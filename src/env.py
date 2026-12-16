"""Thin Robosuite wrapper: state-snapshot reset, formal fail-states, oracle phases, and scripted controller."""

import copy
import numpy as np
import robosuite as suite


FAIL_THRESHOLDS = {
    "contact_force": 150.0,   # N: hard collision
    "wrench_norm": 80.0,      # N*m: jamming / wedging
    "tilt_rad": 0.65,         # rad (~37 deg): excessive object tilt
    "drop_clearance": 0.01,   # m above initial table_z: dropped back to table mid-transport
}

_OBJ_PREFIXES = ("SquareNut", "RoundNut", "Can", "Bread", "cube", "Milk")


def _quat_yaw(q_xyzw: np.ndarray) -> float:
    x, y, z, w = q_xyzw
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


class ManipulationEnv:
    """Minimal multi-phase manipulation wrapper over Robosuite (Panda, OSC_POSE)."""

    def __init__(self, task: str = "PickPlaceCan", horizon: int = 160, seed: int = 0):
        self.task = task
        self.horizon = horizon
        self.rng = np.random.default_rng(seed)
        self.env = suite.make(
            env_name=task,
            robots="Panda",
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            use_object_obs=True,
            reward_shaping=False,
            control_freq=20,
            horizon=horizon,
        )
        self._obs_keys: list[str] = []
        self._obj_pos_key: str = ""
        self._obj_quat_key: str = ""
        self._obs_dict: dict = {}
        self._lifted_once: bool = False
        self._had_tilt_error: bool = False
        self._table_z: float = 0.82
        self._grasp_dwell: int = 0

        obs = self.reset()
        self.obs_dim = obs.shape[0]
        self.act_dim = self.env.action_dim

    def _bind_obs_schema(self, obs_dict: dict):
        if self._obs_keys:
            return
        self._obs_keys = sorted(
            k for k, v in obs_dict.items()
            if isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.number)
        )
        for prefix in _OBJ_PREFIXES:
            if f"{prefix}_pos" in obs_dict and f"{prefix}_quat" in obs_dict:
                self._obj_pos_key = f"{prefix}_pos"
                self._obj_quat_key = f"{prefix}_quat"
                return
        raise KeyError(f"Task '{self.task}' has no recognized object pose keys in {list(obs_dict.keys())}")

    def _sync_obs(self, obs_dict: dict) -> np.ndarray:
        """Canonical state sync: updates cached obs and lifted flag in one place."""
        self._bind_obs_schema(obs_dict)
        self._obs_dict = obs_dict
        if (float(obs_dict[self._obj_pos_key][2]) - self._table_z) > 0.04:
            self._lifted_once = True
        return np.concatenate([obs_dict[k].ravel() for k in self._obs_keys]).astype(np.float32)

    def reset(self) -> np.ndarray:
        obs_dict = self.env.reset()
        self._bind_obs_schema(obs_dict)
        self._lifted_once = False
        self._had_tilt_error = False
        self._grasp_dwell = 0
        self._table_z = float(obs_dict[self._obj_pos_key][2])
        return self._sync_obs(obs_dict)

    def snapshot(self) -> dict:
        return {
            "sim_state": copy.deepcopy(self.env.sim.get_state()),
            "ctrl": self.env.sim.data.ctrl.copy(),
            "obs_cache": copy.deepcopy(self.env._obs_cache),
            "timestep": int(self.env.timestep),
            "cur_time": float(self.env.cur_time),
            "lifted_once": bool(self._lifted_once),
            "had_tilt_error": bool(self._had_tilt_error),
            "table_z": float(self._table_z),
            "grasp_dwell": int(self._grasp_dwell),
        }

    def restore(self, snap: dict) -> np.ndarray:
        self.env.sim.set_state(copy.deepcopy(snap["sim_state"]))
        self.env.sim.data.ctrl[:] = snap["ctrl"]
        self.env.sim.forward()
        self.env._obs_cache = copy.deepcopy(snap["obs_cache"])
        self.env.timestep = snap["timestep"]
        self.env.cur_time = snap["cur_time"]
        self.env.done = False
        self._lifted_once = snap["lifted_once"]
        self._had_tilt_error = snap["had_tilt_error"]
        self._table_z = snap["table_z"]
        self._grasp_dwell = snap["grasp_dwell"]
        return self._sync_obs(self.env._get_observations(force_update=True))

    def object_pos(self) -> np.ndarray:
        return np.asarray(self._obs_dict[self._obj_pos_key], dtype=np.float64)

    def object_quat(self) -> np.ndarray:
        return np.asarray(self._obs_dict[self._obj_quat_key], dtype=np.float64)

    def grasp_point(self) -> np.ndarray:
        """Grasp target point (nut handle for NutAssemblySquare, object center otherwise)."""
        obj = self.object_pos()
        if "NutAssembly" in self.task:
            yaw = _quat_yaw(self.object_quat())
            # SquareNut handle extends ~0.055m along local +x axis
            return obj + np.array([0.055 * np.cos(yaw), 0.055 * np.sin(yaw), 0.0])
        return obj

    def target_pos(self) -> np.ndarray:
        if "NutAssembly" in self.task:
            peg_id = self.env.sim.model.body_name2id("peg1")
            return self.env.sim.data.body_xpos[peg_id].copy() + np.array([0.0, 0.0, 0.14])
        if "PickPlace" in self.task and hasattr(self.env, "target_bin_placements"):
            idx = getattr(self.env, "object_id", 0)
            return np.asarray(self.env.target_bin_placements[idx], dtype=np.float64) + np.array([0.0, 0.0, 0.16])
        p = self.object_pos().copy()
        p[2] = self._table_z + 0.15
        return p

    def oracle_phase(self) -> int:
        """Pure 4-phase ground-truth query (ONLY for Oracle baseline & diagnostic evaluation)."""
        eef = np.asarray(self._obs_dict["robot0_eef_pos"], dtype=np.float64)
        gp = self.grasp_point()
        obj = self.object_pos()
        tgt = self.target_pos()
        if (obj[2] - self._table_z) <= 0.04:
            return 0 if np.linalg.norm(eef[:2] - gp[:2]) > 0.035 else 1
        return 2 if np.linalg.norm(obj[:2] - tgt[:2]) > 0.06 else 3

    def check_fail_states(self, success: bool) -> dict[str, bool]:
        """Objective physics fail-state checks (anti-reward-hacking)."""
        cfrc = np.asarray(self.env.sim.data.cfrc_ext)
        max_force = float(np.max(np.linalg.norm(cfrc[:, 3:], axis=1))) if cfrc.size else 0.0
        max_torque = float(np.max(np.linalg.norm(cfrc[:, :3], axis=1))) if cfrc.size else 0.0
        obj = self.object_pos()
        q = self.object_quat()
        tilt = float(np.arccos(np.clip(1.0 - 2.0 * (q[0] ** 2 + q[1] ** 2), -1.0, 1.0)))

        in_transport = self._lifted_once and not success and self.oracle_phase() < 3
        return {
            "hard_collision": max_force > FAIL_THRESHOLDS["contact_force"],
            "jamming": max_torque > FAIL_THRESHOLDS["wrench_norm"],
            "object_drop": bool(in_transport and obj[2] < self._table_z + FAIL_THRESHOLDS["drop_clearance"]),
            "pose_tilt_error": bool(in_transport and tilt > FAIL_THRESHOLDS["tilt_rad"]),
            "timeout": bool(self.env.timestep >= self.horizon and not success),
        }

    def step(self, action: np.ndarray):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        obs_dict, _, done, info = self.env.step(action)
        flat_obs = self._sync_obs(obs_dict)
        raw_success = bool(self.env._check_success())
        fails = self.check_fail_states(raw_success)
        if fails["pose_tilt_error"]:
            self._had_tilt_error = True
        # Latch episode-level tilt error into fail_states so terminal logging never undercounts mid-transport tilts
        fails["pose_tilt_error"] = self._had_tilt_error
        hard_fail = fails["hard_collision"] or fails["jamming"] or fails["object_drop"]
        any_fail = hard_fail or self._had_tilt_error
        success = raw_success and not any_fail
        # Terminate on raw_success even if tilt latched (prevents zombie post-placement flailing)
        terminated = raw_success or hard_fail or bool(done)
        reward = 1.0 if success else 0.0
        info = {
            **info,
            "success": success,
            "fail_states": fails,
            "hard_fail": hard_fail,
            "oracle_phase": self.oracle_phase(),
        }
        return flat_obs, reward, terminated, info

    def scripted_action(self, noise_std: float = 0.0, bias_phase: int | None = None, bias_vec: np.ndarray | None = None) -> np.ndarray:
        """Multi-phase proportional controller with grasp-dwell and yaw alignment."""
        eef = np.asarray(self._obs_dict["robot0_eef_pos"], dtype=np.float64)
        eef_q = np.asarray(self._obs_dict["robot0_eef_quat"], dtype=np.float64)
        gp, obj, tgt, phase = self.grasp_point(), self.object_pos(), self.target_pos(), self.oracle_phase()
        act = np.zeros(self.act_dim, dtype=np.float64)

        if phase == 0:  # Approach above grasp point (open gripper)
            self._grasp_dwell = 0
            goal = gp + np.array([0.0, 0.0, 0.06])
            act[:3] = np.clip(8.0 * (goal - eef), -1.0, 1.0)
            act[-1] = -1.0
        elif phase == 1:  # Descend -> dwell to close gripper -> lift cleanly
            z_err = eef[2] - gp[2]
            if z_err > 0.012 and self._grasp_dwell == 0:
                act[:3] = np.clip(8.0 * (gp - eef), -1.0, 1.0)
                act[-1] = -1.0
            elif self._grasp_dwell < 6:
                self._grasp_dwell += 1
                act[:3] = np.clip(4.0 * (gp - eef), -0.3, 0.3)
                act[-1] = 1.0  # hold still while closing fingers
            else:
                act[:3] = np.array([0.0, 0.0, 0.9])
                act[-1] = 1.0
        elif phase == 2:  # Lift to safe clearance & transport above target
            safe_z = max(self._table_z + 0.16, tgt[2] + 0.02)
            goal = np.array([tgt[0], tgt[1], safe_z])
            if eef[2] < safe_z - 0.04:
                act[:3] = np.array([0.0, 0.0, 0.9])
            else:
                act[:3] = np.clip(8.0 * (goal - eef), -1.0, 1.0)
            act[-1] = 1.0
        else:  # Lower into target & release
            drop_goal = tgt - np.array([0.0, 0.0, 0.06])
            act[:3] = np.clip(6.0 * (drop_goal - eef), -1.0, 1.0)
            act[-1] = -1.0 if np.linalg.norm(eef[:2] - drop_goal[:2]) < 0.05 and eef[2] < tgt[2] else 1.0

        # Yaw alignment for NutAssemblySquare
        if "NutAssembly" in self.task and phase in (0, 1):
            yaw_err = np.arctan2(np.sin(_quat_yaw(self.object_quat()) - _quat_yaw(eef_q)),
                                 np.cos(_quat_yaw(self.object_quat()) - _quat_yaw(eef_q)))
            act[5] = float(np.clip(2.0 * yaw_err, -1.0, 1.0))

        if bias_phase is not None and phase == bias_phase and bias_vec is not None:
            act[:len(bias_vec)] += bias_vec
        if noise_std > 0.0:
            act[:3] += self.rng.normal(0.0, noise_std, size=3)
        return np.clip(act, -1.0, 1.0).astype(np.float32)

    def close(self):
        self.env.close()
