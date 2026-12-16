"""Unified runner for AutoGain-RL, 6 baselines, 5 ablations, and Hungarian-aligned CPD diagnostic."""

import os
# Prevent 4x16 BLAS/OMP thread thrashing before importing numpy/torch/scipy under --workers > 1
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
import json
import multiprocessing as mp
import random
import time
from typing import Literal
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr

from env import ManipulationEnv
from autogain import (
    AutoGainTrainer,
    DemoMixedBuffer,
    PhaseAssigner,
    UCBAllocator,
    estimate_completion_gain_and_gates,
    train_bc,
)


@dataclass(frozen=True)
class MethodSpec:
    phase_mode: Literal["cpd", "fixed_window", "oracle"]
    allocator: Literal["none", "full", "uniform", "failure_rate", "oracle", "ucb"]
    use_reachability: bool = True
    use_gating: bool = False
    use_reset: bool = False
    ucb_c: float = 0.8
    run_diagnostic: bool = False


METHOD_SPECS: dict[str, MethodSpec] = {
    "base":                     MethodSpec("cpd",          "none"),
    "full_residual":            MethodSpec("cpd",          "full", use_gating=False, use_reset=False),
    "full_residual_gated":      MethodSpec("cpd",          "full", use_gating=True,  use_reset=False),
    "uniform":                  MethodSpec("oracle",       "uniform",      use_reset=True),
    "failure_rate":             MethodSpec("oracle",       "failure_rate", use_reset=True),
    "oracle":                   MethodSpec("oracle",       "oracle",       use_reset=True),
    "autogain":                 MethodSpec("cpd",          "ucb", use_gating=True,  use_reset=False, run_diagnostic=True),
    "ablation_with_reset":      MethodSpec("cpd",          "ucb", use_gating=True,  use_reset=True),
    "ablation_no_reachability": MethodSpec("cpd",          "ucb", use_reachability=False, use_gating=True, use_reset=False),
    "ablation_greedy":          MethodSpec("cpd",          "ucb", ucb_c=0.0,        use_gating=True, use_reset=False),
    "ablation_fixed_window":    MethodSpec("fixed_window", "ucb", use_gating=True,  use_reset=False),
    "ablation_no_gating":       MethodSpec("cpd",          "ucb", use_gating=False, use_reset=False),
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@contextmanager
def isolated_rng(seed: int):
    """Isolate Python, NumPy, PyTorch CPU, AND PyTorch CUDA RNG states (never clobbers training RNG)."""
    py_state, np_state = random.getstate(), np.random.get_state()
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    set_seed(seed)
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def collect_demos(env: ManipulationEnv, n_demos: int, noisy_bias_phase: int | None = 1):
    """Collect a single shared imperfect demo pool for BOTH base BC and demo_buf (no privileged filtering)."""
    demo_buf = DemoMixedBuffer(env.obs_dim, env.act_dim)
    bc_obs, bc_acts = [], []
    bias_vec = np.array([0.12, -0.10, 0.0], dtype=np.float64)
    demo_succ = 0

    for i in range(n_demos):
        obs = env.reset()
        use_bias = (noisy_bias_phase is not None) and (i % 2 == 0)
        ep_trans = []
        ep_ret = 0.0
        for t in range(env.horizon):
            op = env.oracle_phase()
            act = env.scripted_action(
                noise_std=0.03,
                bias_phase=noisy_bias_phase if use_bias else None,
                bias_vec=bias_vec if use_bias else None,
            )
            nobs, rew, done, info = env.step(act)
            ep_trans.append((obs, act, nobs, done, t, op, info["oracle_phase"]))
            bc_obs.append(obs)
            bc_acts.append(act)
            obs = nobs
            if done:
                ep_ret = 1.0 if info["success"] else 0.0
                demo_succ += int(info["success"])
                break
        for s_t, a_t, ns_t, d_t, t_idx, op_t, onp_t in ep_trans:
            demo_buf.add(s_t, a_t, ep_ret, ns_t, d_t, t=t_idx, oracle_p=op_t, oracle_np=onp_t)
    return demo_buf, np.asarray(bc_obs, dtype=np.float32), np.asarray(bc_acts, dtype=np.float32), demo_succ / max(1, n_demos)


def rollout_base(env: ManipulationEnv, base_policy, n_episodes: int, device: torch.device) -> tuple[list[dict], int]:
    rollouts, total_steps = [], 0
    for _ in range(n_episodes):
        obs = env.reset()
        ep_obs, ep_acts, ep_snaps, ep_oracle = [], [], [], []
        success, fail_info = False, {}
        for _ in range(env.horizon):
            ep_snaps.append(env.snapshot())
            ep_oracle.append(env.oracle_phase())
            act = base_policy.act(obs, device)
            nobs, _, done, info = env.step(act)
            total_steps += 1
            ep_obs.append(obs)
            ep_acts.append(act)
            obs = nobs
            if done:
                success, fail_info = bool(info["success"]), info["fail_states"]
                break
        rollouts.append({
            "obs": np.asarray(ep_obs, dtype=np.float32),
            "acts": np.asarray(ep_acts, dtype=np.float32),
            "snaps": ep_snaps,
            "oracle_phases": np.asarray(ep_oracle, dtype=np.int32),
            "success": success,
            "fail_states": fail_info,
        })
    return rollouts, total_steps


def compute_reach_and_fail_rates(rollouts: list[dict], n_phases: int) -> tuple[np.ndarray, np.ndarray]:
    """Fast reachability and failure-rate refresh from pre-cached ep['phases'] (zero redundant predict/allocs)."""
    reached = np.zeros(n_phases, dtype=np.float64)
    failures = np.zeros(n_phases, dtype=np.float64)
    for ep in rollouts:
        phases = ep["phases"]
        if len(phases) == 0:
            continue
        for p in set(int(x) for x in phases):
            reached[p] += 1.0
        if not ep["success"]:
            failures[int(phases[-1])] += 1.0
    return reached / max(1, len(rollouts)), failures / np.maximum(1.0, reached)


def build_phase_pools(rollouts: list[dict], assigner: PhaseAssigner, horizon: int):
    """Pure pool builder (never mutates input rollout dicts); returns lightweight rollout_records."""
    M = assigner.n_phases
    phase_states = [[] for _ in range(M)]
    entry_snaps = [[] for _ in range(M)]
    rollout_records = []

    for ep in rollouts:
        phases = [
            assigner.predict(ep["obs"][t], t, horizon,
                             oracle_phase=int(ep["oracle_phases"][t]) if assigner.mode == "oracle" else None)
            for t in range(len(ep["obs"]))
        ]
        rollout_records.append({"phases": np.asarray(phases, dtype=np.int32), "success": ep["success"]})
        seen = set()
        for t, p in enumerate(phases):
            phase_states[p].append(ep["obs"][t])
            if p not in seen:
                seen.add(p)
                if "snaps" in ep and t < len(ep["snaps"]):
                    entry_snaps[p].append(ep["snaps"][t])

    obs_dim = rollouts[0]["obs"].shape[1]
    state_arrays = [np.asarray(s, dtype=np.float32) if s else np.zeros((0, obs_dim), dtype=np.float32) for s in phase_states]
    reach_probs, fail_rates = compute_reach_and_fail_rates(rollout_records, M)
    return state_arrays, entry_snaps, rollout_records, reach_probs, fail_rates


def estimate_oracle_completion_gain(env: ManipulationEnv, base_policy, entry_snaps: list[list],
                                    reach_probs: np.ndarray, device: torch.device, n_pairs: int = 8) -> np.ndarray:
    """Oracle paired-episode Completion Gain G_p (Enwerem et al., 2026)."""
    oracle_gains = np.zeros(len(entry_snaps), dtype=np.float64)
    for p, snaps in enumerate(entry_snaps):
        if not snaps:
            continue
        k = min(n_pairs, len(snaps))
        base_succ, corr_succ = 0.0, 0.0
        for snap in snaps[:k]:
            for use_corr in (False, True):
                obs = env.restore(snap)
                for _ in range(env.horizon - snap["timestep"]):
                    act = env.scripted_action() if (use_corr and env.oracle_phase() == p) else base_policy.act(obs, device)
                    obs, _, done, info = env.step(act)
                    if done:
                        if use_corr:
                            corr_succ += float(info["success"])
                        else:
                            base_succ += float(info["success"])
                        break
        oracle_gains[p] = float(reach_probs[p]) * max(0.0, (corr_succ - base_succ) / k)
    return oracle_gains


def compute_cpd_diagnostic(rollouts: list[dict], assigner: PhaseAssigner, cpd_gains: np.ndarray,
                           env: ManipulationEnv, base_policy, horizon: int, device: torch.device) -> dict:
    """Align CPD phases to oracle phases via Hungarian matching and compute Spearman rho honestly."""
    M = assigner.n_phases
    conf = np.zeros((M, M), dtype=np.int64)  # [oracle_p, cpd_p]
    for ep in rollouts:
        for t in range(len(ep["obs"])):
            op = int(ep["oracle_phases"][t])
            cp = assigner.predict(ep["obs"][t], t, horizon)
            conf[op, cp] += 1
    row_ind, col_ind = linear_sum_assignment(-conf)
    align_acc = float(conf[row_ind, col_ind].sum() / max(1, conf.sum()))
    aligned_cpd_gains = np.array([cpd_gains[col_ind[p]] for p in range(M)], dtype=np.float64)

    oracle_assigner = PhaseAssigner(n_phases=M, mode="oracle")
    _, o_snaps, _, o_reach, o_fail = build_phase_pools(rollouts, oracle_assigner, horizon)
    o_oracle = estimate_oracle_completion_gain(env, base_policy, o_snaps, o_reach, device)

    def safe_rho(x, y):
        return float(spearmanr(x, y).statistic) if len(x) > 1 and np.std(x) > 0 and np.std(y) > 0 else 0.0

    return {
        "cpd_alignment_accuracy": align_acc,
        "failure_rate_per_phase": o_fail.tolist(),
        "oracle_gain_per_phase": o_oracle.tolist(),
        "autogain_hat_per_phase": aligned_cpd_gains.tolist(),
        "spearman_autogain_vs_oracle": safe_rho(o_oracle, aligned_cpd_gains),
        "spearman_failrate_vs_oracle": safe_rho(o_oracle, o_fail),
    }


def evaluate_policy(env: ManipulationEnv, trainer: AutoGainTrainer, assigner: PhaseAssigner | None,
                    gates: np.ndarray | None, n_eval: int, use_residual: bool, eval_seed: int = 10_000) -> dict:
    """Evaluate with isolated CPU+CUDA RNG so all methods share identical scenes without clobbering training RNG."""
    succ, fail_counts = 0, {k: 0 for k in ("hard_collision", "jamming", "object_drop", "pose_tilt_error", "timeout")}
    with isolated_rng(eval_seed):
        for _ in range(n_eval):
            obs = env.reset()
            for t in range(env.horizon):
                step_gate = None
                if gates is not None and assigner is not None:
                    op = env.oracle_phase() if assigner.mode == "oracle" else None
                    step_gate = gates[assigner.predict(obs, t, env.horizon, oracle_phase=op)]
                act = trainer.combined_action(obs, gate=step_gate, use_residual=use_residual, deterministic=True)
                obs, _, done, info = env.step(act)
                if done:
                    succ += int(info["success"])
                    for k in fail_counts:
                        fail_counts[k] += int(info["fail_states"].get(k, False))
                    break
    return {"success_rate": succ / max(1, n_eval), "fail_counts": fail_counts}


def select_phase(spec: MethodSpec, ep_idx: int, n_phases: int, ucb: UCBAllocator,
                 gains: np.ndarray, fail_rates: np.ndarray, oracle_gains: np.ndarray) -> int | None:
    if spec.allocator == "full":
        return None
    if spec.allocator == "uniform":
        return (ep_idx - 1) % n_phases
    if spec.allocator == "failure_rate":
        probs = fail_rates + 1e-3
        return int(np.random.choice(n_phases, p=probs / probs.sum()))
    if spec.allocator == "oracle":
        probs = np.maximum(oracle_gains, 0.0) + 1e-3
        return int(np.random.choice(n_phases, p=probs / probs.sum()))
    return ucb.select(gains)


def _run_online_episode(env: ManipulationEnv, trainer: AutoGainTrainer, assigner: PhaseAssigner,
                        gates: np.ndarray | None, p_star: int | None, spec: MethodSpec,
                        entry_snaps: list[list], horizon: int, online_buf: DemoMixedBuffer) -> tuple[np.ndarray, np.ndarray, int, bool, int]:
    """Execute one online training episode, append transitions with collection-time exec_gate, return rollout obs & phases."""
    if spec.use_reset and p_star is not None and entry_snaps[p_star]:
        snap = entry_snaps[p_star][np.random.randint(len(entry_snaps[p_star]))]
        obs, start_t = env.restore(snap), snap["timestep"]
    else:
        obs, start_t = env.reset(), 0

    ep_obs, ep_phases, ep_trans, ep_succ, steps = [], [], [], False, 0
    for t in range(start_t, horizon):
        op = env.oracle_phase() if assigner.mode == "oracle" else None
        cur_p = assigner.predict(obs, t, horizon, oracle_phase=op)
        active_res = (p_star is None) or (cur_p == p_star)
        step_gate = gates[cur_p] if (gates is not None and active_res) else None
        act = trainer.combined_action(obs, gate=step_gate, use_residual=active_res, deterministic=False)
        nobs, _, done, info = env.step(act)
        steps += 1
        next_op = info["oracle_phase"] if assigner.mode == "oracle" else None
        next_p = assigner.predict(nobs, t + 1, horizon, oracle_phase=next_op)
        ep_trans.append((obs, act, nobs, done, t, cur_p, next_p, active_res, step_gate))
        ep_obs.append(obs)
        ep_phases.append(cur_p)
        obs = nobs
        if done:
            ep_succ = bool(info["success"])
            break

    ep_ret = 1.0 if ep_succ else 0.0
    for s_t, a_t, ns_t, d_t, t_idx, cp_t, np_t, ar_t, eg_t in ep_trans:
        online_buf.add(s_t, a_t, ep_ret, ns_t, d_t, t=t_idx, phase=cp_t, next_phase=np_t,
                       res_active=ar_t, exec_gate=eg_t)
    return np.asarray(ep_obs, dtype=np.float32), np.asarray(ep_phases, dtype=np.int32), start_t, ep_succ, steps


def _append_episode_to_pools(ep_arr: np.ndarray, ep_phases: np.ndarray, start_t: int, ep_succ: bool,
                             phase_states: list[np.ndarray], all_rollouts: list[dict]):
    """Batch-append episode observations using pre-computed phases (zero redundant assigner.predict calls)."""
    if len(ep_arr) == 0:
        return
    for p in range(len(phase_states)):
        mask = (ep_phases == p)
        if np.any(mask):
            phase_states[p] = np.vstack([phase_states[p], ep_arr[mask]])[-512:]
    if start_t == 0:
        all_rollouts.append({"phases": ep_phases, "success": ep_succ})


def run_method(method: str, task: str, seed: int, budget: int, n_phases: int,
               n_demos: int, n_init: int, n_eval: int, horizon: int, device: torch.device) -> dict:
    t0_wall = time.perf_counter()
    spec = METHOD_SPECS[method]
    set_seed(seed)
    env = ManipulationEnv(task=task, horizon=horizon, seed=seed)
    demo_buf, bc_obs, bc_acts, demo_sr = collect_demos(env, n_demos=n_demos)
    base_policy = train_bc(bc_obs, bc_acts, epochs=120, device=device)

    init_rollouts, env_steps = rollout_base(env, base_policy, n_episodes=n_init, device=device)
    trainer = AutoGainTrainer(env.obs_dim, env.act_dim, base_policy, gamma=1.0, device=device)
    eval_every = max(1, budget // 5)
    eval_eps = {e for e in range(1, budget + 1) if e % eval_every == 0 or e == budget}
    # Fixed held-out evaluation scenes per seed across ALL checkpoints (ensures exact pairing with frozen base)
    fixed_eval_seed = 10_000 + seed * 100

    if spec.allocator == "none":
        ep0 = {"episode": 0, "env_steps": env_steps, **evaluate_policy(env, trainer, None, None, n_eval, use_residual=False, eval_seed=fixed_eval_seed)}
        curve = [ep0] + [{**ep0, "episode": ep_idx, "env_steps": env_steps} for ep_idx in sorted(eval_eps)]
        env.close()
        return {"method": method, "task": task, "seed": seed, "demo_success_rate": demo_sr, "wall_time_sec": round(time.perf_counter() - t0_wall, 2), "curve": curve, "diagnostic": {}}

    assigner = PhaseAssigner(n_phases=n_phases, mode=spec.phase_mode)
    assigner.fit(init_rollouts)
    # Critical: relabel demo_buf with active PhaseAssigner (zero oracle-phase leakage into autogain)
    demo_buf.relabel_phases(assigner, horizon)

    # Pure pool build ONCE before seeding online_buf (eliminates duplicate predict and prevents diagnostic mutation)
    phase_states, entry_snaps, all_rollouts, reach_probs, fail_rates = build_phase_pools(init_rollouts, assigner, horizon)
    online_buf = DemoMixedBuffer(env.obs_dim, env.act_dim)
    for ep, rec in zip(init_rollouts, all_rollouts):
        T = len(ep["obs"])
        phases = rec["phases"]
        ep_ret = 1.0 if ep["success"] else 0.0
        for t in range(T):
            ns = ep["obs"][t + 1] if t + 1 < T else ep["obs"][t]
            np_id = int(phases[t + 1]) if t + 1 < T else int(phases[t])
            online_buf.add(ep["obs"][t], ep["acts"][t], ep_ret, ns, t == T - 1, t=t,
                           phase=int(phases[t]), next_phase=np_id, res_active=False)

    batch_size = min(128, max(16, demo_buf.size))
    # Critic-only warmup so zero-init actor is not corrupted before Q_succ calibrates
    trainer.update(demo_buf, online_buf, batch_size=batch_size, updates=60, train_actor=False)

    oracle_gains = estimate_oracle_completion_gain(env, base_policy, entry_snaps, reach_probs, device) if spec.allocator == "oracle" else np.zeros(n_phases)
    gains, raw_gates = estimate_completion_gain_and_gates(
        trainer.critic, base_policy, phase_states, reach_probs,
        use_reachability=spec.use_reachability, use_gating=spec.use_gating, device=device,
    )
    gates = raw_gates if spec.use_gating else None

    diagnostic = compute_cpd_diagnostic(init_rollouts, assigner, gains, env, base_policy, horizon, device) if spec.run_diagnostic else {}

    ucb = UCBAllocator(n_phases=n_phases, c=spec.ucb_c)
    curve = [{"episode": 0, "env_steps": env_steps, **evaluate_policy(env, trainer, assigner, gates, n_eval, use_residual=True, eval_seed=fixed_eval_seed)}]

    for ep_idx in range(1, budget + 1):
        p_star = select_phase(spec, ep_idx, n_phases, ucb, gains, fail_rates, oracle_gains)
        ep_arr, ep_phases, start_t, ep_succ, ep_steps = _run_online_episode(
            env, trainer, assigner, gates, p_star, spec, entry_snaps, horizon, online_buf
        )
        env_steps += ep_steps
        _append_episode_to_pools(ep_arr, ep_phases, start_t, ep_succ, phase_states, all_rollouts)

        trainer.update(demo_buf, online_buf, gates=gates, batch_size=batch_size, updates=16)

        if ep_idx % max(2, eval_every // 2) == 0:
            reach_probs, fail_rates = compute_reach_and_fail_rates(all_rollouts[-40:], n_phases)
            if spec.allocator == "ucb" or spec.use_gating:
                gains, raw_gates = estimate_completion_gain_and_gates(
                    trainer.critic, base_policy, phase_states, reach_probs,
                    use_reachability=spec.use_reachability, use_gating=spec.use_gating, device=device,
                )
                if spec.use_gating:
                    gates = raw_gates

        if ep_idx in eval_eps:
            curve.append({"episode": ep_idx, "env_steps": env_steps, **evaluate_policy(env, trainer, assigner, gates, n_eval, use_residual=True, eval_seed=fixed_eval_seed)})

    if spec.run_diagnostic:
        diagnostic["final_cpd_gains"] = gains.tolist()
    env.close()
    return {
        "method": method, "task": task, "seed": seed, "demo_success_rate": demo_sr,
        "wall_time_sec": round(time.perf_counter() - t0_wall, 2),
        "curve": curve, "phase_counts": ucb.counts.tolist(),
        "final_gains": gains.tolist(), "diagnostic": diagnostic,
    }


def _run_job(job: tuple) -> str:
    m, task, s, budget, n_phases, n_demos, n_init, n_eval, horizon, out_dir = job
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = run_method(m, task, s, budget, n_phases, n_demos, n_init, n_eval, horizon, device)
    out_path = os.path.join(out_dir, f"{task}_{m}_seed{s}.json")
    tmp_path = f"{out_path}.{os.getpid()}.tmp"
    with open(tmp_path, "w") as f:
        json.dump(res, f, indent=2)
    os.replace(tmp_path, out_path)
    return f"[{task}] {m:24s} seed={s} | demo_sr={res['demo_success_rate']:.2f} | steps={res['curve'][-1]['env_steps']} | final SR={res['curve'][-1]['success_rate']:.3f} ({res['wall_time_sec']:.0f}s)"


def main():
    p = argparse.ArgumentParser(description="Run AutoGain-RL experiments on Robosuite.")
    p.add_argument("--task", default="PickPlaceCan", choices=["PickPlaceCan", "PickPlaceBread", "NutAssemblySquare", "PickPlaceMilk", "Lift"])
    p.add_argument("--methods", nargs="+", default=list(METHOD_SPECS.keys()))
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--budget", type=int, default=60)
    p.add_argument("--n-phases", type=int, default=4)
    p.add_argument("--n-demos", type=int, default=45)
    p.add_argument("--n-init", type=int, default=15)
    p.add_argument("--n-eval", type=int, default=25)
    p.add_argument("--horizon", type=int, default=160)
    p.add_argument("--workers", type=int, default=1, help="Parallel worker processes (e.g., 4 on 8-core CPU)")
    p.add_argument("--skip-existing", action="store_true", help="Skip (task, method, seed) jobs whose JSON already exists")
    p.add_argument("--out-dir", default="experiments/results")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    jobs = [
        (m, args.task, s, args.budget, args.n_phases, args.n_demos, args.n_init, args.n_eval, args.horizon, args.out_dir)
        for m in args.methods for s in args.seeds
        if not (args.skip_existing and os.path.exists(os.path.join(args.out_dir, f"{args.task}_{m}_seed{s}.json")))
    ]
    if args.workers <= 1:
        for job in jobs:
            print(_run_job(job), flush=True)
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            for fut in as_completed([ex.submit(_run_job, j) for j in jobs]):
                print(fut.result(), flush=True)


if __name__ == "__main__":
    main()
