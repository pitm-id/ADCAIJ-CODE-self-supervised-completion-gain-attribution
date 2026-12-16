"""Core AutoGain-RL modules: Base BC, Standardized CPD Phase Discovery, Undiscounted Q_succ + Gating, Discounted-UCB Residual RL."""

import math
from typing import Literal
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(in_dim: int, out_dim: int, hidden: int = 128) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.ReLU(),
        nn.Linear(hidden, out_dim),
    )


class BaseBCPolicy(nn.Module):
    """Frozen imitation base policy pi_base(s) with registered input normalization."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))
        self.net = mlp(obs_dim, act_dim, hidden)

    def normalize(self, obs: torch.Tensor) -> torch.Tensor:
        return (obs - self.obs_mean) / self.obs_std

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(self.normalize(obs)))

    @torch.no_grad()
    def act(self, obs: np.ndarray, device: torch.device) -> np.ndarray:
        x = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        return self.forward(x).squeeze(0).cpu().numpy()


def train_bc(obs_arr: np.ndarray, act_arr: np.ndarray, epochs: int = 120, batch_size: int = 256,
             lr: float = 1e-3, device: torch.device = torch.device("cpu")) -> BaseBCPolicy:
    policy = BaseBCPolicy(obs_arr.shape[1], act_arr.shape[1]).to(device)
    obs_t = torch.as_tensor(obs_arr, dtype=torch.float32, device=device)
    act_t = torch.as_tensor(act_arr, dtype=torch.float32, device=device)
    policy.obs_mean.copy_(obs_t.mean(dim=0))
    policy.obs_std.copy_(obs_t.std(dim=0, unbiased=False) + 1e-6)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    n = len(obs_t)
    for _ in range(epochs):
        perm = torch.as_tensor(np.random.permutation(n), dtype=torch.long, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            loss = F.mse_loss(policy(obs_t[idx]), act_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    for p in policy.parameters():
        p.requires_grad_(False)
    policy.eval()
    return policy


# ---------------------------------------------------------------------------
# Module 1: Self-Supervised Phase Discovery (Standardized Exact DP CPD)
# ---------------------------------------------------------------------------

def segment_trajectory_cpd(obs: np.ndarray, acts: np.ndarray, n_phases: int = 4) -> np.ndarray:
    """Segment trajectory into M latent phases via vectorized exact L2 change-point DP.

    shortcut: uses L2 variance cost on standardized (s, a, Delta_s); upgrade to RBF kernel cost if non-linear clusters overlap.
    """
    T = len(obs)
    if T < n_phases * 2:
        return np.clip(np.arange(T) * n_phases // max(1, T), 0, n_phases - 1).astype(np.int32)

    delta_s = np.zeros_like(obs)
    delta_s[:-1] = obs[1:] - obs[:-1]
    feat = np.concatenate([obs, acts, delta_s], axis=1)
    Z = (feat - feat.mean(axis=0, keepdims=True)) / (feat.std(axis=0, keepdims=True) + 1e-6)

    csum = np.vstack([np.zeros((1, Z.shape[1])), np.cumsum(Z, axis=0)])
    csum2 = np.concatenate([[0.0], np.cumsum(np.sum(Z * Z, axis=1))])

    inf = 1e18
    dp = np.full((n_phases + 1, T + 1), inf)
    prev = np.zeros((n_phases + 1, T + 1), dtype=np.int32)
    dp[0, 0] = 0.0
    min_len = max(2, T // (n_phases * 4))

    for m in range(1, n_phases + 1):
        k_lo = (m - 1) * min_len
        for t in range(m * min_len, T + 1):
            ks = np.arange(k_lo, t - min_len + 1)
            lengths = (t - ks).astype(np.float64)
            seg_sum = csum[t] - csum[ks]
            costs = dp[m - 1, ks] + (csum2[t] - csum2[ks]) - np.sum(seg_sum * seg_sum, axis=1) / lengths
            best = int(np.argmin(costs))
            dp[m, t] = costs[best]
            prev[m, t] = ks[best]

    bounds = [T]
    curr = T
    for m in range(n_phases, 0, -1):
        curr = int(prev[m, curr])
        bounds.append(curr)
    bounds.reverse()

    labels = np.zeros(T, dtype=np.int32)
    for p in range(n_phases):
        labels[bounds[p]:bounds[p + 1]] = p
    return labels


class PhaseAssigner:
    """Unified phase mapper ('cpd', 'fixed_window', 'oracle') using standardized obs centroids."""

    def __init__(self, n_phases: int = 4, mode: Literal["cpd", "fixed_window", "oracle"] = "cpd"):
        self.n_phases = n_phases
        self.mode = mode
        self.obs_mean: np.ndarray | None = None
        self.obs_std: np.ndarray | None = None
        self.centroids: np.ndarray | None = None

    def fit(self, rollouts: list[dict]):
        if self.mode != "cpd":
            return
        all_obs = np.concatenate([ep["obs"] for ep in rollouts], axis=0)
        self.obs_mean = all_obs.mean(axis=0)
        self.obs_std = all_obs.std(axis=0) + 1e-6

        # Exclude severely truncated crashes (<40% median length) from corrupting late-phase centroids
        med_len = float(np.median([len(ep["obs"]) for ep in rollouts]))
        eligible = [ep for ep in rollouts if len(ep["obs"]) >= max(self.n_phases * 2, 0.4 * med_len)] or rollouts

        buckets = [[] for _ in range(self.n_phases)]
        for ep in eligible:
            labels = segment_trajectory_cpd(ep["obs"], ep["acts"], self.n_phases)
            z_obs = (ep["obs"] - self.obs_mean) / self.obs_std
            for t, p in enumerate(labels):
                buckets[p].append(z_obs[t])
        self.centroids = np.stack([
            np.mean(b, axis=0) if b else np.zeros_like(self.obs_mean)
            for b in buckets
        ])

    def predict(self, obs: np.ndarray, t: int, horizon: int, oracle_phase: int | None = None) -> int:
        if self.mode == "oracle":
            assert oracle_phase is not None, "oracle_phase required when mode='oracle'"
            return int(oracle_phase)
        if self.mode == "fixed_window" or self.centroids is None:
            return min(self.n_phases - 1, int(t * self.n_phases / max(1, horizon)))
        z = (obs - self.obs_mean) / self.obs_std
        return int(np.argmin(np.linalg.norm(self.centroids - z[None, :], axis=1)))


# ---------------------------------------------------------------------------
# Demo-Mixed Replay Buffer (with self-supervised phase relabeling)
# ---------------------------------------------------------------------------

class DemoMixedBuffer:
    def __init__(self, obs_dim: int, act_dim: int, capacity: int = 50_000):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros((capacity, 1), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)
        self.step_t = np.zeros(capacity, dtype=np.int32)
        self.phase = np.zeros(capacity, dtype=np.int64)
        self.next_phase = np.zeros(capacity, dtype=np.int64)
        self.oracle_p = np.zeros(capacity, dtype=np.int64)
        self.oracle_np = np.zeros(capacity, dtype=np.int64)
        self.res_active = np.ones((capacity, 1), dtype=np.float32)
        self.exec_gate = np.ones((capacity, act_dim), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, s, a, r, ns, d, t: int = 0, phase: int = 0, next_phase: int = 0,
            oracle_p: int = 0, oracle_np: int = 0, res_active: bool = True,
            exec_gate: np.ndarray | None = None):
        self.obs[self.ptr] = s
        self.act[self.ptr] = a
        self.rew[self.ptr] = r
        self.next_obs[self.ptr] = ns
        self.done[self.ptr] = float(d)
        self.step_t[self.ptr] = t
        self.phase[self.ptr] = phase
        self.next_phase[self.ptr] = next_phase
        self.oracle_p[self.ptr] = oracle_p
        self.oracle_np[self.ptr] = oracle_np
        self.res_active[self.ptr] = float(res_active)
        self.exec_gate[self.ptr] = 1.0 if exec_gate is None else exec_gate
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def relabel_phases(self, assigner: PhaseAssigner, horizon: int):
        """Relabel all stored transitions using the active PhaseAssigner (eliminates oracle leakage)."""
        for i in range(self.size):
            t = int(self.step_t[i])
            op = int(self.oracle_p[i]) if assigner.mode == "oracle" else None
            onp = int(self.oracle_np[i]) if assigner.mode == "oracle" else None
            self.phase[i] = assigner.predict(self.obs[i], t, horizon, oracle_phase=op)
            self.next_phase[i] = assigner.predict(self.next_obs[i], t + 1, horizon, oracle_phase=onp)

    def sample(self, batch_size: int, device: torch.device):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.as_tensor(self.obs[idx], device=device),
            torch.as_tensor(self.act[idx], device=device),
            torch.as_tensor(self.rew[idx], device=device),
            torch.as_tensor(self.next_obs[idx], device=device),
            torch.as_tensor(self.done[idx], device=device),
            torch.as_tensor(self.phase[idx], device=device),
            torch.as_tensor(self.next_phase[idx], device=device),
            torch.as_tensor(self.res_active[idx], device=device),
            torch.as_tensor(self.exec_gate[idx], device=device),
        )


def sample_mixed(demo_buf: DemoMixedBuffer, online_buf: DemoMixedBuffer, batch_size: int, device: torch.device):
    if online_buf.size < batch_size // 2:
        return demo_buf.sample(batch_size, device)
    half = batch_size // 2
    b1 = demo_buf.sample(half, device)
    b2 = online_buf.sample(batch_size - half, device)
    return tuple(torch.cat([x, y], dim=0) for x, y in zip(b1, b2))


# ---------------------------------------------------------------------------
# Module 2: Undiscounted Q_succ Critic + Counterfactual Completion Gain + Gating
# ---------------------------------------------------------------------------

class SuccessCritic(nn.Module):
    """Twin Q_succ(s, a) in [0, 1] predicting undiscounted full-task terminal success probability."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128):
        super().__init__()
        self.q1 = mlp(obs_dim + act_dim, 1, hidden)
        self.q2 = mlp(obs_dim + act_dim, 1, hidden)

    def forward(self, obs: torch.Tensor, act: torch.Tensor):
        x = torch.cat([obs, act], dim=-1)
        return torch.sigmoid(self.q1(x)), torch.sigmoid(self.q2(x))

    def min_q(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        q1, q2 = self.forward(obs, act)
        return torch.minimum(q1, q2)


class ResidualPolicy(nn.Module):
    """Zero-initialized residual policy pi_res(delta_a | s) bounded in [-1, 1] with fixed exploration std."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128, log_std: float = -2.5):
        super().__init__()
        self.act_dim = act_dim
        self.expl_std = math.exp(log_std)
        self.net = mlp(obs_dim, act_dim, hidden)
        # Zero-init final layer (Silver et al., 2018) so initial residual starts at 0 with gentle std (~0.082)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)

    def sample(self, obs: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        mu = self.forward(obs)
        return torch.tanh(mu) if deterministic else torch.tanh(mu + self.expl_std * torch.randn_like(mu))


def estimate_completion_gain_and_gates(
    critic: SuccessCritic,
    base_policy: BaseBCPolicy,
    phase_states: list[np.ndarray],
    reach_probs: np.ndarray,
    eps: float = 0.25,
    n_candidates: int = 16,
    grad_steps: int = 3,
    use_reachability: bool = True,
    use_gating: bool = True,
    device: torch.device = torch.device("cpu"),
) -> tuple[np.ndarray, np.ndarray]:
    """Compute online counterfactual completion gain G_hat_p (Eq. 4) and action-dimension gates g_p (Eq. 5)."""
    M, act_dim = len(phase_states), base_policy.act_dim
    gains = np.zeros(M, dtype=np.float64)
    gates = np.ones((M, act_dim), dtype=np.float32)

    critic.eval()
    for p, states in enumerate(phase_states):
        if len(states) == 0:
            continue
        idx = np.random.choice(len(states), size=min(64, len(states)), replace=False)
        s_raw = torch.as_tensor(states[idx], dtype=torch.float32, device=device)
        s = base_policy.normalize(s_raw)
        with torch.no_grad():
            a_base = base_policy(s_raw)
            v_succ = critic.min_q(s, a_base)
            # Include delta=0 among candidates so q_max >= v_succ holds without optimizer noise
            cand = (torch.rand(len(s), n_candidates, act_dim, device=device) * 2.0 - 1.0) * eps
            cand[:, 0, :] = 0.0
            s_rep = s.unsqueeze(1).expand(-1, n_candidates, -1).reshape(-1, s.shape[-1])
            a_cand = torch.clamp(a_base.unsqueeze(1) + cand, -1.0, 1.0).reshape(-1, act_dim)
            q_cand = critic.min_q(s_rep, a_cand).view(len(s), n_candidates)
            q_init, best_idx = q_cand.max(dim=1)
            q_init = q_init.unsqueeze(-1)
            best_delta = cand[torch.arange(len(s), device=device), best_idx]

        delta = best_delta.clone().detach().requires_grad_(True)
        for _ in range(grad_steps):
            q_val = critic.min_q(s, torch.clamp(a_base + delta, -1.0, 1.0)).sum()
            grad = torch.autograd.grad(q_val, delta, create_graph=False)[0]
            delta = torch.clamp(delta + 0.03 * grad.sign(), -eps, eps).detach().requires_grad_(True)

        with torch.no_grad():
            # Monotonicity guard: never degrade below best sampled candidate (which includes delta=0)
            q_max = torch.maximum(q_init, critic.min_q(s, torch.clamp(a_base + delta, -1.0, 1.0)))
            delta_p = max(0.0, float((q_max - v_succ).mean().item()))
        gains[p] = (float(reach_probs[p]) if use_reachability else 1.0) * delta_p

        if use_gating:
            a_in = a_base.clone().detach().requires_grad_(True)
            g_act = torch.autograd.grad(critic.min_q(s, a_in).sum(), a_in)[0].abs().mean(dim=0).detach().cpu().numpy()
            gates[p] = np.where(g_act / (g_act.max() + 1e-8) >= 0.25, 1.0, 0.1).astype(np.float32)

    return gains, gates


# ---------------------------------------------------------------------------
# Module 3: Non-Stationary Discounted-UCB Allocator + Undiscounted Residual RL
# ---------------------------------------------------------------------------

class UCBAllocator:
    """Discounted-UCB allocator on normalized gains with mandatory 1-pull-per-phase initialization."""

    def __init__(self, n_phases: int, c: float = 0.8, discount: float = 0.95):
        self.counts = np.zeros(n_phases, dtype=np.int64)
        self.eff_counts = np.zeros(n_phases, dtype=np.float64)
        self.c = c
        self.discount = discount

    def select(self, gains: np.ndarray) -> int:
        # Ensure every latent phase is visited at least once before bandit exploitation
        if np.any(self.counts == 0):
            p = int(np.argmin(self.counts))
        else:
            self.eff_counts *= self.discount
            n_eff = max(2.0, float(self.eff_counts.sum()) + 1.0)
            g_scale = gains / (float(np.max(gains)) + 1e-8) if np.max(gains) > 0 else gains
            scores = g_scale if self.c <= 0.0 else g_scale + self.c * np.sqrt(math.log(n_eff) / (self.eff_counts + 1.0))
            p = int(np.argmax(scores))
        self.counts[p] += 1
        self.eff_counts[p] += 1.0
        return p


class AutoGainTrainer:
    """Off-policy AWR residual actor over undiscounted (gamma=1.0) MC-TD terminal-success critic Q_succ."""

    def __init__(self, obs_dim: int, act_dim: int, base_policy: BaseBCPolicy,
                 alpha_res: float = 0.25, gamma: float = 1.0, lr: float = 3e-4,
                 device: torch.device = torch.device("cpu")):
        self.device = device
        self.base_policy = base_policy
        self.alpha_res = alpha_res
        self.gamma = gamma
        self.critic = SuccessCritic(obs_dim, act_dim).to(device)
        self.critic_target = SuccessCritic(obs_dim, act_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.actor = ResidualPolicy(obs_dim, act_dim).to(device)
        self.q_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.pi_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.awr_temp = 0.1

    @torch.no_grad()
    def combined_action(self, obs: np.ndarray, gate: np.ndarray | None = None,
                        use_residual: bool = True, deterministic: bool = False) -> np.ndarray:
        """Single GPU round-trip for base + gated residual action."""
        s_raw = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        a_base = self.base_policy(s_raw)
        if not use_residual:
            return a_base.squeeze(0).cpu().numpy()
        delta = self.actor.sample(self.base_policy.normalize(s_raw), deterministic=deterministic)
        if gate is not None:
            delta = delta * torch.as_tensor(gate, dtype=torch.float32, device=self.device)
        return torch.clamp(a_base + self.alpha_res * delta, -1.0, 1.0).squeeze(0).cpu().numpy()

    def update(self, demo_buf: DemoMixedBuffer, online_buf: DemoMixedBuffer,
               gates: np.ndarray | None = None, batch_size: int = 128, updates: int = 1,
               train_actor: bool = True) -> dict:
        gates_t = torch.as_tensor(gates, dtype=torch.float32, device=self.device) if gates is not None else None
        last_q, last_pi = 0.0, 0.0
        for _ in range(updates):
            s_raw, a, r_mc, ns_raw, d, p_idx, np_idx, res_active, exec_gate = sample_mixed(
                demo_buf, online_buf, batch_size, self.device
            )
            s = self.base_policy.normalize(s_raw)
            ns = self.base_policy.normalize(ns_raw)
            with torch.no_grad():
                ndelta = self.actor.sample(ns, deterministic=False)
                if gates_t is not None:
                    ndelta = ndelta * gates_t[np_idx]
                na = torch.clamp(self.base_policy(ns_raw) + self.alpha_res * ndelta, -1.0, 1.0)
                td_target = torch.clamp((1.0 - d) * self.gamma * self.critic_target.min_q(ns, na) + d * r_mc, 0.0, 1.0)
                # Blend exact MC episode outcome (r_mc in {0,1}) with TD for fast, calibrated Q_succ
                target = 0.5 * r_mc + 0.5 * td_target

            q1, q2 = self.critic(s, a)
            q_loss = F.binary_cross_entropy(q1, target) + F.binary_cross_entropy(q2, target)
            self.q_opt.zero_grad()
            q_loss.backward()
            self.q_opt.step()

            # Guard against zero-active mini-batches so Adam momentum cannot drift actor weights
            active_count = float(res_active.sum().item())
            if train_actor and active_count > 0.0:
                with torch.no_grad():
                    a_base = self.base_policy(s_raw)
                    adv = self.critic.min_q(s, a) - self.critic.min_q(s, a_base)
                    weights = torch.exp(torch.clamp(adv / self.awr_temp, -5.0, 5.0))
                    w_denom = (weights * res_active).sum() / active_count
                    weights = weights / (w_denom + 1e-6)
                    # Exact pre-gate inversion using collection-time exec_gate (1.0 for demos/ungated)
                    target_delta = torch.clamp((a - a_base) / (self.alpha_res * exec_gate), -1.0, 1.0)
                pred_delta = torch.tanh(self.actor(s))
                sq_err = (pred_delta - target_delta).pow(2)
                if gates_t is not None:
                    sq_err = sq_err * gates_t[p_idx]
                pi_loss = (weights * res_active * sq_err.mean(dim=-1, keepdim=True)).sum() / active_count
                self.pi_opt.zero_grad()
                pi_loss.backward()
                self.pi_opt.step()
                last_pi = float(pi_loss.item())

            with torch.no_grad():
                for p, tp in zip(self.critic.parameters(), self.critic_target.parameters()):
                    tp.data.mul_(0.995).add_(0.005 * p.data)
            last_q = float(q_loss.item())
        return {"q_loss": last_q, "pi_loss": last_pi}
