"""End-to-end verification tests covering physics, scripted demos, zero oracle leakage, and statistical reporting."""

import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from env import ManipulationEnv
from autogain import (
    AutoGainTrainer,
    DemoMixedBuffer,
    PhaseAssigner,
    SuccessCritic,
    UCBAllocator,
    estimate_completion_gain_and_gates,
    segment_trajectory_cpd,
    train_bc,
)
import pytest
from run_experiments import build_phase_pools, collect_demos, compute_cpd_diagnostic, isolated_rng, rollout_base, run_method
from eval_plot import holm_bonferroni, iqm_bootstrap_ci, paired_permutation_pvalue


def test_env_snapshot_fail_states_and_scripted_success():
    env = ManipulationEnv(task="Lift", horizon=120, seed=0)
    obs = env.reset()
    snap = env.snapshot()
    _, rew, _, info = env.step(env.scripted_action())
    assert rew in (0.0, 1.0)
    assert set(info["fail_states"].keys()) == {"hard_collision", "jamming", "object_drop", "pose_tilt_error", "timeout"}
    assert np.allclose(obs, env.restore(snap), atol=1e-4)

    # Verify scripted_action actually solves Lift cleanly
    succ = False
    for _ in range(120):
        _, _, d, info = env.step(env.scripted_action(noise_std=0.0))
        if d:
            succ = info["success"]
            break
    assert succ, "scripted_action() must solve Lift cleanly"
    env.close()

    # Regression test: PickPlaceCan multi-step restore must restore _obs_cache cleanly (no stale Can_to_eef)
    can_env = ManipulationEnv(task="PickPlaceCan", horizon=160, seed=0)
    obs_can = can_env.reset()
    for _ in range(15):
        obs_can, _, d, _ = can_env.step(can_env.scripted_action())
        if d:
            break
    snap_can = can_env.snapshot()
    can_env.reset()
    for _ in range(10):
        can_env.step(can_env.scripted_action())
    restored_can = can_env.restore(snap_can)
    assert np.allclose(obs_can, restored_can, atol=2e-3), f"Stale _obs_cache max err={np.max(np.abs(obs_can - restored_can)):.4f}"
    can_env.close()


def test_standardized_cpd_relabeling_and_counterfactual_gain():
    rng = np.random.default_rng(0)
    obs = np.vstack([rng.normal(loc=p * 5.0, scale=0.2, size=(12, 8)) for p in range(4)]).astype(np.float32)
    acts = np.zeros((48, 4), dtype=np.float32)
    labels = segment_trajectory_cpd(obs, acts, n_phases=4)
    assert labels.shape == (48,) and len(set(labels.tolist())) == 4
    # Short trajectory guard (n_phases < T < 2*n_phases) must assign all phases, not collapse to phase 3
    short_labels = segment_trajectory_cpd(obs[:6], acts[:6], n_phases=4)
    assert len(set(short_labels.tolist())) == 4

    assigner = PhaseAssigner(n_phases=4, mode="cpd")
    assigner.fit([{"obs": obs, "acts": acts}])
    assert assigner.obs_mean is not None and assigner.obs_std is not None

    # Verify demo_buf relabeling replaces oracle IDs with CPD IDs (no oracle leakage)
    buf = DemoMixedBuffer(8, 4, capacity=64)
    for t in range(48):
        buf.add(obs[t], acts[t], 0.0, obs[min(47, t + 1)], t == 47, t=t, oracle_p=3, oracle_np=3)
    buf.relabel_phases(assigner, horizon=48)
    assert len(set(buf.phase[:48].tolist())) == 4

    base = train_bc(obs, acts, epochs=2)
    critic = SuccessCritic(8, 4)
    phase_states = [obs[p * 12:(p + 1) * 12] for p in range(4)]
    gains, gates = estimate_completion_gain_and_gates(
        critic, base, phase_states, np.array([1.0, 0.9, 0.7, 0.4]), use_gating=True
    )
    assert gains.shape == (4,) and np.all(gains >= 0.0)
    assert gates.shape == (4, 4) and np.all((gates == 0.1) | (gates == 1.0))

    # Regression test: action-invariant critic MUST yield zero gain (guards against (N,) vs (N,1) broadcast bug)
    class ActionInvariantCritic(torch.nn.Module):
        def min_q(self, s, a):
            return torch.sigmoid(s[:, :1]) + 0.0 * a.sum(dim=-1, keepdim=True)
    inv_gains, _ = estimate_completion_gain_and_gates(
        ActionInvariantCritic(), base, phase_states, np.ones(4), use_gating=False
    )
    assert np.allclose(inv_gains, 0.0, atol=1e-6), f"Broadcast bug: {inv_gains}"

    ucb = UCBAllocator(4, c=0.8)
    assert all(0 <= ucb.select(gains) < 4 for _ in range(8))

    # Regression test: res_active=False produces zero actor update even with populated Adam momentum
    trainer = AutoGainTrainer(8, 4, base)
    active_buf = DemoMixedBuffer(8, 4, capacity=32)
    for t in range(16):
        active_buf.add(obs[t], acts[t] + 0.1, 1.0, obs[t + 1], False, t=t, phase=0, next_phase=0, res_active=True)
    trainer.update(active_buf, active_buf, batch_size=8, updates=2)  # populate Adam momentum m_t != 0
    w_before = trainer.actor.net[0].weight.detach().clone()
    inactive_buf = DemoMixedBuffer(8, 4, capacity=32)
    g_exec = np.array([1.0, 0.1, 1.0, 0.1], dtype=np.float32)
    for t in range(16):
        inactive_buf.add(obs[t], acts[t], 1.0, obs[t + 1], False, t=t, phase=0, next_phase=0,
                         res_active=False, exec_gate=g_exec)
    trainer.update(inactive_buf, inactive_buf, gates=np.ones((4, 4), dtype=np.float32), batch_size=8, updates=2)
    assert torch.allclose(w_before, trainer.actor.net[0].weight.detach(), atol=1e-7), "res_active=False drifted actor via Adam!"
    assert np.allclose(inactive_buf.exec_gate[0], g_exec)

    # Regression test: isolated_rng must preserve CUDA RNG state (never rewind GPU noise across checkpoints)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        with isolated_rng(10_000):
            _ = torch.randn(4, device="cuda")
        draw1 = torch.randn(4, device="cuda")
        with isolated_rng(10_000):
            _ = torch.randn(4, device="cuda")
        draw2 = torch.randn(4, device="cuda")
        assert not torch.allclose(draw1, draw2), "CUDA RNG was clobbered by isolated_rng!"


def test_end_to_end_autogain_reset_free_and_stats():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = run_method(
        method="autogain", task="Lift", seed=0, budget=4,
        n_phases=4, n_demos=4, n_init=3, n_eval=2, horizon=80, device=device,
    )
    assert len(res["curve"]) >= 2 and "env_steps" in res["curve"][-1]
    assert "cpd_alignment_accuracy" in res["diagnostic"]
    assert "spearman_autogain_vs_oracle" in res["diagnostic"]

    res_wr = run_method(
        method="ablation_with_reset", task="Lift", seed=0, budget=2,
        n_phases=4, n_demos=2, n_init=2, n_eval=2, horizon=60, device=device,
    )
    assert len(res_wr["curve"]) >= 2

    res_fg = run_method(
        method="full_residual_gated", task="Lift", seed=0, budget=2,
        n_phases=4, n_demos=2, n_init=2, n_eval=2, horizon=60, device=device,
    )
    assert len(res_fg["curve"]) >= 2

    # Regression test: build_phase_pools & compute_cpd_diagnostic must NEVER mutate input rollouts or all_rollouts
    diag_env = ManipulationEnv(task="Lift", horizon=40, seed=0)
    _, d_obs, d_acts, _ = collect_demos(diag_env, n_demos=2)
    d_base = train_bc(d_obs, d_acts, epochs=2, device=device)
    d_init, _ = rollout_base(diag_env, d_base, n_episodes=3, device=device)
    d_assigner = PhaseAssigner(n_phases=4, mode="cpd")
    d_assigner.fit(d_init)
    _, _, d_records, _, _ = build_phase_pools(d_init, d_assigner, horizon=40)
    assert all("phases" not in ep for ep in d_init), "build_phase_pools mutated input rollout dicts!"
    before_phases = [r["phases"].copy() for r in d_records]
    _ = compute_cpd_diagnostic(d_init, d_assigner, np.ones(4), diag_env, d_base, horizon=40, device=device)
    assert all("phases" not in ep for ep in d_init), "compute_cpd_diagnostic mutated init_rollouts!"
    assert all(np.array_equal(b, r["phases"]) for b, r in zip(before_phases, d_records)), "all_rollouts mutated by diagnostic!"
    diag_env.close()

    res_base = run_method(
        method="base", task="Lift", seed=0, budget=4,
        n_phases=4, n_demos=4, n_init=3, n_eval=2, horizon=80, device=device,
    )
    assert len(res_base["curve"]) == len(res["curve"])
    assert res_base["curve"][0]["success_rate"] == res["curve"][0]["success_rate"]

    est, lo, hi = iqm_bootstrap_ci([0.2, 0.4, 0.6, 0.8, 0.9], n_boot=500)
    assert lo <= est <= hi
    pval = paired_permutation_pvalue([0.8, 0.9, 0.85, 0.95, 0.9], [0.2, 0.3, 0.25, 0.35, 0.3], stat="iqm")
    pval_mean = paired_permutation_pvalue([0.8, 0.9, 0.85, 0.95, 0.9], [0.2, 0.3, 0.25, 0.35, 0.3], stat="mean")
    assert abs(pval - 0.0625) < 1e-6 and abs(pval_mean - 0.0625) < 1e-6
    with pytest.raises(ValueError):
        paired_permutation_pvalue([0.8, 0.9], [0.2, 0.3], stat="invalid")  # type: ignore[arg-type]
    adj = holm_bonferroni({"m1": pval, "m2": 0.5})
    assert 0.0 <= adj["m1"] <= 0.2 and adj["m2"] >= adj["m1"]
