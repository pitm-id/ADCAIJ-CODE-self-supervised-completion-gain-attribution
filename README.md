# AutoGain-RL (TL;DR)

**AutoGain-RL** is a reset-free, phase-targeted residual reinforcement learning framework built on top of a frozen Behavior Cloning (BC) base policy for multi-phase robotic manipulation in [Robosuite](https://robosuite.ai/) (MuJoCo, Panda arm).

Instead of applying residual RL uniformly across an entire trajectory or relying on oracle phase labels / simulator resets, AutoGain-RL discovers task phases online, estimates which phase has the highest counterfactual impact on full-task success, and focuses gated residual updates there.

---

## How It Works

1. **Self-Supervised Phase Discovery (`PhaseAssigner`, `segment_trajectory_cpd`)**  
   Segments base-policy rollouts into $M$ latent phases using exact L2 change-point dynamic programming (CPD) over standardized $(s, a, \Delta s)$, then maps states to phases via nearest standardized centroid.
2. **Counterfactual Completion Gain & Action Gating (`SuccessCritic`, `estimate_completion_gain_and_gates`)**  
   Trains an undiscounted ($\gamma = 1.0$) twin terminal-success critic $Q_{\text{succ}}(s, a) \in [0, 1]$ via blended MC–TD updates. For each phase, estimates counterfactual completion gain $\hat{G}_p$ (reachability $\times$ local $Q_{\text{succ}}$ improvement) and per-dimension action gates $g_p \in \{0.1, 1.0\}$ from $|\nabla_a Q_{\text{succ}}|$.
3. **Phase-Targeted Residual RL (`UCBAllocator`, `AutoGainTrainer`)**  
   Uses a non-stationary Discounted-UCB bandit to select which phase $p^*$ receives active residual exploration/updates each episode (reset-free), optimizing a zero-initialized residual policy $\pi_{\text{res}}$ via Advantage-Weighted Regression (AWR) on demo + online data.

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| `src/env.py` | Thin Robosuite wrapper (`ManipulationEnv`): snapshot/restore, objective physics fail-states (`hard_collision`, `jamming`, `object_drop`, `pose_tilt_error`, `timeout`), oracle phase diagnostics, and a scripted proportional controller for demo collection. |
| `src/autogain.py` | Core algorithms: `BaseBCPolicy` / `train_bc`, CPD `PhaseAssigner`, `DemoMixedBuffer`, `SuccessCritic`, `ResidualPolicy`, counterfactual gain & gating, `UCBAllocator`, and `AutoGainTrainer`. |
| `src/run_experiments.py` | Unified experiment runner for `autogain`, 6 baselines (`base`, `full_residual`, `full_residual_gated`, `uniform`, `failure_rate`, `oracle`), 5 ablations, and Hungarian-aligned CPD diagnostics. Saves per-seed JSON logs. |
| `src/eval_plot.py` | Computes IQM + 95% bootstrap CIs, exact paired permutation tests with Holm–Bonferroni correction, Spearman $\rho$, and exports publication figures (`.tiff`, `.eps`, `.png`). |
| `tests/test_smoke.py` | End-to-end verification and regression tests (physics snapshots, zero oracle leakage, gating, RNG isolation, stats). |
| `experiments/results/` | Saved per-seed JSON experiment outputs. |

---

## Quick Start

### 1. Install dependencies
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run smoke tests
```bash
pytest tests/test_smoke.py
```

### 3. Run experiments
```bash
python src/run_experiments.py \
  --task PickPlaceCan \
  --methods autogain base full_residual oracle \
  --seeds 0 1 2 \
  --budget 60 \
  --workers 4 \
  --skip-existing
```
Supported tasks: `PickPlaceCan`, `PickPlaceBread`, `NutAssemblySquare`, `PickPlaceMilk`, `Lift`.

### 4. Evaluate & generate plots
```bash
python src/eval_plot.py \
  --results-dir experiments/results \
  --tasks PickPlaceCan PickPlaceBread \
  --fig-dir paper/figures
```

