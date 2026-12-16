"""Statistical evaluation (IQM + 95% bootstrap CI, Holm-Bonferroni p-values, per-seed & pooled Spearman) & ADCAIJ figures."""

import argparse
import glob
import json
import os
from typing import Literal
import numpy as np
from scipy.stats import spearmanr, trim_mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt


# ADCAIJ artwork compliance: PostScript Type-1 Times font (zero DejaVuSans in EPS), 300 dpi TIFF
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman"],
    "ps.useafm": True,
    "pdf.use14corefonts": True,
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

METHOD_LABELS = {
    "autogain": "AutoGain-RL",
    "oracle": "Oracle",
    "uniform": "Uniform",
    "failure_rate": "Failure-Rate",
    "full_residual_gated": "Full Res. + Gate",
    "full_residual": "Full Residual",
    "base": "Base BC",
    "ablation_with_reset": "w/ Snapshot Reset",
    "ablation_no_reachability": "w/o Reachability",
    "ablation_greedy": "Greedy (c=0)",
    "ablation_fixed_window": "Fixed Window",
    "ablation_no_gating": "w/o Gating",
}


def iqm(scores: np.ndarray) -> float:
    return float(trim_mean(np.asarray(scores, dtype=np.float64), proportiontocut=0.25))


def iqm_bootstrap_ci(scores: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Return (IQM, CI_low, CI_high) via 95% percentile bootstrap resampling."""
    rng = np.random.default_rng(seed)
    arr = np.asarray(scores, dtype=np.float64)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = np.array([iqm(arr[row]) for row in idx])
    return iqm(arr), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def paired_permutation_pvalue(a: np.ndarray, b: np.ndarray, stat: Literal["iqm", "mean"] = "iqm",
                              n_perm: int = 10_000, seed: int = 0) -> float:
    """Two-sided exact paired sign-flip permutation test on IQM or mean difference (exact for n<=12)."""
    if stat not in ("iqm", "mean"):
        raise ValueError(f"Unsupported stat '{stat}'; expected 'iqm' or 'mean'.")
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    fn = iqm if stat == "iqm" else (lambda x: float(np.mean(x)))
    n = len(a)
    obs = abs(fn(a) - fn(b))
    if n <= 12:
        ge = 0
        total = 1 << n
        for mask in range(total):
            swap = np.array([(mask >> i) & 1 for i in range(n)], dtype=bool)
            pa, pb = np.where(swap, b, a), np.where(swap, a, b)
            if abs(fn(pa) - fn(pb)) >= obs - 1e-12:
                ge += 1
        return float(ge / total)
    rng = np.random.default_rng(seed)
    ge = 0
    for _ in range(n_perm):
        swap = rng.integers(0, 2, size=n, dtype=bool)
        pa, pb = np.where(swap, b, a), np.where(swap, a, b)
        if abs(fn(pa) - fn(pb)) >= obs - 1e-12:
            ge += 1
    return float((ge + 1) / (n_perm + 1))


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    m, adjusted, running_max = len(ordered), {}, 0.0
    for rank, (k, p) in enumerate(ordered):
        running_max = max(running_max, min(1.0, p * (m - rank)))
        adjusted[k] = running_max
    return adjusted


def save_adcaij_fig(fig, out_stem: str):
    fig.savefig(f"{out_stem}.tiff", dpi=300, bbox_inches="tight")
    fig.savefig(f"{out_stem}.eps", bbox_inches="tight")
    fig.savefig(f"{out_stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def load_results(results_dir: str, task: str) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for path in sorted(glob.glob(os.path.join(results_dir, f"{task}_*_seed*.json"))):
        with open(path) as f:
            d = json.load(f)
        grouped.setdefault(d["method"], []).append(d)
    return grouped


def _plot_sample_efficiency_ax(ax, grouped: dict, task: str, x_key: str, x_label: str, show_legend: bool = True):
    main_methods = ["autogain", "oracle", "uniform", "failure_rate", "full_residual_gated", "full_residual", "base"]
    x_span: list[float] = []
    for m in main_methods:
        if m not in grouped:
            continue
        n_pts = min(len(r["curve"]) for r in grouped[m])
        xs = [float(np.mean([r["curve"][i].get(x_key, r["curve"][i]["episode"]) for r in grouped[m]])) for i in range(n_pts)]
        if m == "base" and x_key == "env_steps" and x_span:
            xs = list(np.linspace(min(x_span), max(x_span), n_pts))
        elif m != "base":
            x_span.extend(xs)
        means, los, his = [], [], []
        for i in range(n_pts):
            est, lo, hi = iqm_bootstrap_ci([r["curve"][i]["success_rate"] for r in grouped[m]])
            means.append(est); los.append(lo); his.append(hi)
        ls = "--" if m == "base" else "-"
        mk = "" if (m == "base" and x_key == "env_steps") else "o"
        line, = ax.plot(xs, means, marker=mk, markersize=4, linestyle=ls, linewidth=1.8, label=METHOD_LABELS[m], zorder=3)
        rgb = np.array(mcolors.to_rgb(line.get_color()))
        ax.fill_between(xs, los, his, color=tuple(0.18 * rgb + 0.82), linewidth=0, zorder=1)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Full-Task Success Rate (IQM, 95% CI)")
    ax.set_title(task)
    ax.set_ylim(-0.02, 1.05)
    if show_legend:
        ax.legend(frameon=False, fontsize=8, loc="lower right")


def _plot_heatmap_ax(ax, diags: list[dict], task: str):
    mat = np.vstack([
        np.mean([d["failure_rate_per_phase"] for d in diags], axis=0),
        np.mean([d["oracle_gain_per_phase"] for d in diags], axis=0),
        np.mean([d["autogain_hat_per_phase"] for d in diags], axis=0),
    ])
    mat_norm = mat / (mat.max(axis=1, keepdims=True) + 1e-8)
    im = ax.imshow(mat_norm, cmap="viridis", aspect="auto")
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["Failure Rate", "Oracle G_p", "AutoGain G_hat_p"])
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels([f"Phase {i+1}" for i in range(mat.shape[1])])
    for r in range(3):
        for c in range(mat.shape[1]):
            fmt = f"{mat[r, c]:.3f}" if r == 2 else f"{mat[r, c]:.2f}"
            txt_col = "black" if mat_norm[r, c] > 0.62 else "white"
            ax.text(c, r, fmt, ha="center", va="center", color=txt_col, fontsize=8.5, fontweight="bold")
    per_ag = [d["spearman_autogain_vs_oracle"] for d in diags]
    sd_ag = float(np.std(per_ag, ddof=1)) if len(per_ag) > 1 else 0.0
    acc = float(np.mean([d.get("cpd_alignment_accuracy", 0.0) for d in diags]))
    ax.set_title(f"{task} (rho={np.mean(per_ag):.2f}+/-{sd_ag:.2f}, Align={acc:.2f})", fontsize=9.5)
    return im


def _plot_ablation_ax(ax, grouped: dict, task: str):
    abl_methods = ["autogain", "ablation_with_reset", "ablation_no_reachability", "ablation_greedy", "ablation_fixed_window", "ablation_no_gating"]
    present = [m for m in abl_methods if m in grouped]
    ests, errs_lo, errs_hi = [], [], []
    for m in present:
        e, lo, hi = iqm_bootstrap_ci([r["curve"][-1]["success_rate"] for r in grouped[m]])
        ests.append(e); errs_lo.append(e - lo); errs_hi.append(hi - e)
    x = np.arange(len(present))
    colors = ["#1a365d" if m == "autogain" else "#4a90d9" for m in present]
    ax.bar(x, ests, yerr=[errs_lo, errs_hi], capsize=3.5, color=colors)
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS[m] for m in present], rotation=22, ha="right", fontsize=8.5)
    ax.set_ylabel("Final Success Rate (IQM, 95% CI)")
    ax.set_title(task)
    ax.set_ylim(0, 1.05)


def generate_plots(results_dir: str, tasks: list[str], fig_dir: str):
    os.makedirs(fig_dir, exist_ok=True)
    all_grouped = {t: load_results(results_dir, t) for t in tasks}
    valid_tasks = [t for t in tasks if all_grouped[t]]
    if not valid_tasks:
        print(f"No results found in {results_dir}")
        return

    # Side-by-side combined figures for ADCAIJ manuscript (Figures 2, 3, 4)
    n = len(valid_tasks)
    for x_key, x_label, stem in [
        ("episode", "Interaction Budget (Episodes)", "combined_sample_efficiency"),
        ("env_steps", "Total Environment Steps (incl. Init Rollouts)", "combined_sample_efficiency_steps"),
    ]:
        fig, axes = plt.subplots(1, n, figsize=(5.4 * n, 3.8), squeeze=False)
        for i, t in enumerate(valid_tasks):
            _plot_sample_efficiency_ax(axes[0, i], all_grouped[t], f"({chr(97+i)}) {t}", x_key, x_label, show_legend=(i == 0))
        fig.tight_layout()
        save_adcaij_fig(fig, os.path.join(fig_dir, stem))

    task_diags = {t: [r["diagnostic"] for r in all_grouped[t].get("autogain", []) if r.get("diagnostic")] for t in valid_tasks}
    if any(task_diags.values()):
        fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 2.9), squeeze=False)
        for i, t in enumerate(valid_tasks):
            if task_diags[t]:
                im = _plot_heatmap_ax(axes[0, i], task_diags[t], f"({chr(97+i)}) {t}")
                fig.colorbar(im, ax=axes[0, i], fraction=0.046, pad=0.04)
            else:
                axes[0, i].axis("off")
        fig.tight_layout()
        save_adcaij_fig(fig, os.path.join(fig_dir, "combined_phase_heatmap"))

    fig, axes = plt.subplots(1, n, figsize=(5.4 * n, 3.8), squeeze=False)
    for i, t in enumerate(valid_tasks):
        _plot_ablation_ax(axes[0, i], all_grouped[t], f"({chr(97+i)}) {t}")
    fig.tight_layout()
    save_adcaij_fig(fig, os.path.join(fig_dir, "combined_ablation"))

    # Print per-task summaries including per-seed + pooled Spearman rho
    for t in valid_tasks:
        grouped = all_grouped[t]
        diags = [r["diagnostic"] for r in grouped.get("autogain", []) if r.get("diagnostic")]
        if diags:
            po = np.concatenate([d["oracle_gain_per_phase"] for d in diags])
            ph = np.concatenate([d["autogain_hat_per_phase"] for d in diags])
            pf = np.concatenate([d["failure_rate_per_phase"] for d in diags])
            safe_rho = lambda x, y: float(spearmanr(x, y).statistic) if len(x) > 1 and np.std(x) > 0 and np.std(y) > 0 else 0.0
            per_ag = [d["spearman_autogain_vs_oracle"] for d in diags]
            per_fr = [d["spearman_failrate_vs_oracle"] for d in diags]
            dd = 1 if len(per_ag) > 1 else 0
            p_rho = paired_permutation_pvalue(per_ag, per_fr, stat="mean") if len(per_ag) > 1 else 1.0
            print(f"\nDiagnostic ({t}, n={len(diags)}): per-seed rho_AG={np.mean(per_ag):.3f}+/-{np.std(per_ag, ddof=dd):.3f} | per-seed FR={np.mean(per_fr):.3f}+/-{np.std(per_fr, ddof=dd):.3f} (paired p={p_rho:.4f}) | pooled AG={safe_rho(po, ph):.3f}, FR={safe_rho(po, pf):.3f}")
        ag_by_seed = {r["seed"]: r["curve"][-1]["success_rate"] for r in grouped.get("autogain", [])}
        raw_p = {}
        for m, runs in grouped.items():
            if m == "autogain":
                continue
            m_by_seed = {r["seed"]: r["curve"][-1]["success_rate"] for r in runs}
            common = sorted(set(ag_by_seed) & set(m_by_seed))
            if common:
                raw_p[m] = paired_permutation_pvalue([ag_by_seed[s] for s in common], [m_by_seed[s] for s in common], stat="iqm")
        adj_p = holm_bonferroni(raw_p) if raw_p else {}
        print(f"=== Summary ({t}, Exact Paired Permutation on IQM, Holm-Bonferroni m={len(raw_p)}) ===")
        fc_keys = ("hard_collision", "jamming", "object_drop", "pose_tilt_error", "timeout")
        for m, runs in grouped.items():
            vals = [r["curve"][-1]["success_rate"] for r in runs]
            e, lo, hi = iqm_bootstrap_ci(vals)
            mean_v = float(np.mean(vals))
            steps_v = float(np.mean([r["curve"][-1].get("env_steps", 0) for r in runs]))
            fcs = "/".join(f"{np.mean([r['curve'][-1]['fail_counts'][k] for r in runs]):.1f}" for k in fc_keys)
            p_str = f" | p_raw={raw_p[m]:.4f} p_adj={adj_p[m]:.4f}" if m in adj_p else ""
            print(f"{m:25s} | n={len(vals):2d} | IQM={e:.3f} [{lo:.3f}, {hi:.3f}] | Mean={mean_v:.3f} | Steps={steps_v:5.0f}{p_str} | Fails(HC/JM/OD/PT/TO)={fcs}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default="experiments/results")
    p.add_argument("--tasks", nargs="+", default=["PickPlaceCan", "PickPlaceBread"])
    p.add_argument("--fig-dir", default="paper/figures")
    args = p.parse_args()
    generate_plots(args.results_dir, args.tasks, args.fig_dir)
