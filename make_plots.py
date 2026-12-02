"""
make_plots.py - generate the headline figures from scored benchmark results.

Produces a small set of clean, high-resolution PNGs (large fonts,
colorblind-safe palette, plain-English titles and captions) suitable for a
non-expert audience. Each figure answers one question in one glance.

Usage:
    python3 make_plots.py
    python3 make_plots.py --input results/results_scored.jsonl --outdir results/figures
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless / no display needed
import matplotlib.pyplot as plt
import numpy as np


# =============================================================================
# Styling - large text, high contrast
# =============================================================================

# Professional, muted palette (seaborn "deep") - consistent across the report.
C_BASE      = "#DD8452"   # muted orange - standard model (Llama)
C_REASON    = "#4C72B0"   # muted blue   - reasoning model (gpt-oss)
C_GROUNDED  = "#C44E52"   # muted red    - real-world names (priors active)
C_NONSENSE  = "#55A868"   # muted green  - nonsense names (no priors)
C_NORMAL    = "#8C8C8C"   # gray         - normal direction (matches reality)
C_INVERTED  = "#C44E52"   # muted red    - inverted direction (contradicts reality)
C_NEUTRAL   = "#64B5CD"
C_PRIOR     = "#C44E52"   # muted red    - prior-override failures
C_LOGIC     = "#8C8C8C"   # gray         - logic failures

MODEL_LABELS = {
    "llama33_70b": "Llama-3.3 70B\n(standard)",
    "gpt_oss_120b": "gpt-oss 120B\n(reasoning)",
}
MODEL_COLORS = {"llama33_70b": C_BASE, "gpt_oss_120b": C_REASON}

# Friendly motif names for a non-expert audience
MOTIF_LABELS = {
    "chain": "Chain\n(A→B→C)",
    "mediator": "Mediator",
    "diamond": "Diamond\n(two paths)",
    "fork": "Fork\n(common cause)",
    "confounder": "Confounder",
    "front_door": "Front-door",
    "collider": "Collider\n(common effect)",
    "m_bias": "M-bias",
    "instrumental_variable": "Instrumental\nvariable",
}


def _style():
    plt.rcParams.update({
        "font.size": 15,
        "axes.labelsize": 15,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        # Full box: keep all four spines (caption carries the explanation; no titles).
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 1.0,
        "figure.dpi": 130,
        "savefig.bbox": "tight",
        "savefig.dpi": 200,
    })


# =============================================================================
# Data loading + helpers
# =============================================================================

def load(path: str) -> list[dict]:
    recs = [json.loads(l) for l in open(path) if l.strip()]
    return [r for r in recs if r.get("score_method") != "skipped_error"]


def acc(rows: list[dict]) -> float:
    return 100.0 * sum(r["score"] for r in rows) / len(rows) if rows else float("nan")


def wilson_ci(rows: list[dict]) -> tuple[float, float]:
    """95% Wilson score interval (in percentage points) for a binary mean."""
    n = len(rows)
    if n == 0:
        return (0.0, 0.0)
    p = sum(r["score"] for r in rows) / n
    z = 1.96
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = (z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))) / denom
    return (100 * (center - half), 100 * (center + half))


def _bar_labels(ax, bars, values, fmt="{:.0f}%", dy=1.0):
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + dy,
                fmt.format(v), ha="center", va="bottom", fontweight="bold")


# =============================================================================
# Figures
# =============================================================================

def fig_model_overall(recs, outdir):
    """Fig 1 - headline: reasoning vs standard model overall accuracy."""
    _style()
    models = ["llama33_70b", "gpt_oss_120b"]
    vals = [acc([r for r in recs if r["model"] == m]) for m in models]
    cis = [wilson_ci([r for r in recs if r["model"] == m]) for m in models]
    errs = [[v - lo for v, (lo, hi) in zip(vals, cis)],
            [hi - v for v, (lo, hi) in zip(vals, cis)]]

    fig, ax = plt.subplots(figsize=(7, 5.5))
    bars = ax.bar([MODEL_LABELS[m] for m in models], vals,
                  color=[MODEL_COLORS[m] for m in models], width=0.6,
                  yerr=errs, capsize=6, error_kw={"elinewidth": 1.5})
    _bar_labels(ax, bars, vals)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.axhline(50, ls="--", c="gray", lw=1)
    ax.text(1.45, 52, "chance", color="gray", fontsize=11)
    fig.savefig(Path(outdir) / "fig1_model_overall.png")
    plt.close(fig)


def fig_structure_difficulty(recs, outdir):
    """Fig 2 - accuracy by causal structure, per model (the difficulty ordering)."""
    _style()
    # order structures by Llama accuracy (hardest first)
    llama = [r for r in recs if r["model"] == "llama33_70b"]
    by_struct = defaultdict(list)
    for r in llama:
        by_struct[r["structure"]].append(r)
    order = sorted(by_struct, key=lambda s: acc(by_struct[s]))

    gpt = [r for r in recs if r["model"] == "gpt_oss_120b"]
    gpt_by = defaultdict(list)
    for r in gpt:
        gpt_by[r["structure"]].append(r)

    llama_v = [acc(by_struct[s]) for s in order]
    gpt_v = [acc(gpt_by[s]) for s in order]
    y = np.arange(len(order))

    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.barh(y - 0.2, llama_v, height=0.38, color=C_BASE, label="Llama-3.3 70B (standard)")
    ax.barh(y + 0.2, gpt_v, height=0.38, color=C_REASON, label="gpt-oss 120B (reasoning)")
    ax.set_yticks(y)
    ax.set_yticklabels([MOTIF_LABELS.get(s, s).replace("\n", " ") for s in order])
    ax.set_xlabel("Accuracy (%)")
    ax.set_xlim(0, 108)
    # Legend below the plot so it never overlaps the bars.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, frameon=False)
    for yi, v in zip(y - 0.2, llama_v):
        ax.text(v + 1, yi, f"{v:.0f}", va="center", fontsize=10, color=C_BASE, fontweight="bold")
    for yi, v in zip(y + 0.2, gpt_v):
        ax.text(v + 1, yi, f"{v:.0f}", va="center", fontsize=10, color=C_REASON, fontweight="bold")
    fig.savefig(Path(outdir) / "fig2_structure_difficulty.png")
    plt.close(fig)


def fig_prior_override(recs, outdir):
    """Fig 3 - the sharp story: when the model fails on a 'flipped' world,
    how often does it just give the real-world answer?"""
    _style()
    models = ["llama33_70b", "gpt_oss_120b"]
    rates = []
    for m in models:
        fails = [r for r in recs
                 if r["model"] == m and r["direction"] == "inverted"
                 and r["naming_style"] == "grounded" and r["strategy"] == "baseline"
                 and r["score"] == 0]
        prior = sum(1 for r in fails if r.get("failure_type") == "PRIOR")
        rates.append(100 * prior / len(fails) if fails else 0.0)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    bars = ax.bar([MODEL_LABELS[m] for m in models], rates,
                  color=[MODEL_COLORS[m] for m in models], width=0.6)
    _bar_labels(ax, bars, rates)
    ax.set_ylabel("% of mistakes that revert to the\nreal-world answer")
    ax.set_ylim(0, 100)
    fig.savefig(Path(outdir) / "fig3_prior_override.png")
    plt.close(fig)


def fig_rung(recs, outdir):
    """Fig 4 - accuracy across Pearl's three rungs of causal reasoning."""
    _style()
    rung_names = {1: "Rung 1\nAssociation\n(seeing)",
                  2: "Rung 2\nIntervention\n(doing)",
                  3: "Rung 3\nCounterfactual\n(imagining)"}
    models = ["llama33_70b", "gpt_oss_120b"]
    rungs = [1, 2, 3]
    x = np.arange(len(rungs))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for i, m in enumerate(models):
        vals = [acc([r for r in recs if r["model"] == m and r["rung"] == k]) for k in rungs]
        bars = ax.bar(x + (i - 0.5) * w, vals, width=w,
                      color=MODEL_COLORS[m], label=MODEL_LABELS[m].replace("\n", " "))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}",
                    ha="center", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([rung_names[k] for k in rungs])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 108)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False, ncol=2)
    fig.savefig(Path(outdir) / "fig4_pearl_rungs.png")
    plt.close(fig)


def fig_prior_interference(recs, outdir):
    """Fig 5 - the controlled prior-interference contrast (Llama, baseline):
    accuracy with real-world names vs nonsense names, normal vs flipped."""
    _style()
    m = [r for r in recs if r["model"] == "llama33_70b" and r["strategy"] == "baseline"]
    cells = {}
    for d in ["normal", "inverted"]:
        for ns in ["grounded", "nonsense"]:
            cells[(d, ns)] = acc([r for r in m
                                  if r["direction"] == d and r["naming_style"] == ns])
    x = np.arange(2)
    w = 0.38
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    g = [cells[("normal", "grounded")], cells[("inverted", "grounded")]]
    n = [cells[("normal", "nonsense")], cells[("inverted", "nonsense")]]
    b1 = ax.bar(x - w/2, g, width=w, color=C_GROUNDED, label="Real-world names (priors active)")
    b2 = ax.bar(x + w/2, n, width=w, color=C_NONSENSE, label="Nonsense names (no priors)")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.6,
                    f"{b.get_height():.0f}", ha="center", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["Normal world\n(matches reality)", "Flipped world\n(contradicts reality)"])
    ax.set_ylabel("Accuracy (%), Llama-3.3 70B")
    ax.set_ylim(0, 100)
    ax.legend(loc="lower left", frameon=False)
    fig.savefig(Path(outdir) / "fig5_prior_interference.png")
    plt.close(fig)


def fig_reasoning_helps_hard(recs, outdir):
    """Fig 6 - reasoning's biggest payoff is on the hardest structures."""
    _style()
    hard = ["instrumental_variable", "m_bias", "collider"]
    easy = ["chain", "mediator", "fork"]
    def grp(model, structs):
        return acc([r for r in recs if r["model"] == model and r["structure"] in structs])
    groups = ["Easy structures\n(chain, mediator, fork)", "Hard structures\n(collider, IV, M-bias)"]
    llama = [grp("llama33_70b", easy), grp("llama33_70b", hard)]
    gpt = [grp("gpt_oss_120b", easy), grp("gpt_oss_120b", hard)]
    x = np.arange(2); w = 0.38
    fig, ax = plt.subplots(figsize=(9, 5.5))
    b1 = ax.bar(x - w/2, llama, width=w, color=C_BASE, label="Llama-3.3 70B (standard)")
    b2 = ax.bar(x + w/2, gpt, width=w, color=C_REASON, label="gpt-oss 120B (reasoning)")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+1,
                    f"{b.get_height():.0f}", ha="center", fontsize=11, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(groups)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 108)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False, ncol=2)
    fig.savefig(Path(outdir) / "fig6_reasoning_on_hard.png")
    plt.close(fig)


def fig_inversion_prior(recs, outdir):
    """Fig 7 - the novelty axis: which KIND of contradiction triggers the model
    to fall back on its real-world prior? (Llama, inverted+grounded failures.)"""
    _style()
    base = [r for r in recs if r["model"] == "llama33_70b" and r["strategy"] == "baseline"
            and r["direction"] == "inverted" and r["naming_style"] == "grounded"]
    labels = {
        "edge_reversal": "Reverse the arrow\n(A→B becomes B→A)",
        "topology_swap_collider": "Swap to collider",
        "edge_deletion": "Delete an edge\n(A no longer affects B)",
        "topology_swap_fork": "Swap to fork",
        "topology_swap_chain": "Swap to chain",
        "sign_flip_all": "Flip the sign\n(causes → prevents)",
    }
    MIN_FAILS = 8  # drop inversion types with too few failures to be meaningful
    rows = []
    for inv in labels:
        fails = [r for r in base if r["inversion_type"] == inv and r["score"] == 0]
        prior = sum(1 for r in fails if r.get("failure_type") == "PRIOR")
        if len(fails) >= MIN_FAILS:
            rows.append((inv, 100 * prior / len(fails), prior, len(fails)))
    rows.sort(key=lambda t: t[1], reverse=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    y = np.arange(len(rows))
    vals = [r[1] for r in rows]
    bars = ax.barh(y, vals, color=C_PRIOR, height=0.62)
    ax.set_yticks(y)
    ax.set_yticklabels([labels[r[0]] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("% of mistakes that revert to the real-world answer")
    ax.set_xlim(0, 100)
    for b, r in zip(bars, rows):
        ax.text(b.get_width() + 1.5, b.get_y() + b.get_height() / 2,
                f"{r[1]:.0f}%  ({r[2]}/{r[3]})", va="center", fontweight="bold", fontsize=11)
    fig.savefig(Path(outdir) / "fig7_inversion_prior.png")
    plt.close(fig)


def fig_prior_strength(recs, outdir):
    """Fig 8 - the mechanism: only STRONG real-world priors hurt in the flipped
    world. Normal vs inverted accuracy by prior strength (Llama, grounded)."""
    _style()
    base = [r for r in recs if r["model"] == "llama33_70b" and r["strategy"] == "baseline"
            and r["naming_style"] == "grounded"]
    levels = ["high", "medium", "low"]
    level_labels = ["Strong prior\n(e.g. smoking→cancer)",
                    "Medium prior", "Weak prior"]
    normal = [acc([r for r in base if r["prior_strength"] == p and r["direction"] == "normal"])
              for p in levels]
    inverted = [acc([r for r in base if r["prior_strength"] == p and r["direction"] == "inverted"])
                for p in levels]
    x = np.arange(len(levels)); w = 0.38
    fig, ax = plt.subplots(figsize=(9, 5.8))
    b1 = ax.bar(x - w/2, normal, width=w, color=C_NORMAL, label="Normal world (matches reality)")
    b2 = ax.bar(x + w/2, inverted, width=w, color=C_INVERTED, label="Flipped world (contradicts reality)")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.8,
                    f"{b.get_height():.0f}", ha="center", fontsize=11, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(level_labels)
    ax.set_ylabel("Accuracy (%), Llama-3.3 70B")
    ax.set_ylim(0, 105)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False, ncol=2)
    fig.savefig(Path(outdir) / "fig8_prior_strength.png")
    plt.close(fig)


def fig_collider_cliff(recs, outdir):
    """Fig 9 - association accuracy by structure: the difficulty is the COLLIDER
    family, not 'association' per se. Chain-association is ~99%; M-bias is below
    chance. Resolves the 'why is association hardest?' confusion."""
    _style()
    r1 = [r for r in recs if r["model"] == "llama33_70b" and r["rung"] == 1]
    by = defaultdict(list)
    for r in r1:
        by[r["structure"]].append(r)
    order = sorted(by, key=lambda s: acc(by[s]))
    vals = [acc(by[s]) for s in order]
    # collider-family flagged in red, others gray-blue
    collider_fam = {"collider", "m_bias", "instrumental_variable"}
    colors = [C_INVERTED if s in collider_fam else C_REASON for s in order]
    y = np.arange(len(order))

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(y, vals, color=colors, height=0.62)
    ax.axvline(50, ls="--", c="black", lw=1.2)
    ax.text(50, len(order) - 0.3, " chance (50%)", fontsize=11, va="top")
    ax.set_yticks(y)
    ax.set_yticklabels([MOTIF_LABELS.get(s, s).replace("\n", " ") for s in order])
    ax.set_xlabel("Association accuracy (%), Llama-3.3 70B")
    ax.set_xlim(0, 105)
    for b, v in zip(bars, vals):
        ax.text(b.get_width() + 1.5, b.get_y() + b.get_height() / 2,
                f"{v:.0f}%", va="center", fontweight="bold", fontsize=11)
    fig.savefig(Path(outdir) / "fig9_collider_cliff.png")
    plt.close(fig)


# =============================================================================
# Main
# =============================================================================

def main():
    p = argparse.ArgumentParser(description="Generate the headline result figures.")
    p.add_argument("--input", default="results/results_scored.jsonl")
    p.add_argument("--outdir", default="results/figures")
    args = p.parse_args()

    recs = load(args.input)
    os.makedirs(args.outdir, exist_ok=True)
    print(f"[plots] loaded {len(recs)} scored records")

    fig_model_overall(recs, args.outdir)
    fig_structure_difficulty(recs, args.outdir)
    fig_prior_override(recs, args.outdir)
    fig_rung(recs, args.outdir)
    fig_prior_interference(recs, args.outdir)
    fig_reasoning_helps_hard(recs, args.outdir)
    fig_inversion_prior(recs, args.outdir)
    fig_prior_strength(recs, args.outdir)
    fig_collider_cliff(recs, args.outdir)

    figs = sorted(Path(args.outdir).glob("*.png"))
    print(f"[plots] wrote {len(figs)} figures to {args.outdir}/")
    for f in figs:
        print(f"   - {f.name}")


if __name__ == "__main__":
    main()
