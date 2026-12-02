"""
make_figures.py - composite, report-quality figures from scored benchmark results.

Unlike make_plots.py (single-variable bar charts), every figure here combines
2–3 experimental factors - or mines untapped columns (response length) - so the
reader sees *interactions* and *mechanisms*, not marginals. All figures share one
palette/typography, carry uncertainty, and lead with a one-sentence finding.

Factors: model(2) · structure(9) · rung(3) · direction · naming_style ·
strategy(3) · prior_strength(3) · inversion_type(6) · failure_type · plus the
verbalized response text (length used as a behavioural signal).

Usage:
    python3 make_figures.py
    python3 make_figures.py --input results/results_scored.jsonl --outdir results/figures_report
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch
from matplotlib.lines import Line2D


# =============================================================================
# Shared style
# =============================================================================

C_BASE     = "#E69F00"   # orange  - Llama (standard)
C_REASON   = "#0072B2"   # blue    - gpt-oss (reasoning)
C_NORMAL   = "#8A94A6"   # gray    - normal world
C_INVERT   = "#CC3311"   # red     - flipped world
C_CORRECT  = "#2E8B57"   # green   - correct
C_WRONG    = "#CC3311"   # red     - wrong
C_DIRECT   = "#E69F00"   # orange  - directional family
C_COLLIDE  = "#0072B2"   # blue    - collider family
C_INK      = "#14213D"   # navy ink for titles

MODELS = ["llama33_70b", "gpt_oss_120b"]
MODEL_SHORT = {"llama33_70b": "Llama-3.3 70B", "gpt_oss_120b": "gpt-oss 120B"}
MODEL_TAG   = {"llama33_70b": "Llama-3.3 70B (standard)",
               "gpt_oss_120b": "gpt-oss 120B (reasoning)"}
MODEL_COLOR = {"llama33_70b": C_BASE, "gpt_oss_120b": C_REASON}

MOTIF = {
    "chain": "Chain", "fork": "Fork", "collider": "Collider",
    "confounder": "Confounder", "mediator": "Mediator",
    "instrumental_variable": "Instrumental var.", "front_door": "Front-door",
    "m_bias": "M-bias", "diamond": "Diamond",
}
COLLIDER_FAM = {"collider", "instrumental_variable", "m_bias", "front_door"}
RUNG = {1: "Rung 1\nAssociation", 2: "Rung 2\nIntervention", 3: "Rung 3\nCounterfactual"}
INV3 = {"edge_reversal": "Reverse\narrow", "edge_deletion": "Delete\nedge",
        "sign_flip_all": "Flip\nsign"}


def _style():
    plt.rcParams.update({
        "font.size": 13, "axes.titlesize": 15, "axes.titleweight": "bold",
        "axes.titlecolor": C_INK, "axes.labelsize": 13,
        "xtick.labelsize": 11.5, "ytick.labelsize": 11.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.dpi": 130, "savefig.bbox": "tight", "savefig.dpi": 200,
        "font.family": "sans-serif",
    })


def _suptitle(fig, finding, sub, y=1.02):
    fig.suptitle(finding, fontsize=17, fontweight="bold", color=C_INK, y=y)
    fig.text(0.5, y - 0.045, sub, ha="center", va="top", fontsize=12, color="#48566B")


# =============================================================================
# Data + stats helpers
# =============================================================================

def load(path):
    recs = [json.loads(l) for l in open(path) if l.strip()]
    return [r for r in recs if r.get("score_method") != "skipped_error"]


def acc(rows):
    return 100.0 * sum(r["score"] for r in rows) / len(rows) if rows else float("nan")


def wilson(rows):
    """(point%, low_err, high_err) - Wilson score interval."""
    n = len(rows)
    if n == 0:
        return (float("nan"), 0.0, 0.0)
    p = sum(r["score"] for r in rows) / n
    z = 1.96
    denom = 1 + z * z / n
    c = (p + z * z / (2 * n)) / denom
    h = (z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    pt = 100 * p
    return (pt, max(0.0, pt - 100 * (c - h)), max(0.0, 100 * (c + h) - pt))


def sub(recs, **kw):
    out = recs
    for k, v in kw.items():
        out = [r for r in out if r.get(k) == v]
    return out


def rlen(r):
    """Total response length in characters (chain-of-thought + answer)."""
    return len(r.get("response_reasoning") or "") + len(r.get("response") or "")


# =============================================================================
# FIG 0 - Effect of each factor vs a reference (main-effects forest / tornado)
# =============================================================================

def _delta(level_rows, ref_rows):
    """Δ accuracy (pp) of level vs reference + 95% CI half-width (diff of proportions)."""
    n1, n0 = len(level_rows), len(ref_rows)
    if n1 == 0 or n0 == 0:
        return float("nan"), 0.0, n1
    p1 = sum(r["score"] for r in level_rows) / n1
    p0 = sum(r["score"] for r in ref_rows) / n0
    se = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    return 100 * (p1 - p0), 100 * 1.96 * se, n1


def fig_effects_forest(recs, outdir):
    """One picture: how much each factor moves accuracy relative to a base cell.
    Experimental factors are balanced, so these marginal deltas ≈ main effects."""
    _style()
    grand = acc(recs)
    # (field, ref, [(level, label)], group)
    spec = [
        ("model", "llama33_70b", [("gpt_oss_120b", "Reasoning model (gpt-oss)")],
         "MODEL & QUERY"),
        ("rung", 1, [(2, "Intervention (Rung 2)"), (3, "Counterfactual (Rung 3)")],
         "MODEL & QUERY"),
        ("direction", "normal", [("inverted", "Flip the world")], "OUR MANIPULATIONS"),
        ("naming_style", "grounded", [("nonsense", "Nonsense names")], "OUR MANIPULATIONS"),
        ("strategy", "baseline", [("graph_extraction", "Prompt: graph extraction"),
                                  ("explicit_dsep", "Prompt: explicit d-sep")],
         "OUR MANIPULATIONS"),
        ("inversion_type", "edge_reversal", [("edge_deletion", "Contradiction: delete edge"),
                                             ("sign_flip_all", "Contradiction: flip sign")],
         "OUR MANIPULATIONS"),
        ("structure", "chain",
         [(s, MOTIF[s]) for s in ["mediator", "diamond", "fork", "confounder",
                                  "front_door", "collider", "m_bias", "instrumental_variable"]],
         "STRUCTURE (vs Chain)"),
    ]
    rows = []  # (group, label, d, ci, sig)
    for field, ref, levels, group in spec:
        refrows = sub(recs, **{field: ref})
        for lv, lab in levels:
            d, ci, n = _delta(sub(recs, **{field: lv}), refrows)
            rows.append((group, lab, d, ci, abs(d) > ci))

    # lay out with group headers
    groups = ["MODEL & QUERY", "OUR MANIPULATIONS", "STRUCTURE (vs Chain)"]
    yticks, ylabels, ys, ds, cis, cols = [], [], [], [], [], []
    y = 0.0
    header_y = {}
    for g in groups:
        grows = [r for r in rows if r[0] == g]
        header_y[g] = y
        y -= 1.0
        for _, lab, d, ci, sig in grows:
            ys.append(y); ds.append(d); cis.append(ci)
            yticks.append(y); ylabels.append(lab)
            if not sig:
                cols.append("#9AA3AD")
            else:
                cols.append(C_CORRECT if d > 0 else C_INVERT)
            y -= 1.0
        y -= 0.4  # gap between groups

    fig, ax = plt.subplots(figsize=(11.5, 9))
    ax.axvline(0, color="#333", lw=1.4, zorder=1)
    ax.errorbar(ds, ys, xerr=cis, fmt="o", ms=10, color="none", ecolor="#888",
                elinewidth=1.6, capsize=4, zorder=2)
    ax.scatter(ds, ys, c=cols, s=130, zorder=3, edgecolors="white", linewidths=1.5)
    for d, yy, ci in zip(ds, ys, cis):
        ax.text(d + (ci + 0.6) * (1 if d >= 0 else -1), yy, f"{d:+.1f}",
                va="center", ha="left" if d >= 0 else "right",
                fontsize=10.5, fontweight="bold", color="#333")
    ax.set_yticks(yticks); ax.set_yticklabels(ylabels, fontsize=11.5)
    for g in groups:
        ax.text(-32, header_y[g], g, fontsize=11, fontweight="bold",
                color=C_INK, va="center")
    ax.set_ylim(min(ys) - 0.8, 0.8)
    ax.set_xlim(-32, 22)
    ax.set_xlabel("Change in accuracy vs the base cell (percentage points)")
    # legend / reference description
    ax.text(0.98, 0.02,
            "Base cell:  Llama · Chain · Association · Normal world ·\n"
            "Real-world names · Baseline prompt · Reverse-arrow contradiction\n"
            f"(base-cell ref · grand-mean accuracy = {grand:.0f}%)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9.5,
            color="#48566B", bbox=dict(boxstyle="round", fc="#F4F6F8", ec="#D5DBE3"))
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=C_CORRECT, ms=11, label="Helps (significant)"),
               Line2D([0], [0], marker="o", color="w", markerfacecolor=C_INVERT, ms=11, label="Hurts (significant)"),
               Line2D([0], [0], marker="o", color="w", markerfacecolor="#9AA3AD", ms=11, label="No effect (n.s.)")]
    ax.legend(handles=handles, loc="lower left", frameon=True, fontsize=10.5)
    _suptitle(fig, "Effect of each factor on accuracy, relative to a base condition",
              "Model and structure dominate. Strikingly, our three manipulations — names, prompts, "
              "even flipping the world — have ~null AVERAGE effects: the action is in the interactions.")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(Path(outdir) / "fig0_effects_forest.png")
    plt.close(fig)


# =============================================================================
# FIG 1 - Difficulty landscape: structure × rung × model (heatmaps)
# =============================================================================

def fig_landscape(recs, outdir):
    _style()
    structs = sorted(MOTIF, key=lambda s: acc(sub(recs, model="llama33_70b", structure=s)))
    rungs = [1, 2, 3]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 7.2), sharey=True)
    norm = TwoSlopeNorm(vmin=0, vcenter=50, vmax=100)
    im = None
    for ax, m in zip(axes, MODELS):
        M = np.array([[acc(sub(recs, model=m, structure=s, rung=k)) for k in rungs]
                      for s in structs])
        im = ax.imshow(M, cmap=plt.cm.RdYlGn, norm=norm, aspect="auto")
        ax.set_xticks(range(3)); ax.set_xticklabels([RUNG[k] for k in rungs])
        ax.set_yticks(range(len(structs))); ax.set_yticklabels([MOTIF[s] for s in structs])
        ax.set_title(MODEL_TAG[m], fontsize=14)
        for i in range(len(structs)):
            for j in range(3):
                v = M[i, j]
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=11,
                        fontweight="bold", color="white" if (v < 32 or v > 88) else "#14213D")
        ax.set_xticks(np.arange(-.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(structs), 1), minor=True)
        ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="minor", length=0)
    cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cbar.set_label("Accuracy (%)  ·  centre line = chance (50%)")
    cbar.ax.axhline(50, color="black", lw=1)
    _suptitle(fig, "Where causal reasoning breaks down: structure × question type",
              "Each cell = accuracy. Rows sorted hardest→easiest. The standard model's "
              "collider family falls to / below chance; the reasoning model never does.")
    fig.savefig(Path(outdir) / "fig1_difficulty_landscape.png")
    plt.close(fig)


# =============================================================================
# FIG 2 - Two regimes of world-flipping: baseline accuracy vs flip penalty (scatter)
# =============================================================================

def fig_flip_regimes(recs, outdir):
    _style()
    base = sub(recs, model="llama33_70b", naming_style="grounded", strategy="baseline")
    xs, ys, names, cols = [], [], [], []
    for s in MOTIF:
        n = acc(sub(base, structure=s, direction="normal"))
        i = acc(sub(base, structure=s, direction="inverted"))
        xs.append(n); ys.append(n - i); names.append(MOTIF[s])
        cols.append(C_COLLIDE if s in COLLIDER_FAM else C_DIRECT)
    r = np.corrcoef(xs, ys)[0, 1]

    fig, ax = plt.subplots(figsize=(10.5, 7))
    ax.axhspan(0, 30, color="#FBE9E7", alpha=0.6, zorder=0)
    ax.axhspan(-35, 0, color="#E3F2FD", alpha=0.6, zorder=0)
    ax.axhline(0, color="#555", lw=1.2)
    # trend line
    b, a = np.polyfit(xs, ys, 1)
    xx = np.linspace(min(xs) - 3, 101, 50)
    ax.plot(xx, a + b * xx, ls="--", color="#666", lw=1.3, zorder=1)
    ax.scatter(xs, ys, c=cols, s=230, edgecolors="white", linewidths=1.8, zorder=3)
    for x, y, nm in zip(xs, ys, names):
        ax.annotate(nm, (x, y), textcoords="offset points", xytext=(0, 11),
                    ha="center", fontsize=10.5, fontweight="bold", color="#222")
    ax.text(62, 26, "Flipping HURTS  ▲", color="#B00020", fontsize=12.5, fontweight="bold")
    ax.text(62, -32, "Flipping HELPS  ▼", color="#0D47A1", fontsize=12.5, fontweight="bold")
    ax.text(0.03, 0.04, f"r = {r:.2f}", transform=ax.transAxes, fontsize=12,
            color="#666", style="italic")
    ax.set_xlabel("Accuracy in the normal world (%)  →  intrinsic difficulty")
    ax.set_ylabel("Flip penalty  (Normal − Flipped, points)")
    ax.set_xlim(55, 103); ax.set_ylim(-35, 30)
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=C_DIRECT, ms=13,
                      label="Directional family (chain, fork, mediator, …)"),
               Line2D([0], [0], marker="o", color="w", markerfacecolor=C_COLLIDE, ms=13,
                      label="Collider family (collider, IV, M-bias, front-door)")]
    ax.legend(handles=handles, loc="lower right", frameon=True, fontsize=11)
    _suptitle(fig, "Two regimes: contradicting reality helps on colliders, hurts on chains",
              "Each point a structure. Easy directional structures lose accuracy when flipped; "
              "the hard collider family actually gains — flipping turns it into an easier shape.")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(Path(outdir) / "fig2_flip_regimes.png")
    plt.close(fig)


# =============================================================================
# FIG 3 - The error tell: response length when correct vs wrong (untapped signal)
# =============================================================================

def fig_error_tell(recs, outdir):
    _style()
    rungs = [1, 2, 3]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.4), sharey=False)
    for ax, m in zip(axes, MODELS):
        x = np.arange(len(rungs)); w = 0.36; panel_top = 0.0
        for off, score, col, lab in [(-w/2, 1, C_CORRECT, "Correct"),
                                     (+w/2, 0, C_WRONG, "Wrong")]:
            meds, los, his, ns = [], [], [], []
            for k in rungs:
                vals = [rlen(r) for r in sub(recs, model=m, rung=k) if r["score"] == score]
                if vals:
                    md = np.median(vals)
                    meds.append(md); los.append(md - np.percentile(vals, 25))
                    his.append(np.percentile(vals, 75) - md); ns.append(len(vals))
                    panel_top = max(panel_top, np.percentile(vals, 75))
                else:
                    meds.append(0); los.append(0); his.append(0); ns.append(0)
            ax.bar(x + off, meds, w, color=col, label=lab,
                   yerr=[los, his], capsize=3, error_kw={"elinewidth": 1, "alpha": .6})
            for xi, (md, nn) in enumerate(zip(meds, ns)):
                if nn == 0:
                    ax.text(xi + off, 60, "no\nerrors", ha="center", va="bottom",
                            fontsize=9.5, color="#777", style="italic")
        ax.set_ylim(0, panel_top * 1.32)   # headroom so ratio labels clear the title
        # ratio annotations (wrong / correct) just above each rung's tallest bar
        for xi, k in enumerate(rungs):
            c = [rlen(r) for r in sub(recs, model=m, rung=k) if r["score"] == 1]
            wv = [rlen(r) for r in sub(recs, model=m, rung=k) if r["score"] == 0]
            if c and wv:
                ratio = np.median(wv) / np.median(c)
                top = max(np.percentile(c, 75), np.percentile(wv, 75))
                ax.text(xi, top + panel_top * 0.05, f"{ratio:.1f}×", ha="center",
                        fontsize=12.5, fontweight="bold", color="#B00020")
        ax.set_xticks(x); ax.set_xticklabels([RUNG[k] for k in rungs])
        ax.set_title(MODEL_TAG[m], fontsize=14)
        ax.set_ylabel("Median response length (characters)")
        ax.legend(loc="upper left", frameon=False, fontsize=11)
    _suptitle(fig, "A tell for failure: both models get more verbose right before a wrong answer",
              "Median response length when correct vs wrong (bars = IQR; ratio shown). The reasoning "
              "model nearly triples its output on the interventions it gets wrong.")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(Path(outdir) / "fig3_error_tell.png")
    plt.close(fig)


# =============================================================================
# FIG 4 - Which contradiction breaks which structure (inversion × structure heatmap)
# =============================================================================

def fig_inversion_heatmap(recs, outdir):
    _style()
    base = sub(recs, model="llama33_70b", naming_style="grounded", strategy="baseline")
    structs = sorted(MOTIF, key=lambda s: acc(sub(base, structure=s)))
    invs = list(INV3)
    M = np.array([[acc(sub(base, structure=s, inversion_type=inv)) for inv in invs]
                  for s in structs])
    fig, ax = plt.subplots(figsize=(8.6, 7.4))
    norm = TwoSlopeNorm(vmin=40, vcenter=70, vmax=100)
    im = ax.imshow(M, cmap=plt.cm.RdYlGn, norm=norm, aspect="auto")
    ax.set_xticks(range(len(invs))); ax.set_xticklabels([INV3[i] for i in invs])
    ax.set_yticks(range(len(structs))); ax.set_yticklabels([MOTIF[s] for s in structs])
    for i in range(len(structs)):
        for j in range(len(invs)):
            v = M[i, j]
            txt = "—" if np.isnan(v) else f"{v:.0f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=12, fontweight="bold",
                    color="white" if (not np.isnan(v) and (v < 58 or v > 92)) else "#14213D")
    ax.set_xticks(np.arange(-.5, len(invs), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(structs), 1), minor=True)
    ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="minor", length=0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Accuracy (%)")
    _suptitle(fig, "Flipping a causal sign is the most damaging contradiction",
              "Standard model, real-world names. Sign-flips (right column) hit the collider "
              "family hardest — exactly the structures it already struggles with.", y=1.0)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(Path(outdir) / "fig4_inversion_heatmap.png")
    plt.close(fig)


# =============================================================================
# FIG 5 - Reasoning advantage per structure (diverging bars)
# =============================================================================

def fig_reasoning_gap(recs, outdir):
    _style()
    rows = []
    for s in MOTIF:
        la = acc(sub(recs, model="llama33_70b", structure=s))
        ga = acc(sub(recs, model="gpt_oss_120b", structure=s))
        rows.append((s, ga - la, la, ga))
    rows.sort(key=lambda t: t[1])
    y = np.arange(len(rows)); gaps = [r[1] for r in rows]
    fig, ax = plt.subplots(figsize=(11, 6.6))
    bars = ax.barh(y, gaps, color=[C_REASON if g >= 0 else C_BASE for g in gaps], height=0.64)
    ax.axvline(0, color="#333", lw=1)
    ax.set_yticks(y); ax.set_yticklabels([MOTIF[r[0]] for r in rows])
    ax.set_xlabel("Reasoning advantage  (gpt-oss − Llama, accuracy points)")
    for b, r in zip(bars, rows):
        off = 0.6 if r[1] >= 0 else -0.6
        ax.text(b.get_width() + off, b.get_y() + b.get_height() / 2,
                f"{r[1]:+.0f} pp   ({r[2]:.0f}→{r[3]:.0f})", va="center",
                ha="left" if r[1] >= 0 else "right", fontsize=10.5, fontweight="bold", color="#222")
    ax.set_xlim(min(gaps) - 14, max(gaps) + 16)
    _suptitle(fig, "Reasoning helps most exactly where it is needed: the hard structures",
              "Bar = gpt-oss accuracy minus Llama, per structure (numbers show Llama→gpt-oss). "
              "Biggest gains on colliders, IVs and M-bias.")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(Path(outdir) / "fig5_reasoning_gap.png")
    plt.close(fig)


# =============================================================================
# FIG 6 - Honest prior result: flip penalty by prior strength × model
# =============================================================================

def fig_prior_penalty(recs, outdir):
    _style()
    base = sub(recs, strategy="baseline", naming_style="grounded")
    levels = ["high", "medium", "low"]; lvl_lbl = ["Strong\nprior", "Medium\nprior", "Weak\nprior"]
    x = np.arange(3); w = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.2), sharey=True)
    for ax, m in zip(axes, MODELS):
        nv = [wilson(sub(base, model=m, prior_strength=p, direction="normal")) for p in levels]
        iv = [wilson(sub(base, model=m, prior_strength=p, direction="inverted")) for p in levels]
        ax.bar(x - w/2, [v[0] for v in nv], w, color=C_NORMAL, capsize=3,
               yerr=[[v[1] for v in nv], [v[2] for v in nv]], label="Normal world (matches reality)")
        ax.bar(x + w/2, [v[0] for v in iv], w, color=C_INVERT, capsize=3,
               yerr=[[v[1] for v in iv], [v[2] for v in iv]], label="Flipped world (contradicts reality)")
        for xi, (a, b) in enumerate(zip(nv, iv)):
            pen = a[0] - b[0]
            ax.text(xi, max(a[0], b[0]) + 5, f"{pen:+.0f} pp", ha="center", fontweight="bold",
                    fontsize=11, color="#B00020" if pen > 1 else "#2E7D32")
        ax.set_xticks(x); ax.set_xticklabels(lvl_lbl); ax.set_ylim(0, 112)
        ax.axhline(50, ls=":", c="gray", lw=1); ax.set_title(MODEL_TAG[m], fontsize=14)
        if ax is axes[0]:
            ax.set_ylabel("Accuracy (%) — real-world names")
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False)
    _suptitle(fig, "Flipping the world hurts only the standard model — and only on strong priors",
              "Number above each pair = penalty (Normal − Flipped). Positive (red) only for the "
              "standard model's strong-prior items; the reasoning model is flat.")
    fig.tight_layout(rect=[0, 0.04, 1, 0.93])
    fig.savefig(Path(outdir) / "fig6_prior_penalty.png")
    plt.close(fig)


# =============================================================================
# FIG 7 - Remediation slopegraph: strategy × model (flipped + real-world)
# =============================================================================

def fig_remediation(recs, outdir):
    _style()
    cond = sub(recs, direction="inverted", naming_style="grounded")
    strat = ["baseline", "graph_extraction", "explicit_dsep"]
    strat_lbl = ["Baseline", "Graph\nextraction", "Explicit\nd-separation"]
    fig, ax = plt.subplots(figsize=(9, 6.4)); x = np.arange(len(strat))
    for m in MODELS:
        pts, los, his = zip(*[wilson(sub(cond, model=m, strategy=s)) for s in strat])
        ax.errorbar(x, pts, yerr=[los, his], color=MODEL_COLOR[m], lw=2.6, marker="o",
                    ms=11, capsize=5, label=MODEL_TAG[m])
        ax.text(x[0] - 0.06, pts[0], f"{pts[0]:.0f}%", ha="right", va="center",
                fontsize=12, fontweight="bold", color=MODEL_COLOR[m])
        ax.text(x[-1] + 0.06, pts[-1], f"{pts[-1]:.0f}%", ha="left", va="center",
                fontsize=12, fontweight="bold", color=MODEL_COLOR[m])
        ax.annotate(f"{pts[-1]-pts[0]:+.0f} pp vs baseline", (x[-1], pts[-1]),
                    textcoords="offset points", xytext=(8, -20), fontsize=10.5, color=MODEL_COLOR[m])
    ax.set_xticks(x); ax.set_xticklabels(strat_lbl)
    ax.set_ylabel("Flipped-world accuracy, real-world names (%)")
    ax.set_ylim(0, 105); ax.axhline(50, ls=":", c="gray", lw=1)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, frameon=False)
    _suptitle(fig, "Prompting strategies barely move the flipped-world gap",
              "Accuracy on the hardest condition under three prompt scaffolds. Even explicit "
              "d-separation instructions add only a few points.")
    fig.tight_layout(rect=[0, 0.02, 1, 0.93])
    fig.savefig(Path(outdir) / "fig7_remediation.png")
    plt.close(fig)


# =============================================================================
# FIG 8 - Composite: every flat average hides a sharp interaction
# =============================================================================

def fig_where_effects_live(recs, outdir):
    _style()
    base = sub(recs, model="llama33_70b", naming_style="grounded", strategy="baseline")

    def reff(fn):  # reasoning effect (gpt − llama) over a structure subset
        g = acc([r for r in recs if r["model"] == "gpt_oss_120b" and fn(r["structure"])])
        l = acc([r for r in recs if r["model"] == "llama33_70b" and fn(r["structure"])])
        return g - l

    def flipf(rows, fn):  # flip effect (flipped − normal) over a subset
        n = acc([r for r in rows if fn(r["structure"]) and r["direction"] == "normal"])
        i = acc([r for r in rows if fn(r["structure"]) and r["direction"] == "inverted"])
        return i - n

    easy = lambda s: s not in COLLIDER_FAM
    hard = lambda s: s in COLLIDER_FAM
    allf = lambda s: True

    def strong_flip(m):
        b = sub(recs, model=m, naming_style="grounded", strategy="baseline", prior_strength="high")
        return acc(sub(b, direction="inverted")) - acc(sub(b, direction="normal"))

    panels = [
        ("Use the reasoning model", 13.6, "average effect",
         [("Easy\nstructures", reff(easy)), ("Hard\nstructures", reff(hard))]),
        ("Flip the world", 3.4, "average effect",
         [("Directional\nfamily", flipf(base, easy)), ("Collider\nfamily", flipf(base, hard))]),
        ("Flip a strong real-world link", 3.4, "avg flip effect",
         [("Standard\nmodel", strong_flip("llama33_70b")), ("Reasoning\nmodel", strong_flip("gpt_oss_120b"))]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.6), sharey=True)
    for ax, (title, avg, avglab, bars) in zip(axes, panels):
        labels = [b[0] for b in bars]; vals = [b[1] for b in bars]
        x = np.arange(len(bars))
        cols = [C_CORRECT if v >= 0 else C_INVERT for v in vals]
        ax.bar(x, vals, width=0.6, color=cols)
        ax.axhline(avg, ls="--", color="#555", lw=1.5)
        ax.text(-0.46, avg + 1.3, f"{avglab}: {avg:+.1f}", va="bottom", ha="left",
                fontsize=9.5, color="#555", fontweight="bold")
        ax.axhline(0, color="#333", lw=1)
        for xi, v in zip(x, vals):
            ax.text(xi, v + (1.2 if v >= 0 else -1.2), f"{v:+.0f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=12.5, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels(labels)
        ax.set_title(title, fontsize=13.5)
        ax.set_ylim(-26, 30)
        if ax is axes[0]:
            ax.set_ylabel("Effect on accuracy (pp)")
    _suptitle(fig, "Every flat average hides a sharp interaction",
              "Dashed line = the marginal (average) effect from the forest plot. Split by the right "
              "factor, the same manipulation helps in one regime and hurts in another.")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(Path(outdir) / "fig8_where_effects_live.png")
    plt.close(fig)


# =============================================================================
# CONTROLLED VARIATIONS - each manipulation vs the SAME base, matched & paired
#   Base state = normal world · real-world names · baseline prompt.
#   Every variation toggles exactly one axis on the identical scenario
#   (same model, grounding, query, contradiction), so deltas are causal.
# =============================================================================

BASE_AXES = ("normal", "grounded", "baseline")   # (direction, naming, strategy)


def _index(recs):
    idx = {}
    for r in recs:
        idx[(r["model"], r["grounding_name"], r["query_id_suffix"], r["inversion_type"],
             r["direction"], r["naming_style"], r["strategy"])] = r["score"]
    items = sorted(set((r["model"], r["grounding_name"], r["query_id_suffix"],
                        r["inversion_type"]) for r in recs))
    gstruct = {r["grounding_name"]: r["structure"] for r in recs}
    return idx, items, gstruct


def _paired(idx, items, gstruct, model, var, struct=None, invfilter=None, base=BASE_AXES):
    """Matched base→var on identical scenarios. Returns dict(base,var,d,ci,n)."""
    bs, vs = [], []
    for (m, g, q, inv) in items:
        if m != model:
            continue
        if struct and gstruct[g] != struct:
            continue
        if invfilter and inv not in invfilter:
            continue
        bk = (m, g, q, inv) + base
        vk = (m, g, q, inv) + var
        if bk in idx and vk in idx:
            bs.append(idx[bk]); vs.append(idx[vk])
    if not bs:
        return None
    b, v = np.array(bs), np.array(vs)
    diff = v - b
    return dict(base=100 * b.mean(), var=100 * v.mean(), d=100 * diff.mean(),
                ci=100 * 1.96 * diff.std() / np.sqrt(len(diff)), n=len(diff))


def _base_acc(idx, items, model):
    vals = [idx[(model, g, q, inv) + BASE_AXES] for (m, g, q, inv) in items
            if m == model and (model, g, q, inv) + BASE_AXES in idx]
    return 100 * np.mean(vals) if vals else float("nan")


# variation registry: name -> (var_axes, invfilter, accent color)
VARIATIONS = {
    "Nonsense names":          (("normal", "nonsense", "baseline"), None, "#009E73"),
    "Flip the world":          (("inverted", "grounded", "baseline"), None, C_INVERT),
    "Graph-extraction prompt": (("normal", "grounded", "graph_extraction"), None, C_BASE),
    "Explicit d-sep prompt":   (("normal", "grounded", "explicit_dsep"), None, C_REASON),
}


def figV0_overview(recs, outdir):
    """4 panels: each manipulation's base-state accuracy vs the varied accuracy,
    per model, with the matched paired Δ labelled above each varied bar."""
    _style()
    idx, items, gstruct = _index(recs)
    bacc = {m: _base_acc(idx, items, m) for m in MODELS}

    def panel(ax, title, cats):
        n = len(cats); w = 0.8 / n; x = np.arange(len(MODELS))
        for j, (lab, color, var, invf) in enumerate(cats):
            xs = x + (j - (n - 1) / 2) * w
            for mi, m in enumerate(MODELS):
                if var == "BASE":
                    v, d = bacc[m], None
                else:
                    pp = _paired(idx, items, gstruct, m, var, invfilter=invf)
                    v, d = pp["var"], pp["d"]
                ax.bar(xs[mi], v, w, color=color, edgecolor="white")
                ax.text(xs[mi], v + 1.2, f"{v:.0f}", ha="center", fontsize=8.5, fontweight="bold")
                if d is not None:
                    ax.text(xs[mi], v + 5.5, f"{d:+.0f}", ha="center", fontsize=8.5,
                            fontweight="bold", color="#B00020" if d < -0.5 else
                            ("#2E7D32" if d > 0.5 else "#777"))
            ax.bar(np.nan, 0, color=color, label=lab)  # legend proxy
        ax.set_xticks(x); ax.set_xticklabels([MODEL_SHORT[m] for m in MODELS])
        ax.set_ylim(0, 116); ax.set_title(title, fontsize=13)
        ax.legend(fontsize=8.5, loc="lower center", ncol=2, frameon=False,
                  bbox_to_anchor=(0.5, -0.22))
        ax.set_ylabel("Accuracy (%)")

    fig, axs = plt.subplots(2, 2, figsize=(13, 9.5))
    panel(axs[0, 0], "Names  (base: real-world)",
          [("Base: real-world", C_NORMAL, "BASE", None),
           ("Nonsense names", "#009E73", ("normal", "nonsense", "baseline"), None)])
    panel(axs[0, 1], "World  (base: normal)",
          [("Base: normal", C_NORMAL, "BASE", None),
           ("Flipped world", C_INVERT, ("inverted", "grounded", "baseline"), None)])
    panel(axs[1, 0], "Prompt scaffold  (base: none)",
          [("Base: none", C_NORMAL, "BASE", None),
           ("Graph-extract", C_BASE, ("normal", "grounded", "graph_extraction"), None),
           ("Explicit d-sep", C_REASON, ("normal", "grounded", "explicit_dsep"), None)])
    panel(axs[1, 1], "Contradiction type  (base: normal)",
          [("Base: normal", C_NORMAL, "BASE", None),
           ("Reverse arrow", "#E69F00", ("inverted", "grounded", "baseline"), {"edge_reversal"}),
           ("Delete edge", "#56B4E9", ("inverted", "grounded", "baseline"), {"edge_deletion"}),
           ("Flip sign", "#CC3311", ("inverted", "grounded", "baseline"), {"sign_flip_all"})])
    _suptitle(fig, "Effect of each variation, measured against the same base state",
              "Each bar = accuracy on matched scenarios; the number above a variation bar is the paired Δ "
              "(toggling only that one axis). On AVERAGE every manipulation is small.")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(Path(outdir) / "figV0_variation_overview.png")
    plt.close(fig)


def _fig_drill(recs, outdir, var_name, fname, finding, sub_txt):
    """Per-structure paired Δ for one variation, both models (matched & paired)."""
    _style()
    idx, items, gstruct = _index(recs)
    var, invf, _ = VARIATIONS[var_name]
    structs = sorted(MOTIF, key=lambda s: (_paired(idx, items, gstruct, "llama33_70b",
                     var, struct=s, invfilter=invf) or {"d": 0})["d"])
    y = np.arange(len(structs)); h = 0.38
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.axvline(0, color="#333", lw=1.2)
    for off, m, col in [(-h/2, "llama33_70b", C_BASE), (h/2, "gpt_oss_120b", C_REASON)]:
        ds, cis = [], []
        for s in structs:
            pp = _paired(idx, items, gstruct, m, var, struct=s, invfilter=invf)
            ds.append(pp["d"] if pp else 0); cis.append(pp["ci"] if pp else 0)
        ax.barh(y + off, ds, height=h, color=col, xerr=cis,
                error_kw={"elinewidth": 1, "alpha": .5}, label=MODEL_TAG[m])
        for yi, d in zip(y + off, ds):
            ax.text(d + (0.6 if d >= 0 else -0.6), yi, f"{d:+.0f}", va="center",
                    ha="left" if d >= 0 else "right", fontsize=9, fontweight="bold", color="#333")
    ax.set_yticks(y); ax.set_yticklabels([MOTIF[s] for s in structs])
    ax.set_xlabel(f"Paired effect of '{var_name}' on accuracy (pp)   ·   negative = hurts")
    ax.legend(loc="lower right", frameon=True, fontsize=10.5)
    ax.set_xlim(-40, 40)
    _suptitle(fig, finding, sub_txt)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(Path(outdir) / fname)
    plt.close(fig)


def figV_drilldowns(recs, outdir):
    _fig_drill(recs, outdir, "Flip the world", "figV2_flip_by_structure.png",
               "Flipping the world: helps the collider family, hurts directional structures",
               "Paired effect of contradicting reality, per structure (all else at base). The "
               "average (~+2) hides a swing from −20 to +30.")
    _fig_drill(recs, outdir, "Nonsense names", "figV1_names_by_structure.png",
               "Stripping real-world names: small and inconsistent across structures",
               "Paired effect of replacing real-world names with nonsense, per structure. No "
               "structure shows a large, reliable shift — priors barely bite once everything else is fixed.")
    _fig_drill(recs, outdir, "Explicit d-sep prompt", "figV3_prompt_by_structure.png",
               "The explicit d-separation prompt barely moves any structure",
               "Paired effect of adding the d-separation scaffold to the base prompt, per structure. "
               "Effects hover near zero even on the hard collider family.")


# =============================================================================
# FIG N - Does nonsense naming help? (composite: lollipop + bars + model contrast)
# =============================================================================

def _name_effect(recs, model, structure=None, family=None, direction=None):
    """Naming effect = acc(nonsense) − acc(grounded), with 95% CI (diff of props)."""
    rows = [r for r in recs if r["model"] == model
            and (structure is None or r["structure"] == structure)
            and (family is None or (r["structure"] in COLLIDER_FAM) == (family == "complex"))
            and (direction is None or r["direction"] == direction)]
    a = [r for r in rows if r["naming_style"] == "nonsense"]
    b = [r for r in rows if r["naming_style"] == "grounded"]
    na, nb = len(a), len(b)
    if na == 0 or nb == 0:
        return float("nan"), 0.0, 0
    pa = sum(r["score"] for r in a) / na
    pb = sum(r["score"] for r in b) / nb
    se = np.sqrt(pa * (1 - pa) / na + pb * (1 - pb) / nb)
    return 100 * (pa - pb), 100 * 1.96 * se, na + nb


def fig_naming_complexity(recs, outdir, model=None):
    """ONE message: on hard (collider-family) structures, replacing real-world
    names with nonsense HURTS when the world matches reality (the prior helps)
    but HELPS when the world is flipped (the prior misleads). That sign flip =
    the standard model leaning on priors; the reasoning model shows no flip."""
    _style()
    C_NORM = "#5B6B7F"   # normal world
    C_INV = "#CC3311"    # flipped world
    mods = ["llama33_70b", "gpt_oss_120b"]
    x = np.arange(len(mods)); w = 0.36

    fig, ax = plt.subplots(figsize=(9.5, 6.4))
    ax.axhspan(0, 12, color="#EAF4EC", zorder=0)     # green: nonsense helps
    ax.axhspan(-14, 0, color="#FDECEA", zorder=0)    # red: nonsense hurts
    for off, d, col, lab in [(-w/2, "normal", C_NORM, "Normal world  (prior is correct)"),
                             (w/2, "inverted", C_INV, "Flipped world  (prior misleads)")]:
        effs, cis = zip(*[(lambda e, c, n: (e, c))(
            *_name_effect(recs, m, family="complex", direction=d)) for m in mods])
        ax.bar(x + off, effs, w, yerr=cis, capsize=5, color=col, label=lab,
               edgecolor="white")
        for xi, (e, c) in enumerate(zip(effs, cis)):
            ax.text(x[xi] + off, e + (0.5 if e >= 0 else -0.5) + (c if e >= 0 else -c),
                    f"{e:+.0f}", ha="center", va="bottom" if e >= 0 else "top",
                    fontsize=12, fontweight="bold")
    ax.axhline(0, color="#333", lw=1.3)
    ax.text(1.46, 10.5, "nonsense HELPS", color="#1B7A3D", fontsize=11, fontweight="bold", ha="right")
    ax.text(1.46, -12.5, "nonsense HURTS", color="#B00020", fontsize=11, fontweight="bold", ha="right")
    ax.set_xticks(x); ax.set_xticklabels(["Standard model\n(Llama-3.3 70B)",
                                          "Reasoning model\n(gpt-oss 120B)"])
    ax.set_ylabel("Effect of nonsense vs real-world names  (pp)")
    ax.set_ylim(-14, 12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=11)
    _suptitle(fig, "Does removing real-world names help? Only when the prior is wrong.",
              "Effect of nonsense vs real-world names on hard (collider-family) structures, by world. "
              "The standard model's effect flips sign with the world — it relies on priors. The reasoning model does not.")
    fig.tight_layout(rect=[0, 0.04, 1, 0.93])
    fig.savefig(Path(outdir) / "figN_naming_complexity.png", bbox_inches="tight")
    plt.close(fig)


def fig_structure_by_naming(recs, outdir, direction, model="llama33_70b"):
    """Like fig2_structure_difficulty, but the two bars are naming styles
    (real-world vs nonsense) for ONE direction and ONE model."""
    _style()
    C_G, C_N = "#D55E00", "#009E73"   # real-world (vermillion) vs nonsense (green)
    data = sub(recs, model=model, direction=direction)
    order = sorted(MOTIF, key=lambda s: acc(sub(data, structure=s, naming_style="grounded")))
    y = np.arange(len(order))
    gv = [wilson(sub(data, structure=s, naming_style="grounded")) for s in order]
    nv = [wilson(sub(data, structure=s, naming_style="nonsense")) for s in order]

    fig, ax = plt.subplots(figsize=(10, 6.8))
    ax.barh(y - 0.2, [v[0] for v in gv], height=0.38, color=C_G, label="Real-world names",
            xerr=[[v[1] for v in gv], [v[2] for v in gv]], capsize=2,
            error_kw={"elinewidth": 1, "alpha": .5})
    ax.barh(y + 0.2, [v[0] for v in nv], height=0.38, color=C_N, label="Nonsense names",
            xerr=[[v[1] for v in nv], [v[2] for v in nv]], capsize=2,
            error_kw={"elinewidth": 1, "alpha": .5})
    for yi, v in zip(y - 0.2, gv):
        ax.text(v[0] + v[2] + 1, yi, f"{v[0]:.0f}", va="center", fontsize=9.5,
                color=C_G, fontweight="bold")
    for yi, v in zip(y + 0.2, nv):
        ax.text(v[0] + v[2] + 1, yi, f"{v[0]:.0f}", va="center", fontsize=9.5,
                color=C_N, fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels([MOTIF[s] for s in order])
    ax.set_xlabel("Accuracy (%)"); ax.set_xlim(0, 112)
    ax.axvline(50, ls="--", color="gray", lw=1)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False)
    world = "Normal world (matches reality)" if direction == "normal" else \
            "Flipped world (contradicts reality)"
    _suptitle(fig, f"Accuracy by structure — {world}",
              f"{MODEL_TAG[model]}.  Real-world vs nonsense variable names, per causal structure "
              f"(95% CIs). Structures ordered hardest→easiest.")
    fig.tight_layout(rect=[0, 0.02, 1, 0.93])
    tag = "normal" if direction == "normal" else "inverted"
    fig.savefig(Path(outdir) / f"figS_structure_naming_{tag}.png", bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Main
# =============================================================================

def main():
    p = argparse.ArgumentParser(description="Composite report-quality figures.")
    p.add_argument("--input", default="results/results_scored.jsonl")
    p.add_argument("--outdir", default="results/figures_report")
    args = p.parse_args()

    recs = load(args.input)
    os.makedirs(args.outdir, exist_ok=True)
    print(f"[figures] loaded {len(recs):,} scored records")

    fig_effects_forest(recs, args.outdir)
    fig_landscape(recs, args.outdir)
    fig_flip_regimes(recs, args.outdir)
    fig_error_tell(recs, args.outdir)
    fig_inversion_heatmap(recs, args.outdir)
    fig_reasoning_gap(recs, args.outdir)
    fig_prior_penalty(recs, args.outdir)
    fig_remediation(recs, args.outdir)
    fig_where_effects_live(recs, args.outdir)
    figV0_overview(recs, args.outdir)
    figV_drilldowns(recs, args.outdir)

    figs = sorted(Path(args.outdir).glob("*.png"))
    print(f"[figures] wrote {len(figs)} composite figures to {args.outdir}/")
    for f in figs:
        print("   -", f.name)


if __name__ == "__main__":
    main()
