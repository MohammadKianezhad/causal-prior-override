"""
analyze_conditioned.py - matched-pairs effect analysis for the report.

Every effect is measured on matched pairs: toggle exactly one variable, hold
the rest of the record key (model, grounding, query, inversion, direction,
naming style, strategy) fixed, and average the per-pair score differences.
Each effect is then split by the moderators that actually change it (naming
by world direction, flipping by structure family) and averaged over the rest.

Outputs (results/figures_report/ and results/):
  cond_prior_reliance.png        - (a) prior-override rate, (b) naming x direction
  cond_naming_by_direction.png   - naming effect split by world direction
  cond_flip_by_family.png        - flip effect split by structure family
  conditioned_results.md         - moderator table + headline numbers
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C_LLAMA, C_GPT = "#DD8452", "#4C72B0"     # consistent report palette
MODELS = ["llama33_70b", "gpt_oss_120b"]
MODEL_LBL = {"llama33_70b": "Llama-3.3 70B (standard)", "gpt_oss_120b": "gpt-oss 120B (reasoning)"}
COLL = {"collider", "instrumental_variable", "m_bias", "front_door"}
ORDER = ["model", "grounding_name", "query_id_suffix", "inversion_type",
         "direction", "naming_style", "strategy"]


def load(path="results/results_scored.jsonl"):
    rs = [json.loads(l) for l in open(path) if l.strip()]
    return [r for r in rs if r.get("score_method") != "skipped_error"]


def _style():
    plt.rcParams.update({
        "font.size": 14, "axes.labelsize": 14, "xtick.labelsize": 12.5,
        "ytick.labelsize": 12.5, "axes.spines.top": True, "axes.spines.right": True,
        "axes.edgecolor": "#333333", "axes.linewidth": 1.0,
        "figure.dpi": 130, "savefig.bbox": "tight", "savefig.dpi": 200,
    })


def build(rs):
    idx = {tuple(r[f] for f in ORDER): r["score"] for r in rs}
    gstruct = {r["grounding_name"]: r["structure"] for r in rs}
    qrung = {r["query_id_suffix"]: r["rung"] for r in rs}
    return idx, list(idx), gstruct, qrung


def effect(idx, keys, gstruct, qrung, field, frm, to, **filt):
    """Matched-pairs effect of toggling `field` frm->to, within a filter.
    Returns (mean_pp, ci95_pp, n_pairs)."""
    pos = ORDER.index(field)
    diffs = []
    for k in keys:
        if k[pos] != frm:
            continue
        if "model" in filt and k[0] != filt["model"]:
            continue
        if "direction" in filt and k[4] != filt["direction"]:
            continue
        if "family" in filt and (("complex" if gstruct[k[1]] in COLL else "simple") != filt["family"]):
            continue
        if "rung" in filt and qrung[k[2]] != filt["rung"]:
            continue
        kk = list(k); kk[pos] = to
        kk = tuple(kk)
        if kk in idx:
            diffs.append(idx[kk] - idx[k])
    if not diffs:
        return float("nan"), 0.0, 0
    a = np.array(diffs)
    return 100 * a.mean(), 100 * 1.96 * a.std() / np.sqrt(len(a)), len(a)


def grouped_bars(spec, xlabels, ylabel, fname, ymax=None, ymin=None):
    """spec: list of (series_label, color, [(mean,ci) per x])."""
    _style()
    n = len(spec); x = np.arange(len(xlabels)); w = 0.8 / n
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    for j, (lbl, col, vals) in enumerate(spec):
        xs = x + (j - (n - 1) / 2) * w
        means = [v[0] for v in vals]; cis = [v[1] for v in vals]
        ax.bar(xs, means, w, yerr=cis, capsize=4, color=col, label=lbl, edgecolor="white")
        for xi, (mn, ci) in zip(xs, vals):
            ax.text(xi, mn + (0.6 if mn >= 0 else -0.6) + (ci if mn >= 0 else -ci),
                    f"{mn:+.1f}", ha="center", va="bottom" if mn >= 0 else "top",
                    fontsize=11, fontweight="bold")
    ax.axhline(0, color="#333", lw=1.2)
    ax.set_xticks(x); ax.set_xticklabels(xlabels)
    ax.set_ylabel(ylabel)
    if ymax is not None:
        ax.set_ylim(ymin, ymax)
    ax.legend(frameon=False, fontsize=11, loc="best")
    fig.tight_layout()
    Path("results/figures_report").mkdir(parents=True, exist_ok=True)
    fig.savefig(f"results/figures_report/{fname}")
    plt.close(fig)


def fig_prior_reliance(rs):
    """Composite: (a) how often the standard model reverts to the real-world
    answer when wrong on flipped worlds, and (b) the nonsense-naming effect by
    world direction. Two complementary views of prior reliance."""
    _style()
    idx, keys, gstruct, qrung = build(rs)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))

    # (a) prior-override rate among flipped-world mistakes
    ax = axes[0]; vals, cis = [], []
    for m in MODELS:
        fails = [r for r in rs if r["model"] == m and r["strategy"] == "baseline"
                 and r["direction"] == "inverted" and r["naming_style"] == "grounded"
                 and r["score"] == 0]
        p = (sum(1 for r in fails if r.get("failure_type") == "PRIOR") / len(fails)
             if fails else 0.0)
        vals.append(100 * p)
        cis.append(100 * 1.96 * np.sqrt(p * (1 - p) / len(fails)) if fails else 0.0)
    ax.bar(range(2), vals, width=0.6, color=[C_LLAMA, C_GPT], yerr=cis, capsize=5,
           edgecolor="white")
    for x, v in zip(range(2), vals):
        ax.text(x, v + 3, f"{v:.0f}%", ha="center",
                fontsize=13, fontweight="bold")
    ax.set_xticks(range(2)); ax.set_xticklabels(["Standard\n(Llama)", "Reasoning\n(gpt-oss)"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Mistakes matching the\nreal-world answer (%)")
    ax.set_title("(a) Reverting to priors on flipped worlds", fontsize=12.5)

    # (b) nonsense-naming effect by world direction
    ax = axes[1]; x = np.arange(2); w = 0.36
    for j, (m, col) in enumerate([("llama33_70b", C_LLAMA), ("gpt_oss_120b", C_GPT)]):
        eff = [effect(idx, keys, gstruct, qrung, "naming_style", "grounded", "nonsense",
                      model=m, direction=d) for d in ("normal", "inverted")]
        means = [e[0] for e in eff]; ci = [e[1] for e in eff]
        ax.bar(x + (j - 0.5) * w, means, w, yerr=ci, capsize=4, color=col,
               edgecolor="white", label=MODEL_LBL[m].split(" (")[0])
        for xi, mn, c in zip(x + (j - 0.5) * w, means, ci):
            ax.text(xi, mn + (0.4 if mn >= 0 else -0.4) + (c if mn >= 0 else -c),
                    f"{mn:+.0f}", ha="center", va="bottom" if mn >= 0 else "top",
                    fontsize=10, fontweight="bold")
    ax.axhline(0, color="#333", lw=1)
    ax.set_xticks(x); ax.set_xticklabels(["Normal world", "Flipped world"])
    ax.set_ylabel("Effect of nonsense names (pp)"); ax.set_ylim(-8, 8)
    ax.set_title("(b) Nonsense-naming effect by world", fontsize=12.5)
    ax.legend(frameon=False, fontsize=9.5, loc="lower right")

    fig.tight_layout()
    fig.savefig("results/figures_report/cond_prior_reliance.png")
    plt.close(fig)


def main():
    rs = load()
    idx, keys, gstruct, qrung = build(rs)
    E = lambda *a, **k: effect(idx, keys, gstruct, qrung, *a, **k)
    fig_prior_reliance(rs)

    # ---- Figure 1: NAMING effect, split by world direction (per model) ------
    spec1 = []
    for m, col in [("llama33_70b", C_LLAMA), ("gpt_oss_120b", C_GPT)]:
        vals = [E("naming_style", "grounded", "nonsense", model=m, direction=d)[:2]
                for d in ("normal", "inverted")]
        spec1.append((MODEL_LBL[m], col, vals))
    grouped_bars(spec1, ["Normal world", "Flipped world"],
                 "Effect of nonsense names (pp)\n(nonsense − real-world)",
                 "cond_naming_by_direction.png", ymax=8, ymin=-8)

    # ---- Figure 2: FLIP effect, split by structure family (per model) -------
    spec2 = []
    for m, col in [("llama33_70b", C_LLAMA), ("gpt_oss_120b", C_GPT)]:
        vals = [E("direction", "normal", "inverted", model=m, family=fam)[:2]
                for fam in ("simple", "complex")]
        spec2.append((MODEL_LBL[m], col, vals))
    grouped_bars(spec2, ["Simple structures", "Complex (collider family)"],
                 "Effect of flipping the world (pp)\n(flipped − normal)",
                 "cond_flip_by_family.png", ymax=30, ymin=-15)

    # ---- Table: the moderator summary --------------------------------------
    lines = ["# Properly-conditioned effects (matched pairs)", "",
             "Each effect splits by the variable that changes it; averages over the rest.",
             "Standard model = Llama-3.3 70B. 95% CIs in parentheses.", ""]
    def row(name, field, frm, to, splits):
        cells = []
        for lbl, filt in splits:
            mn, ci, n = E(field, frm, to, model="llama33_70b", **filt)
            cells.append(f"{lbl}: {mn:+.1f} (±{ci:.1f})")
        lines.append(f"- **{name}**: " + "  vs  ".join(cells))
    lines.append("## Manipulations that REVERSE depending on context")
    row("Nonsense names (split by world)", "naming_style", "grounded", "nonsense",
        [("normal", {"direction": "normal"}), ("flipped", {"direction": "inverted"})])
    row("Flip the world (split by family)", "direction", "normal", "inverted",
        [("simple", {"family": "simple"}), ("complex", {"family": "complex"})])
    lines.append("")
    lines.append("## Manipulation with NO real effect (flat everywhere)")
    a = E("strategy", "baseline", "explicit_dsep", model="llama33_70b")
    b = E("strategy", "baseline", "graph_extraction", model="llama33_70b")
    lines.append(f"- **Prompt scaffolds**: d-separation: {a[0]:+.1f} (±{a[1]:.1f});  "
                 f"graph-extraction: {b[0]:+.1f} (±{b[1]:.1f}); no meaningful change.")
    Path("results/conditioned_results.md").write_text("\n".join(lines))
    print("wrote 2 figures + results/conditioned_results.md")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
