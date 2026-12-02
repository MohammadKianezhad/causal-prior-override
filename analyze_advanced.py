"""
analyze_advanced.py - deeper, causality-specific results for the report.

Three different plot types, each a distinct, novel finding:
  adv_collider_fallacy.png   (bar)     - the textbook d-separation error
  adv_confusion_rung2.png    (heatmap) - where intervention answers go wrong
  adv_prior_dose_response.png(line)    - contradiction penalty scales with prior strength
"""
from __future__ import annotations
import json
from pathlib import Path
from collections import Counter
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C_LLAMA, C_GPT = "#DD8452", "#4C72B0"
OUT = "results/figures_report"


def load(path="results/results_scored.jsonl"):
    rs = [json.loads(l) for l in open(path) if l.strip()]
    return [r for r in rs if r.get("score_method") != "skipped_error"]


def sub(rs, **k):
    o = rs
    for kk, v in k.items():
        o = [r for r in o if r.get(kk) == v]
    return o


def _style():
    plt.rcParams.update({
        "font.size": 13.5, "axes.labelsize": 14, "xtick.labelsize": 12.5,
        "ytick.labelsize": 12.5, "axes.spines.top": True, "axes.spines.right": True,
        "axes.edgecolor": "#333333", "axes.linewidth": 1.0,
        "figure.dpi": 130, "savefig.bbox": "tight", "savefig.dpi": 200,
    })


def norm_answer(a):
    """Canonicalize ground_truth/classification to one keyword."""
    a = (a or "").lower()
    if a.startswith("yes"):
        return "yes"
    if a.startswith("no effect") or a == "no_effect":
        return "no_effect"
    if a.startswith("no"):
        return "no"
    if "increase" in a:
        return "increases"
    if "decrease" in a:
        return "decreases"
    return a


def wilson_half(p, n):
    if n == 0:
        return 0.0
    return 1.96 * np.sqrt(p * (1 - p) / n)


# =====================================================================
# FIG 1 - the collider fallacy (bar)
# =====================================================================
def fig_collider_fallacy(rs):
    _style()
    structs = ["instrumental_variable", "m_bias", "collider", "fork", "front_door", "chain"]
    name = {"instrumental_variable": "Instrumental var.", "m_bias": "M-bias",
            "collider": "Collider", "fork": "Fork", "front_door": "Front-door", "chain": "Chain"}
    rows = []
    for s in structs:
        vals = {}
        for m in ["llama33_70b", "gpt_oss_120b"]:
            indep = [r for r in sub(rs, model=m, structure=s, rung=1)
                     if norm_answer(r["ground_truth"]) == "no"]
            p = (sum(1 for r in indep if norm_answer(r["classification"]) == "yes") / len(indep)
                 if indep else float("nan"))
            vals[m] = (100 * p, 100 * wilson_half(p, len(indep)))
        rows.append((s, vals))
    rows.sort(key=lambda t: -t[1]["llama33_70b"][0])
    y = np.arange(len(rows)); h = 0.38

    fig, ax = plt.subplots(figsize=(9, 5.6))
    for off, m, col, lbl in [(h/2, "llama33_70b", C_LLAMA, "Llama-3.3 70B (standard)"),
                             (-h/2, "gpt_oss_120b", C_GPT, "gpt-oss 120B (reasoning)")]:
        vals = [r[1][m][0] for r in rows]; cis = [r[1][m][1] for r in rows]
        ax.barh(y + off, vals, height=h, color=col, xerr=cis, capsize=3,
                error_kw={"elinewidth": 1, "alpha": .5}, label=lbl)
        for yi, v in zip(y + off, vals):
            ax.text(v + 1.5, yi, f"{v:.0f}%", va="center", fontsize=10, fontweight="bold")
    ax.axvline(50, ls="--", color="#888", lw=1)
    ax.set_yticks(y); ax.set_yticklabels([name[r[0]] for r in rows])
    ax.set_xlabel("Truly-independent pairs wrongly called “associated” (%)")
    ax.set_xlim(0, 100)
    ax.legend(frameon=False, fontsize=11, loc="upper right")
    fig.tight_layout()
    fig.savefig(f"{OUT}/adv_collider_fallacy.png")
    plt.close(fig)


# =====================================================================
# FIG 2 - intervention confusion matrices (heatmap)
# =====================================================================
def fig_confusion_rung2(rs):
    _style()
    cats = ["increases", "decreases", "no_effect"]
    clab = ["increases", "decreases", "no effect"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8),
                             gridspec_kw={"wspace": 0.15})
    for ax, (m, title) in zip(axes, [("llama33_70b", "Llama-3.3 70B (standard)"),
                                     ("gpt_oss_120b", "gpt-oss 120B (reasoning)")]):
        cell = sub(rs, model=m, rung=2)
        M = np.zeros((3, 3))
        for i, t in enumerate(cats):
            sub_t = [r for r in cell if norm_answer(r["ground_truth"]) == t]
            n = len(sub_t)
            for j, p in enumerate(cats):
                M[i, j] = (sum(1 for r in sub_t if norm_answer(r["classification"]) == p) / n
                           if n else 0)
        im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="equal")
        ax.set_xticks(range(3)); ax.set_xticklabels(clab, rotation=20, ha="right")
        ax.set_yticks(range(3)); ax.set_yticklabels(clab)
        ax.set_xlabel("Model's answer");
        if ax is axes[0]:
            ax.set_ylabel("Correct answer (oracle)")
        ax.set_title(title, fontsize=12.5, pad=8)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{100*M[i,j]:.0f}", ha="center", va="center",
                        fontsize=12, fontweight="bold",
                        color="white" if M[i, j] > 0.55 else "#14213D")
    cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cbar.set_label("Row-normalized share")
    fig.savefig(f"{OUT}/adv_confusion_rung2.png", bbox_inches="tight")
    plt.close(fig)


# =====================================================================
# FIG 3 - prior-strength dose-response (line)
# =====================================================================
def fig_prior_dose(rs):
    _style()
    levels = ["low", "medium", "high"]
    fig, ax = plt.subplots(figsize=(8, 5.4))
    for m, col, lbl in [("llama33_70b", C_LLAMA, "Llama-3.3 70B (standard)"),
                        ("gpt_oss_120b", C_GPT, "gpt-oss 120B (reasoning)")]:
        ys, es = [], []
        for ps in levels:
            n = sub(rs, model=m, naming_style="grounded", direction="normal",
                    prior_strength=ps, inversion_type="sign_flip_all")
            i = sub(rs, model=m, naming_style="grounded", direction="inverted",
                    prior_strength=ps, inversion_type="sign_flip_all")
            pn = sum(r["score"] for r in n) / len(n)
            pi = sum(r["score"] for r in i) / len(i)
            ys.append(100 * (pn - pi))
            es.append(100 * np.sqrt(wilson_half(pn, len(n))**2/3.84 + wilson_half(pi, len(i))**2/3.84) * 1.96)
        ax.errorbar(range(3), ys, yerr=es, color=col, lw=2.5, marker="o", ms=11,
                    capsize=5, label=lbl)
        for x, v in zip(range(3), ys):
            ax.text(x, v + 1.5, f"{v:+.0f}", ha="center", fontsize=11, fontweight="bold", color=col)
    ax.axhline(0, color="#333", lw=1)
    ax.set_xticks(range(3)); ax.set_xticklabels(["Weak", "Medium", "Strong"])
    ax.set_xlabel("Real-world prior strength")
    ax.set_ylabel("Penalty for contradicting reality (pp)\n(normal − flipped accuracy)")
    ax.legend(frameon=False, fontsize=11, loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{OUT}/adv_prior_dose_response.png")
    plt.close(fig)


# =====================================================================
# FIG 4 - remediation (line), style-consistent
# =====================================================================
def fig_remediation(rs):
    _style()
    strat = ["baseline", "graph_extraction", "explicit_dsep"]
    slab = ["Baseline", "Graph\nextraction", "Explicit\nd-separation"]
    fig, ax = plt.subplots(figsize=(8, 5.4))
    for m, col, lbl in [("llama33_70b", C_LLAMA, "Llama-3.3 70B (standard)"),
                        ("gpt_oss_120b", C_GPT, "gpt-oss 120B (reasoning)")]:
        ys, es = [], []
        for s in strat:
            cell = sub(rs, model=m, strategy=s, direction="inverted", naming_style="grounded")
            p = sum(r["score"] for r in cell) / len(cell)
            ys.append(100 * p); es.append(100 * wilson_half(p, len(cell)))
        ax.errorbar(range(3), ys, yerr=es, color=col, lw=2.5, marker="o", ms=11,
                    capsize=5, label=lbl)
        ax.text(0 - 0.06, ys[0], f"{ys[0]:.0f}%", ha="right", va="center",
                fontsize=11.5, fontweight="bold", color=col)
        ax.text(2 + 0.06, ys[-1], f"{ys[-1]:.0f}%", ha="left", va="center",
                fontsize=11.5, fontweight="bold", color=col)
    ax.set_xticks(range(3)); ax.set_xticklabels(slab)
    ax.set_xlim(-0.5, 2.7)
    ax.set_ylabel("Flipped-world accuracy, real-world names (%)")
    ax.set_ylim(60, 105)
    ax.legend(frameon=False, fontsize=11, loc="center right")
    fig.tight_layout()
    fig.savefig(f"{OUT}/adv_remediation.png")
    plt.close(fig)


def fig_mechanism_combined(rs):
    """One compact figure: (a,b) intervention confusion per model, (c) prior
    dose-response, (d) remediation. Space-efficient single PNG for the report."""
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    cats = ["increases", "decreases", "no_effect"]; clab = ["inc.", "dec.", "no eff."]
    # (a,b) confusion matrices
    for ax, (m, title, tag) in zip(axes[0],
            [("llama33_70b", "Standard model", "(a)"), ("gpt_oss_120b", "Reasoning model", "(b)")]):
        cell = sub(rs, model=m, rung=2); M = np.zeros((3, 3))
        for i, t in enumerate(cats):
            st = [r for r in cell if norm_answer(r["ground_truth"]) == t]; n = len(st)
            for j, p in enumerate(cats):
                M[i, j] = sum(1 for r in st if norm_answer(r["classification"]) == p) / n if n else 0
        ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="equal")
        ax.set_xticks(range(3)); ax.set_xticklabels(clab, fontsize=10)
        ax.set_yticks(range(3)); ax.set_yticklabels(clab, fontsize=10)
        ax.set_xlabel("model answer", fontsize=11)
        if ax is axes[0, 0]:
            ax.set_ylabel("correct answer", fontsize=11)
        ax.set_title(f"{tag} {title}: intervention errors", fontsize=11.5)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{100*M[i,j]:.0f}", ha="center", va="center",
                        fontsize=11, fontweight="bold",
                        color="white" if M[i, j] > 0.55 else "#14213D")
    # (c) dose-response
    ax = axes[1, 0]
    for m, col, lbl in [("llama33_70b", C_LLAMA, "Standard"), ("gpt_oss_120b", C_GPT, "Reasoning")]:
        ys = []
        for ps in ["low", "medium", "high"]:
            nn = sub(rs, model=m, naming_style="grounded", direction="normal", prior_strength=ps, inversion_type="sign_flip_all")
            ii = sub(rs, model=m, naming_style="grounded", direction="inverted", prior_strength=ps, inversion_type="sign_flip_all")
            ys.append(100 * (sum(r["score"] for r in nn)/len(nn) - sum(r["score"] for r in ii)/len(ii)))
        ax.plot(range(3), ys, color=col, lw=2.3, marker="o", ms=9, label=lbl)
        for x, v in zip(range(3), ys):
            ax.text(x, v + 1.3, f"{v:+.0f}", ha="center", fontsize=9.5, fontweight="bold", color=col)
    ax.axhline(0, color="#333", lw=1); ax.set_xticks(range(3))
    ax.set_xticklabels(["weak", "medium", "strong"]); ax.set_xlabel("prior strength", fontsize=11)
    ax.set_ylabel("penalty for\ncontradicting reality (pp)", fontsize=10.5)
    ax.set_title("(c) Penalty grows with prior strength", fontsize=11.5)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    # (d) remediation
    ax = axes[1, 1]
    strat = ["baseline", "graph_extraction", "explicit_dsep"]
    for m, col, lbl in [("llama33_70b", C_LLAMA, "Standard"), ("gpt_oss_120b", C_GPT, "Reasoning")]:
        ys = []
        for s in strat:
            c = sub(rs, model=m, strategy=s, direction="inverted", naming_style="grounded")
            ys.append(100 * sum(r["score"] for r in c) / len(c))
        ax.plot(range(3), ys, color=col, lw=2.3, marker="o", ms=9, label=lbl)
    ax.set_xticks(range(3)); ax.set_xticklabels(["baseline", "graph\nextract", "explicit\nd-sep"], fontsize=9.5)
    ax.set_ylabel("flipped-world\naccuracy (%)", fontsize=10.5); ax.set_ylim(60, 105)
    ax.set_title("(d) Prompting barely helps", fontsize=11.5)
    ax.legend(frameon=False, fontsize=9.5, loc="center right")
    fig.tight_layout()
    fig.savefig(f"{OUT}/adv_mechanism_combined.png")
    plt.close(fig)


def main():
    rs = load()
    Path(OUT).mkdir(parents=True, exist_ok=True)
    fig_collider_fallacy(rs)
    fig_confusion_rung2(rs)
    fig_prior_dose(rs)
    fig_remediation(rs)
    fig_mechanism_combined(rs)
    print("wrote 5 advanced figures to", OUT)


if __name__ == "__main__":
    main()
