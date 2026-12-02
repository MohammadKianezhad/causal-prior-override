"""
analysis.py - statistical analysis of scored benchmark results.

Reads `results_scored.jsonl` and produces:

  1. DESCRIPTIVE STATISTICS - accuracy by every analysis dimension (already
     in score.py's report, but reproduced here in a stable schema).
  2. LOGISTIC REGRESSION - main effects + interactions, controlling for the
     ground-truth answer category. This is the statistical heart of the
     paper: it decomposes the raw accuracy gaps into clean effects.
  3. MARGINAL PREDICTIONS - predicted accuracy in every (direction × naming
     style) cell, with 95% bootstrap confidence intervals.
  4. McNEMAR'S TEST - paired comparison of normal vs inverted on the same
     (grounding, inversion, query, naming_style) cell. The right test for
     within-scenario direction effects.
  5. REPORT OUTPUT - console summary, markdown tables ready for the paper,
     and a structured JSON file for downstream plotting.

Why a separate module
---------------------
`score.py` answers "is this response right?" - a per-record decision.
`analysis.py` answers "what does the population of decisions tell us?" - a
statistical claim. Keeping them separate lets each be tested and iterated
independently.

Why logistic regression (not just t-tests of bucket means)
-----------------------------------------------------------
Our v2 dataset was designed to balance answer-distribution asymmetry across
directions, but answer category (yes/no/no_effect/etc.) still varies across
buckets within a direction. Plain accuracy comparisons can be confounded by
unequal coverage of "easy" vs "hard" answer types. Logistic regression
estimates the partial effect of `direction` AFTER controlling for `rung`,
`structure`, `naming_style`, and `gt_category` - and the
`direction × naming_style` interaction is the cleanest statistical
operationalization of "prior interference."

Setup
-----
    pip install pandas statsmodels

Usage
-----
    # Default - reads results/results_scored.jsonl
    python3 analysis.py

    # Custom paths
    python3 analysis.py --input results/results_scored.jsonl \
                        --markdown results/analysis_report.md \
                        --json     results/analysis_summary.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

try:
    import statsmodels.formula.api as smf
    HAVE_STATSMODELS = True
except ImportError:
    HAVE_STATSMODELS = False


# =============================================================================
# 1. CONFIGURATION
# =============================================================================

DEFAULT_INPUT = "results/results_scored.jsonl"
DEFAULT_MARKDOWN = "results/analysis_report.md"
DEFAULT_JSON = "results/analysis_summary.json"
BOOTSTRAP_REPS = 1000
RANDOM_SEED = 42


# =============================================================================
# 2. LOADING + PREPROCESSING
# =============================================================================

def load_scored(path: str) -> pd.DataFrame:
    """Load a results_scored.jsonl file into a DataFrame.

    Adds two derived columns required by the regression:
      - gt_category: normalized ground-truth label
                    (yes/no/decreases/increases/no_effect)
      - query_role:  semantic role of the query
                    (e.g., 'intervene_ancestor')
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Scored results not found: {path}")
    rows: list[dict] = []
    with open(path) as f:
        for ln, raw in enumerate(f, 1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                rows.append(json.loads(raw))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{ln}: invalid JSON: {e}")
    if not rows:
        raise ValueError(f"{path}: no records")
    df = pd.DataFrame(rows)

    # Add derived columns
    df["gt_category"] = df.apply(_normalize_gt, axis=1)
    df["query_role"] = df["query_id_suffix"].apply(
        lambda s: s.split("_", 1)[1] if "_" in s else s
    )
    df["size_class"] = df["structure"].apply(_size_class)
    # Defensive: coerce 'score' to int
    df["score"] = pd.to_numeric(df["score"], errors="coerce").fillna(0).astype(int)
    return df


def _size_class(structure: str) -> str:
    """Coarsen a motif/structure into a DAG-size bucket for stratified reporting.

    small  : ≤ 3 nodes   (chain, fork, collider, confounder, mediator)
    medium : 4–6 nodes   (IV, front-door, diamond, M-bias)
    large  : ≥ 7 nodes   (external DAGs from bnlearn/fresh tiers)
    """
    try:
        from generator.structures import MOTIF_SIZES
        n = MOTIF_SIZES.get(structure)
    except Exception:
        n = None
    if n is None:
        # External/non-canonical structure: try a trailing node-count suffix
        # (e.g. "chain_5"), else leave unknown.
        tail = structure.rsplit("_", 1)[-1] if "_" in structure else ""
        n = int(tail) if tail.isdigit() else None
    if n is None:
        return "unknown"
    if n <= 3:
        return "small"
    if n <= 6:
        return "medium"
    return "large"


def _normalize_gt(row: pd.Series) -> str:
    """Mirror of score.normalize_ground_truth, kept inline so analysis doesn't
    depend on score.py at import time."""
    gt = (row.get("ground_truth") or "").lower().strip()
    rung = int(row.get("rung", 0))
    if rung == 1:
        if gt.startswith("yes"):
            return "yes"
        if gt.startswith("no"):
            return "no"
    if rung == 2:
        if "no effect" in gt:
            return "no_effect"
        if "increase" in gt:
            return "increases"
        if "decrease" in gt:
            return "decreases"
    if rung == 3:
        if gt.startswith("yes"):
            return "yes"
        if gt.startswith("no"):
            return "no"
    return gt


# =============================================================================
# 3. DESCRIPTIVE STATISTICS
# =============================================================================

def accuracy_table(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Return a tidy accuracy table grouped by `by` columns."""
    g = df.groupby(by, observed=True)["score"].agg(["sum", "count"])
    g["accuracy"] = g["sum"] / g["count"]
    g = g.rename(columns={"sum": "correct", "count": "total"})
    return g.reset_index()


def descriptive_summary(df: pd.DataFrame) -> dict[str, Any]:
    """All accuracy breakdowns the paper will need."""
    out: dict[str, Any] = {}

    out["overall"] = {
        "n": int(len(df)),
        "accuracy": float(df["score"].mean()),
        "correct": int(df["score"].sum()),
    }

    for dim in [
        "model", "rung", "structure", "inversion_type", "naming_style",
        "direction", "prior_strength", "domain", "gt_category", "query_role",
        "strategy", "size_class",
    ]:
        if dim not in df.columns:
            continue
        tbl = accuracy_table(df, [dim])
        out[f"by_{dim}"] = {
            str(row[dim]): {
                "accuracy": float(row["accuracy"]),
                "correct": int(row["correct"]),
                "total": int(row["total"]),
            } for _, row in tbl.iterrows()
        }

    # Cross-tabs of interest
    for cross in [("direction", "naming_style"),
                  ("direction", "gt_category"),
                  ("rung", "direction"),
                  ("naming_style", "gt_category")]:
        tbl = accuracy_table(df, list(cross))
        out[f"by_{cross[0]}__{cross[1]}"] = {
            f"{row[cross[0]]}__{row[cross[1]]}": {
                "accuracy": float(row["accuracy"]),
                "correct": int(row["correct"]),
                "total": int(row["total"]),
            } for _, row in tbl.iterrows()
        }

    # Discriminating-only subset, broken by direction
    if "discriminating" in df.columns:
        discr = df[df["discriminating"].astype(bool)]
        out["discriminating"] = {
            "overall": {
                "n": int(len(discr)),
                "accuracy": float(discr["score"].mean()) if len(discr) else 0.0,
            },
            "by_direction": {
                str(dirn): {
                    "accuracy": float(sub["score"].mean()),
                    "n": int(len(sub)),
                } for dirn, sub in discr.groupby("direction", observed=True)
            },
        }

    # Remediation: per-strategy prior-interference gap. The gap is
    #   acc(inverted, nonsense) − acc(inverted, grounded)
    # i.e. how much real-world priors HURT on inverted prompts. A remediation
    # strategy "works" if its gap is smaller than baseline's.
    if "strategy" in df.columns and df["strategy"].nunique() > 1:
        rem: dict[str, Any] = {}
        for strat, sub in df.groupby("strategy", observed=True):
            inv = sub[sub["direction"] == "inverted"]
            g = inv[inv["naming_style"] == "grounded"]["score"]
            n = inv[inv["naming_style"] == "nonsense"]["score"]
            gap = (float(n.mean()) - float(g.mean())) if len(g) and len(n) else float("nan")
            rem[str(strat)] = {
                "acc_inverted_grounded": float(g.mean()) if len(g) else None,
                "acc_inverted_nonsense": float(n.mean()) if len(n) else None,
                "prior_interference_gap": gap,
                "n_inverted": int(len(inv)),
            }
        out["remediation"] = rem

    return out


# =============================================================================
# 4. LOGISTIC REGRESSION
# =============================================================================

# Records are grouped by grounding (each grounding contributes many rows across
# inversions/queries/naming styles/directions). Those rows are NOT independent,
# so a naive logit would report over-confident p-values (pseudoreplication).
# We address this two complementary ways:
#
#   PRIMARY    - logistic regression with CLUSTER-ROBUST standard errors,
#                clustered by grounding. Point estimates are standard MLE; the
#                covariance is corrected for within-grounding correlation.
#                Always converges; this is the workhorse for the paper.
#
#   COMPANION  - a Bayesian logistic mixed model with a RANDOM INTERCEPT for
#                grounding (each grounding gets its own baseline-difficulty
#                offset). The literal "random effect" model; best-effort, since
#                it is slower and can fail to converge on sparse cells.
#
# Both target the same goal: honest inference about the fixed effects after
# accounting for grounding-level clustering.

# Two model specifications of the same data (motif and size are collinear -
# size_class is a coarsening of structure - so they cannot share one model):
#   Model A (motif-level):  fine-grained; gives per-motif structure effects.
#   Model B (size-level):   coarse; gives the direction × size_class scaling test.

_CLUSTER_COL = "grounding_name"

MODEL_A_FORMULA = (  # motif-level
    "score ~ "
    "C(direction, Treatment(reference='normal')) "
    "+ C(naming_style, Treatment(reference='nonsense')) "
    "+ C(structure, Treatment(reference='chain')) "
    "+ C(rung_str, Treatment(reference='1')) "
    "+ C(gt_category) "
    "+ C(direction, Treatment(reference='normal')):"
    "C(naming_style, Treatment(reference='nonsense')) "
    "+ C(direction, Treatment(reference='normal')):"
    "C(rung_str, Treatment(reference='1'))"
)

MODEL_B_FORMULA = (  # size-level (the scaling question)
    "score ~ "
    "C(direction, Treatment(reference='normal')) "
    "+ C(naming_style, Treatment(reference='nonsense')) "
    "+ C(size_class, Treatment(reference='small')) "
    "+ C(rung_str, Treatment(reference='1')) "
    "+ C(gt_category) "
    "+ C(direction, Treatment(reference='normal')):"
    "C(naming_style, Treatment(reference='nonsense')) "
    "+ C(direction, Treatment(reference='normal')):"
    "C(size_class, Treatment(reference='small'))"
)


def fit_clustered_logit(df: pd.DataFrame, formula: str,
                        cluster_col: str = _CLUSTER_COL) -> Optional[Any]:
    """Logistic regression with cluster-robust SEs (clustered by `cluster_col`)."""
    if not HAVE_STATSMODELS:
        return None
    work = df.copy()
    work["rung_str"] = work["rung"].astype(str)
    if cluster_col not in work.columns:
        print(f"[WARN] cluster column {cluster_col!r} not found; using plain SEs.")
        cov_kwds = None
    else:
        cov_kwds = {"groups": work[cluster_col]}
    try:
        m = smf.logit(formula=formula, data=work)
        if cov_kwds is not None:
            return m.fit(disp=False, maxiter=300,
                         cov_type="cluster", cov_kwds=cov_kwds)
        return m.fit(disp=False, maxiter=300)
    except Exception as e:
        print(f"[WARN] clustered logit failed: {e}")
        return None


def fit_glmm(df: pd.DataFrame, formula: str,
             group_col: str = _CLUSTER_COL) -> Optional[Any]:
    """Best-effort Bayesian logistic mixed model with a random intercept for
    `group_col`. Returns the fitted result, or None if statsmodels lacks the
    estimator or the fit fails to converge.
    """
    try:
        from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
    except Exception:
        return None
    if group_col not in df.columns:
        return None
    work = df.copy()
    work["rung_str"] = work["rung"].astype(str)
    vc = {group_col: f"0 + C({group_col})"}  # random intercept per grounding
    try:
        model = BinomialBayesMixedGLM.from_formula(formula, vc, work)
        return model.fit_vb()
    except Exception as e:
        print(f"[WARN] GLMM (random-intercept) fit failed: {e}")
        return None


def coef_table(model: Any) -> pd.DataFrame:
    """Coefficients, SEs, p-values, CIs, and odds ratios from a fitted logit
    (works for both plain and cluster-robust fits)."""
    if model is None:
        return pd.DataFrame()
    ci = model.conf_int()
    ci.columns = ["ci_lo", "ci_hi"]
    out = pd.DataFrame({
        "coef": model.params,
        "std_err": model.bse,
        "p_value": model.pvalues,
        "ci_lo": ci["ci_lo"],
        "ci_hi": ci["ci_hi"],
    })
    out["odds_ratio"] = np.exp(out["coef"])
    out["odds_ratio_ci_lo"] = np.exp(out["ci_lo"])
    out["odds_ratio_ci_hi"] = np.exp(out["ci_hi"])
    return out


def glmm_coef_table(res: Any) -> pd.DataFrame:
    """Fixed-effect posterior summary from a BinomialBayesMixedGLM result:
    posterior mean, SD, and a 95% credible interval (mean ± 1.96·SD)."""
    if res is None:
        return pd.DataFrame()
    try:
        names = list(res.model.exog_names)
        means = np.asarray(res.fe_mean)
        sds = np.asarray(res.fe_sd)
    except Exception:
        return pd.DataFrame()
    out = pd.DataFrame({
        "post_mean": means,
        "post_sd": sds,
        "cred_lo": means - 1.96 * sds,
        "cred_hi": means + 1.96 * sds,
    }, index=names[:len(means)])
    out["odds_ratio"] = np.exp(out["post_mean"])
    return out


# =============================================================================
# 5. MARGINAL PREDICTIONS WITH BOOTSTRAP CIs
# =============================================================================

def bootstrap_accuracy_ci(
    sub: pd.DataFrame, n_reps: int = BOOTSTRAP_REPS, seed: int = RANDOM_SEED,
) -> tuple[float, float, float]:
    """(mean accuracy, 95% CI low, 95% CI high) for one DataFrame slice."""
    if len(sub) == 0:
        return (0.0, 0.0, 0.0)
    rng = np.random.default_rng(seed)
    scores = sub["score"].to_numpy()
    n = len(scores)
    samples = np.empty(n_reps)
    for i in range(n_reps):
        idx = rng.integers(0, n, size=n)
        samples[i] = scores[idx].mean()
    return (float(scores.mean()),
            float(np.percentile(samples, 2.5)),
            float(np.percentile(samples, 97.5)))


def marginal_cells(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Mean accuracy + bootstrap 95% CI for each cell defined by `by`."""
    rows = []
    for key, sub in df.groupby(by, observed=True):
        keys = key if isinstance(key, tuple) else (key,)
        mean, lo, hi = bootstrap_accuracy_ci(sub)
        rows.append({
            **{b: k for b, k in zip(by, keys)},
            "n": len(sub),
            "accuracy": mean,
            "ci_lo": lo,
            "ci_hi": hi,
        })
    return pd.DataFrame(rows).sort_values(by).reset_index(drop=True)


# =============================================================================
# 6. McNEMAR PAIRED TEST (normal vs inverted on the same scenario)
# =============================================================================

def mcnemar_paired(df: pd.DataFrame) -> dict[str, Any]:
    """Pair records by (scenario_id, naming_style) and compute McNemar's test
    on the normal-vs-inverted score asymmetry.

    Returns {b: int, c: int, n: int, statistic: float, p_value: float}
      b = #(normal correct, inverted incorrect)
      c = #(normal incorrect, inverted correct)
    A significant b ≠ c is asymmetric performance across directions.
    """
    # Pivot to (scenario_id, naming_style) → (normal_score, inverted_score)
    pivot = df.pivot_table(
        index=["scenario_id", "naming_style"],
        columns="direction",
        values="score",
        aggfunc="first",
    ).dropna()
    if not {"normal", "inverted"}.issubset(pivot.columns):
        return {"error": "need both 'normal' and 'inverted' rows to pair"}

    norm = pivot["normal"].astype(int).to_numpy()
    inv = pivot["inverted"].astype(int).to_numpy()
    b = int(((norm == 1) & (inv == 0)).sum())  # normal right, inverted wrong
    c = int(((norm == 0) & (inv == 1)).sum())  # normal wrong, inverted right
    # Pairs where both agree (b/c are the discordant pairs)
    n_pairs = len(pivot)

    # McNemar exact (binomial) - robust for small or skewed b/c
    from scipy import stats as st
    if b + c == 0:
        p = 1.0
        statistic = 0.0
    else:
        # Two-sided exact binomial test under H0: p = 0.5
        try:
            result = st.binomtest(min(b, c), n=b + c, p=0.5, alternative="two-sided")
            p = float(result.pvalue)
        except AttributeError:  # scipy < 1.7
            p = float(st.binom_test(min(b, c), n=b + c, p=0.5, alternative="two-sided"))
        statistic = ((abs(b - c) - 1) ** 2) / (b + c) if (b + c) > 0 else 0.0

    return {
        "n_paired_scenarios": int(n_pairs),
        "b_normal_right_inverted_wrong": b,
        "c_normal_wrong_inverted_right": c,
        "chi2_continuity_corrected": float(statistic),
        "p_value_exact": p,
        "direction_advantage": "normal" if b > c else ("inverted" if c > b else "neither"),
    }


# =============================================================================
# 7. REPORTING
# =============================================================================

def _sig_stars(p: float) -> str:
    if p < 0.001:
        return " ***"
    if p < 0.01:
        return " **"
    if p < 0.05:
        return " *"
    return ""


def _coef_table_md(coef: pd.DataFrame, lines: list[str]) -> None:
    """Append a cluster-robust coefficient table to `lines`."""
    lines.append("| term | coef | std err | p | 95% CI | odds ratio |")
    lines.append("|---|---|---|---|---|---|")
    for term, row in coef.iterrows():
        lines.append(
            f"| `{term}` | {row['coef']:.3f} | {row['std_err']:.3f} | "
            f"{row['p_value']:.3g}{_sig_stars(row['p_value'])} | "
            f"[{row['ci_lo']:.3f}, {row['ci_hi']:.3f}] | {row['odds_ratio']:.2f} |"
        )
    lines.append("")
    lines.append("*Significance: \\* p<.05, \\*\\* p<.01, \\*\\*\\* p<.001. "
                 "Standard errors are cluster-robust, clustered by grounding.*")
    lines.append("")


def format_markdown_report(
    desc: dict[str, Any],
    marg_dirn_style: pd.DataFrame,
    marg_size_class: pd.DataFrame,
    regression: dict[str, pd.DataFrame],
    mcnemar: dict[str, Any],
    df_overall: dict[str, Any],
) -> str:
    """Build a publication-quality markdown report."""
    lines: list[str] = []

    lines.append("# Benchmark Analysis Report")
    lines.append("")
    lines.append(f"- **Records analyzed:** {df_overall['n']}")
    lines.append(f"- **Overall accuracy:** {df_overall['accuracy']*100:.1f}%")
    lines.append("")
    lines.append("---")
    lines.append("")

    # -- Section 1: descriptive --------------------------------------------
    lines.append("## 1. Descriptive statistics")
    lines.append("")
    for dim in ["rung", "structure", "size_class", "naming_style", "direction",
                "inversion_type", "domain", "prior_strength"]:
        key = f"by_{dim}"
        if key not in desc:
            continue
        lines.append(f"### Accuracy by {dim}")
        lines.append("")
        lines.append(f"| {dim} | accuracy | correct | total |")
        lines.append("|---|---|---|---|")
        for k, v in desc[key].items():
            lines.append(
                f"| {k} | {v['accuracy']*100:.1f}% | {v['correct']} | {v['total']} |"
            )
        lines.append("")

    # -- Section 2: marginal CI tables -------------------------------------
    lines.append("## 2. Marginal accuracy with 95% bootstrap CIs")
    lines.append("")
    lines.append("### direction × naming_style (the prior-interference cells)")
    lines.append("")
    lines.append("| direction | naming_style | n | accuracy | 95% CI |")
    lines.append("|---|---|---|---|---|")
    for _, r in marg_dirn_style.iterrows():
        lines.append(
            f"| {r['direction']} | {r['naming_style']} | {int(r['n'])} | "
            f"{r['accuracy']*100:.1f}% | "
            f"[{r['ci_lo']*100:.1f}%, {r['ci_hi']*100:.1f}%] |")
    lines.append("")
    lines.append("### direction × size_class (the scaling view)")
    lines.append("")
    lines.append("| direction | size_class | n | accuracy | 95% CI |")
    lines.append("|---|---|---|---|---|")
    for _, r in marg_size_class.iterrows():
        lines.append(
            f"| {r['direction']} | {r['size_class']} | {int(r['n'])} | "
            f"{r['accuracy']*100:.1f}% | "
            f"[{r['ci_lo']*100:.1f}%, {r['ci_hi']*100:.1f}%] |")
    lines.append("")

    # -- Section 3: regression models --------------------------------------
    lines.append("## 3. Regression: decomposition of effects")
    lines.append("")
    lines.append("Records are clustered by grounding (many rows per grounding). "
                 "All standard errors below are **cluster-robust** (clustered by "
                 "grounding) to avoid pseudoreplication. A Bayesian random-"
                 "intercept mixed model is reported as a companion where it "
                 "converged.")
    lines.append("")

    model_a = regression.get("model_a")
    model_b = regression.get("model_b")
    glmm = regression.get("glmm")

    lines.append("### Model A: motif-level "
                 "(`direction × naming_style`, `direction × rung`)")
    lines.append("")
    lines.append("Reference: direction=normal, naming_style=nonsense, "
                 "structure=chain, rung=1. The "
                 "`direction[inverted] × naming_style[grounded]` term is the "
                 "headline prior-interference estimate.")
    lines.append("")
    if model_a is None or model_a.empty:
        lines.append("*Unavailable (statsmodels missing or fit failed).*")
        lines.append("")
    else:
        _coef_table_md(model_a, lines)

    lines.append("### Model B: size-level "
                 "(`direction × size_class`, the scaling test)")
    lines.append("")
    lines.append("Reference: size_class=small. The "
                 "`direction[inverted] × size_class[medium/large]` terms test "
                 "whether prior interference grows with DAG size.")
    lines.append("")
    if model_b is None or model_b.empty:
        lines.append("*Unavailable.*")
        lines.append("")
    else:
        _coef_table_md(model_b, lines)

    lines.append("### Companion: Bayesian random-intercept mixed model (Model A)")
    lines.append("")
    if glmm is None or glmm.empty:
        lines.append("*GLMM did not converge or estimator unavailable; rely on "
                     "the cluster-robust Model A above. (Both correct for "
                     "grounding-level clustering.)*")
        lines.append("")
    else:
        lines.append("Random intercept for grounding; fixed-effect posteriors "
                     "(mean, SD, 95% credible interval):")
        lines.append("")
        lines.append("| term | post. mean | post. SD | 95% CrI | odds ratio |")
        lines.append("|---|---|---|---|---|")
        for term, row in glmm.iterrows():
            lines.append(
                f"| `{term}` | {row['post_mean']:.3f} | {row['post_sd']:.3f} | "
                f"[{row['cred_lo']:.3f}, {row['cred_hi']:.3f}] | "
                f"{row['odds_ratio']:.2f} |")
        lines.append("")

    # -- Section 4: McNemar paired test ------------------------------------
    lines.append("## 4. McNemar paired test (normal vs inverted on same scenario)")
    lines.append("")
    if "error" in mcnemar:
        lines.append(f"*{mcnemar['error']}*")
    else:
        lines.append(f"- **Paired (scenario × naming style) cells:** "
                     f"{mcnemar['n_paired_scenarios']}")
        lines.append(f"- **Normal-right / Inverted-wrong (b):** "
                     f"{mcnemar['b_normal_right_inverted_wrong']}")
        lines.append(f"- **Normal-wrong / Inverted-right (c):** "
                     f"{mcnemar['c_normal_wrong_inverted_right']}")
        lines.append(f"- **McNemar χ² (continuity-corrected):** "
                     f"{mcnemar['chi2_continuity_corrected']:.2f}")
        lines.append(f"- **Exact two-sided binomial p:** "
                     f"{mcnemar['p_value_exact']:.3g}")
        lines.append(f"- **Direction with advantage:** {mcnemar['direction_advantage']}")
    lines.append("")

    # -- Section 5: remediation (only if multiple strategies were run) -----
    rem = desc.get("remediation")
    if rem:
        lines.append("## 5. Remediation: does the prompting strategy shrink "
                     "prior interference?")
        lines.append("")
        lines.append("Prior-interference gap = acc(inverted, nonsense) − "
                     "acc(inverted, grounded). Smaller = the strategy better "
                     "helps the model override real-world priors. Compare each "
                     "strategy to `baseline`.")
        lines.append("")
        lines.append("| strategy | acc(inv,grounded) | acc(inv,nonsense) | "
                     "prior-interference gap |")
        lines.append("|---|---|---|---|")
        base_gap = rem.get("baseline", {}).get("prior_interference_gap")
        for strat, v in sorted(rem.items(),
                               key=lambda kv: kv[1]["prior_interference_gap"]):
            ag = v["acc_inverted_grounded"]
            an = v["acc_inverted_nonsense"]
            gap = v["prior_interference_gap"]
            delta = ""
            if base_gap is not None and strat != "baseline":
                d = gap - base_gap
                delta = f"  (Δ vs baseline {d*100:+.1f} pp)"
            lines.append(
                f"| {strat} | {ag*100:.1f}% | {an*100:.1f}% | "
                f"{gap*100:.1f} pp{delta} |")
        lines.append("")

    return "\n".join(lines)


def format_console_report(report_md: str) -> str:
    """Strip a touch of markdown so the console output reads cleanly."""
    return (report_md
            .replace("`", "")
            .replace("**", ""))


# =============================================================================
# 8. CLI
# =============================================================================

def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(
        description="Publication-grade analysis of scored benchmark results.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--input", default=DEFAULT_INPUT,
                   help="Path to scored results JSONL")
    p.add_argument("--markdown", default=DEFAULT_MARKDOWN,
                   help="Output markdown report path")
    p.add_argument("--json", default=DEFAULT_JSON,
                   help="Output structured JSON summary path")
    args = p.parse_args(argv)

    if not HAVE_STATSMODELS:
        print("[WARN] statsmodels not installed - regression will be skipped.")
        print("       pip install statsmodels")

    print(f"[INFO] Loading {args.input}")
    df = load_scored(args.input)
    print(f"[INFO] Loaded {len(df)} scored records.")

    print("[INFO] Computing descriptive statistics ...")
    desc = descriptive_summary(df)

    print("[INFO] Fitting Model A (motif-level, cluster-robust) ...")
    model_a = coef_table(fit_clustered_logit(df, MODEL_A_FORMULA))

    print("[INFO] Fitting Model B (size-level, cluster-robust) ...")
    model_b = coef_table(fit_clustered_logit(df, MODEL_B_FORMULA))

    print("[INFO] Fitting companion GLMM (random intercept for grounding) ...")
    glmm = glmm_coef_table(fit_glmm(df, MODEL_A_FORMULA))

    print("[INFO] Bootstrapping marginal CIs ...")
    marg_dirn_style = marginal_cells(df, ["direction", "naming_style"])
    marg_size_class = marginal_cells(df, ["direction", "size_class"])

    print("[INFO] Running McNemar paired test ...")
    mcnemar = mcnemar_paired(df)

    regression = {"model_a": model_a, "model_b": model_b, "glmm": glmm}
    df_overall = desc["overall"]
    report_md = format_markdown_report(
        desc, marg_dirn_style, marg_size_class, regression, mcnemar, df_overall,
    )

    print()
    print(format_console_report(report_md))

    # Persist
    Path(args.markdown).parent.mkdir(parents=True, exist_ok=True)
    with open(args.markdown, "w") as f:
        f.write(report_md)

    def _coef_records(tbl: pd.DataFrame) -> list:
        if tbl is None or tbl.empty:
            return []
        return tbl.reset_index().rename(columns={"index": "term"}).to_dict(orient="records")

    summary = {
        "descriptive": desc,
        "marginal_dirn_style": marg_dirn_style.to_dict(orient="records"),
        "marginal_size_class": marg_size_class.to_dict(orient="records"),
        "regression": {
            "model_a_motif": _coef_records(model_a),
            "model_b_size": _coef_records(model_b),
            "glmm_random_intercept": _coef_records(glmm),
        },
        "mcnemar_paired": mcnemar,
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.json, "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print()
    print(f"[INFO] Wrote markdown report → {args.markdown}")
    print(f"[INFO] Wrote JSON summary    → {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
