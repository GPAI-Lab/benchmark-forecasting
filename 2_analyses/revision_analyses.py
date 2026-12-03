# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Revision analyses
#
# Robustness analyses beyond the ablations of `2_analyses/forecasts.py`: saturation dates per benchmark and
# their shifts across the eight model variants, long-horizon retrodiction, prior sensitivity on the
# asymptote, cross-benchmark residual dependence, posterior figures, and an audit of the lower
# bounds. Runs in stages (`cheap`, `figures`, `retro`, `retro8`, `cqr`, `priors`) passed as
# arguments; results go to `3_outputs/<cutoff>/sensitivity/` and LaTeX tables to `sensitivity/tables/` (or `$TABLES_DIR`).
#
# Percent script: run it as `python 2_analyses/revision_analyses.py` or open it as a notebook (Jupyter reads the `# %%`
# cells through jupytext, VS Code natively). Input: `0_input/`, synced from benchmark-data-pipeline
# with `python -m benchmark_forecasting sync`.

# %%
# Single-threaded BLAS before numpy is imported: with Apple Accelerate, four chain processes each
# spawning a full thread pool oversubscribe the cores and slow NUTS down ~50x.
import os

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json  # noqa: E402
import sys  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
if ROOT.name == "2_analyses":            # opened as a notebook from this folder
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "1_model"))
os.chdir(ROOT)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import arviz as az  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import energy_distance  # noqa: E402

import benchmark_forecasting as bf  # noqa: E402
from benchmark_forecasting.config import (  # noqa: E402
    ALL_MODEL_CONFIGS,
    DATA_CUTOFF,
    MAIN_MODEL,
    MIN_TRAIN_POINTS,
    SAMPLING_CONFIG,
    checked_data_cutoff,
    cutoff_dir,
    cutoff_tag,
    holdout_sampling_for,
    sampling_for,
    variant_slug,
)

plotting = bf.plotting

STAGES = set(sys.argv[1:]) or {"cheap"}

# config.DATA_CUTOFF, shared with forecasts.py, checked against the synced pipeline run
DATA_CUTOFF_DATE = pd.to_datetime(checked_data_cutoff(DATA_CUTOFF))
CUTOFF_TAG = cutoff_tag(DATA_CUTOFF_DATE)

SATURATION_FRACTION = 0.95
SATURATION_TARGET_DATE = pd.Timestamp("2030-01-01")
END_DATE = pd.to_datetime("2030-03-01")

# Model grid, main model and sampling settings: config.py, shared with forecasts.py.

# One folder per cutoff, as in forecasts.py: 3_outputs/cutoffYYYYMMDD/.
CUTOFF_DIR = cutoff_dir(CUTOFF_TAG)
FITS_DIR = CUTOFF_DIR / "fits"
RESULTS_DIR = f"{CUTOFF_DIR}/sensitivity"
CALIB_DIR = f"{CUTOFF_DIR}/calibration"
HIGH_LEVEL_DIR = f"{CUTOFF_DIR}/high_level"
# Manuscript sources live outside this repository; set TABLES_DIR to the
# manuscript's table directory to regenerate the LaTeX tables in place.
TABLES_DIR = os.environ.get("TABLES_DIR", f"{RESULTS_DIR}/tables")
for _dir in (TABLES_DIR, RESULTS_DIR, CALIB_DIR, HIGH_LEVEL_DIR, str(FITS_DIR)):
    os.makedirs(_dir, exist_ok=True)

paper_style = plotting.PlotStyle(language="en", document_type="paper")


def tex_escape(s: str) -> str:
    return str(s).replace("&", r"\&").replace("_", r"\_").replace("%", r"\%").replace("#", r"\#")


# Benchmark names as typeset in the tables, where the pipeline's ASCII name loses a diacritic.
TEX_BENCHMARK_NAMES = {"FrontierMath Erdos": r"FrontierMath Erd\H{o}s"}


def fmt_date(ts) -> str:
    ts = pd.Timestamp(ts)
    if ts.year >= 2100:
        return ">2100"
    return ts.strftime("%Y-%m")


def write_table(path: str, lines: list[str]) -> None:
    """Write a LaTeX table, moving its caption and label above the tabular.

    The tables are assembled with the caption after the rows; NeurIPS style puts table
    captions above the table, so the caption block is moved just before the tabular.
    """
    start = next(i for i, x in enumerate(lines) if x.startswith(r"\caption{"))
    end = next(i for i, x in enumerate(lines) if x.startswith(r"\label{"))
    block, rest = lines[start:end + 1], lines[:start] + lines[end + 1:]
    at = next(i for i, x in enumerate(rest) if x.startswith(r"\begin{tabular}"))
    with open(path, "w") as f:
        f.write("\n".join(rest[:at] + block + rest[at:]) + "\n")


# %%
raw_all = bf.load_dataset()
raw = raw_all[raw_all["release_date"] <= DATA_CUTOFF_DATE].copy()  # inclusive, as in 2_analyses/forecasts.py
data = bf.prepare_dataset(raw, top_n=ALL_MODEL_CONFIGS[MAIN_MODEL].top_n)
print(f"{data['benchmark'].nunique()} benchmarks, {len(data)} frontier observations "
      f"(cutoff {DATA_CUTOFF_DATE.date()})")

results: dict[str, object] = {}

# %% [markdown]
# ## Saturation dates and shifts across model variants
#
# `bf.saturation_dates` inverts the fitted sigmoid analytically, so the
# saturation date is available per posterior draw and per benchmark.  The quantity of
# interest is how much the skew-normal likelihood moves those dates.

# %%
if "cheap" in STAGES:
    sat_by_variant: dict[str, pd.DataFrame] = {}
    for name, cfg in ALL_MODEL_CONFIGS.items():
        idata, _model = bf.fit(data, cfg, sampling_for(cfg), cache_tag=CUTOFF_TAG, fits_dir=FITS_DIR)
        sat_by_variant[name] = bf.saturation_dates(
            idata,
            prepared_frontier=data,
            saturation_fraction=SATURATION_FRACTION,
            target_date=SATURATION_TARGET_DATE,
            ci_level=0.80,
        ).set_index("benchmark")
        med = sat_by_variant[name]["sat_median"]
        print(f"{name:30s} median saturation date across benchmarks: {fmt_date(med.median())}")

    # --- shifts relative to the main model, in months ---
    ref = sat_by_variant[MAIN_MODEL]["sat_median_days"]
    shift_rows = []
    for name, df in sat_by_variant.items():
        shift_months = (df["sat_median_days"] - ref) / 30.44
        shift_rows.append({
            "variant": name,
            "median_sat_date": sat_by_variant[name]["sat_median"].median(),
            "mean_shift_months": float(shift_months.mean()),
            "median_shift_months": float(shift_months.median()),
            "q10_shift_months": float(shift_months.quantile(0.10)),
            "q90_shift_months": float(shift_months.quantile(0.90)),
        })
    shifts = pd.DataFrame(shift_rows).set_index("variant")
    print("\n=== Saturation-date shift vs main model (months; + = later) ===")
    print(shifts.to_string())

    # --- marginal contrasts: each modeling choice averaged over the other two ---
    def _mean_shift(from_variants: list[str], to_variants: list[str]) -> dict[str, float]:
        diffs = []
        for a, b in zip(from_variants, to_variants, strict=True):
            diffs.append((sat_by_variant[b]["sat_median_days"] - sat_by_variant[a]["sat_median_days"]) / 30.44)
        d = pd.concat(diffs)
        return {"mean": float(d.mean()), "median": float(d.median()),
                "q10": float(d.quantile(0.10)), "q90": float(d.quantile(0.90))}

    contrasts = {
        "skew to normal": _mean_shift(
            ["Harvey Joint (skew)", "Harvey Independent (skew)", "Logistic Joint (skew)", "Logistic Independent (skew)"],
            ["Harvey Joint (normal)", "Harvey Independent (normal)", "Logistic Joint (normal)", "Logistic Independent (normal)"],
        ),
        "joint to independent": _mean_shift(
            ["Harvey Joint (skew)", "Harvey Joint (normal)", "Logistic Joint (skew)", "Logistic Joint (normal)"],
            ["Harvey Independent (skew)", "Harvey Independent (normal)", "Logistic Independent (skew)", "Logistic Independent (normal)"],
        ),
        "Harvey to logistic": _mean_shift(
            ["Harvey Joint (skew)", "Harvey Joint (normal)", "Harvey Independent (skew)", "Harvey Independent (normal)"],
            ["Logistic Joint (skew)", "Logistic Joint (normal)", "Logistic Independent (skew)", "Logistic Independent (normal)"],
        ),
    }
    print("\n=== Marginal contrasts (months; + = later saturation) ===")
    for k, v in contrasts.items():
        print(f"  {k:24s} mean={v['mean']:+.1f}  median={v['median']:+.1f}  "
              f"[q10={v['q10']:+.1f}, q90={v['q90']:+.1f}]")

    results["saturation_shifts"] = shifts.reset_index().to_dict(orient="records")
    results["saturation_contrasts"] = contrasts

    # --- simplified LaTeX table (goes in the sensitivity appendix) ---
    lines = [
        r"\begin{table}[ht]", r"\centering", r"\small",
        r"\begin{tabular}{lccc}", r"\toprule",
        r"Modeling choice & Mean shift & Median shift & 10--90\% range \\",
        r"\midrule",
    ]
    label = {"skew to normal": r"Skew-normal $\rightarrow$ normal likelihood",
             "joint to independent": r"Joint $\rightarrow$ independent",
             "Harvey to logistic": r"Harvey $\rightarrow$ logistic"}
    def months(x: float) -> str:
        return f"{x:+.1f} " + ("month" if abs(round(x, 1)) == 1.0 else "months")

    for k, v in contrasts.items():
        lines.append(
            f"{label[k]} & {months(v['mean'])} & {months(v['median'])} & "
            f"[{v['q10']:+.1f}, {v['q90']:+.1f}] \\\\"
        )
    lines += [
        r"\bottomrule", r"\end{tabular}",
        r"\caption{\revised{\textbf{Effect of each modeling choice on projected saturation dates}, in months "
        r"(positive means later saturation). Each row averages the contrast over the two remaining "
        r"factors and over all benchmarks, using the posterior median saturation date per benchmark. "
        r"Per-benchmark dates are reported in Supp.\ Table~\ref{tab:benchmark_details}.}}",
        r"\label{tab:saturation_shifts}", r"\end{table}",
    ]
    write_table(f"{TABLES_DIR}/saturation_shifts.tex", lines)
    print(f"\nWrote {TABLES_DIR}/saturation_shifts.tex")

# %% [markdown]
# ### Full per-benchmark table (separate file)
#
# Fills the placeholder left in the appendix: one row per benchmark with its lower
# bound, posterior asymptote, projected saturation date and probability of
# saturating by 2030.

# %%
if "cheap" in STAGES:
    idata_main, _ = bf.fit(data, ALL_MODEL_CONFIGS[MAIN_MODEL], SAMPLING_CONFIG, cache_tag=CUTOFF_TAG, fits_dir=FITS_DIR)

    L = idata_main.posterior["L"].stack(sample=("chain", "draw")).transpose("benchmark", "sample").to_numpy()
    L_bench = [str(b) for b in idata_main.posterior["L"].coords["benchmark"].to_numpy().tolist()]
    L_df = pd.DataFrame({
        "benchmark": L_bench,
        "L_median": np.median(L, axis=1),
        "L_lower": np.percentile(L, 10, axis=1),
        "L_upper": np.percentile(L, 90, axis=1),
    }).set_index("benchmark")

    detail = sat_by_variant[MAIN_MODEL].join(L_df)
    detail["lower_bound"] = data.groupby("benchmark")["lower_bound"].first()
    detail["n_obs"] = data.groupby("benchmark").size()
    detail["best_observed"] = data.groupby("benchmark")["score"].max()
    detail["source"] = data.groupby("benchmark")["source"].first()

    detail = detail.sort_values(["category", "benchmark"])

    detail.to_csv(f"{RESULTS_DIR}/benchmark_details_{CUTOFF_TAG}.csv")

    # Rows are grouped under category headings rather than carrying a category column:
    # with the category spelled out on every row the table overflows the text width.
    header = (r"Benchmark & $n$ & $\ell$ & Best obs. & $L$ [80\% CI] & "
              r"Saturation date [80\% CI] \\")
    lines = [
        r"% Auto-generated by 2_analyses/revision_analyses.py — do not edit by hand.",
        r"\begingroup\footnotesize",
        r"\begin{longtable}{@{}lccccl@{}}",
        r"\caption{\revised{\textbf{Per-benchmark summary}, grouped by capability category. $\ell$: lower "
        r"bound, the random-chance score where one is defined (Appendix~\ref{app:lower_bounds}). $n$: frontier "
        rf"observations in the fit. Best obs.: highest score recorded up to {DATA_CUTOFF_DATE:%B %Y}. $L$: "
        r"posterior median of the upper asymptote, with its 80\% CI. Saturation: posterior median date at "
        r"which the trajectory reaches 95\% of the score range, with its 80\% credible interval.}}"
        r"\label{tab:benchmark_details} \\",
        r"\toprule", header, r"\midrule", r"\endfirsthead",
        r"\multicolumn{6}{@{}l}{\footnotesize\itshape Table~\ref{tab:benchmark_details}, continued} \\",
        r"\toprule", header, r"\midrule", r"\endhead",
        r"\bottomrule", r"\endfoot",
    ]
    for cat, sub in detail.groupby("category", sort=True):
        lines.append(r"\addlinespace")
        lines.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\itshape {tex_escape(cat)}}} \\")
        for bench, row in sub.iterrows():
            lines.append(
                f"{TEX_BENCHMARK_NAMES.get(bench, tex_escape(bench))} & {int(row['n_obs'])} & "
                f"{row['lower_bound']:.3f} & {row['best_observed']:.2f} & "
                f"{row['L_median']:.2f} [{row['L_lower']:.2f}, {row['L_upper']:.2f}] & "
                f"{fmt_date(row['sat_median'])} [{fmt_date(row['sat_lower'])}, {fmt_date(row['sat_upper'])}] \\\\"
            )
    lines += [r"\end{longtable}", r"\endgroup"]
    with open(f"{TABLES_DIR}/benchmark_details.tex", "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {TABLES_DIR}/benchmark_details.tex ({len(detail)} benchmarks)")
    print(detail[["sat_median", "L_median", "p_saturated_by_target"]].to_string())

# %% [markdown]
# ### Category summary table
#
# Condenses the per-benchmark detail into one row per capability category; the
# per-benchmark numbers are tabulated in the appendix table instead.

# %%
if "cheap" in STAGES:
    CATEGORY_ORDER = [
        "Domain Specific Questions", "General Reasoning", "Mathematics",
        "Core AGI Progress", "Agentic Computer Use", "Autonomous SWE",
        "Biology", "Chemistry", "Trivia & Commonsense QA",
        "Advanced Language and Writing", "Multimodal Understanding", "Cyber",
    ]
    baselines_csv = bf.load_baselines()

    cat_rows = []
    for cat in CATEGORY_ORDER:
        sub = detail.loc[detail["category"] == cat]
        if sub.empty:
            print(f"  (no benchmarks in category {cat!r})")
            continue
        bl_sub = baselines_csv.loc[baselines_csv["benchmark"].isin(sub.index)]
        # Every recorded human baseline for the category, across expertise levels.
        # The ranges therefore span different populations (crowdworkers through expert
        # committees), which the caption states so they are not read as disagreement
        # between measurements of the same thing.
        human = bl_sub["score"]
        if len(human) == 0:
            human_cell = "---"
        elif human.min() == human.max():
            human_cell = f"{human.max() * 100:.0f}\\%"
        else:
            human_cell = f"{human.min() * 100:.0f}--{human.max() * 100:.0f}\\%"
        cat_rows.append({
            "category": cat,
            "n": len(sub),
            "n_with_baseline": sub.index.isin(baselines_csv["benchmark"]).sum(),
            "n_baselines": len(human),
            "groups": ", ".join(sorted(bl_sub["group"].unique())),
            "human_range": human_cell,
            "sat_median": pd.Timestamp(sub["sat_median"].median()),
            "sat_earliest": pd.Timestamp(sub["sat_median"].min()),
            "sat_latest": pd.Timestamp(sub["sat_median"].max()),
        })
    cats = pd.DataFrame(cat_rows).sort_values("sat_latest").reset_index(drop=True)
    print("\n=== Category summary (sorted by latest saturation date) ===")
    print(cats.to_string(index=False))

    lines = [
        r"\begin{table}[ht]", r"\centering", r"\small",
        r"\begin{tabular}{lcccc}", r"\toprule",
        r" & & Human & \multicolumn{2}{c}{Projected saturation} \\",
        r"\cmidrule(lr){4-5}",
        r"Category & $n$ & baseline & Earliest & Latest \\",
        r"\midrule",
    ]
    for _, r in cats.iterrows():
        lines.append(
            f"{tex_escape(r['category'])} & {int(r['n'])} & {r['human_range']} & "
            f"{fmt_date(r['sat_earliest'])} & {fmt_date(r['sat_latest'])} \\\\"
        )
    lines += [
        r"\bottomrule", r"\end{tabular}",
        r"\caption{\revised{\textbf{Projected saturation by capability category}, ordered by the latest "
        r"date in each category. $n$ is the number of benchmarks. The human baseline column gives the "
        r"lowest and highest human score recorded on the category's benchmarks, from crowdworkers to expert "
        r"committees: a wide range comes from these different populations, not from measurements that "
        r"disagree. A dash means that no benchmark in the category has a human baseline "
        r"(Appendix~\ref{app:human_baselines} lists them all). The last two columns give the earliest and "
        r"latest median saturation date in the category. Supp.\ Table~\ref{tab:benchmark_details} lists "
        r"the benchmarks one by one, and Appendix~\ref{app:benchmarks} describes them.}}",
        r"\label{tab:category_summary}", r"\end{table}",
    ]
    write_table(f"{TABLES_DIR}/category_summary.tex", lines)
    print(f"Wrote {TABLES_DIR}/category_summary.tex")
    results["category_summary"] = cats.to_dict(orient="records")

# %% [markdown]
# ## Posterior figures: hyperparameters and per-benchmark asymptote

# %%
if "cheap" in STAGES:
    fig, _ = plotting.plot_hyperparameters(idata_main, plot_style=paper_style)
    fig.savefig(f"{HIGH_LEVEL_DIR}/hyperparameters_en_paper_{CUTOFF_TAG}.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Two panels: a single column of ~100 benchmarks is taller than a page.
    fig, _ = plotting.plot_L_intervals(
        idata_main, prepared_frontier=data, plot_style=paper_style, n_columns=2
    )
    fig.savefig(f"{HIGH_LEVEL_DIR}/L_intervals_en_paper_{CUTOFF_TAG}.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote hyperparameter and L-interval figures to {HIGH_LEVEL_DIR}/")

    # Numbers quoted in the appendix text
    post = idata_main.posterior
    for name, transform in [("L_raw_mu", lambda x: 0.75 + 0.25 * x), ("k_mu", lambda x: x),
                            ("alpha_raw_mu", lambda x: x + 1.0), ("s_mu", lambda x: x)]:
        if name in post:
            v = transform(post[name].values.flatten())
            print(f"  {name:12s} median={np.median(v):.4g}  80% CI=[{np.percentile(v, 10):.4g}, {np.percentile(v, 90):.4g}]")
    Lm = np.median(L, axis=1)
    print(f"  Per-benchmark L: median={np.median(Lm):.3f}, 10th-90th pct=[{np.percentile(Lm, 10):.3f}, {np.percentile(Lm, 90):.3f}], "
          f"min={Lm.min():.3f} ({L_bench[int(np.argmin(Lm))]})")
    results["L_summary"] = {
        "median": float(np.median(Lm)), "p10": float(np.percentile(Lm, 10)),
        "p90": float(np.percentile(Lm, 90)), "min": float(Lm.min()),
        "argmin": L_bench[int(np.argmin(Lm))],
    }

# %% [markdown]
# ## Cross-benchmark residual dependence
#
# The model treats benchmarks as conditionally independent, yet many share datasets,
# tasks, or creators.  Residuals are paired by model release, so a
# shared unmodeled component would show up as positive correlation between
# benchmarks of the same lineage.

# %%
# Benchmark names as in benchmark-data-pipeline (0_input/dated_scores_flat.csv).
LINEAGES = {
    "GPQA Diamond": "GPQA Diamond", "GPQA Diamond Biology": "GPQA Diamond",
    "GPQA Diamond Chemistry": "GPQA Diamond",
    "GPQA Main Biology": "GPQA Main", "GPQA Main Chemistry": "GPQA Main",
    "MMLU": "MMLU", "MMLU Biology": "MMLU", "MMLU Chemistry": "MMLU",
    "MMLU-Pro": "MMLU Pro", "MMLU Pro Biology": "MMLU Pro", "MMLU Pro Chemistry": "MMLU Pro",
    "LAB-Bench Cloning": "LAB-Bench", "LAB-Bench LitQA2": "LAB-Bench",
    "LAB-Bench Protocol": "LAB-Bench", "LAB-Bench SeqQA": "LAB-Bench",
    "ARC-AGI": "ARC-AGI", "ARC-AGI-2": "ARC-AGI",
    "FrontierMath Tiers 1-3 v2": "FrontierMath", "FrontierMath Tier 4 v2": "FrontierMath",
    "FrontierMath Erdos": "FrontierMath",
    "WMDP Biology": "WMDP", "WMDP Chemistry": "WMDP",
    "MultiChallenge": "MultiChallenge", "AudioMultiChallenge": "MultiChallenge",
    "CL-bench": "CL-bench", "CL-bench Life": "CL-bench",
    "AISI CTF Suites - Apprentice": "AISI CTF", "AISI CTF Suites - Expert": "AISI CTF",
    "AISI CTF Suites - Practitioner": "AISI CTF", "AISI CTF Suites - Technical Non-Expert": "AISI CTF",
    "AISI Cyber Ranges - Cooling Tower": "AISI Cyber Ranges",
    "AISI Cyber Ranges - The Last Ones": "AISI Cyber Ranges",
}

# %%
if "cheap" in STAGES:
    diag = bf.residual_diagnostics(idata_main, data, lineages=LINEAGES, min_shared_models=5)
    print(f"Pairs with >= 5 shared model releases: {diag['n_pairs']} "
          f"(of which {diag['n_pairs_same_lineage']} share a lineage), "
          f"{diag['n_models']} distinct models")
    print(f"  mean residual correlation, same lineage : {diag['mean_corr_same_lineage']:+.3f} "
          f"(median {diag['median_corr_same_lineage']:+.3f})")
    print(f"  mean residual correlation, across       : {diag['mean_corr_across_lineage']:+.3f} "
          f"(median {diag['median_corr_across_lineage']:+.3f})")
    print(f"  residual variance explained by model identity (R^2): {diag['r2_model_identity']:.3f}")

    pairs = diag["pairs"]
    assert isinstance(pairs, pd.DataFrame)
    pairs.to_csv(f"{RESULTS_DIR}/residual_pair_correlations_{CUTOFF_TAG}.csv", index=False)
    print("\n  Same-lineage pairs:")
    print(pairs.loc[pairs["same_lineage"]].sort_values("corr", ascending=False)
          [["benchmark_1", "benchmark_2", "n_shared_models", "corr"]].to_string(index=False))

    # Does the residual correlation translate into a bias on the projections?
    # Compare the mean residual per model release with zero: a systematic
    # "strong release" effect would bias the frontier upward or downward.
    resid = diag["residuals"]
    assert isinstance(resid, pd.DataFrame)
    per_model = resid.groupby("model_version")["resid"].agg(["mean", "size"])
    per_model = per_model.loc[per_model["size"] >= 3]
    print(f"\n  Models evaluated on >= 3 benchmarks: {len(per_model)}; "
          f"mean of per-model mean residual = {per_model['mean'].mean():+.4f} "
          f"(sd {per_model['mean'].std():.4f})")

    results["residual_diagnostics"] = {
        k: v for k, v in diag.items() if not isinstance(v, pd.DataFrame)
    }
    results["residual_diagnostics"]["per_model_mean_resid_mean"] = float(per_model["mean"].mean())
    results["residual_diagnostics"]["per_model_mean_resid_sd"] = float(per_model["mean"].std())

    # --- Consequence of the dependence: collapse each lineage to one representative ---
    # If correlated benchmarks were inflating the headline proportion by being counted
    # several times, keeping one benchmark per lineage would lower it.
    all_bench = sorted(data["benchmark"].unique())
    seen_lineages: set[str] = set()
    collapsed: list[str] = []
    for b in all_bench:
        lin = LINEAGES.get(b)
        if lin is None:
            collapsed.append(b)
        elif lin not in seen_lineages:
            seen_lineages.add(lin)
            collapsed.append(b)  # first benchmark of the lineage, alphabetically

    full_prop = bf.saturated_proportion(
        idata_main, prepared_frontier=data, target_date=SATURATION_TARGET_DATE,
        saturation_fraction=SATURATION_FRACTION, ci_level=0.80,
    )
    coll_prop = bf.saturated_proportion(
        idata_main, prepared_frontier=data, target_date=SATURATION_TARGET_DATE,
        saturation_fraction=SATURATION_FRACTION, ci_level=0.80, benchmarks=collapsed,
    )
    print(f"\n  Saturated by 2030, all {full_prop['n_benchmarks']} benchmarks: "
          f"{full_prop['median']:.1%} {full_prop['ci']}")  # type: ignore[str-format]
    print(f"  Saturated by 2030, {coll_prop['n_benchmarks']} lineage representatives: "
          f"{coll_prop['median']:.1%} {coll_prop['ci']}")  # type: ignore[str-format]
    results["lineage_collapsed_saturation"] = {
        "full": {k: v for k, v in full_prop.items() if k != "benchmarks"},
        "collapsed": {k: v for k, v in coll_prop.items() if k != "benchmarks"},
        "collapsed_benchmarks": collapsed,
    }

# %% [markdown]
# ## Lower bounds
#
# Random chance is not 0 for many multiple-choice or structured benchmarks, so it
# matters how many benchmarks fall back on the zero default.
# We check the design of every benchmark set to zero and the weakest score ever
# observed on it.

# %%
if "cheap" in STAGES:
    lb = data.groupby("benchmark")["lower_bound"].first()
    zero_bench = lb[lb == 0].index.tolist()
    min_obs_all = raw.groupby("benchmark")["score"].min()

    print(f"lower_bound == 0: {len(zero_bench)}/{len(lb)} benchmarks")
    print(f"lower_bound  > 0: {(lb > 0).sum()}/{len(lb)} benchmarks (manually gathered)")
    print("\nNon-zero lower bounds:")
    print(lb[lb > 0].sort_values().to_string())

    zero_tab = pd.DataFrame({
        "min_observed": min_obs_all.reindex(zero_bench),
        "category": data.groupby("benchmark")["category"].first().reindex(zero_bench),
    }).sort_values("min_observed")
    print("\nBenchmarks with a zero lower bound, by weakest score ever observed:")
    print(zero_tab.to_string())

    # If the true floor were as high as the weakest observed score, the 95%-of-range
    # threshold would move by 5% of that floor.
    worst_shift = 0.05 * zero_tab["min_observed"].max()
    print(f"\nUpper bound on the induced threshold error: 5% x max(min_observed) = "
          f"{worst_shift:.3f} ({worst_shift * 100:.1f} percentage points), "
          f"for {zero_tab['min_observed'].idxmax()}")
    print(f"Benchmarks whose weakest observed score is below 10%: "
          f"{(zero_tab['min_observed'] < 0.10).sum()}/{len(zero_tab)}")

    results["lower_bounds"] = {
        "n_zero": int(len(zero_bench)),
        "n_nonzero": int((lb > 0).sum()),
        "n_zero_with_min_obs_below_10pct": int((zero_tab["min_observed"] < 0.10).sum()),
        "max_min_observed": float(zero_tab["min_observed"].max()),
        "max_min_observed_benchmark": str(zero_tab["min_observed"].idxmax()),
        "max_threshold_error": float(worst_shift),
        "nonzero_bounds": {str(k): float(v) for k, v in lb[lb > 0].items()},
        "zero_bound_min_observed": {str(k): float(v) for k, v in zero_tab["min_observed"].items()},
    }

# %% [markdown]
# ## Long-horizon retrodiction
#
# The submitted validation trains before 2025-01-01 and tests up to the data cutoff, a
# horizon of about a year and a half, while the headline claim spans four years.  We push
# the cutoff back to 2024 and 2023.  The 2022 cutoff is left out: only three benchmarks have
# MIN_TRAIN_POINTS pre-cutoff points then, too few to say anything.  The 2026 cutoff tests
# the shortest horizon on the most recent progress; its test points are a subset of the 2025
# cutoff's, so it adds a later training set rather than new observations.  The retrospective filter (at least
# MIN_TRAIN_POINTS pre-cutoff frontier observations) removes any benchmark that barely existed at the time, so the
# earlier cutoffs are evaluated on progressively fewer benchmarks — a limitation of
# the exercise that we report rather than hide.

# %%
RETRO_CUTOFFS = ["2023-01-01", "2024-01-01", "2025-01-01", "2026-01-01"]

if "retro" in STAGES:
    retro_rows = []
    for cutoff in RETRO_CUTOFFS:
        c = pd.to_datetime(cutoff)
        prepared = bf.prepare_dataset(raw, top_n=3)
        train = prepared.loc[prepared["release_date"] < c]
        counts = train.groupby("benchmark")["score"].size()
        keep = counts[counts >= MIN_TRAIN_POINTS].index
        n_bench_kept = len(keep)

        print(f"\n=== Retrodiction cutoff {cutoff} — {n_bench_kept} benchmarks kept ===")
        idata_retro = bf.temporal_holdout(
            raw, cutoff_date=c, cfg=ALL_MODEL_CONFIGS[MAIN_MODEL],
            samp=holdout_sampling_for(ALL_MODEL_CONFIGS[MAIN_MODEL], cutoff),
            min_train_points=MIN_TRAIN_POINTS, fits_dir=FITS_DIR,
        )

        y_pred = idata_retro.predictions.stack(sample=("chain", "draw"))["y"].to_numpy()
        y_true = idata_retro.predictions["y_true"].to_numpy()
        lo = np.quantile(y_pred, 0.10, axis=1)
        hi = np.quantile(y_pred, 0.90, axis=1)
        coverage80 = float(np.mean((y_true >= lo) & (y_true <= hi)))

        crps = bf.crps_score(idata_retro)
        rmse = bf.point_error(idata_retro, metric="RMSE")
        horizon = (DATA_CUTOFF_DATE - c).days / 365.25

        # Signed error: positive means the observed score came in above the forecast,
        # i.e. progress was faster than the model predicted.  This is what decides
        # whether degraded coverage makes our projections optimistic or conservative.
        y_mean = y_pred.mean(axis=1)
        bias = float(np.mean(y_true - y_mean))
        frac_above = float(np.mean(y_true > hi))
        frac_below = float(np.mean(y_true < lo))
        rhat_max = float(np.nanmax(az.rhat(idata_retro).to_array().max().to_numpy()))

        row = {
            "cutoff": cutoff, "horizon_years": horizon, "n_benchmarks": n_bench_kept,
            "n_train": int(len(train.loc[train["benchmark"].isin(keep)])),
            "n_test": int(len(y_true)), "crps": crps, "rmse": rmse, "coverage80": coverage80,
            "bias": bias, "frac_above_interval": frac_above, "frac_below_interval": frac_below,
            "rhat_max": rhat_max,
        }
        retro_rows.append(row)
        print(f"  horizon={horizon:.1f} yr, n_test={row['n_test']}, "
              f"CRPS={crps:.4f}, RMSE={rmse:.4f}, 80% coverage={coverage80:.1%}")
        print(f"  signed error (obs - pred) = {bias:+.4f}; test points above the 80% interval: "
              f"{frac_above:.1%}, below: {frac_below:.1%}; max R-hat = {rhat_max:.3f}")

        fig, _ = plotting.plot_calibration_curve(idata_retro, n_points=20, plot_style=paper_style)
        fig.savefig(
            f"{CALIB_DIR}/calibration_harvey_joint_skew_en_paper_retro{c.strftime('%Y%m%d')}"
            f"_min{MIN_TRAIN_POINTS}.pdf",
            dpi=300, bbox_inches="tight",
        )
        plt.close(fig)

    retro = pd.DataFrame(retro_rows)
    print("\n=== Long-horizon retrodiction summary ===")
    print(retro.to_string(index=False))
    retro.to_csv(f"{RESULTS_DIR}/retrodiction_horizons_min{MIN_TRAIN_POINTS}_{CUTOFF_TAG}.csv", index=False)

    lines = [
        r"\begin{table}[ht]", r"\centering", r"\small",
        r"\begin{tabular}{@{}lccccccccc@{}}", r"\toprule",
        r"Train cutoff & Horizon & Benchmarks & $n_{\text{train}}$ & $n_{\text{test}}$ & CRPS & RMSE & 80\% cov. & Above & Below \\",
        r"\midrule",
    ]
    for _, r in retro.iterrows():
        lines.append(
            f"{r['cutoff'][:7]} & {r['horizon_years']:.1f} yr & {int(r['n_benchmarks'])} & "
            f"{int(r['n_train'])} & {int(r['n_test'])} & {r['crps']:.3f} & {r['rmse']:.3f} & "
            f"{r['coverage80'] * 100:.1f}\\% & {round(r['frac_above_interval'] * r['n_test'])} & "
            f"{round(r['frac_below_interval'] * r['n_test'])} \\\\"
        )
    lines += [
        r"\bottomrule", r"\end{tabular}",
        r"\caption{\revised{\textbf{Retrodiction accuracy as a function of forecast horizon} for the main model "
        r"(Harvey joint, skew-normal). Each row trains on frontier scores released before the cutoff and "
        rf"predicts every score observed between the cutoff and {DATA_CUTOFF_DATE:%B %Y}. Earlier cutoffs cover far fewer "
        rf"benchmarks because a benchmark needs at least {MIN_TRAIN_POINTS} frontier observations before the "
        r"cutoff; in 2023, only the commonsense and early question-answering sets and GSM8K qualified. Nominal coverage is 80\%; the last two columns count the held-out "
        r"observations falling above the upper bound of the 80\% credible interval and those falling below "
        r"its lower bound, so a large asymmetry over many observations means the model erred in one "
        r"direction.}}",
        r"\label{tab:retro_horizons}", r"\end{table}",
    ]
    write_table(f"{TABLES_DIR}/retrodiction_horizons.tex", lines)
    print(f"Wrote {TABLES_DIR}/retrodiction_horizons.tex")
    results["retrodiction_horizons"] = retro.to_dict(orient="records")

# %% [markdown]
# ### All 8 variants at the main cutoff
#
# Table 7 of the paper (CQR, CRPS, RMSE, coverage) and the calibration curves are built
# from the 2025 holdout, so they depend on the retrospective filter too.

# %%
if "retro8" in STAGES:
    variant_rows = []
    for name, cfg in ALL_MODEL_CONFIGS.items():
        print(f"\n=== {name} (cutoff 2025-01-01, min_train_points={MIN_TRAIN_POINTS}) ===")
        idata_v = bf.temporal_holdout(
            raw, cutoff_date=pd.to_datetime("2025-01-01"), cfg=cfg,
            samp=holdout_sampling_for(cfg), min_train_points=MIN_TRAIN_POINTS, fits_dir=FITS_DIR,
        )
        y_pred = idata_v.predictions.stack(sample=("chain", "draw"))["y"].to_numpy()
        y_true = idata_v.predictions["y_true"].to_numpy()
        lo, hi = np.quantile(y_pred, 0.10, axis=1), np.quantile(y_pred, 0.90, axis=1)
        # Calibration itself is the `cqr` stage (grouped, repeated CQR); this table keeps the
        # raw 80 % coverage and the accuracy scores.
        row = {
            "variant": name, "n_test": int(len(y_true)),
            "coverage80": float(np.mean((y_true >= lo) & (y_true <= hi))),
            "crps": bf.crps_score(idata_v),
            "rmse": bf.point_error(idata_v, metric="RMSE"),
        }
        variant_rows.append(row)
        print(f"  n_test={row['n_test']}, coverage={row['coverage80']:.1%}, "
              f"CRPS={row['crps']:.4f}, RMSE={row['rmse']:.4f}")

        slug = variant_slug(name)
        fig, _ = plotting.plot_calibration_curve(idata_v, n_points=20, plot_style=paper_style)
        fig.savefig(f"{CALIB_DIR}/calibration_{slug}_en_paper_{CUTOFF_TAG}.pdf",
                    dpi=300, bbox_inches="tight")
        plt.close(fig)

    variants = pd.DataFrame(variant_rows)
    print("\n=== All 8 variants, 2025 holdout ===")
    print(variants.to_string(index=False))
    variants.to_csv(f"{RESULTS_DIR}/retrodiction_variants_min{MIN_TRAIN_POINTS}_{CUTOFF_TAG}.csv", index=False)
    results["retrodiction_variants"] = variants.to_dict(orient="records")

# %% [markdown]
# ### Grouped, repeated CQR at the main cutoff
#
# Replaces the positional calibration/test split of Table 7, which put one set of
# benchmarks in each half and so had no finite-sample guarantee.  Whole benchmarks are
# now assigned at random, 100 times, so Q answers a question the coverage column does
# not already answer: calibrating on some benchmarks, do the intervals cover on others?

# %%
if "cqr" in STAGES:
    cqr_rows = []
    for name, cfg in ALL_MODEL_CONFIGS.items():
        idata_c = bf.temporal_holdout(
            raw, cutoff_date=pd.to_datetime("2025-01-01"), cfg=cfg,
            samp=holdout_sampling_for(cfg), min_train_points=MIN_TRAIN_POINTS, fits_dir=FITS_DIR,
        )
        g = bf.conformal_prediction_coverage_grouped(idata_c, alpha=0.20, n_repeats=100, seed=0)
        row = {
            "variant": name,
            "n_obs": g["n_obs"], "n_benchmarks": g["n_benchmarks"],
            "bayes_cov_all": g["bayesian_coverage_all"],
            "cqr_cov_median": g["cqr_coverage"]["median"],           # type: ignore[index]
            "cqr_cov_q25": g["cqr_coverage"]["q25"],                 # type: ignore[index]
            "cqr_cov_q75": g["cqr_coverage"]["q75"],                 # type: ignore[index]
            "Q_median": g["cqr_Q"]["median"],                        # type: ignore[index]
            "Q_q25": g["cqr_Q"]["q25"], "Q_q75": g["cqr_Q"]["q75"],  # type: ignore[index]
            "crps": bf.crps_score(idata_c),
            "rmse": bf.point_error(idata_c, metric="RMSE"),
        }
        # per-observation scores, so that "indistinguishable from the best" can be a
        # paired comparison rather than an eyeballed tolerance
        yp = idata_c.predictions.stack(sample=("chain", "draw"))["y"].to_numpy()
        yt = idata_c.predictions["y_true"].to_numpy()
        row["_crps_obs"] = np.array([energy_distance(p, (t,)) ** 2 / 2 for p, t in zip(yp, yt, strict=True)])
        row["_sq_err_obs"] = (yp.mean(axis=1) - yt) ** 2
        cqr_rows.append(row)
        print(f"{name:30s} Bayes cov (all)={row['bayes_cov_all']:.1%}  "
              f"CQR cov={row['cqr_cov_median']:.1%} [{row['cqr_cov_q25']:.1%}, {row['cqr_cov_q75']:.1%}]  "
              f"Q={row['Q_median']:+.4f} [{row['Q_q25']:+.4f}, {row['Q_q75']:+.4f}]")

    cqr = pd.DataFrame(cqr_rows)
    cqr.to_csv(f"{RESULTS_DIR}/cqr_grouped_{CUTOFF_TAG}.csv", index=False)
    results["cqr_grouped"] = cqr.to_dict(orient="records")

    # bold what a paired comparison cannot separate from the best variant
    def _indistinguishable(key: str) -> list[bool]:
        obs = [r[key] for r in cqr_rows]
        means = np.array([o.mean() for o in obs])
        best = int(np.argmin(means))
        out = []
        for i, o in enumerate(obs):
            d = o - obs[best]
            se = d.std(ddof=1) / np.sqrt(len(d))
            out.append(bool(i == best or (se > 0 and abs(d.mean()) / se < 1.96)))
        return out

    crps_bold = _indistinguishable("_crps_obs")
    rmse_bold = _indistinguishable("_sq_err_obs")

    def _bold(v: str, b: bool) -> str:
        return (r"\textbf{" + v + "}") if b else v

    lines = [
        r"\begin{table}[ht]", r"\centering", r"\small",
        r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
        r"Model variant & CRPS & RMSE & $Q$ & Bayes.\ cov. & CQR cov. \\",
        r"\midrule",
    ]
    for i, (_, r) in enumerate(cqr.iterrows()):
        label = r["variant"].replace("Independent", "indep.").replace("Joint", "joint")
        crps_s = _bold(format(r["crps"], ".3f"), crps_bold[i])
        rmse_s = _bold(format(r["rmse"], ".3f"), rmse_bold[i])
        q_s = "$" + format(r["Q_median"], "+.3f") + "$"
        cov_s = format(r["bayes_cov_all"] * 100, ".1f")
        cqr_s = format(r["cqr_cov_median"] * 100, ".1f")
        lines.append(
            f"{label} & {crps_s} & {rmse_s} & {q_s} & {cov_s}\\% & {cqr_s}\\% \\\\"
        )
    lines += [
        r"\bottomrule", r"\end{tabular}",
        r"\caption{\revised{\textbf{Held-out accuracy and distribution-free calibration.} CRPS and RMSE "
        r"are out-of-sample scores on the 2025 holdout (lower is better); bold marks the variants a paired "
        r"comparison cannot separate from the best. $Q$ is the Conformalized Quantile Regression "
        r"adjustment~\citep{romano_conformalized_2019} that would be needed for a finite-sample coverage "
        r"guarantee. Bayesian coverage is the fraction of all "
        r"held-out observations inside the nominal 80\% credible interval, and CQR cov.\ the coverage of the "
        r"adjusted intervals. Calibration and test halves are formed by assigning whole benchmarks at random, "
        r"so the quantity measured is whether intervals calibrated on some benchmarks cover on others; $Q$ "
        r"and CQR cov.\ are medians over 100 random assignments.}}",
        r"\label{tab:cqr_results}", r"\end{table}",
    ]
    write_table(f"{TABLES_DIR}/cqr_grouped.tex", lines)
    print(f"\nWrote {TABLES_DIR}/cqr_grouped.tex")

# %% [markdown]
# ## Prior sensitivity on the upper asymptote
#
# The saturation threshold is defined relative to the estimated asymptote $L$, whose
# prior is deliberately informative ($L_{\min} = 0.75$, $\mu_L$ centred on 0.96 with
# sd 0.02).  The question is whether that prior drives the result, especially for
# data-sparse benchmarks.  We refit with a much lower floor, a much weaker prior, and
# both at once.

# %%
# The Beta hyperprior on the asymptote only exists for sd < sqrt(mu(1-mu)) on the
# rescaled axis, which caps sd at 0.092 when L_min = 0.75 and at 0.135 when
# L_min = 0.50.  The widths below are the largest round values inside those caps.
# Each is the main model (`ALL_MODEL_CONFIGS[MAIN_MODEL]`, its clock included) with the
# asymptote prior changed.
PRIOR_VARIANTS = {
    "Main ($L_{\\min}{=}0.75$, sd 0.02)": ALL_MODEL_CONFIGS[MAIN_MODEL],
    "Low floor ($L_{\\min}{=}0.50$)": replace(ALL_MODEL_CONFIGS[MAIN_MODEL], L_min=0.50),
    "Weak prior (sd 0.05)": replace(ALL_MODEL_CONFIGS[MAIN_MODEL], L_prior_sd=0.05),
    "Low floor + weaker prior (sd 0.10)": replace(ALL_MODEL_CONFIGS[MAIN_MODEL], L_min=0.50,
                                                  L_prior_sd=0.10),
}

if "priors" in STAGES:
    prior_rows = []
    for name, cfg in PRIOR_VARIANTS.items():
        print(f"\n=== {name} (slug: {cfg.slug}) ===")
        idata_p, _ = bf.fit(data, cfg, sampling_for(cfg), cache_tag=CUTOFF_TAG, fits_dir=FITS_DIR)

        _, _, sat = plotting.plot_saturation_proportion_posterior(
            idata_p, prepared_frontier=data, target_date=SATURATION_TARGET_DATE,
            saturation_fraction=SATURATION_FRACTION, ci_level=0.80, plot_style=paper_style,
        )
        plt.close("all")

        Lp = idata_p.posterior["L"].stack(sample=("chain", "draw")).transpose("benchmark", "sample").to_numpy()
        L_med = np.median(Lp, axis=1)
        sat_dates = bf.saturation_dates(
            idata_p, prepared_frontier=data, saturation_fraction=SATURATION_FRACTION,
            target_date=SATURATION_TARGET_DATE, ci_level=0.80,
        )

        # A widened prior can degrade sampling, so the diagnostics belong in the table.
        rhat_max = float(np.nanmax(az.rhat(idata_p).to_array().max().to_numpy()))
        ess_min = float(np.nanmin(az.ess(idata_p).to_array().min().to_numpy()))
        n_div = bf.n_divergent(idata_p)  # over every sampled draw, the caches being thinned

        row = {
            "variant": name, "L_min": cfg.L_min, "L_prior_sd": cfg.L_prior_sd,
            "sat_median": float(sat["median"]),  # type: ignore[arg-type]
            "sat_ci_low": float(sat["ci"][0]), "sat_ci_high": float(sat["ci"][1]),  # type: ignore[index]
            "L_median_across_benchmarks": float(np.median(L_med)),
            "L_p10": float(np.percentile(L_med, 10)), "L_p90": float(np.percentile(L_med, 90)),
            "median_sat_date": str(pd.Timestamp(sat_dates["sat_median"].median()).date()),
            "rhat_max": rhat_max, "ess_min": ess_min, "n_divergences": n_div,
        }
        print(f"  diagnostics: max R-hat={rhat_max:.3f}, min ESS={ess_min:.0f}, divergences={n_div}")
        prior_rows.append(row)
        print(f"  saturated by 2030: {row['sat_median']:.1%} "
              f"[{row['sat_ci_low']:.1%}, {row['sat_ci_high']:.1%}]")
        print(f"  L across benchmarks: median={row['L_median_across_benchmarks']:.3f} "
              f"[{row['L_p10']:.3f}, {row['L_p90']:.3f}], median saturation date {row['median_sat_date']}")

    priors = pd.DataFrame(prior_rows)
    print("\n=== Prior sensitivity summary ===")
    print(priors.to_string(index=False))
    priors.to_csv(f"{RESULTS_DIR}/prior_sensitivity_{CUTOFF_TAG}.csv", index=False)

    lines = [
        r"\begin{table}[ht]", r"\centering", r"\footnotesize",
        r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
        r"Prior on $L$ & Sat.\ by 2030 & 80\% CI & Median $L$ & $L$ 10--90\% & ESS / div. \\",
        r"\midrule",
    ]
    for _, r in priors.iterrows():
        lines.append(
            f"{r['variant']} & {r['sat_median'] * 100:.1f}\\% & "
            f"[{r['sat_ci_low'] * 100:.1f}, {r['sat_ci_high'] * 100:.1f}] & "
            f"{r['L_median_across_benchmarks']:.3f} & "
            f"[{r['L_p10']:.3f}, {r['L_p90']:.3f}] & "
            f"{int(r['ess_min'])} / {int(r['n_divergences'])} \\\\"
        )
    # The caption states what the rows show rather than what they showed once.
    sat_main = prior_rows[0]["sat_median"]
    if all(abs(r["sat_median"] - sat_main) < 1e-9 for r in prior_rows):
        effect = "leaves the projected proportion saturated by 2030 unchanged"
    elif min(r["sat_median"] for r in prior_rows) >= sat_main:
        effect = ("does not lower the projected proportion saturated by 2030; it raises it slightly, because "
                  "weaker priors let some asymptotes fall, which narrows the score range a benchmark has to cover")
    else:
        effect = "changes the projected proportion saturated by 2030 as shown"
    worst = min(prior_rows, key=lambda r: r["ess_min"])
    lines += [
        r"\bottomrule", r"\end{tabular}",
        r"\caption{\revised{\textbf{Sensitivity to the prior on the upper asymptote.} $L_{\min}$ is the hard floor "
        r"of the asymptote and sd, on the scale of the asymptote, is both the standard deviation of the "
        r"hyperprior on its population mean and the scale of the half-normal prior on its spread. Relaxing the "
        rf"prior {effect}. "
        r"The last column reports the minimum effective sample size and the number of divergent "
        rf"transitions; the variant that samples least well is {worst['variant']}.}}}}",
        r"\label{tab:prior_sensitivity}", r"\end{table}",
    ]
    write_table(f"{TABLES_DIR}/prior_sensitivity.tex", lines)
    print(f"Wrote {TABLES_DIR}/prior_sensitivity.tex")
    results["prior_sensitivity"] = priors.to_dict(orient="records")

# %% [markdown]
# ## Category forecast figures
#
# Redraws the per-category forecast panels with the same code path and parameters as
# `2_analyses/forecasts.py`, for the cutoff configured above.

# %%
FIGURE_CATEGORIES = sorted(c for c in [
    "Domain Specific Questions", "General Reasoning", "Mathematics", "Core AGI Progress",
    "Agentic Computer Use", "Autonomous SWE", "Biology", "Chemistry", "Trivia & Commonsense QA",
    "Advanced Language and Writing", "Multimodal Understanding", "Cyber",
])

if "figures" in STAGES:
    idata_fig, model_fig = bf.fit(
        data, ALL_MODEL_CONFIGS[MAIN_MODEL], SAMPLING_CONFIG, cache_tag=CUTOFF_TAG, fits_dir=FITS_DIR
    )
    forecast_fig = bf.generate_forecast(
        idata_fig, model_fig, prepared_frontier=data,
        end_date=END_DATE, n_points=250, ci_level=0.8,
    )
    baselines = bf.load_baselines()

    for style, ext in [
        (plotting.PlotStyle(language="en", document_type="paper"), "pdf"),
        (plotting.PlotStyle(language="fr", document_type="note"), "png"),
    ]:
        # Same layout as forecasts.py: one folder per cutoff, FR figures in fr/ with their
        # vector copies in fr/svg/.
        is_fr = style.language == "fr"
        fig_dir = f"{CUTOFF_DIR}/forecasts" + ("/fr" if is_fr else "")
        os.makedirs(f"{fig_dir}/svg" if is_fr else fig_dir, exist_ok=True)
        for cat in FIGURE_CATEGORIES:
            obs_cat = data.loc[data["category"] == cat]
            pred_cat = forecast_fig.loc[forecast_fig["category"] == cat]
            n_baselines = baselines["benchmark"].isin(obs_cat["benchmark"].unique()).sum()
            fig, _ = plotting.plot_forecasts_by_category(
                observed=obs_cat, forecast=pred_cat, baselines=baselines,
                end_date=END_DATE, category_name=cat, plot_style=style,
            )
            path = (f"{fig_dir}/forecast_{cat.replace(' & ', '_').replace(' ', '_')}"
                    f"_{style.language}_{style.document_type}_{CUTOFF_TAG}.{ext}")
            plotting.save_figure(fig, path, dpi=300, also_svg=is_fr)
            plt.close(fig)
            print(f"  wrote {path} ({n_baselines} baseline points in this category)")

# %%
out_path = f"{RESULTS_DIR}/revision_analyses_{'_'.join(sorted(STAGES))}_{CUTOFF_TAG}.json"
with open(out_path, "w") as f:
    json.dump(results, f, indent=2, default=str)
print(f"\nResults written to {out_path}")
