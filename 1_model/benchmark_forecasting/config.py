"""Paths, environment, the two configuration dataclasses and the run settings shared by every step.

The two percent scripts (`2_analyses/`) read the model grid, the sampling settings and the data
cutoff from here, so the two cannot drift apart.

Importing this module first pins BLAS to one thread: with Apple Accelerate, four PyMC chain
processes each spawning a full thread pool oversubscribe the cores and slow NUTS down ~50x
(4 h instead of 3 min for the main fit, measured 2026-09-03).
"""

import hashlib
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent.parent.parent
INPUT_DIR = ROOT / "0_input"

# ── Output layout (the convention shared with Multiaxis_ECI) ───────────────
# Everything a run writes goes under 3_outputs/<data cutoff>/: the fit caches in fits/, the
# figures and result tables by theme (forecasts/, calibration/, sensitivity/, high_level/),
# French renders in a fr/ subfolder beside the English files. The write-ups (paper, note)
# live under 4_writeups/; the note's curated figures are refreshed there by the scripts.
OUTPUTS_DIR = ROOT / "3_outputs"
# Appended to every run folder: empty for the main analysis, "_calendar" for the same run with
# the joint variants on calendar time (`JOINT_CLOCK`, set below from BF_JOINT_CLOCK).
RUN_SUFFIX = "_calendar" if os.environ.get("BF_JOINT_CLOCK", "accelerating") == "calendar" else ""
WRITEUPS_DIR = ROOT / "4_writeups"
NOTE_FIGURES_DIR = WRITEUPS_DIR / "note" / "figures"
FITS_SUBDIR = "fits"


def cutoff_dir(cutoff_tag: str | None) -> Path:
    """`3_outputs/cutoffYYYYMMDD/` for a run's cutoff tag (leading underscore or not),
    `3_outputs/no_cutoff/` when the run fits every score. A run of the joint variants on
    calendar time (`JOINT_CLOCK`) has its own folder, `cutoffYYYYMMDD_calendar/`, with the same
    file names inside, so that two runs on the same data can be compared file by file."""
    tag = (cutoff_tag or "").lstrip("_")
    return OUTPUTS_DIR / ((tag or "no_cutoff") + RUN_SUFFIX)

# The two consumer views of benchmark-data-pipeline, copied by `python -m benchmark_forecasting
# sync` with the pipeline's build manifest so a run can be traced to the exact database it used.
SCORES_FILE = "dated_scores_flat.csv"
BASELINES_FILE = "human_baselines.csv"
MANIFEST_FILE = "build_manifest.json"
PROVENANCE_FILE = "provenance.json"
PIPELINE_DIR = ROOT.parent / "benchmark-data-pipeline"

# The pipeline decides which benchmarks are worth fitting (`0_input/metadata/benchmarks.csv` there);
# this hook exists for exclusions specific to the forecasting model and is empty on purpose.
EXCLUDED_BENCHMARKS: tuple[str, ...] = ()

SigmoidKind = Literal["logistic", "harvey"]
ErrorMetric = Literal["RMSE", "MAE"]


@dataclass(frozen=True)
class ModelConfig:
    """Model configuration.

    The ``L_*`` fields control the prior on the upper asymptote L of each benchmark, a Beta
    distribution rescaled to [L_min, 1] with a shared hyperprior on its mean. Two data-driven
    constraints refine it per benchmark (see ``data.asymptote_bounds``):

    - ``L_floor_observed``: L is at least the best performance observed on the benchmark, human
      baseline or model score in the fitted data (a frontier cannot plateau below what has been
      reached). A benchmark where a human or a model scored 1.0 is thereby pinned at 1.
    - ``L_fixed_from_ceiling``: a benchmark with a known ceiling in the pipeline's metadata gets
      L pinned at that ceiling instead of estimated.

    ``L_fixed`` pins named benchmarks by hand and wins over both. The slug names the cached fit;
    the defaults reproduce the main model.
    """

    sigmoid: SigmoidKind = "harvey"
    joint: bool = True
    top_n: int = 3
    skew: bool = True
    L_min: float = 0.75
    L_prior_mu: float = 0.96
    L_prior_sd: float = 0.02
    L_floor_observed: bool = True
    # How the floors enter the prior.  False (default): the shared Beta is simply cut off below
    # the floor, so the population parameters keep describing the asymptotes actually estimated.
    # True: proper truncated Beta, renormalised per benchmark by 1 - CDF(floor); the population
    # then describes a latent untruncated distribution and is pulled down by the floored
    # benchmarks (population mean 0.83 instead of 0.95 on the September 2026 data).
    L_floor_renormalised: bool = False
    L_fixed_from_ceiling: bool = True
    # Keep the Beta of L at b >= 1 by bounding its sd (model.L_raw_sigma_b1): below 1 the
    # density spikes at L = 1, and the hierarchy put 17 % of its prior there (P(L > 0.999) =
    # 5 %), 26 % of the joint posterior too. The sd's half-normal prior is truncated at the
    # bound (P(L > 0.999) = 0.3 %). A benchmark whose asymptote is known to be 1 is pinned
    # instead (L_fixed_from_ceiling, or a score of 1). User decision, 2026-10-02.
    L_beta_b_min1: bool = True
    # A tuple of pairs rather than a dict so the frozen dataclass stays hashable. Benchmarks
    # absent from the fitted data (e.g. in a retrodiction subset) are ignored.
    L_fixed: tuple[tuple[str, float], ...] = ()
    # Independent model only: integrate each benchmark's own hyperpriors out (marginal.py)
    # instead of sampling them. Same model for every other quantity; the hyperparameters have
    # one member each and stay at their prior, and their geometry kept NUTS at the depth limit
    # (r-hat up to 1.75, bulk ESS 7 on the 2026-10-01 cutoff). On by default since 2026-10-02;
    # the slug carries `marg` so a cache of the sampled hierarchy is never reloaded as this.
    hyper_marginalised: bool = True
    # The time each curve runs on. "calendar": days. "accelerating": a clock shared by every
    # benchmark whose speed grows as exp(gamma * years since model.CLOCK_REF), gamma estimated
    # (prior centred on 0, i.e. on the calendar model). It encodes the cross-benchmark trend of
    # the growth rate with the inflection date: a benchmark crossing its midpoint later crosses
    # it faster. "logistic": the same clock with a speed that levels off at 1/phi times its 2025
    # value, phi estimated (prior in model.py); it ties the exponential in LOO and does slightly
    # worse in every temporal holdout, phi staying at its prior, so it is not in the grid. The
    # grid's joint variants use "accelerating" (`JOINT_CLOCK`); the independent ones stay on
    # calendar time, since a clock shared across benchmarks is what they exclude.
    clock: Literal["calendar", "accelerating", "logistic"] = "calendar"

    @property
    def slug(self) -> str:
        """Short identifier for file naming."""
        parts = [self.sigmoid]
        parts.append("joint" if self.joint else "independent")
        parts.append("skew" if self.skew else "normal")
        if self.top_n != 3:
            # top_n shapes the priors on the growth rate and the skew (model.py), not only the
            # frontier: a non-default value must not reuse the default's cache.
            parts.append(f"top{self.top_n}")
        if self.L_min != 0.75:
            parts.append(f"Lmin{round(self.L_min * 100)}")
        if self.L_prior_mu != 0.96:
            parts.append(f"Lmu{round(self.L_prior_mu * 100)}")
        if self.L_prior_sd != 0.02:
            parts.append(f"Lsd{round(self.L_prior_sd * 1000)}")
        if self.L_floor_observed:
            parts.append("Lobs")
        if self.L_floor_renormalised:
            parts.append("Ltrunc")
        if self.L_fixed_from_ceiling:
            parts.append("Lceil")
        if self.L_beta_b_min1:
            parts.append("Lb1")
        if self.hyper_marginalised and not self.joint:
            # "q": k sampled in the quantile coordinate of its marginal prior (model.py), which
            # changes the draws, not the model; caches sampled in log k are not reused.
            parts.append("margq")
        if self.clock == "accelerating":
            parts.append("accel")
        elif self.clock == "logistic":
            parts.append("logiclock")
        if self.L_fixed:
            # Count plus a short digest of the (benchmark, value) pairs, so two different pinned
            # sets never share a cache file.
            digest = hashlib.md5(repr(sorted(self.L_fixed)).encode()).hexdigest()[:6]
            parts.append(f"Lfix{len(self.L_fixed)}-{digest}")
        return "_".join(parts)


@dataclass(frozen=True)
class SamplingConfig:
    """MCMC sampling configuration."""

    draws: int = 2000
    tune: int = 1000
    target_accept: float = 0.9
    seed: int = 42
    # nutpie (compiled, numba) is the default since 2026-10-01: the 16 fits of a run took 3.0 h
    # with PyMC's Python NUTS, the independent variants 640 to 2,200 s each. "pymc" restores it.
    sampler: str = "nutpie"
    init: str = "adapt_diag"      # PyMC's NUTS only; nutpie adapts its own mass matrix
    progressbar: bool = True


# ── Run settings shared by the two analysis scripts ─────────────────────────
# The data cutoff: only scores released on or before this date are fitted (inclusive). Its tag
# names the run's folder and files, so it must date the data: it is the day the synced pipeline
# run happened (`pipeline_run_date` in 0_input/provenance.json), which `checked_data_cutoff`
# enforces for the main runs. Change it when syncing a newer run and expect every fit to rerun.
DATA_CUTOFF = "2026-12-02"


def pipeline_run_date() -> str:
    """The date the synced pipeline run happened, YYYYMMDD (its `2_database/<date>/` folder), ''
    before the first sync."""
    import json
    p = INPUT_DIR / PROVENANCE_FILE
    return json.loads(p.read_text()).get("pipeline_run_date", "") if p.exists() else ""


def checked_data_cutoff(cutoff: str = DATA_CUTOFF) -> str:
    """`cutoff` once checked against the synced pipeline run; ValueError when they differ.

    The main runs (2_analyses/forecasts.py, revision_analyses.py) name their outputs after the
    cutoff, so a cutoff left behind after a sync would date a newer dataset with an older day.
    Retrospective cutoffs (`fit.temporal_holdout`, `bounds --cutoff`) are not checked.
    """
    import pandas as pd
    run = pipeline_run_date()
    if pd.Timestamp(cutoff).strftime("%Y%m%d") != run:
        expected = pd.Timestamp(run).strftime("%Y-%m-%d") if run else "?"
        raise ValueError(
            f"DATA_CUTOFF {cutoff} does not match the synced pipeline run ({run or 'none'}, "
            f"0_input/{PROVENANCE_FILE}): set config.DATA_CUTOFF = \"{expected}\" or resync "
            "with `python -m benchmark_forecasting sync`")
    return cutoff


def cutoff_tag(cutoff) -> str:
    """`cutoffYYYYMMDD` for a date (string or Timestamp), '' for None. Names the output folder
    (`cutoff_dir`) and suffixes the fit caches and figure files."""
    if cutoff is None:
        return ""
    import pandas as pd
    return f"cutoff{pd.Timestamp(cutoff):%Y%m%d}"


MAIN_MODEL = "Harvey Joint (skew)"
# The clock of the joint variants. Against calendar time, the accelerating clock lowers the CRPS
# of the main model's temporal holdouts by 13 to 18 % at the 2023 to 2026 cutoffs (gamma about
# 0.25 per year, clearly positive from 2025 on); its full-data LOO gain (+12.9, se 7.1) rests on
# points with Pareto k > 0.7. The environment variable BF_JOINT_CLOCK=calendar runs the whole
# grid and every analysis on calendar time instead, to compare with the main analysis: its
# outputs go to `3_outputs/<cutoff>_calendar/` (`RUN_SUFFIX`) and its note figures stay out of
# `4_writeups/note/figures/`. The independent variants are on calendar time in both.
JOINT_CLOCK = os.environ.get("BF_JOINT_CLOCK", "accelerating")
if JOINT_CLOCK not in ("accelerating", "calendar"):
    raise ValueError(f"BF_JOINT_CLOCK={JOINT_CLOCK!r}: use 'accelerating' or 'calendar'")
# The eight variants of the sensitivity grid: sigmoid × structure × likelihood, top-3 frontier.
ALL_MODEL_CONFIGS: dict[str, ModelConfig] = {
    "Harvey Joint (skew)": ModelConfig(sigmoid="harvey", joint=True, top_n=3, skew=True,
                                       clock=JOINT_CLOCK),
    "Harvey Joint (normal)": ModelConfig(sigmoid="harvey", joint=True, top_n=3, skew=False,
                                         clock=JOINT_CLOCK),
    "Harvey Independent (skew)": ModelConfig(sigmoid="harvey", joint=False, top_n=3, skew=True),
    "Harvey Independent (normal)": ModelConfig(sigmoid="harvey", joint=False, top_n=3,
                                               skew=False),
    "Logistic Joint (skew)": ModelConfig(sigmoid="logistic", joint=True, top_n=3, skew=True,
                                         clock=JOINT_CLOCK),
    "Logistic Joint (normal)": ModelConfig(sigmoid="logistic", joint=True, top_n=3, skew=False,
                                           clock=JOINT_CLOCK),
    "Logistic Independent (skew)": ModelConfig(sigmoid="logistic", joint=False, top_n=3,
                                               skew=True),
    "Logistic Independent (normal)": ModelConfig(sigmoid="logistic", joint=False, top_n=3,
                                                 skew=False),
}

SAMPLING_CONFIG = SamplingConfig(draws=2000, tune=1000, target_accept=0.9, seed=42,
                                 progressbar=True)
# The independent variants give each benchmark its own asymptote prior. Its marginal (the
# hyperpriors integrated out) keeps some mass right against 1 for a benchmark whose data do not
# bound the asymptote from above, and NUTS diverges there on 4 to 15 % of draws. They are
# sampled at 0.95 (`_ta95` in the cache name). 0.99 is worse: on 2026-10-02 nutpie's adaptation
# drove one Harvey chain's step size to zero and the trees to the depth limit (r-hat 1.58).
# The independent variants sample at seed 43, in full-data and holdout fits alike
# (`holdout_sampling_for`); the joint variants keep seed 42. Their growth rate is sampled in the
# quantile coordinate of its marginal prior (model.py, marginal.quantile_table), which removed the
# trap of a chain at k = 0 (AISI CTF Suites - Expert, r-hat 1.21 to 1.53 at seeds 42 and 43 on
# the 2026-12-02 data). Benchmarks with nearly flat data keep a real posterior tail at k near 0,
# where tau is held by its prior alone; at seed 42 one chain's excursions there on GDP.pdf v1.1
# still gave r-hat 1.081 on the Logistic Independent (normal) fit, 1.020 to 1.031 at seeds 43 to
# 45. Such rare excursions need more draws than a well-identified curve: the full-data fits of
# the independent variants take 4,000 (`_n4000t1000` in the cache name), the holdout fits 5,000
# like every holdout fit.
INDEPENDENT_SEED = 43
SAMPLING_CONFIG_INDEPENDENT = SamplingConfig(draws=4000, tune=1000, target_accept=0.95,
                                             seed=INDEPENDENT_SEED, progressbar=True)


# The largest r-hat a fit may show and still be used (`fit.check_convergence`, called by `fit` on
# every fit, sampled or reloaded), over every posterior variable and at two decimals: above it
# the chains do not agree on the posterior, and `fit` raises instead of handing the draws to the
# tables and figures. The paper states this bound for the full-data variants.
MAX_RHAT = 1.05


def sampling_for(cfg: ModelConfig) -> SamplingConfig:
    """The sampling configuration matching a model variant."""
    return SAMPLING_CONFIG if cfg.joint else SAMPLING_CONFIG_INDEPENDENT


# Temporal holdouts fit only the benchmarks with enough pre-cutoff points (8 to 49), so the
# population standard deviations of the joint fits are weakly identified and their posterior is a
# funnel: at 0.9 or 0.95 one chain in four could enter its neck and diverge on most of its draws
# (2023 holdout: r-hat up to 1.13 to 1.53 depending on the seed, 2026-10-05). A smaller step
# (0.99) and a longer warmup let the four chains explore it for the 2023 and 2024 holdouts at
# this seed (r-hat 1.01 and 1.02, under 1 % divergent). The 2025 holdouts then mixed slowly
# (r-hat up to 1.07 with 2,000 draws), hence 5,000 draws; every holdout fit uses these settings
# (`_ta99_n5000t2000`).
SAMPLING_CONFIG_HOLDOUT = SamplingConfig(draws=5000, tune=2000, target_accept=0.99, seed=42,
                                         progressbar=True)


# Holdout fits whose seed-42 chains disagreed on the 2026-12-02 data (`check_convergence` refuses
# them), keyed by (clock, retrodiction cutoff): the joint variant on calendar time at the 2026
# cutoff showed r-hat 1.098 on the scale of the per-benchmark growth rates (16 divergent draws of
# 20,000), where the accelerating clock converged. They are sampled again at another seed.
HOLDOUT_SEED_OVERRIDES: dict[tuple[str, str], int] = {("calendar", "2026-01-01"): 43}


def holdout_sampling_for(cfg: ModelConfig, cutoff: str | None = None) -> SamplingConfig:
    """The sampling configuration of a temporal-holdout fit: the same for every variant, apart
    from the seed of the independent ones (`INDEPENDENT_SEED`) and of the fits listed in
    `HOLDOUT_SEED_OVERRIDES` (`cutoff` is the retrodiction cutoff, "YYYY-MM-DD")."""
    if not cfg.joint:
        return replace(SAMPLING_CONFIG_HOLDOUT, seed=INDEPENDENT_SEED)
    seed = HOLDOUT_SEED_OVERRIDES.get((cfg.clock, cutoff or ""))
    return SAMPLING_CONFIG_HOLDOUT if seed is None else replace(SAMPLING_CONFIG_HOLDOUT, seed=seed)


# Minimum pre-cutoff frontier observations for a benchmark to enter a retrodiction.
MIN_TRAIN_POINTS = 5


def variant_slug(name: str) -> str:
    """File-name slug of a variant name: 'Harvey Joint (skew)' -> 'harvey_joint_skew'."""
    return name.lower().replace(" (", "_").replace(")", "").replace(" ", "_")
