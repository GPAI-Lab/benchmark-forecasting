"""Figures of the NeurIPS 2026 poster: the current data (`config.DATA_CUTOFF`) under the
analysis grid's model.

The joint variants run on the shared accelerating clock (`config.JOINT_CLOCK`), as in the main
run. The main model on calendar time, the paper's model, is added to the validation figure for
comparison; its fits come from the calendar-time run of the same data
(`3_outputs/<cutoff>_calendar/`, `BF_JOINT_CLOCK=calendar`).

    uv run python 4_writeups/poster_NeurIPS/make_figures.py               # every figure
    uv run python 4_writeups/poster_NeurIPS/make_figures.py panels        # some of them
    uv run python 4_writeups/poster_NeurIPS/make_figures.py numbers       # only print the numbers
    uv run python 4_writeups/poster_NeurIPS/make_figures.py fits          # sample missing fits
    uv run --with segno python 4_writeups/poster_NeurIPS/make_figures.py qr   # the QR codes

Fits are reloaded from the two runs' caches. Only `fits` samples: it fits, one after the other,
the variants the caches lack (a few minutes each; never while another sampling runs).
Without it the script stops on a missing cache. Figures are drawn at their printed size (font
sizes are real points) and written, as SVG with text as outlines and a PNG preview, into
`figures/`:

- panel_*: one category of trajectories each, with its legend under the axes;
- thumbnail.png: the image neurips.cc shows beside the paper, the mathematics trajectories at
  exactly 320 x 256 px (PNG only);
- eq_curve, eq_clock: the trajectory on the shared clock, typeset by LaTeX;
- validation: the 8 variants, and the main model on calendar time, compared on cross-validated
  fit (LOO-ELPD) and on held-out error (RMSE on the scores released after a training cutoff of
  January 2025), and the main model's held-out scores against its 80% interval. Its numbers are
  computed from the fits and kept in `figures/validation.json`; `refresh` recomputes them;
- qr_paper, qr_code: QR codes to the paper's NeurIPS page and to the repository (only on
  request, since they need `segno`).

`numbers` prints what the text of `blocks.html` quotes.
"""

import dataclasses
import importlib
import itertools
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import arviz as az  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")  # files only; the interactive backend rounds figure sizes differently
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from PIL import Image  # noqa: E402

import benchmark_forecasting as bf  # noqa: E402
from benchmark_forecasting.config import (  # noqa: E402
    ALL_MODEL_CONFIGS,
    DATA_CUTOFF,
    MAIN_MODEL,
    MAX_RHAT,
    MIN_TRAIN_POINTS,
    RUN_SUFFIX,
    checked_data_cutoff,
    cutoff_dir,
    cutoff_tag,
    holdout_sampling_for,
    sampling_for,
)

evaluate = importlib.import_module("benchmark_forecasting.evaluate")
fit_mod = importlib.import_module("benchmark_forecasting.fit")
plotting = importlib.import_module("benchmark_forecasting.plotting")

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
PAPER_URL = "https://neurips.cc/virtual/2026/poster/140041"
CODE_URL = "https://github.com/GPAI-Lab/benchmark-forecasting"
CUTOFF_DATE = pd.Timestamp(checked_data_cutoff(DATA_CUTOFF))
TAG = cutoff_tag(CUTOFF_DATE)
if RUN_SUFFIX:
    raise SystemExit("Run without BF_JOINT_CLOCK: the poster reads both runs itself.")
FITS = cutoff_dir(TAG) / "fits"
FITS_CALENDAR = cutoff_dir(TAG).parent / f"{TAG}_calendar" / "fits"
# The eight variants of the sensitivity grid, then the main model on calendar time.
CALENDAR = f"{MAIN_MODEL}, calendar time"
VARIANTS = dict(ALL_MODEL_CONFIGS)
VARIANTS[CALENDAR] = dataclasses.replace(ALL_MODEL_CONFIGS[MAIN_MODEL], clock="calendar")
HOLDOUT_CUTOFF = pd.Timestamp("2025-01-01")  # the paper's temporal holdout
# A full-data fit whose chains did not mix (r-hat above the package's bound, `MAX_RHAT`) is
# compared with nothing: the figure lists the variant without numbers.
TARGET = pd.Timestamp("2030-01-01")
END = pd.Timestamp("2030-03-01")

# The lab's colours, as in benchmark_forecasting.plotting.PlotStyle and poster.css.
NAVY, GOLD, MUTED, GRID = "#0e294c", "#d4af37", "#5b6876", "#dfe5ec"
PAPER = "#faf8f3"  # the poster's background, behind a note written over grid lines
MM = 1 / 25.4  # inches per millimetre
PT_PER_MM = 72 / 25.4

# Text is saved as outlines, so the poster's PDF needs none of these fonts.
plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"]})

# The eight categories shown, (file name, category in the data). Top row of the poster: the
# four that bear on loss of control (AI R&D, autonomous operation, cyber, general autonomy).
PANELS = [
    ("swe", "Autonomous SWE"),
    ("agentic", "Agentic Computer Use"),
    ("cyber", "Cyber"),
    ("agi", "Core AGI Progress"),
    ("biology", "Biology"),
    ("math", "Mathematics"),
    ("reasoning", "General Reasoning"),
    ("domain", "Domain Specific Questions"),
]
LEGEND_COLUMNS = 3

# The model's equations on the accelerating clock (`model._clock`): the argument of the curve is
# k_i times the clock time elapsed since tau_i, the clock's speed exp(gamma y) with y in years
# since 2025, where it runs at calendar speed.
EQUATIONS = {
    "eq_curve": (
        r"\mu_i(t) = \ell_i + (L_i - \ell_i)\left[1 - (1 - \alpha_i)\,"
        r"e^{-k_i\,(g(t) - g(\tau_i))}\right]^{\frac{1}{1-\alpha_i}}"
    ),
    "eq_clock": (
        r"g(t) = \frac{e^{\gamma t} - 1}{\gamma},\qquad "
        r"y_i(t) \sim \mathrm{SkewNormal}\!\left(\mu_i(t),\ \xi_i(t),\ s_i\right)"
    ),
}


# --------------------------------------------------------------------------------------------
# Data and fit
# --------------------------------------------------------------------------------------------


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Scores up to the cutoff, and their top-3 frontier."""
    raw = bf.load_dataset()
    raw = raw[raw["release_date"] <= CUTOFF_DATE].copy()
    return raw, bf.prepare_dataset(raw, top_n=VARIANTS[MAIN_MODEL].top_n)


def fits_dir(name: str) -> Path:
    return FITS_CALENDAR if name == CALENDAR else FITS


def _cached(prepared: pd.DataFrame, cfg, tag: str, samp, folder: Path) -> bool:
    """Whether `bf.fit` would reload this fit: the file name it builds, token by token."""
    name = f"{cfg.slug}_{tag}"
    if samp.target_accept != 0.9:
        name += f"_ta{round(samp.target_accept * 100)}"
    if (samp.draws, samp.tune) != (2000, 1000):
        name += f"_n{samp.draws}t{samp.tune}"
    if samp.seed != 42:
        name += f"_s{samp.seed}"
    if samp.sampler != "pymc":
        name += f"_{samp.sampler}"
    return (folder / f"{name}_d{fit_mod.data_fingerprint(prepared)}.nc").exists()


def sampling(name: str):
    """Sampling settings of a variant on the full data."""
    return sampling_for(VARIANTS[name])


def holdout_sampling(name: str):
    """Sampling settings of a variant's temporal holdout (seed overrides included)."""
    return holdout_sampling_for(VARIANTS[name], f"{HOLDOUT_CUTOFF:%Y-%m-%d}")


def load_fit(data: pd.DataFrame, name: str, *, sample: bool = False):
    """(idata, model) of a variant on the full data; sampled only when `sample` is set."""
    cfg = VARIANTS[name]
    if not sample and not _cached(data, cfg, TAG, sampling(name), fits_dir(name)):
        raise SystemExit(f"No cached fit of {name} in {fits_dir(name)}: run this script "
                         "with `fits` (it samples), alone on the machine.")
    # Loaded even when its chains disagree, so that the figure can say so (`validation_numbers`).
    return bf.fit(data, cfg, sampling(name), cache_tag=TAG, fits_dir=fits_dir(name),
                  require_converged=name == MAIN_MODEL)


def holdout_cached(raw: pd.DataFrame, name: str) -> bool:
    """Whether the temporal holdout of a variant is in the cache (its training set names it)."""
    cfg = VARIANTS[name]
    train = bf.prepare_dataset(raw.loc[raw["release_date"] < HOLDOUT_CUTOFF], top_n=cfg.top_n)
    counts = train.groupby("benchmark")["score"].size()
    train = train.loc[train["benchmark"].isin(counts[counts >= MIN_TRAIN_POINTS].index)]
    return _cached(train, cfg, f"retro_{HOLDOUT_CUTOFF:%Y%m%d}_min{MIN_TRAIN_POINTS}",
                   holdout_sampling(name), fits_dir(name))


def load_holdout(raw: pd.DataFrame, name: str, *, sample: bool = False):
    """Temporal holdout of a variant: trained before `HOLDOUT_CUTOFF`, predicting what follows."""
    cfg = VARIANTS[name]
    if not sample and not holdout_cached(raw, name):
        raise SystemExit(f"No cached holdout of {name} in {fits_dir(name)}: run this script "
                         "with `fits` (it samples), alone on the machine.")
    return bf.temporal_holdout(raw, cutoff_date=HOLDOUT_CUTOFF, cfg=cfg,
                               samp=holdout_sampling(name),
                               min_train_points=MIN_TRAIN_POINTS, fits_dir=fits_dir(name))


def sample_missing(raw: pd.DataFrame, data: pd.DataFrame) -> None:
    for name, cfg in VARIANTS.items():
        if _cached(data, cfg, TAG, sampling(name), fits_dir(name)):
            print(f"cached: {name}")
        else:
            print(f"sampling: {name}")
            idata, _ = load_fit(data, name, sample=True)
            print(f"  done, {bf.n_divergent(idata)} divergent transitions")
        if holdout_cached(raw, name):
            print(f"cached: holdout of {name}")
        else:
            print(f"sampling: holdout of {name}")
            held = load_holdout(raw, name, sample=True)
            print(f"  done, {bf.n_divergent(held)} divergent transitions")


def saturation_draws(idata, data: pd.DataFrame, details: pd.DataFrame) -> pd.DataFrame:
    """Saturation date of every benchmark at every posterior draw, in days since 1970.

    The computation of `evaluate.saturation_dates`, kept per draw so that the share saturated
    can be followed through time, and checked against that function and against
    `evaluate.saturated_proportion`.
    """
    post = idata.posterior
    names = [str(b) for b in post["k"].coords["benchmark"].values]

    def stack(name: str) -> np.ndarray:
        return post[name].stack(sample=("chain", "draw")).transpose("benchmark", "sample").values

    k, tau, alpha = stack("k"), stack("tau"), stack("alpha")
    z_star = -np.log(np.maximum((1.0 - np.power(0.95, 1.0 - alpha)) / (1.0 - alpha), 1e-300))
    starts = data.groupby("benchmark")["release_date"].min().reindex(names)
    t_star = evaluate.crossing_days(post, k, tau, z_star, starts)
    start_days = starts.to_numpy().astype("datetime64[D]").astype(float)
    late = _days("2100-01-01")
    draws = np.clip(np.nan_to_num(start_days[:, None] + t_star, nan=late, posinf=late),
                    _days("1990-01-01"), late)

    table = details.set_index("benchmark").reindex(names)
    for q, col in ((10, "sat_lower"), (90, "sat_upper")):
        got = np.round(np.percentile(draws, q, axis=1)).astype("int64").astype("datetime64[D]")
        if not (got == table[col].to_numpy().astype("datetime64[D]")).all():
            raise ValueError(f"{col} of evaluate.saturation_dates not reproduced.")
    share = (draws <= _days(TARGET)).mean(axis=0)
    headline = evaluate.saturated_proportion(idata, prepared_frontier=data, target_date=TARGET)
    if not np.allclose([np.median(share), *np.percentile(share, [10, 90])],
                       [headline["median"], *headline["ci"]]):
        raise ValueError("Share saturated by 2030 differs from evaluate.saturated_proportion.")
    return pd.DataFrame(draws, index=names)


def bootstrap_rmse(sq_err: dict[str, np.ndarray], groups: np.ndarray, *, n_boot: int = 10_000,
                   seed: int = 0) -> dict[str, dict]:
    """Uncertainty of each variant's held-out RMSE, from a bootstrap over whole benchmarks.

    The held-out scores of one benchmark are strongly dependent, so resampling scores would
    give intervals far too narrow; benchmarks are resampled instead, each replicate weighting
    them by how many times they were drawn (as `plotting.calibration_coverage` does). Every
    variant sees the same replicates, which makes its gap to the main model a paired comparison.
    """
    n_groups = groups.max() + 1
    size = np.bincount(groups, minlength=n_groups).astype(float)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n_groups, np.full(n_groups, 1.0 / n_groups), size=n_boot)
    boot = {name: np.sqrt((weights @ np.bincount(groups, weights=sq, minlength=n_groups))
                          / (weights @ size))
            for name, sq in sq_err.items()}
    out = {}
    for name, draws in boot.items():
        gap = draws - boot[MAIN_MODEL]
        out[name] = {
            "rmse_se": float(draws.std(ddof=1)),
            "rmse_lower": float(np.quantile(draws, 0.025)),
            "rmse_upper": float(np.quantile(draws, 0.975)),
            "rmse_gap_main": float(np.sqrt(sq_err[name].mean())
                                   - np.sqrt(sq_err[MAIN_MODEL].mean())),
            "rmse_gap_lower": float(np.quantile(gap, 0.025)),
            "rmse_gap_upper": float(np.quantile(gap, 0.975)),
        }
    return out


def validation_numbers(raw: pd.DataFrame, data: pd.DataFrame) -> dict:
    """Per variant, in calendar time and from the cached fits: the share saturated by 2030 at
    three thresholds, the cross-validated fit, and the accuracy on the temporal holdout."""
    out, loos, sq_err, labels = {}, {}, {}, None
    for name in VARIANTS:
        idata, _ = load_fit(data, name)
        rhat = az.rhat(idata.posterior)
        row = {"divergent": int(bf.n_divergent(idata)),
               "rhat": max(float(rhat[v].max()) for v in rhat.data_vars)}
        if round(row["rhat"], 2) > MAX_RHAT:
            out[name] = row
            continue
        row |= {
            f"t{round(100 * f)}": evaluate.saturated_proportion(
                idata, prepared_frontier=data, target_date=TARGET, saturation_fraction=f
            )["median"]
            for f in (0.90, 0.95, 0.99)
        }
        loos[name] = az.loo(idata, var_name="y")
        row["pareto_k_bad"] = int((loos[name].pareto_k > 0.7).sum())
        held = load_holdout(raw, name)
        row["holdout_divergent"] = int(bf.n_divergent(held))
        y_pred = held.predictions.stack(sample=("chain", "draw"))["y"].to_numpy()
        y_true = held.predictions["y_true"].to_numpy()
        lo, hi = np.quantile(y_pred, 0.10, axis=1), np.quantile(y_pred, 0.90, axis=1)
        tested = held.predictions["benchmark_label"].to_numpy()
        if labels is None:
            labels = tested
        elif not np.array_equal(tested, labels):
            raise ValueError(f"{name}: the holdout does not test the same scores as the others.")
        sq_err[name] = (y_pred.mean(axis=1) - y_true) ** 2
        row.update(
            n_test=int(len(y_true)), n_test_benchmarks=int(len(np.unique(tested))),
            rmse=float(bf.point_error(held, metric="RMSE")),
            crps=float(bf.crps_score(held)),
            coverage80=float(np.mean((y_true >= lo) & (y_true <= hi))),
            frac_above_interval=float(np.mean(y_true > hi)),
            frac_below_interval=float(np.mean(y_true < lo)),
        )
        out[name] = row
    for name, row in bootstrap_rmse(sq_err, pd.factorize(labels)[0]).items():
        out[name].update(row)
    ranking = az.compare(loos)
    for name in loos:
        out[name].update(
            elpd=float(ranking.loc[name, "elpd_loo"]),
            # az.compare gives the distance to the best model; signed here, so worse is negative.
            elpd_diff=-float(ranking.loc[name, "elpd_diff"]), dse=float(ranking.loc[name, "dse"]),
            weight=float(ranking.loc[name, "weight"]),
        )
    return out


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------


def _save(fig, name: str, folder: Path = FIG) -> None:
    """SVG for the poster (text as outlines), PNG to look at."""
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.svg")
    fig.savefig(folder / f"{name}.png", dpi=60, facecolor="white")
    plt.close(fig)
    print("wrote", name)


def _days(ts) -> float:
    return float(np.datetime64(pd.Timestamp(ts), "D").astype(int))


def share_over_time(draws: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Posterior median and 80% interval of the share of benchmarks saturated by each date."""
    values = draws.to_numpy()
    rows = []
    for d in dates:
        share = (values <= _days(d)).mean(axis=0)
        rows.append((np.median(share), *np.percentile(share, [10, 90])))
    return pd.DataFrame(rows, index=dates, columns=["median", "lower", "upper"])


def equations(items: dict[str, str], folder: Path = FIG) -> None:
    """Model equations typeset by LaTeX in the lab's navy, as SVG outlines."""
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for name, tex in items.items():
            source = (
                "\\documentclass[border=1pt]{standalone}\n"
                "\\usepackage{amsmath,amssymb,xcolor}\n"
                "\\definecolor{navy}{HTML}{0E294C}\n"
                f"\\begin{{document}}\\color{{navy}}$\\displaystyle {tex}$\\end{{document}}\n"
            )
            (Path(tmp) / f"{name}.tex").write_text(source)
            subprocess.run(["pdflatex", "-interaction=batchmode", f"{name}.tex"], cwd=tmp,
                           check=True, stdout=subprocess.DEVNULL)
            subprocess.run(["pdftocairo", "-svg", f"{tmp}/{name}.pdf",
                            str(folder / f"{name}.svg")], check=True)
    print("typeset", len(items), "equations")


def qr_codes() -> None:
    """QR codes to the paper's NeurIPS page and to the repository."""
    import segno  # only here: `uv run --with segno`

    for name, url in (("qr_paper", PAPER_URL), ("qr_code", CODE_URL)):
        segno.make(url, error="q").save(str(FIG / f"{name}.svg"), dark=NAVY, light=None,
                                         border=0, xmldecl=False, svgns=True, scale=10)
    print("wrote QR codes")


# --------------------------------------------------------------------------------------------
# One category of trajectories
# --------------------------------------------------------------------------------------------


def panel(name: str, category: str, data: pd.DataFrame, forecast: pd.DataFrame,
          baselines: pd.DataFrame, style, *, width: float, plot_height: float,
          legend_rows: int, base: float = 21.0, legend_size: float = 15.5) -> None:
    """Observed frontier, posterior mean and 80% band of each benchmark of a category.

    Drawn with the package's own helpers, so the curves, colours and baseline markers are the
    paper's; the legend goes under the axes, in `legend_rows` rows of `LEGEND_COLUMNS` entries,
    so that panels of one poster row share their height whatever the number of benchmarks.
    """
    observed = data.loc[data["category"] == category]
    preds = forecast.loc[forecast["category"] == category]
    order = [b for b in plotting._benchmark_plot_order(observed, preds)
             if (observed["benchmark"].astype(str) == b).any()]
    if len(order) > legend_rows * LEGEND_COLUMNS:
        raise ValueError(f"{category}: {len(order)} benchmarks do not fit {legend_rows} rows.")
    colours = dict(zip(order, itertools.cycle(style.palette)))

    row = legend_size * 1.42 / PT_PER_MM  # legend row pitch in millimetres
    left, right, top, ticks = 22.0, 8.0, 3.0, 11.5
    legend_h = legend_rows * row + 1.5
    height = top + plot_height + ticks + legend_h
    fig = plt.figure(figsize=(width * MM, height * MM))
    ax = fig.add_axes([left / width, (legend_h + ticks) / height, (width - left - right) / width,
                       plot_height / height])

    for bench in order:
        colour = colours[bench]
        obs_b = observed.loc[observed["benchmark"] == bench]
        preds_b = preds.loc[preds["benchmark"] == bench]
        plotting._plot_datapoints(ax, obs_b, color=colour, size=(base * 0.42) ** 2, alpha=0.45,
                                  zorder=1)
        plotting._plot_forecast_with_split_style(
            ax, preds_b, color=colour,
            last_observed_date=pd.to_datetime(obs_b["release_date"].max()), label=bench,
            ci_alpha=0.18, observed_alpha=0.9, forecast_alpha=0.6, linewidth=base * 0.17,
            dash_style=(5, (3.2, 1.8)), zorder=2,
        )
        plotting._plot_baseline_points(
            ax, baselines.loc[baselines["benchmark"] == bench], preds_b, end_date=TARGET,
            color=colour, size=(base * 0.95) ** 2, zorder=3,
            date_offset=style.baseline_date_offset,
        )
    ax.axvline(CUTOFF_DATE, color=GOLD, lw=2.4, zorder=0.5)

    # From the year of the category's first score; the axis starts a little before it so that
    # the first year label does not sit under the 0% of the other axis.
    first = pd.to_datetime(observed["release_date"].min())
    x0 = pd.Timestamp(year=max(first.year, 2019), month=1, day=1)
    span = END.year - x0.year
    ax.set_xlim(x0 - pd.Timedelta(days=30 * span // 2 + 20), END)
    ax.xaxis.set_major_locator(mdates.YearLocator(2 if span > 6 else 1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylim(0.0, 1.04)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "", "50%", "", "100%"])
    ax.tick_params(axis="both", labelsize=base, colors=MUTED, length=0, pad=base * 0.25)
    ax.grid(True, color=GRID, lw=1.0, alpha=1.0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c5ccd4")

    handles = [Line2D([0], [0], color=colours[b], lw=base * 0.26, solid_capstyle="round")
               for b in order]
    labels = [style._legend_label(b).replace("\n", " ") for b in order]
    legend = fig.legend(
        handles, labels, loc="upper left", ncol=LEGEND_COLUMNS, mode="expand",
        bbox_to_anchor=(1.5 / width, 0.0, (width - 3.0) / width, (legend_h - 0.5) / height),
        fontsize=legend_size, frameon=False, handlelength=1.0, handletextpad=0.45,
        columnspacing=0.8, labelspacing=0.3, borderpad=0.0, borderaxespad=0.0,
    )
    for text in legend.get_texts():
        text.set_color(NAVY)
    _save(fig, name, FIG)


def thumbnail(category: str, title: str, data: pd.DataFrame, forecast: pd.DataFrame,
              baselines: pd.DataFrame, style, *, scale: int = 4) -> None:
    """The thumbnail neurips.cc shows beside the paper: one category of trajectories, as in the
    paper's figures, at exactly 320 x 256 px (the site's size). Drawn at `scale` times that size,
    then reduced, so that thin lines keep smooth edges."""
    fig = plt.figure(figsize=(3.2, 2.56), dpi=100 * scale)
    fig.patch.set_facecolor(PAPER)
    ax = fig.add_axes([0.13, 0.11, 0.84, 0.75])
    ax.set_facecolor(PAPER)
    observed = data.loc[data["category"] == category]
    preds = forecast.loc[forecast["category"] == category]
    order = [b for b in plotting._benchmark_plot_order(observed, preds)
             if (observed["benchmark"].astype(str) == b).any()]
    colours = dict(zip(order, itertools.cycle(style.palette)))
    for bench in order:
        obs_b = observed.loc[observed["benchmark"] == bench]
        preds_b = preds.loc[preds["benchmark"] == bench]
        plotting._plot_datapoints(ax, obs_b, color=colours[bench], size=5, alpha=0.5, zorder=1)
        plotting._plot_forecast_with_split_style(
            ax, preds_b, color=colours[bench],
            last_observed_date=pd.to_datetime(obs_b["release_date"].max()), label=bench,
            ci_alpha=0.18, observed_alpha=0.95, forecast_alpha=0.7, linewidth=1.3,
            dash_style=(2, (2.5, 1.4)), zorder=2,
        )
        plotting._plot_baseline_points(
            ax, baselines.loc[baselines["benchmark"] == bench], preds_b, end_date=TARGET,
            color=colours[bench], size=30, zorder=3, date_offset=style.baseline_date_offset,
        )
    ax.axvline(CUTOFF_DATE, color=GOLD, lw=1.6, zorder=0.5)
    # Starts in May 2021, so that the label of 2022 clears the 0% of the other axis.
    ax.set_xlim(pd.Timestamp("2021-05-01"), END)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylim(0.0, 1.04)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0%", "50%", "100%"])
    ax.tick_params(labelsize=7.5, colors=MUTED, length=0, pad=2)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c5ccd4")
    fig.text(0.03, 0.935, title, ha="left", va="center", fontsize=10.5, fontweight="bold",
             color=NAVY)
    path = FIG / "thumbnail.png"
    fig.savefig(path, dpi=100 * scale, facecolor=PAPER)
    plt.close(fig)
    Image.open(path).convert("RGB").resize((320, 256), Image.LANCZOS).save(path, optimize=True)
    print("wrote thumbnail")


# --------------------------------------------------------------------------------------------
# Validation in one figure
# --------------------------------------------------------------------------------------------


SHORT = {"Harvey": "Harvey", "Logistic": "Logistic", "Joint": "joint", "Independent": "indep.",
         "(skew)": "skew", "(normal)": "normal"}


def label(name: str) -> str:
    """Row label of a variant: 'Harvey · joint · skew', or the main model without its clock."""
    if name == CALENDAR:
        return "same, without the clock"
    return " · ".join(SHORT[w] for w in name.split())


def validation(name: str, numbers: dict, *, width: float, base: float = 23.0) -> None:
    """The 8 variants on cross-validated fit and held-out error, each with a whisker of one
    standard error, above the main model's held-out scores against its 80% interval."""
    # The main model, then its calendar-time version right under it, then the other variants.
    variants = [MAIN_MODEL, CALENDAR] + [v for v in VARIANTS if v not in (MAIN_MODEL, CALENDAR)]
    sound = [v for v in variants if "elpd" in numbers[v]]
    best = max(sound, key=lambda v: numbers[v]["elpd"])
    left, right, between = 97.0, 5.0, 13.0
    head, row_h, axis, note_h, gap, key, bar = 17.0, 9.2, 11.5, 7.0, 5.0, 10.0, 12.2
    rows = len(variants) * row_h
    height = head + rows + axis + note_h + gap + key + bar + 1.0
    panel_w = (width - left - right - between) / 2
    fig = plt.figure(figsize=(width * MM, height * MM))
    y_axes = (height - head - rows) / height

    def panel(x_mm: float, title: str, note: str):
        ax = fig.add_axes([x_mm / width, y_axes, panel_w / width, rows / height])
        fig.text(x_mm / width, 1 - 4.5 / height, title, ha="left", va="center",
                 fontsize=base * 0.9, fontweight="bold")
        fig.text(x_mm / width, 1 - 11.5 / height, note, ha="left", va="center",
                 fontsize=base * 0.76, color=MUTED)
        ax.set_ylim(len(variants) - 0.5, -0.5)
        ax.set_yticks([])
        ax.grid(axis="x", color=GRID, lw=1.0)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=base * 0.25, labelsize=base * 0.85, colors=MUTED)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#c5ccd4")
        return ax

    for i, v in enumerate(variants):
        main = v == MAIN_MODEL
        y_row = (height - head - (i + 0.5) * row_h) / height
        fig.text((left - 4) / width, y_row, label(v),
                 ha="right", va="center", fontsize=base * 0.88,
                 fontweight="bold" if main else "normal", color=NAVY if main else MUTED)
        if v not in sound:
            fig.text((left + 2) / width, y_row, "did not converge on this data", ha="left",
                     va="center", fontsize=base * 0.8, fontstyle="italic", color=MUTED,
                     bbox={"facecolor": PAPER, "edgecolor": "none", "pad": 2.0}, zorder=10)

    # --- Cross-validated fit: LOO-ELPD, as a distance to the best variant -------------------
    ax = panel(left, "Cross-validated fit", "LOO-ELPD, gap to the best")
    diffs = np.array([numbers[v].get("elpd_diff", np.nan) for v in variants])
    for i, v in enumerate(variants):
        colour = GOLD if v == MAIN_MODEL else NAVY
        if v not in sound:
            continue
        if v == best:
            ax.scatter([0], [i], s=(base * 0.6) ** 2, facecolor=colour, edgecolor=NAVY,
                       linewidth=2.0, zorder=4, clip_on=False)
            ax.text(np.nanmin(diffs) * 0.06, i, "best", ha="right", va="center",
                    fontsize=base * 0.85, fontweight="bold")
            continue
        ax.barh(i, diffs[i], height=0.62, color=colour, lw=0, zorder=3)
        ax.plot([diffs[i] - numbers[v]["dse"], diffs[i] + numbers[v]["dse"]], [i, i],
                color="#8b97a6", lw=2.2, zorder=4, solid_capstyle="butt")
        ax.text(diffs[i] - numbers[v]["dse"] + np.nanmin(diffs) * 0.03, i,
                f"\u2212{-diffs[i]:.0f}",
                ha="right", va="center", fontsize=base * 0.85, color=NAVY)
    lowest = np.nanmin(diffs)
    ax.set_xlim(lowest * 1.42, 0)
    step = 100 if lowest < -150 else 50
    ticks = np.arange(0, lowest * 1.42, -step)
    ax.set_xticks(ticks)
    ax.set_xticklabels(["0" if t == 0 else f"\u2212{-t:.0f}" for t in ticks])

    # --- Held-out error: RMSE of the posterior predictive mean, in score points -------------
    year = HOLDOUT_CUTOFF.year
    ax2 = panel(left + panel_w + between, "Held-out error", f"RMSE in points, {year} holdout")
    rmse = np.array([100 * numbers[v].get("rmse", np.nan) for v in variants])
    se = np.array([100 * numbers[v].get("rmse_se", np.nan) for v in variants])
    reach = np.nanmax(rmse + se)
    for i, v in enumerate(variants):
        if v not in sound:
            continue
        ax2.barh(i, rmse[i], height=0.62, color=GOLD if v == MAIN_MODEL else NAVY, lw=0,
                 zorder=3)
        ax2.plot([rmse[i] - se[i], rmse[i] + se[i]], [i, i], color="#8b97a6", lw=2.2, zorder=4,
                 solid_capstyle="butt")
        ax2.text(rmse[i] + se[i] + reach * 0.025, i, f"{rmse[i]:.1f}", ha="left", va="center",
                 fontsize=base * 0.85, color=NAVY,
                 fontweight="bold" if v == MAIN_MODEL else "normal")
    ax2.set_xlim(0, reach * 1.22)
    ax2.set_xticks(np.arange(0, reach * 1.22, 5))
    # One line for both panels: the LOO whisker is the standard error of the gap (az.compare's
    # dse), the RMSE whisker the bootstrap standard error over the held-out benchmarks.
    # It sits in the label column, clear of both axes' tick labels.
    fig.text((left - 4) / width, (height - head - rows - axis - note_h / 2) / height,
             "Whiskers: \u00b1 1 standard error",
             ha="right", va="center", fontsize=base * 0.76, color=MUTED)

    # --- Held-out scores of the main model against its 80% interval ---------------------------
    ours = numbers[MAIN_MODEL]
    ax3 = fig.add_axes([left / width, 1.0 / height, (width - left - right) / width, bar / height])
    widths = {"below": ours["frac_below_interval"], "above": ours["frac_above_interval"]}
    widths["inside"] = 1 - widths["below"] - widths["above"]
    x = 0.0
    for part, colour, ink in (("below", "#b9c3cf", NAVY), ("inside", NAVY, "white"),
                              ("above", GOLD, NAVY)):
        w = 100 * widths[part]
        ax3.barh(0, w, left=x, height=0.66, color=colour, lw=0)
        if w >= 5:
            ax3.text(x + w / 2, 0, f"{w:.0f}%", ha="center", va="center", fontsize=base * 0.9,
                     fontweight="bold", color=ink)
        x += w
    ax3.set_xlim(0, 100)
    ax3.set_ylim(0.5, -0.5)
    ax3.axis("off")
    fig.text((left - 4) / width, (1.0 + bar / 2) / height, f"Trained before {year}", ha="right",
             va="center", fontsize=base * 0.88, fontweight="bold")
    y = (1.0 + bar + key / 2) / height
    fig.text(4 / width, y, "Held-out scores", ha="left", va="center", fontsize=base * 0.9,
             fontweight="bold")
    x = left
    for text, colour in (("below", "#b9c3cf"), ("in our 80% interval", NAVY), ("above", GOLD)):
        fig.add_artist(plt.Rectangle((x / width, y - 2.5 / height), 5.0 / width, 5.0 / height,
                                     color=colour, transform=fig.transFigure, lw=0))
        fig.text((x + 7) / width, y, text, ha="left", va="center", fontsize=base * 0.85,
                 color=MUTED)
        x += 7 + base * 0.85 * 0.5 * len(text) / PT_PER_MM + 8
    print(f"  validation figure: {height:.0f} mm high")
    _save(fig, name, FIG)


# --------------------------------------------------------------------------------------------
# Numbers quoted in the text
# --------------------------------------------------------------------------------------------


def numbers(idata, data, baselines, details, shares, checks) -> None:
    post = idata.posterior
    print(f"benchmarks: {details.shape[0]}, categories: {details.category.nunique()}, "
          f"frontier points: {len(data)}")
    for ts in (CUTOFF_DATE, "2028-01-01", "2029-01-01", TARGET):
        r = shares.loc[pd.Timestamp(ts)]
        print(f"  share saturated by {pd.Timestamp(ts).date()}: {100 * r['median']:.1f}% "
              f"[{100 * r['lower']:.1f}, {100 * r['upper']:.1f}]")
    print(f"  late end of own 80% interval before 2030: "
          f"{(details.sat_upper < TARGET).sum()} of {len(details)}")
    alpha_mu = post["alpha_raw_mu"].values.ravel() + 1
    print(f"  alpha_mu: mean {alpha_mu.mean():.2f}, median {np.median(alpha_mu):.2f}")
    for cat, sub in details.groupby("category"):
        last = sub.sort_values("sat_median").tail(2)
        print(f"  {cat:32s} n={len(sub):2d}  latest: "
              + "; ".join(f"{r.benchmark} {r.sat_median:%Y-%m-%d}" for r in last.itertuples()))
    groups = baselines[baselines.benchmark.isin(details.benchmark)]
    print(f"  benchmarks with a human baseline: {groups.benchmark.nunique()}")
    if checks is None:
        return
    table = pd.DataFrame(checks).T
    shares = 100 * table[["t90", "t95", "t99"]]
    print(shares.round(1).to_string())
    print(f"  lowest cell {shares.min().min():.1f}%, lowest at 95% {shares.t95.min():.1f}%")
    print(table[["divergent", "rhat", "elpd", "elpd_diff", "dse", "weight", "pareto_k_bad"]]
          .round(3).to_string())
    print(table[["holdout_divergent", "n_test", "rmse", "crps", "coverage80",
                 "frac_above_interval", "frac_below_interval"]].round(4).to_string())
    print("  held-out RMSE in points, bootstrap over the "
          f"{int(table.n_test_benchmarks.max())} benchmarks (gap: to the main model, paired)")
    print((100 * table[["rmse", "rmse_se", "rmse_lower", "rmse_upper", "rmse_gap_main",
                        "rmse_gap_lower", "rmse_gap_upper"]].astype(float)).round(2).to_string())


def main() -> None:
    args = set(sys.argv[1:])
    if "qr" in args:
        qr_codes()
        return
    raw, data = load_data()
    if "fits" in args:
        sample_missing(raw, data)
        return
    figures = {"panels", "thumbnail", "validation", "equations"}
    wanted = args & figures or figures
    idata, model = load_fit(data, MAIN_MODEL)
    details = evaluate.saturation_dates(idata, prepared_frontier=data)
    baselines = bf.load_baselines()
    draws = saturation_draws(idata, data, details)
    # Monthly, plus the cutoff day itself: the share "already saturated" is read there.
    dates = pd.date_range("2021-10-01", "2030-07-01", freq="MS").union([CUTOFF_DATE])
    shares = share_over_time(draws, dates)
    checks = None
    if "validation" in wanted:
        stored = FIG / "validation.json"
        if "refresh" in args or not stored.exists():
            FIG.mkdir(parents=True, exist_ok=True)
            stored.write_text(json.dumps(validation_numbers(raw, data), indent=1))
        checks = json.loads(stored.read_text())
    numbers(idata, data, baselines, details, shares, checks)
    saturated = (draws.to_numpy() <= _days(TARGET)).sum(axis=0)
    print(f"  benchmarks saturated by {TARGET.date()}: median {np.median(saturated):.0f}, "
          f"80% interval {np.percentile(saturated, 10):.0f}-{np.percentile(saturated, 90):.0f}, "
          f"95% interval {np.percentile(saturated, 2.5):.0f}-{np.percentile(saturated, 97.5):.0f}")
    if "numbers" in args:
        return
    style = plotting.PlotStyle(language="en", document_type="paper")
    plt.rcParams.update({"svg.fonttype": "path", "text.color": NAVY, "axes.edgecolor": NAVY,
                         "figure.facecolor": "none", "axes.facecolor": "none",
                         "axes.grid": False})
    if wanted & {"panels", "thumbnail"}:
        forecast = bf.generate_forecast(idata, model, prepared_frontier=data, end_date=END,
                                        n_points=250, ci_level=0.8)
    if "thumbnail" in wanted:
        thumbnail("Mathematics", "Mathematics benchmarks", data, forecast, baselines, style)
    if "panels" in wanted:
        for i, (name, category) in enumerate(PANELS):
            panel(f"panel_{name}", category, data, forecast, baselines, style, width=243.5,
                  plot_height=160, legend_rows=6 if i < 4 else 4)
    if "validation" in wanted:
        validation("validation", checks, width=296, base=25.0)
    if "equations" in wanted:
        equations(EQUATIONS, folder=FIG)


if __name__ == "__main__":
    main()
