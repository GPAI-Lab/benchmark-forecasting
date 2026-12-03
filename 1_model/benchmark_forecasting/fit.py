"""MCMC fitting with a cache keyed on the model slug and a fingerprint of the fitted data."""

import hashlib
import os
import re
from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm

from benchmark_forecasting.config import (
    FITS_SUBDIR,
    MAX_RHAT,
    ModelConfig,
    SamplingConfig,
    cutoff_dir,
)
from benchmark_forecasting.data import prepare_dataset
from benchmark_forecasting.model import build_model, sampler_initvals


def data_fingerprint(prepared: pd.DataFrame) -> str:
    """Short hash of the fitted observations, of the asymptote inputs (baselines, ceilings) and
    of the centre of the prior on the inflection date (`days_mid`), so a retrodiction whose
    training window changed the prior does not reload a cache fitted under another one."""
    cols = ["benchmark", "release_date", "score"]
    cols += [c for c in ("lower_bound", "human_max", "ceiling", "days_mid")
             if c in prepared.columns]
    key = prepared[cols].copy()
    key["release_date"] = pd.to_datetime(key["release_date"]).dt.strftime("%Y-%m-%d")
    for c in cols[2:]:
        key[c] = pd.to_numeric(key[c], errors="coerce").astype(float).round(6)
    payload = key.sort_values(cols[:3]).to_csv(index=False)
    return hashlib.md5(payload.encode()).hexdigest()[:6]


# One draw in four is kept, so the caches take a quarter of the disk. It is not free: nutpie's
# draws are nearly independent (the kept ones autocorrelate by about 0.02), so the parameters
# that mix well lose most of their effective sample size; the slow hyperparameters, which set a
# fit's smallest ESS, lose little. What is left is enough: bulk ESS >= 566 and tail ESS >= 279
# over 2,000 kept draws, and the saturation dates of two chains against the other two differ by
# a few days at the median.
SAVE_THIN = 4

# The caches store the posterior and the pointwise log-likelihood in float32, half the disk of
# float64. The rounding (relative 6e-8) is far below the Monte Carlo error of anything read off a
# fit; `widen_idata` turns them back into float64 on load, so every computation downstream (the
# Harvey inversion near alpha = 1, 1 - L near 1, the clock's exponential, PSIS) runs in float64.
STORE_DTYPE = np.float32
STORE_GROUPS = ("posterior", "log_likelihood")


def thin_idata(idata: az.InferenceData, thin: int = SAVE_THIN) -> az.InferenceData:
    """Keep one draw in `thin` in every group indexed by draw, once.

    The divergences counted over every sampled draw are kept in ``sample_stats.attrs``
    (`n_divergent_sampled`, with `n_draws_sampled` and `thin`), since a count over the kept draws
    would be about a quarter of it; `n_divergent` reads them. A fit already thinned is returned
    as it is.
    """
    stats = idata.sample_stats if "sample_stats" in idata.groups() else None
    if thin <= 1 or (stats is not None and "thin" in stats.attrs):
        return idata
    full = {"thin": thin, "n_draws_sampled": int(idata.posterior.sizes["chain"]
                                                 * idata.posterior.sizes["draw"])}
    if stats is not None and "diverging" in stats:
        full["n_divergent_sampled"] = int(stats["diverging"].sum())
    groups = {}
    for name in idata.groups():
        ds = idata[name]
        groups[name] = ds.isel(draw=slice(None, None, thin)) if "draw" in ds.dims else ds
    thinned = az.InferenceData(**groups)
    if "sample_stats" in thinned.groups():
        thinned.sample_stats.attrs.update(full)
    return thinned


def n_divergent(idata: az.InferenceData) -> int:
    """Divergent transitions over every sampled draw, thinned or not; -1 without the stat."""
    stats = idata.sample_stats if "sample_stats" in idata.groups() else None
    if stats is None or "diverging" not in stats:
        return -1
    return int(stats.attrs.get("n_divergent_sampled", stats["diverging"].sum()))


class ConvergenceError(RuntimeError):
    """A fit whose chains disagree (r-hat above the threshold) was about to be used."""


def convergence(idata: az.InferenceData) -> dict:
    """How well the chains of a fit agree: the largest r-hat over every posterior variable
    (rank-normalised split r-hat, `az.rhat`), the variable that carries it, the divergent
    transitions over every sampled draw (`n_divergent`) and their share of those draws.

    A variable that never moves (the asymptote of a pinned benchmark) has no r-hat and is
    skipped; with fewer than four kept draws per chain no variable has one, and `max_rhat` is
    NaN.
    """
    rhat = az.rhat(idata.posterior)
    worst = {v: float(rhat[v].max(skipna=True)) for v in rhat.data_vars}
    worst = {v: r for v, r in worst.items() if np.isfinite(r)}
    var = max(worst, key=worst.get) if worst else ""
    n_div = n_divergent(idata)
    stats = idata.sample_stats if "sample_stats" in idata.groups() else None
    n_draws = int(idata.posterior.sizes["chain"] * idata.posterior.sizes["draw"])
    if stats is not None:
        n_draws = int(stats.attrs.get("n_draws_sampled", n_draws))
    return {"max_rhat": worst.get(var, float("nan")), "max_rhat_var": var, "n_divergent": n_div,
            "n_draws": n_draws, "divergent_share": n_div / n_draws if n_div >= 0 else float("nan")}


def check_convergence(idata: az.InferenceData, label: str, *, max_rhat: float = MAX_RHAT,
                      require: bool = True) -> dict:
    """Print the convergence line of a fit and stop on one whose chains disagree.

    Raises `ConvergenceError` when the largest r-hat exceeds `max_rhat`, or cannot be computed:
    such a fit is not a sample of the posterior, and nothing computed from it (saturation
    shares, LOO, figures) means anything. On 2026-11-18 a sensitivity variant with three chains
    of four stuck near the starting point (r-hat 3.5, LOO-ELPD -38,988 against about 2,500 for
    the seven others) went into the sensitivity table, the LOO comparison and its figures without
    a word. The r-hat is compared at two decimals, the precision the paper prints it at and about
    what 2,000 kept draws resolve. With `require=False` the fit is only flagged, for diagnosis.
    A fit whose cache name contains one of the comma-separated fragments of the environment
    variable `BF_ALLOW_NONCONVERGED` is flagged and used anyway: for a run that must finish while
    a known refusal waits for a decision, naming that fit alone and no other, which still stops
    the run. Returns `convergence(idata)`.
    """
    diag = convergence(idata)
    line = (f"r-hat max {diag['max_rhat']:.3f} ({diag['max_rhat_var'] or 'too few draws'}), "
            f"{diag['n_divergent']:,} divergent of {diag['n_draws']:,} draws "
            f"({diag['divergent_share']:.1%})")
    if round(diag["max_rhat"], 2) <= max_rhat:  # False for NaN
        print(f"  Convergence: {line}")
        return diag
    message = (f"{label} has NOT CONVERGED: {line}; r-hat must stay at or below {max_rhat}. "
               "Sample it again (delete its cache, or change the model or the sampling settings) "
               "before using any number of this fit; `require_converged=False` loads it for "
               "diagnosis.")
    print("\n" + "!" * 100 + f"\n  {message}\n" + "!" * 100 + "\n", flush=True)
    fragments = os.environ.get("BF_ALLOW_NONCONVERGED", "").split(",")
    allowed = [a for a in fragments if a and a in label]
    if require and allowed:
        print(f"  USED ANYWAY, named in BF_ALLOW_NONCONVERGED ({allowed[0]}): every number of "
              f"{label} comes from chains that disagree.\n", flush=True)
        return diag
    if require:
        raise ConvergenceError(message)
    return diag


def _cast_floats(idata: az.InferenceData, groups, src, dst) -> az.InferenceData:
    """`idata` with the `src` floating variables of `groups` cast to `dst`; the same object when
    there is none, so a caller can tell whether anything changed."""
    out, changed = {}, False
    for name in idata.groups():
        ds = idata[name]
        if name in groups:
            cast = {v: ds[v].astype(dst) for v in ds.data_vars if ds[v].dtype == src}
            if cast:
                ds = ds.assign(cast)  # keeps the group's attrs (thinning, sampler)
                changed = True
        out[name] = ds
    return az.InferenceData(**out) if changed else idata


def compact_idata(idata: az.InferenceData) -> az.InferenceData:
    """The posterior and log-likelihood in `STORE_DTYPE`, as a cache stores them."""
    return _cast_floats(idata, STORE_GROUPS, np.float64, STORE_DTYPE)


def widen_idata(idata: az.InferenceData) -> az.InferenceData:
    """Every float32 variable back in float64, so nothing downstream computes in float32.

    The Harvey shape is stored twice, `alpha_raw` and the deterministic `alpha = alpha_raw + 1`.
    Near alpha = 1, float32 keeps the small `alpha_raw` but rounds `alpha` to exactly 1 (its
    spacing there is 1.2e-7; draws of alpha_raw go down to 1e-10), where the curve's exponent
    1 / (1 - alpha) is infinite: posterior predictive draws and saturation dates turned NaN on
    8 of 25,000 draws of the 2025 holdout. `alpha` is therefore rebuilt in float64 from
    `alpha_raw`, which also mends caches already written.
    """
    out = _cast_floats(idata, idata.groups(), np.float32, np.float64)
    if out is not idata and "posterior" in out.groups():
        post = out.posterior
        if "alpha" in post and "alpha_raw" in post:
            out.posterior = post.assign(alpha=post["alpha_raw"] + 1.0)
    return out


def thin_cached_fits(fits_dir: Path, thin: int = SAVE_THIN) -> list[Path]:
    """Thin and compact (`compact_idata`) every cache of `fits_dir` that is not yet, in place
    (written to a temporary file, then swapped in, so a reader never sees a half-written cache).
    Returns the rewritten files."""
    done = []
    for path in sorted(Path(fits_dir).glob("*.nc")):
        if _cache_stem(path) is None:
            continue
        idata = az.from_netcdf(str(path))
        thinned = compact_idata(thin_idata(idata, thin))
        if thinned is idata:
            continue
        thinned.load()
        mtime = path.stat().st_mtime
        tmp = path.with_suffix(".nc.tmp")
        thinned.to_netcdf(str(tmp))
        os.replace(tmp, path)
        os.utime(path, (mtime, mtime))  # thinning is not a use, `prune_stale_fits` reads this
        done.append(path)
    return done


def _cache_stem(path: Path) -> str | None:
    """The cache name without its data fingerprint, or None if `path` is not a cache file."""
    m = re.fullmatch(r"(.+)_d[0-9a-f]+\.nc", path.name)
    return m.group(1) if m else None


def prune_stale_fits(fits_dir: Path, *, dry_run: bool = False) -> list[Path]:
    """Delete the caches no data can reload: per fit (the cache name without its fingerprint),
    every file but the last used one.

    The fingerprint changes with the fitted data and the data only moves forward, so of the
    files one fit left over successive data refreshes only the last used can match the current
    data; the others are never read again (9.8 GB of 23 at cutoff 2026-10-01). `fit` touches a
    cache when it reloads it, so the modification time is the last use. A fit no longer run at
    all keeps its last file. Returns the deleted (or, with `dry_run`, deletable) files.
    """
    by_stem: dict[str, list[Path]] = {}
    for path in Path(fits_dir).glob("*.nc"):
        stem = _cache_stem(path)
        if stem is not None:
            by_stem.setdefault(stem, []).append(path)
    stale = []
    for paths in by_stem.values():
        paths.sort(key=lambda q: q.stat().st_mtime, reverse=True)
        stale += paths[1:]
    if not dry_run:
        for path in stale:
            path.unlink()
    return sorted(stale)


def fit(
    prepared: pd.DataFrame,
    cfg: ModelConfig,
    samp: SamplingConfig,
    *,
    cache_tag: str | None = None,
    use_cache: bool = True,
    fits_dir: Path | None = None,
    require_converged: bool = True,
) -> tuple[az.InferenceData, pm.Model]:
    """Fit the model and return (idata, model).

    Parameters
    ----------
    cache_tag : optional label appended to the slug for the NetCDF filename.
        The name always ends with ``_d<hash>``, a fingerprint of the fitted data, and carries
        the sampling settings that differ from the defaults (``_ta95`` for the acceptance
        target, ``_n<draws>t<tune>``, ``_s<seed>`` and ``_nutpie`` for any sampler but PyMC's),
        so a cache is only reused for the same data, model and sampling:
        ``{fits_dir}/{cfg.slug}[_{cache_tag}][_ta95][_n..t..][_s..][_nutpie]_d{hash}.nc``.
    use_cache : if *True* (default), load from ``fits_dir`` if the file exists,
        and save there after sampling, deleting the same fit's caches of older data (other
        fingerprints, see `prune_stale_fits`).  Set to *False* to force re-fitting.
    fits_dir : the cache folder, normally the run's ``3_outputs/<cutoff>/fits/``
        (``config.cutoff_dir(tag) / config.FITS_SUBDIR``); defaults to the no-cutoff one.
    require_converged : if *True* (default), a fit whose largest r-hat exceeds
        ``config.MAX_RHAT`` raises `ConvergenceError`, sampled or reloaded (`check_convergence`;
        a sampled one is cached first, so it can be inspected). *False* only flags it.
    """
    fits_dir = Path(fits_dir) if fits_dir is not None else cutoff_dir(None) / FITS_SUBDIR
    model = build_model(prepared, cfg)

    # --- cache path ---
    # The filename carries a fingerprint of the fitted observations: a cache is only
    # reused for the exact same data.  Without it, a retrodiction fit computed on an
    # older dataset would be silently reloaded after a data refresh (the cutoff tag
    # alone does not change when the underlying files do).
    fname = cfg.slug if cache_tag is None else f"{cfg.slug}_{cache_tag}"
    if samp.target_accept != 0.9:
        # A tighter acceptance target changes the posterior draws, so it names the cache too.
        fname = f"{fname}_ta{round(samp.target_accept * 100)}"
    if (samp.draws, samp.tune) != (2000, 1000):
        fname = f"{fname}_n{samp.draws}t{samp.tune}"
    if samp.seed != 42:
        fname = f"{fname}_s{samp.seed}"
    if samp.sampler != "pymc":
        # The draws depend on the sampler; a PyMC-era cache keeps its name.
        fname = f"{fname}_{samp.sampler}"
    fname = f"{fname}_d{data_fingerprint(prepared)}"
    cache_path = fits_dir / f"{fname}.nc"

    if use_cache and cache_path.exists():
        print(f"  Loading cached fit: {cache_path}")
        # thin_idata: a cache from before SAVE_THIN
        idata = widen_idata(thin_idata(az.from_netcdf(str(cache_path))))
        os.utime(cache_path)  # mark it used, for `prune_stale_fits`
        check_convergence(idata, cache_path.name, require=require_converged)
        return idata, model

    if samp.sampler == "nutpie":
        import nutpie
        # pm.sample(nuts_sampler="nutpie") drops `initvals`, which the truncated L_raw needs;
        # nutpie takes them as `initial_points`. No jitter, like PyMC's adapt_diag: with
        # nutpie's default U(-1, 1) jitter on every transformed value, three of four chains of
        # the Harvey joint skew fit started where the step size collapsed to 1e-4 and every
        # draw diverged (2026-10-01).
        compiled = nutpie.compile_pymc_model(model, initial_points=sampler_initvals(prepared, cfg),
                                             jitter_rvs=set())
        idata = nutpie.sample(compiled, draws=samp.draws, tune=samp.tune, chains=4,
                              seed=samp.seed, target_accept=samp.target_accept,
                              progress_bar=samp.progressbar, save_warmup=False)
        # nutpie stores the unconstrained values too; nothing reads them.
        idata.posterior = idata.posterior.drop_vars(
            [v for v in idata.posterior.data_vars if v.endswith("__")])
        pm.compute_log_likelihood(idata, model=model, progressbar=False)
    elif samp.sampler != "pymc":
        raise ValueError(f"unknown sampler {samp.sampler!r} (nutpie or pymc)")
    else:
        with model:
            idata = pm.sample(
                draws=samp.draws,
                tune=samp.tune,
                return_inferencedata=True,
                random_seed=samp.seed,
                target_accept=samp.target_accept,
                init=samp.init,
                initvals=sampler_initvals(prepared, cfg),
                progressbar=samp.progressbar,
                idata_kwargs={"log_likelihood": True},
            )

    # Thinned and rounded to float32 before the cache, so a fit returns the same draws whether
    # sampled or reloaded.
    idata = compact_idata(thin_idata(idata))
    if use_cache:
        fits_dir.mkdir(parents=True, exist_ok=True)
        idata.to_netcdf(str(cache_path))
        print(f"  Saved fit: {cache_path}")
        # The same fit on older data is now unreachable (its fingerprint no longer matches).
        stem = _cache_stem(cache_path)
        for old in fits_dir.glob("*.nc"):
            if old != cache_path and _cache_stem(old) == stem:
                old.unlink()
                print(f"  Removed stale fit: {old.name}")

    idata = widen_idata(idata)
    check_convergence(idata, cache_path.name, require=require_converged)
    return idata, model


def temporal_holdout(
    raw: pd.DataFrame,
    *,
    cutoff_date: pd.Timestamp,
    cfg: ModelConfig,
    samp: SamplingConfig,
    min_train_points: int = 5,
    use_cache: bool = True,
    fits_dir: Path | None = None,
    require_converged: bool = True,
) -> az.InferenceData:
    """Train on data before cutoff_date, evaluate on data >= cutoff_date.

    Everything the model sees is computed from the training rows alone: the frontier (the
    expanding top-N is causal, so it is the same as the full frontier truncated at the cutoff)
    and the centre of the prior on the inflection date, `days_mid`, half of the last observed
    day per benchmark. Until 2026-09-10 that centre was taken from the whole cutoff dataset,
    test period included, a leak of the test dates into the prior. `fits_dir` is the run's cache
    folder and `require_converged` the convergence guard, as in `fit`.
    """
    train_raw = raw.loc[raw["release_date"] < cutoff_date]
    train = prepare_dataset(train_raw, top_n=cfg.top_n)
    train_counts = train.groupby("benchmark")["score"].size()
    keep = train_counts[train_counts >= min_train_points].index
    train = train.loc[train["benchmark"].isin(keep)].copy()

    # Test rows: the full frontier after the cutoff, on the benchmarks the model was trained on,
    # with `days` counted from the same first training date as the model's time axis.
    prepared = prepare_dataset(raw, top_n=cfg.top_n)
    test = prepared.loc[prepared["release_date"] >= cutoff_date].copy()
    test = test.loc[test["benchmark"].isin(train["benchmark"].unique())].copy()

    # The training set depends on min_train_points, so it belongs in the cache key.
    cutoff_tag = f"{cutoff_date.strftime('%Y%m%d')}_min{min_train_points}"
    idata, model = fit(train, cfg, samp, cache_tag=f"retro_{cutoff_tag}", use_cache=use_cache,
                       fits_dir=fits_dir, require_converged=require_converged)

    bench_codes = pd.Categorical(
        test["benchmark"],
        categories=model.coords["benchmark"],
        ordered=True,
    ).codes
    valid = bench_codes >= 0
    test = test.loc[valid].reset_index(drop=True)
    bench_codes = bench_codes[valid]

    with model:
        pm.set_data(
            {"t_obs": test["days"].to_numpy(), "idx_obs": bench_codes},
            coords={"obs": np.arange(len(test))},
        )
        idata = pm.sample_posterior_predictive(
            idata,
            predictions=True,
            extend_inferencedata=True,
            random_seed=samp.seed,
            progressbar=samp.progressbar,
        )

    idata.predictions["y_true"] = (("obs",), test["score"].to_numpy())
    # Kept so that downstream calibration checks can group observations by benchmark
    # instead of reconstructing the mapping from row order.
    idata.predictions["benchmark_label"] = (("obs",), test["benchmark"].astype(str).to_numpy())
    # So that figures of this holdout can say which cutoff they test (plot_calibration_curve).
    idata.predictions.attrs["holdout_cutoff"] = cutoff_date.strftime("%Y-%m-%d")
    idata.predictions.attrs["min_train_points"] = int(min_train_points)
    return idata
