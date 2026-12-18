"""Astrometric and photometric quality cuts for Gaia DR2 sources.

The criteria follow the recommendations of Lindegren et al. (2018, A&A 616, A2,
appendix C) and Arenou et al. (2018, A&A 616, A17), as they were applied in the
original 2018 analysis. Every ``mask_*`` function is pure. It takes a DataFrame with
Gaia DR2 column names and returns a boolean Series aligned with its index, where
``True`` means the source passes. Rows with missing inputs fail the cut.
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

RUWE_COLUMN = "ruwe"


# --------------------------------------------------------------------------------------
# Derived quality quantities
# --------------------------------------------------------------------------------------
def unit_weight_error(df: pd.DataFrame) -> pd.Series:
    """Astrometric unit weight error ``u = sqrt(chi2_al / (n_good_obs_al - 5))``."""
    dof = df["astrometric_n_good_obs_al"].astype(float) - 5.0
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.sqrt(df["astrometric_chi2_al"].astype(float) / dof.where(dof > 0))
    return pd.Series(u, index=df.index, name="unit_weight_error")


def u_max(df: pd.DataFrame) -> pd.Series:
    """Magnitude-dependent reference ``max(1, 1.2 exp(-0.2 (G - 19.5)))``.

    This is the form used in the original code. Lindegren et al. (2018, eq. C.1) write
    the threshold as ``1.2 max(1, exp(-0.2 (G - 19.5)))``. Combined with the default
    ``factor=1.2`` of :func:`mask_unit_weight_error`, the original code therefore applies
    an extra factor 1.2 inside the exponential branch, which is kept here for fidelity.
    """
    g = df["phot_g_mean_mag"].astype(float)
    return np.maximum(1.0, 1.2 * np.exp(-0.2 * (g - 19.5))).rename("u_max")


def colour_squared(df: pd.DataFrame) -> pd.Series:
    """``(BP - RP)^2`` from the mean BP and RP magnitudes."""
    return ((df["phot_bp_mean_mag"] - df["phot_rp_mean_mag"]) ** 2).rename("bp_rp_squared")


def read_u0_table(path: str | os.PathLike[str]) -> pd.DataFrame:
    """Read the ``u0(G, BP-RP)`` normalisation table used to compute the RUWE.

    The table distributed by the Gaia DPAC with the DR2 RUWE technical note is expected,
    with columns ``g_mag``, ``bp_rp`` and ``u0``. Any format readable by
    ``astropy.table.Table.read`` with ``format="ascii"`` works.
    """
    from astropy.table import Table

    table = Table.read(os.fspath(path), format="ascii").to_pandas()
    missing = {"g_mag", "bp_rp", "u0"} - set(table.columns)
    if missing:
        raise ValueError(f"u0 table is missing columns {sorted(missing)}")
    return table[["g_mag", "bp_rp", "u0"]]


def compute_ruwe(df: pd.DataFrame, u0_table: pd.DataFrame) -> pd.Series:
    """Renormalised unit weight error ``RUWE = u / u0(G, BP-RP)``.

    For each source the nearest tabulated G and the nearest tabulated BP-RP are found
    independently, and ``u0`` is the mean over the table rows that have both values,
    exactly as in the original implementation (vectorised here). Sources without a
    BP-RP colour get NaN.
    """
    table = u0_table.groupby(["g_mag", "bp_rp"], as_index=True)["u0"].mean()
    g_grid = np.unique(u0_table["g_mag"].to_numpy(dtype=float))
    c_grid = np.unique(u0_table["bp_rp"].to_numpy(dtype=float))

    g = df["phot_g_mean_mag"].to_numpy(dtype=float)
    colour = (
        df["bp_rp"].to_numpy(dtype=float)
        if "bp_rp" in df.columns
        else (df["phot_bp_mean_mag"] - df["phot_rp_mean_mag"]).to_numpy(dtype=float)
    )
    ok = np.isfinite(g) & np.isfinite(colour)
    u0 = np.full(len(df), np.nan)
    if ok.any():
        g_near = g_grid[np.abs(g[ok, None] - g_grid[None, :]).argmin(axis=1)]
        c_near = c_grid[np.abs(colour[ok, None] - c_grid[None, :]).argmin(axis=1)]
        keys = pd.MultiIndex.from_arrays([g_near, c_near])
        u0[ok] = table.reindex(keys).to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        ruwe = unit_weight_error(df).to_numpy() / u0
    return pd.Series(ruwe, index=df.index, name=RUWE_COLUMN)


# --------------------------------------------------------------------------------------
# Cuts
# --------------------------------------------------------------------------------------
def mask_unique_source(df: pd.DataFrame) -> pd.Series:
    """Keep the first occurrence of every ``source_id``."""
    return ~df["source_id"].duplicated(keep="first")


def mask_visibility_periods(df: pd.DataFrame, min_periods: int = 7) -> pd.Series:
    """``visibility_periods_used > min_periods`` (strict, as in the original code)."""
    return df["visibility_periods_used"] > min_periods


def mask_parallax_snr(df: pd.DataFrame, min_snr: float = 10.0) -> pd.Series:
    """``parallax / parallax_error > min_snr``."""
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = df["parallax"].astype(float) / df["parallax_error"].astype(float)
    return snr > min_snr


def mask_unit_weight_error(df: pd.DataFrame, factor: float = 1.2) -> pd.Series:
    """``u < factor * u_max(G)``, the astrometric criterion of Lindegren et al. (2018)."""
    return unit_weight_error(df) < factor * u_max(df)


def mask_photometric_excess(df: pd.DataFrame) -> pd.Series:
    """``1.0 + 0.015 (BP-RP)^2 < E < 1.3 + 0.06 (BP-RP)^2``, with E the BP/RP flux excess."""
    excess = df["phot_bp_rp_excess_factor"].astype(float)
    c2 = colour_squared(df)
    return (excess > 1.0 + 0.015 * c2) & (excess < 1.3 + 0.06 * c2)


def mask_ruwe(df: pd.DataFrame, max_ruwe: float = 1.4) -> pd.Series:
    """``RUWE < max_ruwe``. Needs a ``ruwe`` column (see :func:`compute_ruwe`)."""
    return df[RUWE_COLUMN].astype(float) < max_ruwe


# --------------------------------------------------------------------------------------
# Combined filter
# --------------------------------------------------------------------------------------
@dataclass
class QualityReport:
    """Number of sources left after each successive cut."""

    n_input: int
    steps: list[tuple[str, int]] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)

    @property
    def n_output(self) -> int:
        return self.steps[-1][1] if self.steps else self.n_input

    def as_dict(self) -> dict[str, object]:
        return {
            "n_input": self.n_input,
            "steps": [{"cut": name, "remaining": n} for name, n in self.steps],
            "skipped": list(self.skipped),
            "n_output": self.n_output,
        }

    def __str__(self) -> str:
        lines = [f"{'input':<28s}{self.n_input:>8d}"]
        lines += [f"{name:<28s}{n:>8d}" for name, n in self.steps]
        lines += [f"{name:<28s}{'skipped':>8s}" for name in self.skipped]
        return "\n".join(lines)


def apply_quality_cuts(
    df: pd.DataFrame,
    *,
    min_visibility_periods: int | None = 7,
    min_parallax_snr: float | None = 10.0,
    max_ruwe: float | None = 1.4,
    u0_table: pd.DataFrame | str | os.PathLike[str] | None = None,
    unit_weight_error_factor: float | None = None,
    photometric_excess: bool = False,
) -> tuple[pd.DataFrame, QualityReport]:
    """Apply the quality cuts in sequence and report how many sources survive each one.

    The defaults reproduce the filtering of Canovas et al. (2019) and of the 2018
    notebooks, namely duplicate removal, more than 7 visibility periods, parallax S/N
    above 10 and RUWE below 1.4. The ``u < 1.2 u_max`` and BP/RP excess criteria are
    available but off by default, since they were not part of that filtering. Passing ``None``
    disables a cut.

    The RUWE is taken from a ``ruwe`` column if the catalogue has one. Otherwise it is
    computed from ``u0_table`` (a DataFrame or a path). If neither is available the RUWE
    cut is skipped with a warning.
    """
    report = QualityReport(n_input=len(df))
    out = df

    def step(name: str, mask: pd.Series) -> None:
        nonlocal out
        out = out.loc[mask.fillna(False).astype(bool)]
        report.steps.append((name, len(out)))

    step("unique source_id", mask_unique_source(out))
    if min_visibility_periods is not None:
        step(
            f"visibility_periods > {min_visibility_periods}",
            mask_visibility_periods(out, min_visibility_periods),
        )
    if min_parallax_snr is not None:
        step(f"parallax S/N > {min_parallax_snr:g}", mask_parallax_snr(out, min_parallax_snr))
    if unit_weight_error_factor is not None:
        step(
            f"u < {unit_weight_error_factor:g} u_max",
            mask_unit_weight_error(out, unit_weight_error_factor),
        )
    if photometric_excess:
        step("BP/RP flux excess", mask_photometric_excess(out))
    if max_ruwe is not None:
        if RUWE_COLUMN not in out.columns and u0_table is not None:
            table = u0_table if isinstance(u0_table, pd.DataFrame) else read_u0_table(u0_table)
            out = out.assign(**{RUWE_COLUMN: compute_ruwe(out, table)})
        if RUWE_COLUMN in out.columns:
            step(f"RUWE < {max_ruwe:g}", mask_ruwe(out, max_ruwe))
        else:
            warnings.warn(
                "no 'ruwe' column and no u0 table given, skipping the RUWE cut",
                UserWarning,
                stacklevel=2,
            )
            report.skipped.append(f"RUWE < {max_ruwe:g}")
    return out.copy(), report
