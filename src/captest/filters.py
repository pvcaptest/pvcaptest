"""Filter step classes and row-filter helper functions.

This module is imported one-way by ``capdata.py``; it never imports
``capdata``. Filter steps touch a ``CapData`` instance only through the
runtime ``capdata`` argument to ``run``/``_execute``.
"""

import datetime
import difflib
import importlib.util
import math
import numbers
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
import param
import sklearn.covariance as sk_cv
import statsmodels.formula.api as smf

from captest import util
from captest.clearsky import localize_index

pvlib_spec = importlib.util.find_spec("pvlib")
if pvlib_spec is not None:
    from pvlib.clearsky import detect_clearsky
else:
    warnings.warn("Clear sky filtering will not work without the pvlib package.")


def perc_difference(x, y):
    """Calculate percent difference of two values."""
    if x == y == 0:
        return 0
    else:
        if x + y == 0:
            return 1
        else:
            return abs(x - y) / ((x + y) / 2)


def check_all_perc_diff_comb(series, perc_diff):
    """
    Check series for pairs of values with percent difference above perc_diff.

    Calculates the percent difference between all combinations of two values in
    the passed series and checks if all of them are below the passed perc_diff.

    Parameters
    ----------
    series : pd.Series
        Pandas series of values to check.
    perc_diff : float
        Percent difference threshold value as decimal i.e. 5% is 0.05.

    Returns
    -------
    bool
    """
    c = combinations(series.__iter__(), 2)
    return all(perc_difference(x, y) < perc_diff for x, y in c)


def abs_diff_from_average(series, threshold):
    """Check each value in series <= average of other values.

    Drops NaNs from series before calculating difference from average for each value.

    Returns True if there is only one value in the series.

    Parameters
    ----------
    series : pd.Series
        Pandas series of values to check.
    threshold : numeric
        Threshold value for absolute difference from average.

    Returns
    -------
    bool
    """
    series = series.dropna()
    if len(series) == 1:
        return True
    abs_diffs = []
    for i, val in enumerate(series):
        abs_diffs.append(abs(val - series.drop(series.index[i]).mean()) <= threshold)
    return all(abs_diffs)


def sensor_filter(df, threshold, row_filter=check_all_perc_diff_comb):
    """
    Check dataframe for rows with inconsistent values.

    Applies check_all_perc_diff_comb function along rows of passed dataframe.

    Parameters
    ----------
    df : pandas DataFrame
    perc_diff : float
        Percent difference as decimal.
    """
    if df.shape[1] >= 2:
        bool_ser = df.apply(row_filter, args=(threshold,), axis=1)
        return df[bool_ser].index
    elif df.shape[1] == 1:
        return df.index


def filter_irr(df, irr_col, low, high, ref_val=None):
    """
    Top level filter on irradiance values.

    Parameters
    ----------
    df : DataFrame
        Dataframe to be filtered.
    irr_col : str
        String that is the name of the column with the irradiance data.
    low : float or int
        Minimum value as fraction (0.8) or absolute 200 (W/m^2)
    high : float or int
        Max value as fraction (1.2) or absolute 800 (W/m^2)
    ref_val : float or int
        Must provide arg when low/high are fractions

    Returns
    -------
    DataFrame
    """
    if ref_val is not None:
        low *= ref_val
        high *= ref_val

    return df.loc[(df[irr_col] >= low) & (df[irr_col] <= high), :]


def filter_grps(grps, rcs, irr_col, low, high, freq, **kwargs):
    """
    Apply irradiance filter around passsed reporting irradiances to groupby.

    For each group in the grps argument the irradiance is filtered by a
    percentage around the reporting irradiance provided in rcs.

    Parameters
    ----------
    grps : pandas groupby
        Groupby object with time groups (months, seasons, etc.).
    rcs : pandas DataFrame
        Dataframe of reporting conditions.  Use the rep_cond method to generate
        a dataframe for this argument.
    irr_col : str
        String that is the name of the column with the irradiance data.
    low : float
        Minimum value as fraction e.g. 0.8.
    high : float
        Max value as fraction e.g. 1.2.
    freq : str
        Frequency to groupby e.g. 'MS' for month start.
    **kwargs
        Passed to pandas Grouper to control label and closed side of intervals.
        See pandas Grouper doucmentation for details. Default is left labeled
        and left closed.

    Returns
    -------
    pandas groupby
    """
    flt_dfs = []
    for grp_name, grp_df in grps:
        ref_val = rcs.loc[grp_name, "poa"]
        grp_df_flt = filter_irr(grp_df, irr_col, low, high, ref_val=ref_val)
        flt_dfs.append(grp_df_flt)
    df_flt = pd.concat(flt_dfs)
    df_flt_grpby = df_flt.groupby(pd.Grouper(freq=freq, **kwargs))
    return df_flt_grpby


def wrap_year_end(df, start, end):
    """
    Shifts data before or after new year to form a contigous time period.

    This function shifts data from the end of the year a year back or data from
    the begining of the year a year forward, to create a contiguous time
    period. Intended to be used on historical typical year data.

    If start date is in dataframe, then data at the beginning of the year will
    be moved ahead one year.  If end date is in dataframe, then data at the end
    of the year will be moved back one year.

    cntg (contiguous); eoy (end of year)

    Parameters
    ----------
    df: pandas DataFrame
        Dataframe to be adjusted.
    start: pandas Timestamp
        Start date for time period.
    end: pandas Timestamp
        End date for time period.

    Todo
    ----
    Need to test and debug this for years not matching.
    """
    if df.index[0].year == start.year:
        df_start = df.loc[start:, :]

        df_end = df.copy()
        df_end.index = df_end.index + pd.DateOffset(days=365)
        df_end = df_end.loc[:end, :]

    elif df.index[0].year == end.year:
        df_end = df.loc[:end, :]

        df_start = df.copy()
        df_start.index = df_start.index - pd.DateOffset(days=365)
        df_start = df_start.loc[start:, :]

    df_return = pd.concat([df_start, df_end], axis=0)
    ix_series = df_return.index.to_series()
    df_return["index"] = ix_series.apply(lambda x: x.strftime("%m/%d/%Y %H %M"))  # noqa E501
    return df_return


def spans_year(start_date, end_date):
    """
    Determine if dates passed are in the same year.

    Parameters
    ----------
    start_date: pandas Timestamp
    end_date: pandas Timestamp

    Returns
    -------
    bool
    """
    return start_date.year != end_date.year


def fit_model(
    df, fml="power ~ poa + I(poa * poa) + I(poa * t_amb) + I(poa * w_vel) - 1"
):  # noqa E501
    """
    Fits linear regression using statsmodels to dataframe passed.

    Dataframe must be first argument for use with pandas groupby object
    apply method.

    Parameters
    ----------
    df : pandas dataframe
    fml : str
        Formula to fit; refer to the statsmodels formula documentation for
        format.
        Default is the formula in ASTM E2848.

    Returns
    -------
    Statsmodels linear model regression results wrapper object.
    """
    mod = smf.ols(formula=fml, data=df)
    reg = mod.fit()
    return reg


def _backtracking_geometry_error(axis_tilt, axis_azimuth, gcr, cross_axis_tilt):
    """Return a reason string if the resolved backtracking geometry is invalid.

    Returns ``None`` when every value is usable. Invalid conditions, checked in
    order: any value is ``None`` (unresolved); any value is not a real number
    (``bool`` is rejected explicitly, since it is a ``numbers.Real`` subtype and
    would otherwise be silently coerced to 1/0); any value is non-finite
    (``NaN``/``inf``); ``gcr <= 0`` (the axes-distance denominator must be
    positive and nonzero); or ``cross_axis_tilt`` outside the open interval
    ``(-90, 90)`` (so ``cosd(cross_axis_tilt)`` is finite and strictly positive
    — a robust replacement for a ``cosd(...) == 0`` check that pvlib's non-exact
    ``cosd(90) ≈ 6e-17`` would defeat).

    The type check precedes ``math.isfinite`` so non-numeric site metadata (a
    string, ``pd.NA``, an arbitrary object) is reported as a reason rather than
    raising ``TypeError``.

    Parameters
    ----------
    axis_tilt, axis_azimuth, gcr, cross_axis_tilt
        Resolved tracker-geometry values to validate.

    Returns
    -------
    str or None
        A human-readable reason when the geometry is invalid, otherwise None.
    """
    checks = {
        "axis_tilt": axis_tilt,
        "axis_azimuth": axis_azimuth,
        "gcr": gcr,
        "cross_axis_tilt": cross_axis_tilt,
    }
    for name, value in checks.items():
        if value is None:
            return (
                f"{name} could not be resolved (pass it explicitly or set it "
                "in site['sys'])"
            )
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            return f"{name}={value!r} is not a real number"
        if not math.isfinite(value):
            return f"{name}={value!r} is not a finite number"
    if gcr <= 0:
        return f"gcr={gcr!r} must be greater than 0"
    if not (-90 < cross_axis_tilt < 90):
        return f"cross_axis_tilt={cross_axis_tilt!r} must be between -90 and 90"
    return None


def backtracking_active(
    apparent_zenith,
    solar_azimuth,
    axis_tilt,
    axis_azimuth,
    gcr,
    cross_axis_tilt=0,
):
    """Return a boolean Series marking single-axis-tracker backtracking.

    Direct transcription of pvlib's ``tracking.singleaxis`` backtracking test
    (Anderson & Mikofski 2020): an interval is backtracking-active when the sun
    is above the horizon (``apparent_zenith <= 90``) and row-to-row shade would
    occur under true-tracking.

    Parameters
    ----------
    apparent_zenith : pd.Series
        Apparent solar zenith angle (degrees).
    solar_azimuth : pd.Series
        Solar azimuth angle (degrees).
    axis_tilt : float
        Tracker axis tilt (degrees).
    axis_azimuth : float
        Tracker axis azimuth (degrees).
    gcr : float
        Ground coverage ratio; must be greater than 0.
    cross_axis_tilt : float, default 0
        Cross-axis tilt (degrees); must be in the open interval (-90, 90).

    Returns
    -------
    pd.Series
        Boolean Series indexed like ``apparent_zenith``; True where backtracking
        is geometrically active.

    Raises
    ------
    ValueError
        If the geometry is invalid (see ``_backtracking_geometry_error``).
    """
    from pvlib import shading
    from pvlib.tools import cosd

    reason = _backtracking_geometry_error(axis_tilt, axis_azimuth, gcr, cross_axis_tilt)
    if reason is not None:
        raise ValueError(f"Invalid backtracking geometry: {reason}.")

    omega_ideal = shading.projected_solar_zenith_angle(
        solar_zenith=apparent_zenith,
        solar_azimuth=solar_azimuth,
        axis_tilt=axis_tilt,
        axis_azimuth=axis_azimuth,
    )
    axes_distance = 1 / (gcr * cosd(cross_axis_tilt))
    return (apparent_zenith <= 90) & (
        (axes_distance * cosd(omega_ideal - cross_axis_tilt)).abs() < 1
    )


class BaseSummaryStep(util.StrictAttrs, param.Parameterized):
    """Common ancestor for steps that appear in the filtering summary.

    Holds the shared lifecycle (`run`), the optional `custom_name` display
    parameter, and the `args_repr` rendering used by the summary table.
    Subclasses implement `_execute`, returning the pandas ``Index`` of rows
    to keep after the step.

    Runtime state (`pts_after`, `ix_after`) is set by `run` as plain attributes
    and is never serialized. A step's "before" index/count and points-removed
    are not stored — they are chain-derived on demand via
    `CapData._ix_before`/`_pts_before`.

    Attribute assignment is restricted by `util.StrictAttrs`: a step accepts
    its declared `param` parameters, private (leading-underscore) names, and
    the non-param runtime attributes named in `_runtime_attrs`. A subclass that
    writes a plain attribute in `_execute` must list it in its own
    `_runtime_attrs`; `__init_subclass__` unions those declarations down the
    hierarchy, so subclasses declare only what they add. Without the guard, the
    documented edit-then-replay workflow — adjust a step's params, then
    `CapData.rerun_filters_from(index)` — would silently do nothing when a
    param name is mistyped (e.g. `Outliers.contamination`, whose real param is
    `envelope_kwargs`).
    """

    custom_name = param.String(
        default=None,
        allow_None=True,
        doc="Optional display name in the summary table.",
    )

    # Class-intrinsic human-readable template; set by concrete subclasses.
    # Plain class attribute (not a param) so it is never serialized.
    _explanation_template = None

    # Non-param instance attributes this class is allowed to set. Accumulated
    # across the MRO by __init_subclass__, so a subclass lists only its own.
    _runtime_attrs = frozenset({"ix_after", "pts_after"})

    def run(self, capdata):
        """Execute the step, record runtime state, and append self to filters.

        Records only ``ix_after``/``pts_after`` (the rows this step kept and
        their count). A step's "before" index/count and points-removed are not
        stored — they are derived from the chain on demand by
        ``CapData._ix_before(i)``/``_pts_before(i)`` and surfaced through
        ``get_summary`` / ``_removed_by_step``. This keeps attribution correct
        for filters that make nested filter calls during ``_execute`` (e.g.
        ``Outliers`` invoking ``filter_missing`` on NaN): the nested step
        is appended to ``capdata.filters`` before this one, so this step's
        ``_ix_before`` resolves to the post-nested-call state and counts only
        what this step itself removed. If ``_execute`` raises, any steps
        appended by nested filter calls are rolled back (truncation by
        reassignment) before the exception propagates.
        """
        n_before = len(capdata.filters)
        try:
            self.ix_after = self._execute(capdata)
        except Exception:
            # Roll back any steps appended by nested filter calls (e.g.
            # Outliers -> filter_missing) so a failed step leaves the
            # pipeline byte-identical. Truncate via REASSIGNMENT so param
            # watchers fire.
            if len(capdata.filters) != n_before:
                capdata.filters = capdata.filters[:n_before]
            raise
        self.pts_after = len(self.ix_after)
        capdata.filters = capdata.filters + [self]
        if self.pts_after == 0:
            warnings.warn("The last filter removed all data!")

    def _execute(self, capdata):
        """Return a pandas Index of rows to keep. Implemented by subclasses."""
        raise NotImplementedError

    @property
    def args_repr(self):
        """Render the step's params for the summary.

        Includes every non-None value (defaults included, for full
        transparency); only ``None`` values and the internal
        ``custom_name``/``name`` keys are skipped. Subclasses override
        ``_args_for_repr`` to substitute runtime-resolved display values
        (e.g. a resolved ``ref_val``) without mutating the serialized params.
        """
        skip = {"custom_name", "name"}
        items = [
            f"{k}={v}"
            for k, v in self._args_for_repr().items()
            if k not in skip and v is not None
        ]
        return ", ".join(items) if items else "Default arguments"

    def _args_for_repr(self):
        """Mapping of param name -> display value for ``args_repr``.

        Defaults to the serialized param values; subclasses may override to
        swap in runtime-resolved values.
        """
        return dict(self.param.values())

    @property
    def explanation(self):
        """Human-readable description of the step's effect (read after run()).

        Renders ``_explanation_template`` with ``_explanation_values()``.
        Returns None when no template is defined or when the step has not yet
        been run (``_explanation_values`` typically depends on runtime-resolved
        state set during ``_execute``). Subclasses whose phrasing depends on
        which params are set override this property directly.
        """
        if self._explanation_template is None:
            return None
        if not hasattr(self, "ix_after"):
            return None
        return self._explanation_template.format(**self._explanation_values())

    def _explanation_values(self):
        """Substitution mapping for ``_explanation_template``.

        Defaults to ``_args_for_repr()``; subclasses override to supply
        run-time-resolved values (resolved column names, effective bounds).
        """
        return self._args_for_repr()

    def to_config(self):
        """Serialize this step to a config dict (every param, defaults
        included; the param-system ``name`` is omitted).

        Param values are deep-copied by ``util.params_to_config`` so the
        returned dict is an independent snapshot — mutating it never reaches
        back into the step's params. Numpy scalars (e.g. a ``ref_val`` taken
        from ``cd.rc['poa'].iloc[0]``) are coerced to native Python types so
        the dict survives ``yaml.safe_dump``; subclasses whose params hold
        callables override to encode them.
        """
        config = {"type": type(self).__name__}
        config.update(util.params_to_config(self))
        return config

    @classmethod
    def from_config(cls, config):
        """Build an instance from a ``to_config()`` dict.

        The ``type`` key (emitted by ``to_config``) is dropped if present, so
        ``Cls.from_config(Cls(...).to_config())`` round-trips directly, not only
        through ``step_from_config``.
        """
        config = {k: v for k, v in config.items() if k != "type"}
        return cls(**config)


class BaseFilter(BaseSummaryStep):
    """A pure row-filtering step.

    Adds no interface beyond `BaseSummaryStep`; exists to distinguish row
    filters from non-filter summary steps (e.g. RepCond, FitRegression) for
    display styling and type checks.
    """

    pass


class Irradiance(BaseFilter):
    """Filter rows by an irradiance column to a low/high band.

    ``low``/``high`` are absolute values (W/m^2) unless ``ref_val`` is set,
    in which case they are treated as fractions of ``ref_val``.
    """

    _explanation_template = (
        "Intervals where {col_name} is below {low} or above {high}{units} were removed."
    )
    _runtime_attrs = frozenset(
        {"ref_val_resolved", "col_name_resolved", "low_effective", "high_effective"}
    )

    low = param.Number(
        default=None,
        allow_None=True,
        doc="Lower bound (W/m^2, or fraction of ref_val when ref_val is set).",
    )
    high = param.Number(
        default=None,
        allow_None=True,
        doc="Upper bound (W/m^2, or fraction of ref_val when ref_val is set).",
    )
    ref_val = param.Parameter(
        default=None,
        doc="Reference value; low/high are fractions of it. May be 'rep_irr'/"
        "'self_val' to resolve from capdata.rc at run time.",
    )
    col_name = param.String(
        default=None,
        allow_None=True,
        doc="Irradiance column to filter. Inferred from regression_cols if None.",
    )
    units = param.String(
        default="W/m^2",
        allow_None=True,
        doc="Unit label appended to the summary explanation. None/empty omits "
        "it — used by filter_threshold for non-irradiance columns.",
    )

    def _execute(self, capdata):
        irr_col = self.col_name if self.col_name is not None else capdata._get_poa_col()

        ref_val = self.ref_val
        if ref_val == "self_val":
            ref_val = "rep_irr"
        if ref_val == "rep_irr":
            # Resolve the reporting irradiance via the CapData, which honors a
            # CapTest-wired rc_source (so e.g. a sim filter can anchor on the
            # meas reporting irradiance) and falls back to its own rc.
            ref_val = capdata.rep_irr

        # Store effective/resolved values as runtime state (NOT params, so they
        # are never serialized). The ref_val param keeps the user's intent
        # ('rep_irr'/'self_val'/number) for YAML round-trip and re-resolution.
        self.ref_val_resolved = ref_val
        self.col_name_resolved = irr_col
        self.low_effective = (
            self.low * ref_val
            if (ref_val is not None and self.low is not None)
            else self.low
        )
        self.high_effective = (
            self.high * ref_val
            if (ref_val is not None and self.high is not None)
            else self.high
        )

        # Filter from the effective bounds so a None bound means "unbounded on
        # that side" rather than raising (low/high are allow_None params).
        df = capdata.data_filtered
        mask = pd.Series(True, index=df.index)
        if self.low_effective is not None:
            mask &= df[irr_col] >= self.low_effective
        if self.high_effective is not None:
            mask &= df[irr_col] <= self.high_effective
        return df.index[mask]

    def _args_for_repr(self):
        vals = dict(self.param.values())
        resolved = getattr(self, "ref_val_resolved", None)
        if resolved is not None:
            vals["ref_val"] = resolved
        # ``units`` only affects explanation wording; keep it out of the
        # summary's filter_arguments column.
        vals.pop("units", None)
        return vals

    def _explanation_values(self):
        # Effect-oriented: resolved column + effective absolute bounds.
        return {
            "col_name": self.col_name_resolved,
            "low": self.low_effective,
            "high": self.high_effective,
            "units": f" {self.units}" if self.units else "",
        }


class RollingStd(BaseFilter):
    """Remove intervals where a column's rolling-window standard deviation is
    at or above ``threshold`` (unstable / variable irradiance).

    ``column`` defaults to the regression POA column when None. ``window`` is
    passed to ``DataFrame.rolling`` and may be an int row count or a pandas
    offset alias (e.g. ``'10min'``). The leading rows of the window produce a
    NaN std and are removed, matching the original ``unstable_irr_filter``.
    """

    _explanation_template = (
        "Intervals where the rolling std (window={window}) of {column} was at "
        "or above {threshold} were removed."
    )

    column = param.String(
        default=None,
        allow_None=True,
        doc="Column to evaluate. Inferred from the regression POA column when None.",
    )
    window = param.Parameter(
        default=None,
        doc="Rolling window: int row count or pandas offset alias (e.g. "
        "'10min'). Passed to DataFrame.rolling.",
    )
    threshold = param.Number(
        default=None,
        allow_None=True,
        doc="Standard-deviation threshold; intervals whose rolling std is at "
        "or above this are removed.",
    )

    _runtime_attrs = frozenset({"column_resolved"})

    def _execute(self, capdata):
        if self.window is None or self.threshold is None:
            raise ValueError("RollingStd requires both window and threshold.")
        col = self.column if self.column is not None else capdata._get_poa_col()
        self.column_resolved = col
        df = capdata.data_filtered
        std = df[col].rolling(self.window).std()
        return df.index[std < self.threshold]

    def _explanation_values(self):
        return {
            "window": self.window,
            "column": getattr(self, "column_resolved", self.column),
            "threshold": self.threshold,
        }


class AbsDiffPrev(BaseFilter):
    """Remove intervals with a large fractional change from the previous
    interval (a step-change / stability filter).

    For column ``c`` the test is ``abs(c.diff() / c) <= threshold``; intervals
    above the threshold are removed. ``column`` defaults to the regression POA
    column when None. The first interval has an undefined difference (NaN) and
    is removed, matching the original ``filter_abs_perc_diff_prev_interval``.
    """

    _explanation_template = (
        "Intervals where {column} changed by more than {threshold} "
        "(fractional) from the previous interval were removed."
    )

    column = param.String(
        default=None,
        allow_None=True,
        doc="Column to evaluate. Inferred from the regression POA column when None.",
    )
    threshold = param.Number(
        default=0.05,
        doc="Maximum allowed absolute fractional change from the previous "
        "interval; intervals above this are removed.",
    )

    _runtime_attrs = frozenset({"column_resolved"})

    def _execute(self, capdata):
        col = self.column if self.column is not None else capdata._get_poa_col()
        self.column_resolved = col
        df = capdata.data_filtered
        s = df[col]
        abs_diff = (s.diff() / s).abs()
        return df.index[abs_diff <= self.threshold]

    def _explanation_values(self):
        return {
            "column": getattr(self, "column_resolved", self.column),
            "threshold": self.threshold,
        }


class BooleanFlag(BaseFilter):
    """Remove intervals where a boolean/flag column is truthy.

    ``column`` values are coerced with ``astype(bool)`` so 0/1, real booleans,
    and NaN (which is truthy) are handled uniformly. By default rows where the
    column is truthy are removed; set ``invert=True`` to instead remove rows
    where the column is falsy (keeping only the truthy rows).
    """

    column = param.String(
        default=None,
        allow_None=True,
        doc="Boolean/flag column. Rows where this is truthy are removed (or "
        "falsy, when invert=True).",
    )
    invert = param.Boolean(
        default=False,
        doc="If True, remove rows where the column is falsy instead of truthy.",
    )

    def _execute(self, capdata):
        if self.column is None:
            raise ValueError("BooleanFlag requires a column.")
        df = capdata.data_filtered
        mask = df[self.column].astype(bool)
        keep = mask if self.invert else ~mask
        return df.index[keep]

    @property
    def explanation(self):
        if not hasattr(self, "ix_after"):
            return None
        flagged = "False" if self.invert else "True"
        return f"Intervals flagged {flagged} in {self.column} were removed."


class Sensors(BaseFilter):
    """Drop rows where redundant sensors in a group disagree beyond a threshold.

    For each sensor group named in ``thresholds``, a row-wise comparison
    (selected by ``method``) is applied across that group's columns; rows
    flagged inconsistent are removed. Ignores columns generated by
    ``agg_sensors`` by operating on the pre-aggregation columns when present.
    """

    _explanation_template = (
        "Rows with inconsistent readings within sensor group(s) {groups} "
        "(compared using {method}) were removed."
    )
    _runtime_attrs = frozenset({"thresholds_resolved"})

    # String name -> row-filter callable. A callable assigned to ``method``
    # directly bypasses this table (the custom third option).
    _BUILTIN_COMPARISONS = {
        "percent_diff": check_all_perc_diff_comb,
        "abs_diff": abs_diff_from_average,
    }

    method = param.Selector(
        default="percent_diff",
        objects=["percent_diff", "abs_diff"],
        check_on_set=False,
        doc="Sensor-comparison method: 'percent_diff' (pairwise percent "
        "difference) or 'abs_diff' (absolute difference from the group "
        "average). A callable with signature func(series, threshold) -> bool "
        "may also be assigned for a custom comparison.",
    )
    thresholds = param.Dict(
        default=None,
        allow_None=True,
        doc="Map of sensor-group key -> threshold (e.g. {'irr-poa-': 0.05}). "
        "Values are decimal fractions for 'percent_diff' or absolute units "
        "for 'abs_diff'. None defaults to {<poa group>: 0.05} for "
        "'percent_diff'; other methods require an explicit dict.",
    )

    def _resolve_comparison(self):
        if callable(self.method):
            return self.method
        return self._BUILTIN_COMPARISONS[self.method]

    def _method_label(self):
        if callable(self.method):
            return self.method.__name__
        return self.method

    def _execute(self, capdata):
        if capdata.pre_agg_cols is not None:
            df = capdata.data_filtered[capdata.pre_agg_cols]
            trans = capdata.pre_agg_trans
            regression_cols = capdata.pre_agg_reg_trans
        else:
            df = capdata.data_filtered
            trans = capdata.column_groups
            regression_cols = capdata.regression_cols

        thresholds = self.thresholds
        if thresholds is None:
            if self.method == "percent_diff":
                thresholds = {util.reg_col_label(regression_cols["poa"]): 0.05}
            else:
                raise ValueError(
                    "thresholds is required when method is not 'percent_diff'."
                )
        if not thresholds:
            raise ValueError("thresholds must not be empty")
        self.thresholds_resolved = thresholds

        comparison = self._resolve_comparison()
        index = None
        for key, threshold in thresholds.items():
            sensors_df = df[trans[key]]
            next_index = sensor_filter(sensors_df, threshold, row_filter=comparison)
            index = next_index if index is None else index.intersection(next_index)
        return index

    def _args_for_repr(self):
        vals = dict(self.param.values())
        vals["method"] = self._method_label()
        resolved = getattr(self, "thresholds_resolved", None)
        if resolved is not None:
            vals["thresholds"] = resolved
        return vals

    def _explanation_values(self):
        return {
            "groups": ", ".join(self.thresholds_resolved),
            "method": self._method_label(),
        }

    def to_config(self):
        config = super().to_config()
        if callable(self.method):
            config["method"] = util.callable_to_qualname(self.method)
        else:
            config["method"] = self.method
        return config

    @classmethod
    def from_config(cls, config):
        config = dict(config)
        config.pop("type", None)
        method = config.get("method")
        # A qualname-encoded custom callable contains ':'; a built-in name
        # ('percent_diff'/'abs_diff') is left as the plain string.
        if isinstance(method, str) and ":" in method:
            config["method"] = util.callable_from_qualname(method)
        return cls(**config)


class Time(BaseFilter):
    """Filter rows to a time window described by start/end/days/test_date.

    Multiple parameter combinations are supported:

    - ``start`` + ``end`` — keep the window (or drop it if ``drop=True``).
    - ``start`` + ``days`` — keep a window of ``days`` starting at ``start``.
    - ``end`` + ``days`` — keep a window of ``days`` ending at ``end``.
    - ``test_date`` + ``days`` — keep a window of ``days`` centered on
      ``test_date``.
    - ``start`` only — keep rows from ``start`` to the last timestamp.
    - ``end`` only — keep rows from the first timestamp to ``end``.

    The legacy ``wrap_year`` flag is intentionally not supported here; the
    wrap-year functionality has moved to CapTest's auto-wrap step at setup
    time so sim data is already contiguous before any filtering runs. That wrap
    spans two calendar years, so on wrapped data a date outside the data is
    moved one year to land inside it, which is how a window pinned in the
    typical year keeps working when the measured window nears the year end.
    """

    start = param.Parameter(default=None, doc="Window start (str or Timestamp).")
    end = param.Parameter(default=None, doc="Window end (str or Timestamp).")
    test_date = param.Parameter(
        default=None,
        doc="Center of a symmetric ``days``-wide window (str or Timestamp).",
    )
    days = param.Integer(default=None, allow_None=True, doc="Window length in days.")
    drop = param.Boolean(
        default=False,
        doc="When True, remove the resolved window from the data instead of keeping it.",
    )
    tz = param.String(
        default=None,
        allow_None=True,
        doc="IANA time zone for start/end/test_date. Naive values are "
        "localized to it and zone-aware values converted into it before the "
        "window is resolved, so day arithmetic follows the zone's DST. "
        "Written by to_config for named-zone values; None uses values as given. "
        "A naive value that lands on an ambiguous or nonexistent local time "
        "(a DST transition) raises when the filter runs.",
    )

    def _execute(self, capdata):
        df = capdata.data_filtered
        start = self._parse(self.start)
        end = self._parse(self.end)
        test_date = self._parse(self.test_date)

        shift = self._wrapped_year_shift((start, end, test_date), capdata)
        if shift is not None:
            start = None if start is None else start + shift
            end = None if end is None else end + shift
            test_date = None if test_date is None else test_date + shift

        if test_date is not None:
            if self.days is None:
                warnings.warn("Must specify days")
                return df.index
            offset = pd.DateOffset(days=self.days // 2)
            start = test_date - offset
            end = test_date + offset
        elif start is not None and end is not None:
            pass
        elif start is not None:
            if self.days is not None:
                end = start + pd.DateOffset(days=self.days)
            else:
                end = df.index[-1]
        elif end is not None:
            if self.days is not None:
                start = end - pd.DateOffset(days=self.days)
            else:
                start = df.index[0]
        else:
            raise ValueError(
                "filter_time requires at least one of start, end, or test_date"
            )

        # By the time we get here every dispatch branch has set both `start`
        # and `end` (or raised); `drop` applies to whichever bounded window
        # was resolved, not just to the user-gave-both case.
        self._effective_start = start
        self._effective_end = end

        if self.drop:
            selected = df.loc[start:end, :]
            df_temp = df.loc[df.index.difference(selected.index), :]
        else:
            df_temp = df.loc[start:end, :]
        return df_temp.index

    _DATE_PARAMS = ("start", "end", "test_date")

    def _parse(self, value):
        """``value`` as a Timestamp in :attr:`tz` when one is set.

        Naive values are localized to ``tz``; zone-aware values (e.g. an ISO
        string with an offset) are converted into it, which keeps the instant.
        """
        if value is None:
            return None
        ts = pd.to_datetime(value)
        if self.tz is not None:
            ts = ts.tz_localize(self.tz) if ts.tz is None else ts.tz_convert(self.tz)
        return ts

    @staticmethod
    def _wrapped_year_shift(dates, capdata):
        """The one-year offset that moves ``dates`` into wrapped sim data.

        ``None`` unless every given date is on the same side of the data, so a
        window overlapping it stays in one piece. Only data wrapped by
        ``CapTest._maybe_wrap_sim_year_end`` qualifies, and that data is always
        naive: a date outside any other data, such as measured data, means what
        it says.
        """
        if getattr(capdata, "_pre_wrap_data", None) is None:
            return None
        given = [date for date in dates if date is not None]
        if not given or any(date.tz is not None for date in given):
            return None
        index = capdata.data.index
        if min(given) > index[-1]:
            return pd.DateOffset(years=-1)
        if max(given) < index[0]:
            return pd.DateOffset(years=1)
        return None

    @staticmethod
    def _zone_kind(ts):
        """``(kind, name)`` for a Timestamp's zone.

        One of ``("naive", None)``, ``("fixed", None)``,
        ``("named", "<IANA>")`` or ``("unnamed", None)``. ``"unnamed"`` is a
        DST zone whose IANA name cannot be recovered (e.g. a
        ``dateutil.tz.gettz`` zone); writing it as an offset would silently
        change day arithmetic across DST.
        """
        if ts.tz is None:
            return "naive", None
        name = getattr(ts.tz, "key", None) or getattr(ts.tz, "zone", None)
        if name:
            return "named", name
        if ts.tz.utcoffset(None) is not None:
            return "fixed", None
        return "unnamed", None

    @staticmethod
    def _iso(ts):
        """ISO-8601 text; a naive midnight is written as ``YYYY-MM-DD``.

        Uses ``strftime``, so it is ISO-8601 only for years 1000-9999.
        """
        if ts.tz is None and ts == ts.normalize():
            return ts.strftime("%Y-%m-%d")
        return ts.isoformat()

    def to_config(self):
        """Serialize this step, with dates as ISO-8601 strings.

        A zone-aware value is written as its full instant (with offset); a
        value in a named zone also records that zone in ``tz``, which
        :meth:`_parse` converts back into on reload. Strings pass through.

        Assumes capacity-test dates, years 1000-9999: ``strftime`` does not
        zero-pad earlier years and raises beyond 9999. Within that range it
        never raises; ``run_test`` snapshots live pipelines through this.
        When the values cannot be written losslessly as text (a missing value
        such as ``NaT``, an unnamed DST zone, two named zones, a named zone
        mixed with a fixed-offset or naive value, or a named zone that
        conflicts with ``tz``), the raw values are returned unchanged. Replay
        stays exact, and ``canonical_json`` refuses the config for storage.

        Returns
        -------
        dict
        """
        config = super().to_config()
        values = {k: getattr(self, k) for k in self._DATE_PARAMS}
        stamps = {
            k: pd.Timestamp(v)
            for k, v in values.items()
            if isinstance(
                v, (pd.Timestamp, datetime.datetime, datetime.date, np.datetime64)
            )
        }
        kinds = {k: self._zone_kind(t) for k, t in stamps.items() if t is not pd.NaT}
        named = {name for kind, name in kinds.values() if kind == "named"}
        set_values = [k for k, v in values.items() if v is not None]
        missing = any(t is pd.NaT for t in stamps.values())
        unnamed = any(kind == "unnamed" for kind, _ in kinds.values())
        # A zone is inferred only when every set value is a Timestamp in that
        # one named zone and it agrees with tz; any other mixture would change
        # how the remaining values are read on replay.
        inferable = (
            len(named) == 1
            and all(k in kinds and kinds[k][0] == "named" for k in set_values)
            and self.tz in (None, *named)
        )
        if missing or unnamed or (named and not inferable):
            config.update(values)  # replay-only: exact replay, not storable
            config["tz"] = self.tz
            return config
        for k, v in values.items():
            config[k] = self._iso(stamps[k]) if k in stamps else v
        config["tz"] = named.pop() if named else self.tz
        return config

    @property
    def explanation(self):
        if not hasattr(self, "ix_after"):
            return None

        def _fmt(v):
            return str(pd.Timestamp(v).date()) if v is not None else None

        # Effective window edges (set by _execute); fall back to the params
        # for the rare cases where explanation is read without ix_after (the
        # base-class guard above normally prevents this).
        es = _fmt(getattr(self, "_effective_start", None))
        ee = _fmt(getattr(self, "_effective_end", None))
        s, e, td = _fmt(self.start), _fmt(self.end), _fmt(self.test_date)
        d = self.days

        if td is not None:
            if d is None:
                return None
            if self.drop:
                return (
                    f"Data within a {d}-day window centered on {td} "
                    f"({es} to {ee}) was removed."
                )
            return (
                f"Data outside a {d}-day window centered on {td} "
                f"({es} to {ee}) was removed."
            )
        if s is not None and e is not None:
            if self.drop:
                return f"Data between {es} and {ee} was removed."
            return f"Data outside the period {es} to {ee} was removed."
        if s is not None:
            if d is not None:
                if self.drop:
                    return (
                        f"Data within the {d}-day period from {es} to {ee} was removed."
                    )
                return f"Data outside the {d}-day period from {es} to {ee} was removed."
            if self.drop:
                return f"Data from {es} onward was removed."
            return f"Data before {es} was removed."
        if e is not None:
            if d is not None:
                if self.drop:
                    return (
                        f"Data within the {d}-day period from {es} to {ee} was removed."
                    )
                return f"Data outside the {d}-day period from {es} to {ee} was removed."
            if self.drop:
                return f"Data up to {ee} was removed."
            return f"Data after {ee} was removed."
        return None


class TimeOfDay(BaseFilter):
    """Keep (or drop) the intervals inside a daily clock-time window.

    Applies ``DataFrame.between_time(start_time, end_time)`` — the first-class
    equivalent of ``Custom(pd.DataFrame.between_time, start, end)``, which is
    how notebooks have expressed a fixed daily shading window. Both bounds are
    inclusive clock times (``"HH:MM"``). A window that wraps midnight
    (``start_time`` later than ``end_time``) selects the wrapped span, matching
    ``between_time``. By default the window is kept; set ``drop=True`` to
    remove it and keep everything else.
    """

    start_time = param.String(
        default=None,
        allow_None=True,
        doc="Window start clock time, e.g. '08:30'. Inclusive.",
    )
    end_time = param.String(
        default=None,
        allow_None=True,
        doc="Window end clock time, e.g. '18:40'. Inclusive.",
    )
    drop = param.Boolean(
        default=False,
        doc="Remove the daily window from the data instead of keeping it.",
    )

    def _execute(self, capdata):
        if self.start_time is None or self.end_time is None:
            raise ValueError("TimeOfDay requires both start_time and end_time.")
        df = capdata.data_filtered
        window_ix = df.between_time(self.start_time, self.end_time).index
        if self.drop:
            return df.index.difference(window_ix)
        return window_ix

    @property
    def explanation(self):
        if not hasattr(self, "ix_after"):
            return None
        if self.drop:
            return (
                f"Intervals between {self.start_time} and {self.end_time} "
                "each day were removed."
            )
        return (
            f"Intervals outside {self.start_time} to {self.end_time} "
            "each day were removed."
        )


class Custom(BaseFilter):
    """Apply an arbitrary callable to ``capdata.data_filtered`` as a row filter.

    ``func`` is a callable that takes a DataFrame as its first argument and
    returns a DataFrame whose index is the rows to keep. Typical use is a
    pandas DataFrame method like ``pd.DataFrame.dropna`` or
    ``pd.DataFrame.between_time``.

    Unlike most filters, ``func``/``*args``/``**kwargs`` are stored as plain
    instance attributes (not ``param`` parameters). Callables and variadics
    don't fit ``param``'s declared-parameter model; YAML serialization for
    ``func`` (module-qualified-name string) is handled by the YAML plan.
    """

    _explanation_template = "Custom filter {call} was applied."
    _runtime_attrs = frozenset({"func", "args", "kwargs"})

    def __init__(self, func, *args, custom_name=None, **kwargs):
        super().__init__(custom_name=custom_name)
        self.func = func
        self.args = args
        self.kwargs = kwargs

    def _execute(self, capdata):
        result = self.func(capdata.data_filtered, *self.args, **self.kwargs)
        return result.index

    @property
    def args_repr(self):
        """Render ``func_name(arg, ..., k=v, ...)`` — matches the legacy regex.

        Uses ``getattr(self.func, '__name__', repr(self.func))`` because some
        callables (e.g. ``functools.partial`` instances, callable class
        instances) do not expose ``__name__``. Without the guard, accessing
        ``args_repr`` would raise ``AttributeError`` when the step is
        rendered in the filtering summary.
        """
        name = getattr(self.func, "__name__", repr(self.func))
        arg_parts = [repr(a) for a in self.args]
        kwarg_parts = [f"{k}={v!r}" for k, v in self.kwargs.items()]
        return f"{name}({', '.join(arg_parts + kwarg_parts)})"

    def _explanation_values(self):
        return {"call": self.args_repr}

    def to_config(self):
        return {
            "type": "Custom",
            "func": util.callable_to_qualname(self.func),
            "args": list(self.args),
            "kwargs": dict(self.kwargs),
            "custom_name": self.custom_name,
        }

    @classmethod
    def from_config(cls, config):
        config = dict(config)
        func = util.callable_from_qualname(config["func"])
        args = config.get("args") or []
        kwargs = config.get("kwargs") or {}
        return cls(func, *args, custom_name=config.get("custom_name"), **kwargs)


class Outliers(BaseFilter):
    """Remove statistical outliers in the (poa, power) plane via sklearn EllipticEnvelope.

    Reads ``capdata.floc[["poa", "power"]]`` (the regression-mapped columns),
    drops any NaN rows by delegating to ``capdata.filter_missing`` (which
    records its own step), fits ``sklearn.covariance.EllipticEnvelope`` on
    the cleaned 2-D matrix, and keeps the rows whose ``predict`` is 1.

    ``envelope_kwargs`` carries user overrides for ``EllipticEnvelope``;
    defaults (``support_fraction=0.9``, ``contamination=0.04``) are merged in
    at run time. The merged dict is exposed on ``envelope_kwargs_resolved``
    for display.
    """

    _explanation_template = (
        "Statistical outliers in (poa, power), detected via "
        "EllipticEnvelope({kwargs}), were removed."
    )
    _default_envelope_kwargs = {"support_fraction": 0.9, "contamination": 0.04}
    _runtime_attrs = frozenset({"envelope_kwargs_resolved"})

    envelope_kwargs = param.Dict(
        default=None,
        allow_None=True,
        doc="Override kwargs for sklearn EllipticEnvelope. Defaults "
        "(support_fraction=0.9, contamination=0.04) are merged in at run time.",
    )

    def _execute(self, capdata):
        XandY = capdata.floc[["poa", "power"]]
        if XandY.shape[1] > 2:
            warnings.warn(
                "Too many columns. Try running aggregate_sensors before using "
                "filter_outliers."
            )
            return capdata.data_filtered.index

        if XandY.isna().any().any():
            warnings.warn(
                "Poa and/or power columns contain missing values. Calling "
                "filter_missing on poa and power columns before continuing "
                "with filter_outliers."
            )
            capdata.filter_missing(columns=XandY.columns.tolist())
            XandY = capdata.floc[["poa", "power"]]
            # The nested filter_missing step is appended to capdata.filters
            # before this Outliers step, so this step's chain-derived
            # _ix_before resolves to the post-filter_missing state — its
            # removed count reflects only the outlier drop, not the NaN rows.

        resolved = dict(self._default_envelope_kwargs)
        if self.envelope_kwargs:
            resolved.update(self.envelope_kwargs)
        self.envelope_kwargs_resolved = resolved

        X = XandY.values
        clf = sk_cv.EllipticEnvelope(**resolved)
        clf.fit(X)
        mask = clf.predict(X) == 1
        return capdata.data_filtered.index[mask]

    @property
    def args_repr(self):
        """Render ``EllipticEnvelope(k=v, ...)`` using the resolved kwargs."""
        resolved = getattr(self, "envelope_kwargs_resolved", None)
        if resolved is None:
            return super().args_repr
        kw = ", ".join(f"{k}={v}" for k, v in resolved.items())
        return f"EllipticEnvelope({kw})"

    def _explanation_values(self):
        resolved = getattr(self, "envelope_kwargs_resolved", {}) or {}
        kw = ", ".join(f"{k}={v}" for k, v in resolved.items())
        return {"kwargs": kw}


class Clearsky(BaseFilter):
    """Remove intervals where measured GHI doesn't match modeled clear-sky GHI.

    Uses ``pvlib.clearsky.detect_clearsky`` to classify each timestamp as
    clear or cloudy. By default keeps the clear timestamps and removes
    cloudy ones; set ``keep_clear=False`` to invert.

    Requires the ``ghi_mod_csky`` column in ``capdata.data_filtered`` (added
    by ``io.load_data`` when the ``site`` argument is supplied). When
    ``ghi_col`` is None, the measured GHI column is auto-detected from
    ``column_groups`` (the single ``irr-ghi-*`` entry other than
    ``irr-ghi-clear_sky``); multi-column groups are averaged with a warning.
    """

    _explanation_template = (
        "{removed_kind} intervals (detected via pvlib "
        "detect_clearsky({kwargs})) were removed."
    )
    _default_detect_kwargs = {"infer_limits": True}
    _runtime_attrs = frozenset({"detect_kwargs_resolved"})

    ghi_col = param.String(
        default=None,
        allow_None=True,
        doc="Measured GHI column name. Auto-detected from column_groups if None.",
    )
    keep_clear = param.Boolean(
        default=True,
        doc="Keep clear intervals (True) or keep cloudy intervals (False).",
    )
    detect_kwargs = param.Dict(
        default=None,
        allow_None=True,
        doc="Override kwargs for pvlib detect_clearsky. Default "
        "infer_limits=True is merged in at run time.",
    )

    def _execute(self, capdata):
        if "ghi_mod_csky" not in capdata.data_filtered.columns:
            warnings.warn(
                "Modeled clear sky data must be available to run this filter. "
                "Use CapData load_data clear_sky option."
            )
            return capdata.data_filtered.index

        if self.ghi_col is None:
            ghi_keys = []
            for key in capdata.column_groups:
                defs = key.split("-")
                if len(defs) == 1:
                    continue
                if defs[1] == "ghi":
                    ghi_keys.append(key)
            ghi_keys = [k for k in ghi_keys if k != "irr-ghi-clear_sky"]

            if not ghi_keys:
                warnings.warn(
                    "No measured GHI column group found in column_groups. "
                    "Pass column name to ghi_col."
                )
                return capdata.data_filtered.index
            if len(ghi_keys) > 1:
                warnings.warn(
                    "Too many ghi categories. Pass column name to ghi_col to "
                    "use a specific column."
                )
                return capdata.data_filtered.index

            meas_ghi = capdata.floc[ghi_keys[0]]
            if meas_ghi.shape[1] > 1:
                warnings.warn(
                    "Averaging measured GHI data. Pass column name to ghi_col "
                    "to use a specific column."
                )
            meas_ghi = meas_ghi.mean(axis=1)
        else:
            meas_ghi = capdata.data_filtered[self.ghi_col]

        resolved = dict(self._default_detect_kwargs)
        if self.detect_kwargs:
            resolved.update(self.detect_kwargs)
        self.detect_kwargs_resolved = resolved

        clear_per = detect_clearsky(
            measured=meas_ghi,
            clearsky=capdata.data_filtered["ghi_mod_csky"],
            times=meas_ghi.index,
            **resolved,
        )
        if not any(clear_per):
            warnings.warn(
                "No clear periods detected. Try adjusting detect_clearsky "
                "parameters via kwargs."
            )
            return capdata.data_filtered.index

        mask = clear_per if self.keep_clear else ~clear_per
        return capdata.data_filtered.index[mask]

    @property
    def args_repr(self):
        """Render ``detect_clearsky(k=v, ...)`` using the resolved kwargs."""
        resolved = getattr(self, "detect_kwargs_resolved", None)
        if resolved is None:
            return super().args_repr
        kw = ", ".join(f"{k}={v}" for k, v in resolved.items())
        return f"detect_clearsky({kw})"

    def _explanation_values(self):
        resolved = getattr(self, "detect_kwargs_resolved", {}) or {}
        kw = ", ".join(f"{k}={v}" for k, v in resolved.items())
        return {
            "removed_kind": "Cloudy" if self.keep_clear else "Clear",
            "kwargs": kw,
        }


class Backtracking(BaseFilter):
    """Remove intervals where single-axis-tracker backtracking is active.

    Transcribes pvlib's own ``tracking.singleaxis`` backtracking test (Anderson
    & Mikofski 2020): an interval is backtracking-active when the sun is above
    the horizon and row-to-row shade would occur under true-tracking. Solar
    position is computed from ``capdata.site['loc']`` via pvlib; tracker
    geometry defaults to ``capdata.site['sys']`` and is overridable per
    parameter.

    By default keeps true-tracking intervals and removes backtracking-active
    ones; set ``keep_backtracking=True`` to invert (keep only backtracking).

    Degrades to a warn-and-no-op (returns the index unchanged) when pvlib is
    unavailable, ``capdata.site`` (or its ``loc``/``sys``) is missing, or the
    resolved geometry is invalid.
    """

    _explanation_template = (
        "{kind} intervals (gcr={gcr}, axis_tilt={axis_tilt}, "
        "axis_azimuth={axis_azimuth}, cross_axis_tilt={cross_axis_tilt}) "
        "were removed."
    )
    _runtime_attrs = frozenset(
        {
            "axis_tilt_resolved",
            "axis_azimuth_resolved",
            "gcr_resolved",
            "cross_axis_tilt_resolved",
        }
    )

    axis_tilt = param.Number(
        default=None,
        allow_None=True,
        doc="Tracker axis tilt (deg). Resolved from site['sys']['axis_tilt'] "
        "when None.",
    )
    axis_azimuth = param.Number(
        default=None,
        allow_None=True,
        doc="Tracker axis azimuth (deg). Resolved from "
        "site['sys']['axis_azimuth'] when None.",
    )
    gcr = param.Number(
        default=None,
        allow_None=True,
        doc="Ground coverage ratio. Resolved from site['sys']['gcr'] when None.",
    )
    cross_axis_tilt = param.Number(
        default=None,
        allow_None=True,
        doc="Cross-axis tilt (deg) for sloped terrain. Resolved from "
        "site['sys'].get('cross_axis_tilt', 0) when None (flat terrain, "
        "matching pvlib's default). Must be in (-90, 90).",
    )
    keep_backtracking = param.Boolean(
        default=False,
        doc="Keep true-tracking intervals (False) or keep backtracking "
        "intervals (True).",
    )

    def _execute(self, capdata):
        df = capdata.data_filtered

        if pvlib_spec is None:
            warnings.warn(
                "Backtracking filtering requires the pvlib package; "
                "no intervals removed."
            )
            return df.index

        site = getattr(capdata, "site", None)
        if not site or "loc" not in site or "sys" not in site:
            warnings.warn(
                "Backtracking filter requires capdata.site with 'loc' and "
                "'sys'; no intervals removed."
            )
            return df.index

        sys = site["sys"]
        self.axis_tilt_resolved = (
            self.axis_tilt if self.axis_tilt is not None else sys.get("axis_tilt")
        )
        self.axis_azimuth_resolved = (
            self.axis_azimuth
            if self.axis_azimuth is not None
            else sys.get("axis_azimuth")
        )
        self.gcr_resolved = self.gcr if self.gcr is not None else sys.get("gcr")
        self.cross_axis_tilt_resolved = (
            self.cross_axis_tilt
            if self.cross_axis_tilt is not None
            else sys.get("cross_axis_tilt", 0)
        )

        reason = _backtracking_geometry_error(
            self.axis_tilt_resolved,
            self.axis_azimuth_resolved,
            self.gcr_resolved,
            self.cross_axis_tilt_resolved,
        )
        if reason is not None:
            warnings.warn(
                f"Backtracking filter geometry invalid: {reason}; no intervals removed."
            )
            return df.index

        try:
            apparent_zenith, solar_azimuth = self._solar_position(capdata, df)
        except (TypeError, ValueError, KeyError) as err:
            # Malformed site['loc'] (missing key -> TypeError; unknown tz ->
            # ZoneInfoNotFoundError/KeyError) or an unresolvable DST ambiguity
            # (ValueError) must degrade gracefully, not crash the pipeline.
            warnings.warn(
                f"Backtracking filter could not compute solar position "
                f"({type(err).__name__}: {err}); no intervals removed."
            )
            return df.index

        mask = backtracking_active(
            apparent_zenith,
            solar_azimuth,
            self.axis_tilt_resolved,
            self.axis_azimuth_resolved,
            self.gcr_resolved,
            cross_axis_tilt=self.cross_axis_tilt_resolved,
        )
        keep = mask if self.keep_backtracking else ~mask
        return df.index[keep.to_numpy()]

    def _solar_position(self, capdata, df):
        """Compute (apparent_zenith, solar_azimuth) aligned to ``df.index``.

        Builds a pvlib Location from ``capdata.site['loc']`` at the site's true
        altitude and calls ``get_solarposition``. Timezone handling mirrors
        ``calcparams.apparent_zenith``: a tz-naive index is localized with the
        site tz; results are returned tz-naive and reindexed to ``df.index``.

        Ambiguity policy: :func:`captest.clearsky.localize_index` resolves the
        fall-back hour, and spring-forward gaps use
        ``nonexistent="shift_forward"`` rather than ``"NaT"``. These near-midnight
        edge intervals sit below the horizon (``apparent_zenith > 90``), where the
        predicate is ``False`` regardless, so the exact wall-clock offset does not
        affect the result. Any residual localization error is caught by
        ``_execute`` and turned into a warn-and-no-op.
        """
        from pvlib.location import Location

        loc = capdata.site["loc"]
        location = Location(**loc)
        times = df.index
        if times.tz is None:
            times = localize_index(times, loc["tz"], nonexistent="shift_forward")
        solpos = location.get_solarposition(times)
        solpos.index = solpos.index.tz_localize(None)
        target = df.index.tz_localize(None) if df.index.tz is not None else df.index
        apparent_zenith = solpos["apparent_zenith"].reindex(target)
        solar_azimuth = solpos["azimuth"].reindex(target)
        return apparent_zenith, solar_azimuth

    def _args_for_repr(self):
        vals = dict(self.param.values())
        for key in ("axis_tilt", "axis_azimuth", "gcr", "cross_axis_tilt"):
            resolved = getattr(self, f"{key}_resolved", None)
            if resolved is not None:
                vals[key] = resolved
        return vals

    def _explanation_values(self):
        kind = "Non-backtracking" if self.keep_backtracking else "Backtracking-active"
        return {
            "kind": kind,
            "gcr": getattr(self, "gcr_resolved", self.gcr),
            "axis_tilt": getattr(self, "axis_tilt_resolved", self.axis_tilt),
            "axis_azimuth": getattr(self, "axis_azimuth_resolved", self.axis_azimuth),
            "cross_axis_tilt": getattr(
                self, "cross_axis_tilt_resolved", self.cross_axis_tilt
            ),
        }


class Pvsyst(BaseFilter):
    """Remove PVsyst intervals operating off the maximum power point.

    Drops rows where any of the PVsyst current-limit columns
    (``IL Pmin``/``IL Vmin``/``IL Pmax``/``IL Vmax``) is greater than 0.
    Column names with spaces or underscores are both recognized; a missing
    column warns and is skipped.
    """

    _explanation_template = (
        "PVsyst intervals operating off the maximum power point "
        "(IL Pmin/Vmin/Pmax/Vmax > 0) were removed."
    )

    def _execute(self, capdata):
        df = capdata.data_filtered
        columns = ["IL Pmin", "IL Vmin", "IL Pmax", "IL Vmax"]
        index = df.index
        for column in columns:
            if column not in df.columns:
                column = column.replace(" ", "_")
            if column in df.columns:
                indices_to_drop = df[df[column] > 0].index
                if not index.equals(indices_to_drop):
                    index = index.difference(indices_to_drop)
            else:
                warnings.warn(
                    "{} or {} is not a column in the data.".format(
                        column, column.replace("_", " ")
                    )
                )
        return index


class Shade(BaseFilter):
    """Remove intervals of array shading.

    By default removes rows where the PVsyst ``FShdBm`` shading-fraction
    column is below ``fshdbm`` (default 1.0 — i.e. any shading). Pass a
    ``query_str`` to instead filter via ``DataFrame.query`` (e.g. when only
    a shading-loss column is available): ``"ShdLoss<=50"``.
    """

    _explanation_template = (
        "Intervals of array shading (kept where {query}) were removed."
    )

    fshdbm = param.Number(
        default=1.0,
        doc="Shading-fraction threshold; rows with FShdBm below this are "
        "removed. Ignored when query_str is given.",
    )
    query_str = param.String(
        default=None,
        allow_None=True,
        doc="Optional DataFrame.query expression overriding the FShdBm test.",
    )

    def _execute(self, capdata):
        df = capdata.data_filtered
        fshdbm = self.fshdbm  # noqa: F841 - referenced via @fshdbm in query
        query_str = self.query_str
        if query_str is None:
            query_str = "FShdBm>=@fshdbm"
        return df.query(query_str).index

    def _explanation_values(self):
        # For the default query, render the resolved fshdbm value rather than
        # the literal "@fshdbm" placeholder (which is only needed by df.query).
        if self.query_str is None:
            return {"query": f"FShdBm>={self.fshdbm}"}
        return {"query": self.query_str}


class PowerFactor(BaseFilter):
    """Remove intervals with a power factor below a threshold.

    Keeps rows where every column in the power-factor group (the first
    ``column_groups`` key beginning with ``pf``) has an absolute value at or
    above ``pf``.
    """

    _explanation_template = "Intervals with a power factor below {pf} were removed."

    pf = param.Number(
        default=None,
        allow_None=True,
        doc="Power-factor threshold, e.g. 0.999. Rows with any |pf| below "
        "this are removed.",
    )

    def _execute(self, capdata):
        selection = None
        for key in capdata.column_groups:
            if key.find("pf") == 0:
                selection = key
        if selection is None:
            warnings.warn(
                "No power factor column group found in column_groups; "
                "filter_pf made no changes."
            )
            return capdata.data_filtered.index
        df = capdata.data_filtered[capdata.column_groups[selection]]
        mask = (df.abs() >= self.pf).all(axis=1)
        return capdata.data_filtered.index[mask]


class Power(BaseFilter):
    """Remove intervals at or above a power threshold.

    With ``percent`` set, ``power`` is treated as nameplate and the effective
    threshold is ``power * (1 - percent)``. ``columns`` selects the power
    data: None uses the regression power column; a column-group key applies
    the threshold across the group; a bare column name uses that column.
    """

    _explanation_template = "Intervals at or above {threshold} power were removed."
    _runtime_attrs = frozenset({"power_threshold"})

    power = param.Number(
        default=None,
        allow_None=True,
        doc="Power threshold (or nameplate if percent set).",
    )
    percent = param.Number(
        default=None,
        allow_None=True,
        doc="If set, threshold is power*(1-percent). Decimal, e.g. 0.01 for 1%.",
    )
    columns = param.Parameter(
        default=None,
        doc="Column or column-group to filter on. None uses the regression "
        "power column. A non-string non-None value warns and is a no-op "
        "(preserving the legacy validation path).",
    )

    def _execute(self, capdata):
        power = self.power
        if self.percent is not None:
            power = power * (1 - self.percent)
        self.power_threshold = power

        multiple_columns = False
        if self.columns is None:
            power_data = capdata.get_reg_cols("power")
        elif isinstance(self.columns, str):
            if self.columns in capdata.column_groups:
                power_data = capdata.floc[self.columns]
                multiple_columns = True
            else:
                power_data = pd.DataFrame(capdata.data_filtered[self.columns])
                power_data = power_data.rename(columns={power_data.columns[0]: "power"})
        else:
            warnings.warn("columns must be None or a string.")
            return capdata.data_filtered.index

        if multiple_columns:
            mask = power_data.apply(lambda x: all(x.le(power, fill_value=True)), axis=1)
        else:
            mask = power_data["power"] < power
        return capdata.data_filtered.index[mask]

    def _explanation_values(self):
        return {"threshold": getattr(self, "power_threshold", self.power)}


class Days(BaseFilter):
    """Keep (or drop) the timestamps belonging to a list of days.

    Each entry in ``days`` selects all timestamps on that calendar day
    (``DataFrame.loc[day]``). A Timestamp or other datetime-like entry selects
    the calendar day it falls on. By default only those days are kept; set
    ``drop=True`` to remove them and keep everything else.
    """

    days = param.List(
        default=None,
        allow_None=True,
        doc="Days to select (or drop). Each is a date string or Timestamp.",
    )
    drop = param.Boolean(
        default=False,
        doc="Drop the listed days instead of keeping only them.",
    )

    def _execute(self, capdata):
        df = capdata.data_filtered
        ix_all_days = None
        for day in self.days:
            if not isinstance(day, str):
                # .loc matches a Timestamp exactly (one row, returned as a Series
                # indexed by column name); only a date string selects the day.
                day = pd.Timestamp(day).strftime("%Y-%m-%d")
            ix_day = df.loc[day].index
            ix_all_days = ix_day if ix_all_days is None else ix_all_days.union(ix_day)
        if self.drop:
            return df.index.difference(ix_all_days)
        return ix_all_days

    @property
    def explanation(self):
        if not hasattr(self, "ix_after"):
            return None
        days = ", ".join(str(d) for d in (self.days or []))
        if self.drop:
            return f"Timestamps on the days [{days}] were removed."
        return f"All timestamps except the days [{days}] were removed."


class Missing(BaseFilter):
    """Remove rows with missing data (NaN) in the regression columns.

    By default checks the columns identified by ``regression_cols`` (via the
    ``regcols`` floc key); pass ``columns`` to restrict the NaN check to a
    subset.
    """

    _explanation_template = (
        "Intervals with missing data in the regression columns were removed."
    )

    columns = param.List(
        default=None,
        allow_None=True,
        doc="Subset of columns to check for NaN. None uses the regression columns.",
    )

    def _execute(self, capdata):
        if self.columns is None:
            return capdata.floc["regcols"].dropna().index
        return capdata.floc[self.columns].dropna().index


class Regression(BaseFilter):
    """Remove intervals whose regression residuals are statistical outliers.

    Fits the CapData regression formula (``capdata.regression_formula``) to the
    regression columns and keeps only rows whose residual is within ``n_std``
    residual standard deviations. The fitted statsmodels result is exposed on
    ``self.regression_model`` after ``_execute`` so callers (e.g.
    ``CapData.fit_regression``) can print its summary.
    """

    _explanation_template = (
        "Intervals with regression residuals beyond {n_std} standard "
        "deviations were removed."
    )
    _runtime_attrs = frozenset({"regression_model"})

    n_std = param.Number(
        default=2,
        doc="Residual cutoff in standard deviations; rows beyond this are removed.",
    )

    def _execute(self, capdata):
        df = capdata.get_reg_cols()
        if df.isna().any().any():
            warnings.warn(
                "Regression columns contain missing values. Calling "
                "filter_missing before fitting the regression."
            )
            capdata.filter_missing()
            df = capdata.get_reg_cols()
        reg = fit_model(df, fml=capdata.regression_formula)
        self.regression_model = reg
        threshold = self.n_std * reg.scale**0.5
        return reg.resid[reg.resid.abs() < threshold].index


def _encode_func_value(v):
    """Make one RepCond.func value yaml-safe.

    ``perc_wrap(N)`` callable -> ``"perc_N"``; any other named callable ->
    ``"module:qualname"`` (lambdas/closures raise via ``callable_to_qualname``);
    strings (e.g. ``"mean"``) and ``None`` pass through unchanged.
    """
    if callable(v):
        encoded = util._perc_wrap_to_string(v)
        if callable(encoded):  # not a perc_wrap callable -> a named callable
            return util.callable_to_qualname(v)
        return encoded
    return v


def _decode_func_value(v):
    """Inverse of ``_encode_func_value``.

    ``"module:qualname"`` -> imported callable; ``"perc_N"`` -> ``perc_wrap(N)``;
    other strings (``"mean"``) and ``None`` pass through.
    """
    if isinstance(v, str) and ":" in v:
        return util.callable_from_qualname(v)
    return util._resolve_perc_string(v)


def _func_display(v):
    """Summary text for one RepCond.func value: callables by ``__name__``."""
    if callable(v):
        return getattr(v, "__name__", repr(v))
    return repr(v)


class RepCond(BaseSummaryStep):
    """Reporting-conditions calculation as a zero-removal summary step.

    Computes ``capdata.rc`` from the filtered data at this point in the chain
    (or, in values mode, sets it from the step's ``values``)
    and returns the index **unchanged** (``pts_removed == 0``), so the step
    appears in the summary at its position relative to the filters that
    preceded it. The reporting-conditions math is not duplicated here: it lives
    in ``CapData._calc_rep_cond``, reached via the runtime ``capdata`` argument
    so ``filters.py`` needs no import of ``capdata`` or ``ReportingIrradiance``.
    Inherits ``BaseSummaryStep`` directly (not ``BaseFilter``) because it is not
    a row filter; it still belongs in ``capdata.filters`` because that list
    accepts any ``BaseSummaryStep``.
    """

    func = param.Parameter(
        default=None,
        doc="Aggregation(s) for each rhs variable: dict/str/callable/None.",
    )
    w_vel = param.Parameter(
        default=None,
        doc="Override for the wind-speed reporting condition.",
    )
    irr_bal = param.Boolean(
        default=False,
        doc="Use ReportingIrradiance to balance the irradiance band.",
    )
    percent_filter = param.Number(
        default=20,
        doc="Percent band around the reporting irradiance (irr_bal only).",
    )
    front_poa = param.String(
        default="poa",
        doc="regression_cols key used as the irradiance driver (irr_bal only).",
    )
    rc_kwargs = param.Dict(
        default=None,
        allow_None=True,
        doc="Extra kwargs forwarded to ReportingIrradiance (irr_bal only).",
    )
    values = param.Dict(
        default=None,
        allow_None=True,
        doc="Manual reporting conditions: regression rhs variable -> value. "
        "When set, the step sets rc from these values instead of computing it. "
        "Excludes the computed parameters (they must hold their defaults).",
    )

    _explanation_template = (
        "Reporting conditions were calculated (no intervals removed)."
    )

    @property
    def explanation(self):
        """Describe the step; values mode reads differently from computed mode."""
        if self.values is None:
            return super().explanation
        if not hasattr(self, "ix_after"):
            return None
        return (
            "Reporting conditions were set from the step's values "
            "(no intervals removed)."
        )

    _COMPUTED_PARAMS = (
        "func",
        "w_vel",
        "irr_bal",
        "percent_filter",
        "front_poa",
        "rc_kwargs",
    )

    @classmethod
    def _computed_param_defaults(cls):
        """Return ``{name: default}`` for the computed (non-``values``) params."""
        return {name: cls.param[name].default for name in cls._COMPUTED_PARAMS}

    def __init__(self, **params):
        if params.get("values") is not None:
            params["values"] = self._validate_values(params["values"])
        super().__init__(**params)
        self._check_values_exclusive()

    @staticmethod
    def _validate_values(values):
        """Return ``values`` with every value coerced to a finite ``float``.

        Real numbers only (numpy scalars accepted); bool, NaN, +-inf and
        strings are refused, as is an empty mapping.
        """
        if not values:
            raise ValueError("values must name at least one variable")
        return util.coerce_finite_floats(values)

    def _check_values_exclusive(self):
        """Raise ``ValueError`` if ``values`` is set alongside computed params.

        The rule is "at its default", so a config in the old full shape with
        ``values`` added still loads. Not run as a param watcher: batched
        ``param.update`` mode switches must not raise on intermediate states.
        """
        if self.values is None:
            return
        offenders = []
        for name, default in self._computed_param_defaults().items():
            current = getattr(self, name)
            if current is None or default is None:
                at_default = current is default
            else:
                at_default = current == default
            if not at_default:
                offenders.append(name)
        if offenders:
            raise ValueError(
                "RepCond values cannot be combined with computed "
                f"parameters: {', '.join(offenders)} must be at their defaults"
            )

    def _args_for_repr(self):
        """Show callables in ``func`` by name (e.g. ``perc_wrap(60)``).

        The default rendering would show a callable inside a ``func`` dict by
        its object repr (``<function ... at 0x...>``). Callables without a
        ``__name__`` (e.g. ``functools.partial``) fall back to ``repr``.
        """
        values = super()._args_for_repr()
        func = values.get("func")
        if isinstance(func, dict):
            items = ", ".join(f"{k!r}: {_func_display(v)}" for k, v in func.items())
            values["func"] = f"{{{items}}}"
        elif callable(func):
            values["func"] = _func_display(func)
        return values

    def _execute(self, capdata):
        self._check_values_exclusive()
        for other in capdata.filters:
            if (
                isinstance(other, RepCond)
                and other is not self
                and (self.values is not None or other.values is not None)
            ):
                labels = capdata._step_labels()
                i = capdata.filters.index(other)
                this = f"{self.custom_name or type(self).__name__} (step {len(capdata.filters)})"
                prev = f"{labels[i]} (step {i})"
                with_values = [
                    n
                    for n, st in ((this, self), (prev, other))
                    if st.values is not None
                ]
                warnings.warn(
                    f"RepCond step {this} follows {prev} on "
                    f"{capdata.name!r}; values on {' and '.join(with_values)}. "
                    "The later step overwrites the earlier one's reporting "
                    "conditions.",
                    UserWarning,
                    stacklevel=2,
                )
                break
        if self.values is not None:
            capdata._set_rep_cond_values(self.values)
            return capdata.data_filtered.index
        capdata._calc_rep_cond(
            self.func,
            self.w_vel,
            self.irr_bal,
            self.percent_filter,
            self.front_poa,
            self.rc_kwargs,
        )
        return capdata.data_filtered.index

    def to_config(self):
        if self.values is not None:
            # Minimal shape: computed params omitted so the mode is visible.
            config = {"type": type(self).__name__}
            config.update(util.params_to_config(self))
            for name in self._COMPUTED_PARAMS:
                config.pop(name)
            validated = self._validate_values(self.values)
            config["values"] = {str(k): v for k, v in validated.items()}
            return config
        config = super().to_config()
        config.pop("values", None)
        func = self.func
        if isinstance(func, dict):
            config["func"] = {k: _encode_func_value(v) for k, v in func.items()}
        else:
            config["func"] = _encode_func_value(func)
        return config

    @classmethod
    def from_config(cls, config):
        config = dict(config)
        config.pop("type", None)
        func = config.get("func")
        if isinstance(func, dict):
            config["func"] = {k: _decode_func_value(v) for k, v in func.items()}
        else:
            config["func"] = _decode_func_value(func)
        return cls(**config)


FILTER_REGISTRY = {
    "Irradiance": Irradiance,
    "RollingStd": RollingStd,
    "AbsDiffPrev": AbsDiffPrev,
    "BooleanFlag": BooleanFlag,
    "Pvsyst": Pvsyst,
    "Shade": Shade,
    "Time": Time,
    "TimeOfDay": TimeOfDay,
    "Days": Days,
    "Outliers": Outliers,
    "PowerFactor": PowerFactor,
    "Power": Power,
    "Custom": Custom,
    "Sensors": Sensors,
    "Clearsky": Clearsky,
    "Backtracking": Backtracking,
    "Missing": Missing,
    "Regression": Regression,
    "RepCond": RepCond,
}


def step_from_config(d):
    """Build a filter step from a ``to_config()`` dict via ``FILTER_REGISTRY``."""
    d = dict(d)
    cls_name = d.pop("type")
    if cls_name not in FILTER_REGISTRY:
        suggestion = difflib.get_close_matches(cls_name, FILTER_REGISTRY, n=1)
        hint = f" Did you mean {suggestion[0]!r}?" if suggestion else ""
        raise ValueError(f"Unknown filter type {cls_name!r} in pipeline config.{hint}")
    return FILTER_REGISTRY[cls_name].from_config(d)
