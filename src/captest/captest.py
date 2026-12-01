"""Unified test orchestrator and supporting utilities.

This module houses the ``CapTest`` class, the ``TEST_SETUPS`` registry of
named regression presets, the ``CapTestResults`` results container, and small
formatting helpers (``highlight_pvals``, ``perc_wrap``) consumed by
``CapTest`` methods that compare a measured + modeled pair of ``CapData``
instances.

Import direction
----------------
At module-import time the dependency is one-way only:
``captest.captest`` -> ``captest.capdata``. ``CapData`` is imported here at
module scope so ``CapTest`` can declare ``meas``/``sim`` as
``param.ClassSelector(class_=CapData)``. ``captest.capdata`` does NOT import
anything from this module at import time; the single-CapData helper
``predict_at_rc`` is imported lazily from within
``CapTest.captest_results``.
"""

import copy
import difflib
import hashlib
import importlib.util
import inspect
import os
import textwrap
import warnings
import weakref
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
import param
import yaml

from captest import prtest, util
from captest.calcparams import DOWNSTREAM_PARAMS
from captest.capdata import CapData
from captest.filters import spans_year, wrap_year_end
from captest.plotting import ScatterBifiPowerTc, ScatterPlot
from captest.setup import (
    Calc,
    Column,
    DerivationError,
    PrSetup,
    RepConditions,
    SetupFitError,
    Side,
    TestSetup,
    canonical_json,
    check_project_fit,
    derive,
    derive_pr,
    load_setup,
    walk_nodes,
)
from captest.util import perc_wrap, to_native

_hv_spec = importlib.util.find_spec("holoviews")
if _hv_spec is not None:
    import holoviews as hv
else:  # pragma: no cover - optional dep
    hv = None


def highlight_pvals(s):
    """Highlight Series entries >= 0.05 with a yellow background.

    Intended for use with ``pandas.io.formats.style.Styler.apply``. Consumed
    by ``CapTestResults.styled_pvalues``.
    """
    is_greaterthan = s >= 0.05
    return ["background-color: yellow" if v else "" for v in is_greaterthan]


@dataclass
class CapTestResults:
    """Structured results of a measured-vs-modeled capacity test.

    Returned by :meth:`CapTest.captest_results`. ``str(results)`` (or
    :meth:`summary`) reproduces the legacy printed report;
    :meth:`styled_pvalues` reproduces the legacy p-value Styler.

    ``kind``, :attr:`ratio` and :attr:`expected_ratio` are the headline
    accessors shared with :class:`captest.prtest.PrTestResults`, so code that
    reports a result need not know which kind of test produced it.

    Attributes
    ----------
    cap_ratio : float
        Headline capacity test ratio ``actual / expected`` — the ratio the
        pass/fail decision was made on, from the full regression.
    passed : bool
        Pass/fail result for the headline ratio against ``tolerance``.
    tolerance : str
        The ``CapTest.test_tolerance`` string the test was judged against.
    bounds : str
        Human-readable capacity bounds string for the tolerance.
    expected_capacity : float
        Predicted modeled test output at reporting conditions.
    actual_capacity : float
        Predicted measured test output at reporting conditions.
    tested_capacity : float
        ``ac_nameplate`` times the capacity ratio.
    points_used : dict
        Points remaining after filtering, keyed by ``'meas'`` / ``'sim'``.
    regression_tables : dict
        Per-side DataFrames of regression terms with ``coef``, ``pvalue``,
        ``std_err``, ``t``, ``ci_low`` and ``ci_high`` columns (the interval
        is the 95% confidence interval), keyed by ``'meas'`` / ``'sim'``.
    rc : pandas.DataFrame
        The reporting conditions both regressions were predicted at.
    rc_source : str or None
        Provenance of ``rc`` (``'meas'``, ``'sim'``, or ``'manual'``);
        ``None`` only when ``CapTest.rc_source`` was cleared while an RC
        stayed set.
    rc_kind : str or None
        Whether ``rc`` was ``'computed'`` from data or typed in
        (``'manual'``); ``None`` when ``CapTest.rc_kind`` was never set.
    regression_stats : dict or None
        Per-side regression record from
        :func:`captest.capdata.regression_statistics` at ``rc``, keyed by
        ``'meas'`` / ``'sim'``. ``None`` when not computed. The record,
        ``prediction`` included, stays in each fit's own units, so on a
        mixed-unit test it will not match the rescaled headline
        ``actual_capacity``.
    """

    cap_ratio: float
    passed: bool
    tolerance: str
    bounds: str
    expected_capacity: float
    actual_capacity: float
    tested_capacity: float
    points_used: dict
    regression_tables: dict
    rc: pd.DataFrame
    rc_source: str | None
    rc_kind: str | None = None
    regression_stats: dict | None = None

    kind: ClassVar[str] = "cap_ratio"

    @property
    def ratio(self):
        """float: The headline ratio, ``cap_ratio``."""
        return self.cap_ratio

    @property
    def expected_ratio(self):
        """float: The ratio a perfect system scores, always 1.0."""
        return 1.0

    def summary(self):
        """Return the legacy printed report as a string."""
        result = "PASS" if self.passed else "FAIL"
        lines = [
            f"Using reporting conditions from {self.rc_source}. \n",
            "{:<30s}{}".format("Capacity Test Result:", result),
            "{:<30s}{:0.3f}".format("Modeled test output:", self.expected_capacity),
            "{:<30s}{:0.3f}".format("Actual test output:", self.actual_capacity),
            "{:<30s}{:0.3f}".format("Tested output ratio:", self.cap_ratio),
            "{:<30s}{:0.3f}".format("Tested Capacity:", self.tested_capacity),
            "{:<30s}{}\n".format("Bounds:", self.bounds),
        ]
        return "\n".join(lines)

    def __str__(self):
        return self.summary()

    def styled_pvalues(self):
        """Return the legacy p-value/params Styler built from this object.

        Returns
        -------
        pandas.io.formats.style.Styler
            Styled DataFrame with p-values and coefficients for both sides;
            p-values >= 0.05 are highlighted.
        """
        df_pvals = pd.DataFrame(
            {
                "das_pvals": self.regression_tables["meas"]["pvalue"],
                "sim_pvals": self.regression_tables["sim"]["pvalue"],
                "das_params": self.regression_tables["meas"]["coef"],
                "sim_params": self.regression_tables["sim"]["coef"],
            }
        )
        return df_pvals.style.format("{:20,.5f}").apply(
            highlight_pvals, subset=["das_pvals", "sim_pvals"]
        )


# --- TEST_SETUPS registry -------------------------------------------------


def scatter_default(cd, **kwargs):
    """Formula-agnostic scatter of regression lhs vs. first rhs variable.

    Thin wrapper around
    :class:`captest.plotting.ScatterPlot`. Forwards every keyword argument
    through to the class constructor, so callers can opt into the
    AM/PM split, temperature-corrected power, and timeseries-pairing
    features without changing call sites.

    Parameters
    ----------
    cd : CapData
        Must have ``regression_formula`` set and ``regression_cols``
        resolved (e.g. via ``CapTest.setup()`` or
        ``cd.process_regression_columns()``).
    **kwargs
        Forwarded to :class:`ScatterPlot`. See its docstring for the full
        parameter surface.

    Returns
    -------
    hv.Layout
        A single-panel Layout wrapping the scatter plot.
    """
    return ScatterPlot(cd=cd, **kwargs).view()


def scatter_etotal(cd, **kwargs):
    """Single scatter of regression lhs vs. the ``e_total`` column.

    Intended for the ``bifi_e2848_etotal_rear_shade_sim`` /
    ``bifi_e2848_etotal_rear_shade_meas`` presets. Thin wrapper around
    :class:`captest.plotting.ScatterPlot`; resolves the x column from
    ``cd.regression_cols['poa']`` after ``process_regression_columns``
    has materialized the calculated e_total column.
    """
    return ScatterPlot(cd=cd, **kwargs).view()


def scatter_bifi_power_tc(cd, **kwargs):
    """Two-panel layout: lhs vs. ``poa`` and lhs vs. ``rpoa``.

    Intended for the ``bifi_power_tc`` preset whose regression formula is
    ``power ~ poa + rpoa`` (with ``power`` resolved to the
    temperature-corrected calculated column). Thin wrapper around
    :class:`captest.plotting.ScatterBifiPowerTc`; each rhs variable gets
    its own panel.
    """
    return ScatterBifiPowerTc(cd=cd, **kwargs).view()


#: Scatter-plot callables a setup may name under ``scatter_plots``.
SCATTER_REGISTRY = {
    "default": scatter_default,
    "etotal": scatter_etotal,
    "bifi_power_tc": scatter_bifi_power_tc,
}

#: Directory of shipped preset documents.
SETUPS_DIR = Path(str(resources.files("captest").joinpath("setups")))


def _suggest_unknown_key(unknown, known):
    """Return a 'did you mean X?' hint or empty string."""
    matches = difflib.get_close_matches(unknown, list(known), n=1)
    return f" Did you mean {matches[0]!r}?" if matches else ""


def _check_scatter_name(name):
    """Raise ``ValueError`` (with a hint) if ``name`` is not a scatter callable."""
    if name not in SCATTER_REGISTRY:
        raise ValueError(
            f"Unknown scatter_plots {name!r}."
            f"{_suggest_unknown_key(name, SCATTER_REGISTRY)}"
        )


def load_presets(directory=None):
    """Load every ``*.yaml`` preset in ``directory`` (default ``SETUPS_DIR``).

    Parameters
    ----------
    directory : str or pathlib.Path, optional
        Directory of preset documents. Defaults to ``SETUPS_DIR``.

    Returns
    -------
    dict
        Preset name -> :class:`captest.setup.TestSetup` or
        :class:`captest.setup.PrSetup` (by each document's ``kind``), sorted
        by name.

    Raises
    ------
    pydantic.ValidationError, ValueError
        A preset that fails to validate raises at import; a broken shipped
        preset must never be silently absent.
    """
    directory = Path(directory) if directory is not None else SETUPS_DIR
    presets = {}
    for path in sorted(directory.glob("*.yaml")):
        tsd = load_setup(path)
        if tsd.name != path.stem:
            raise ValueError(f"{path.name}: name {tsd.name!r} must equal the file stem")
        if isinstance(tsd, TestSetup):
            _check_scatter_name(tsd.scatter_plots)
        presets[tsd.name] = tsd
    return presets


#: Registry of shipped capacity-test presets.
TEST_SETUPS = load_presets()


def regression_setups():
    """Names of the registered regression setups, sorted.

    Returns
    -------
    list of str
    """
    return sorted(
        name for name, setup in TEST_SETUPS.items() if isinstance(setup, TestSetup)
    )


def pr_setups():
    """Names of the registered PR setups, sorted.

    Returns
    -------
    list of str
    """
    return sorted(
        name for name, setup in TEST_SETUPS.items() if isinstance(setup, PrSetup)
    )


def test_setups(options=True, descriptions=False):
    """
    Display test setups available.

    Parameters
    ----------
    options: bool, default True
        List the names of the test setups, each with its kind in brackets
        (``regression`` or ``pr``).
    descriptions: bool, default False
        List the descriptions of the test setups.

    Returns
    -------
    None
    """
    if options:
        print("All options")
        print("=" * 60)
        for name, setup in TEST_SETUPS.items():
            print(f"{name} [{setup.kind}]")

    if descriptions:
        if options:
            print("\n\n")
        print("Descriptions")
        print("=" * 60)
        for name, setup in TEST_SETUPS.items():
            print("\n")
            print(f"{name}")
            print("-" * 60)
            print(textwrap.fill(setup.description, 60))


def _merge_rep_conditions(base, override):
    """Partial-merge ``override`` onto ``base`` rep_conditions dict.

    Top-level keys in ``override`` replace corresponding keys in ``base``.
    If both have ``func`` dicts, the ``override['func']`` is merged one level
    deep (per-variable) onto ``base['func']``.
    """
    merged = copy.deepcopy(base)
    if not override:
        return merged
    for key, val in override.items():
        if (
            key == "func"
            and isinstance(val, dict)
            and isinstance(merged.get("func"), dict)
        ):
            merged_func = copy.deepcopy(merged["func"])
            merged_func.update(val)
            merged["func"] = merged_func
        else:
            merged[key] = copy.deepcopy(val)
    return merged


#: Overrides merged onto the preset rather than replacing it; empty is no change.
_MERGED_OVERRIDES = ("reg_cols_meas", "reg_cols_sim", "rep_conditions")

_RESOLVE_KEYS = (
    "reg_cols_meas",
    "reg_cols_sim",
    "reg_fml",
    "rep_conditions",
    "params",
    "scatter_plots",
)


def resolve_test_setup(name, overrides=None):
    """Resolve a preset by name plus optional overrides into a ``TestSetup``.

    Parameters
    ----------
    name : str
        Key into ``TEST_SETUPS`` or the literal ``"custom"``.
    overrides : dict or None
        Any of ``reg_cols_meas`` / ``reg_cols_sim`` (merged key by key onto
        the preset's side; ``None`` removes a term), ``rep_conditions``
        (partial-merged: top-level keys replace, ``func`` merges one level
        deep), and ``reg_fml`` / ``params`` / ``scatter_plots`` (replace).
        ``"custom"`` has no base and requires complete ``reg_cols_meas``,
        ``reg_cols_sim`` and ``reg_fml``; it also accepts a ``description``.

    Returns
    -------
    captest.setup.TestSetup or captest.setup.PrSetup
        A ``PrSetup`` when the named preset is a PR setup (only
        ``reg_cols_meas`` / ``reg_cols_sim`` / ``params`` apply to it). For a
        named preset whose overrides change nothing but provenance, the
        ``TEST_SETUPS`` entry itself (``derived_from`` unset, same
        ``content_digest()``).

    Raises
    ------
    KeyError
        Unknown preset name.
    ValueError
        Unknown override key, unknown ``scatter_plots`` name, missing
        ``custom`` requirements, a ``reg_fml`` / ``rep_conditions`` /
        ``scatter_plots`` override on a PR setup, or a ``reg_cols`` override
        that cannot be applied (see :class:`captest.setup.DerivationError`).
    """
    overrides = dict(overrides or {})
    allowed = set(_RESOLVE_KEYS) | ({"description"} if name == "custom" else set())
    unknown = set(overrides) - allowed
    if unknown:
        raise ValueError(f"Unknown override key(s) {sorted(unknown)}")
    if name == "custom":
        missing = {"reg_cols_meas", "reg_cols_sim", "reg_fml"} - set(overrides)
        if missing:
            raise ValueError(
                "test_setup='custom' requires overrides with keys: "
                f"['reg_cols_meas', 'reg_cols_sim', 'reg_fml']; missing: {sorted(missing)}"
            )
        doc = {
            "name": "custom",
            "description": overrides.get("description", ""),
            "reg_fml": overrides["reg_fml"],
            "meas": {"reg_cols": overrides["reg_cols_meas"]},
            "sim": {"reg_cols": overrides["reg_cols_sim"]},
            "params": overrides.get("params") or {},
            "rep_conditions": overrides.get("rep_conditions") or {},
            "scatter_plots": overrides.get("scatter_plots") or "default",
        }
        _check_scatter_name(doc["scatter_plots"])
        return TestSetup.model_validate(doc)
    if name not in TEST_SETUPS:
        available = sorted(TEST_SETUPS) + ["custom"]
        raise KeyError(f"Unknown test_setup={name!r}. Available: {available}")
    base = TEST_SETUPS[name]
    if not any(v is not None for v in overrides.values()):
        return base  # the preset itself, provenance and digest untouched
    if isinstance(base, PrSetup):
        return _resolve_pr_setup(base, overrides)
    if overrides.get("scatter_plots") is not None:
        _check_scatter_name(overrides["scatter_plots"])
    rep_conditions = None
    if overrides.get("rep_conditions"):
        rep_conditions = _merge_rep_conditions(
            base.rep_conditions.model_dump(mode="json"), overrides["rep_conditions"]
        )
    try:
        derived = derive(
            base,
            reg_fml=overrides.get("reg_fml"),
            reg_cols_meas=overrides.get("reg_cols_meas"),
            reg_cols_sim=overrides.get("reg_cols_sim"),
            params=overrides.get("params"),
            rep_conditions=rep_conditions,
            scatter_plots=overrides.get("scatter_plots"),
        )
    except DerivationError as exc:
        raise ValueError(str(exc)) from exc
    # Overrides that change nothing keep the preset's identity: to_yaml writes
    # only the difference, so a reload must resolve to the same setup.
    if _changes_nothing(derived, base):
        return base
    return derived


def _changes_nothing(derived, base):
    """Whether ``derived`` equals ``base`` apart from ``derived_from``.

    Parameters
    ----------
    derived, base : captest.setup.TestSetup or captest.setup.PrSetup

    Returns
    -------
    bool
    """
    return derived.model_copy(update={"derived_from": base.derived_from}) == base


def _resolve_pr_setup(base, overrides):
    """Apply ``overrides`` to the PR preset ``base``.

    Parameters
    ----------
    base : captest.setup.PrSetup
    overrides : dict
        Validated override mapping from :func:`resolve_test_setup`.

    Returns
    -------
    captest.setup.PrSetup
        ``base`` itself when the overrides change nothing but provenance.

    Raises
    ------
    ValueError
        A regression-only key is set, or a ``reg_cols`` override cannot be
        applied.
    """
    for key in ("reg_fml", "rep_conditions", "scatter_plots"):
        if overrides.get(key) is not None:
            raise ValueError(
                f"Override {key!r} does not apply to {base.name!r}: it is a "
                "PR setup (kind: pr) and has no regression."
            )
    try:
        derived = derive_pr(
            base,
            reg_cols_meas=overrides.get("reg_cols_meas"),
            reg_cols_sim=overrides.get("reg_cols_sim"),
            params=overrides.get("params"),
        )
    except DerivationError as exc:
        raise ValueError(str(exc)) from exc
    if _changes_nothing(derived, base):
        return base
    return derived


def _references_column(roles, name):
    """Whether any node of a PR side reads a column called ``name``.

    Looks at ``Column`` nodes at any depth and at literal string arguments
    (or string elements of literal list arguments) of ``Calc`` nodes.

    Parameters
    ----------
    roles : dict
        A side's ``reg_cols`` (role -> node).
    name : str
        Column name to look for.

    Returns
    -------
    bool
    """
    for _, node in walk_nodes(roles):
        if isinstance(node, Column) and node.column == name:
            return True
        if isinstance(node, Calc):
            for value in node.args.values():
                if value == name:
                    return True
                if isinstance(value, (list, tuple)) and name in value:
                    return True
    return False


#: Regression formula a PR test's ``CapData`` carries so that the scatter and
#: plot lookups (which resolve ``power`` and ``poa`` through it) work.
PR_PLOT_FORMULA = "power ~ poa"


def _lift_mapping(sub, key="captest"):
    """Validate a captest sub-mapping and lift it into constructor kwargs.

    The key checks and override lifting that :meth:`CapTest.from_mapping` and
    :func:`resolve_setup_from_mapping` share. Paths are left exactly as
    written (no ``base_dir`` resolution) and ``None`` values are kept.

    Parameters
    ----------
    sub : dict
        Captest sub-mapping. Not mutated.
    key : str, default 'captest'
        Used only in error messages.

    Returns
    -------
    dict
        Keyword arguments for :meth:`CapTest.from_params`, minus the loaders,
        with ``overrides.*`` lifted to top level (``overrides.scatter_plots``
        becomes ``scatter_plots_name``) and ``meas_filters`` /
        ``sim_filters`` / ``meas_checks`` / ``sim_checks`` /
        ``reporting_conditions_values`` / ``overrides`` removed.

    Raises
    ------
    TypeError
        ``sub`` is not a mapping.
    ValueError
        Unknown key, missing ``test_setup``, ``reg_fml`` set twice, or a
        ``custom`` setup without its three regression overrides.
    """
    if not isinstance(sub, dict):
        raise TypeError(f"'sub' must be a mapping; got {type(sub).__name__}.")
    # Unknown-key detection with Levenshtein suggestion.
    for k in sub:
        if k not in _CAPTEST_YAML_KEYS:
            suggestion = _suggest_unknown_key(k, _CAPTEST_YAML_KEYS)
            raise ValueError(
                f"Unknown key {k!r} under the {key!r} sub-mapping.{suggestion}"
            )
    overrides = sub.get("overrides") or {}
    if not isinstance(overrides, dict):
        raise ValueError("'overrides' must be a mapping.")
    for k in overrides:
        if k not in _CAPTEST_OVERRIDE_KEYS:
            suggestion = _suggest_unknown_key(k, _CAPTEST_OVERRIDE_KEYS)
            raise ValueError(f"Unknown key {k!r} under 'overrides'.{suggestion}")
    if "test_setup" not in sub:
        raise ValueError(f"'test_setup' is required under the {key!r} sub-mapping.")
    # Conflicting reg_fml at the top-level and under overrides.
    if sub.get("reg_fml") is not None and overrides.get("reg_fml") is not None:
        raise ValueError(
            "'reg_fml' cannot be set both at the captest top-level and "
            "under 'overrides'; pick one."
        )
    kwargs = {
        k: v
        for k, v in sub.items()
        if k
        not in (
            "overrides",
            "meas_filters",
            "sim_filters",
            "meas_checks",
            "sim_checks",
            "reporting_conditions_values",
        )
    }
    # Lift override keys into direct kwargs; values pass straight to the
    # params and the TestSetup model validates them at setup().
    # ``overrides.scatter_plots`` is the ``scatter_plots_name`` param.
    for k in _CAPTEST_OVERRIDE_KEYS:
        if overrides.get(k) is not None:
            kwargs["scatter_plots_name" if k == "scatter_plots" else k] = overrides[k]
    # 'custom' setup requires the three regression overrides.
    if kwargs.get("test_setup") == "custom":
        for req in ("reg_cols_meas", "reg_cols_sim", "reg_fml"):
            if kwargs.get(req) is None:
                raise ValueError(
                    f"test_setup='custom' requires overrides.{req} to be set."
                )
    return kwargs


def _setup_overrides(values):
    """The :func:`resolve_test_setup` overrides present in ``values``.

    ``None`` values are skipped, and so are empty ``reg_cols_meas`` /
    ``reg_cols_sim`` / ``rep_conditions`` mappings (merging nothing is no
    change), so an untouched test resolves to the preset itself. An empty
    ``params`` is kept: it replaces the preset's constraints wholesale.

    Parameters
    ----------
    values : Mapping
        Holds any of ``reg_cols_meas``, ``reg_cols_sim``, ``reg_fml``,
        ``rep_conditions``, ``params`` and ``scatter_plots_name``.

    Returns
    -------
    dict
    """
    overrides = {}
    for name in (
        "reg_cols_meas",
        "reg_cols_sim",
        "reg_fml",
        "rep_conditions",
        "params",
    ):
        val = values.get(name)
        if val is None or (name in _MERGED_OVERRIDES and not val):
            continue
        overrides[name] = val
    if values.get("scatter_plots_name") is not None:
        overrides["scatter_plots"] = values["scatter_plots_name"]
    return overrides


def resolve_setup_from_mapping(sub, *, key="captest"):
    """Resolve the ``TestSetup`` a captest sub-mapping describes, without data.

    The data-free equivalent of ``CapTest.from_mapping(sub, ...)`` followed
    by ``setup()`` as far as the setup document is concerned: the same key
    checks, the same lifting of top-level and ``overrides`` spellings, the
    same override filtering, then :func:`resolve_test_setup`. It never builds
    a ``CapData``, reads a path or applies prep, so it is safe on a mapping
    whose data is unavailable.

    Parameters
    ----------
    sub : dict
        Captest sub-mapping (a ``to_mapping()`` result or a config section).
        Not mutated.
    key : str, default 'captest'
        Used only in error messages.

    Returns
    -------
    captest.setup.TestSetup
        The preset object itself when the overrides change nothing.

    Raises
    ------
    KeyError
        Unknown preset name.
    ValueError
        Anything :func:`_lift_mapping` or :func:`resolve_test_setup` rejects,
        including an invalid document (``pydantic.ValidationError`` is a
        ``ValueError``).
    TypeError
        ``sub`` is not a mapping.
    """
    kwargs = _lift_mapping(sub, key)
    # from_mapping drops a null test_setup and lets the param default apply;
    # mirror that so both routes accept the same mappings.
    name = kwargs.get("test_setup")
    if name is None:
        name = CapTest.param["test_setup"].default
    return resolve_test_setup(name, _setup_overrides(kwargs))


# --- yaml loading ---------------------------------------------------------


def _serialize_rep_conditions(rc):
    """Return a yaml-safe copy of a ``rep_conditions`` dict.

    ``func`` values are already ``"mean"`` / ``"median"`` / ``"perc_N"``
    strings (the document form); numpy scalars are coerced to native Python
    types via ``util.to_native`` so the dict survives ``yaml.safe_dump``.
    """
    if not isinstance(rc, dict):
        return rc
    return {key: to_native(copy.deepcopy(val)) for key, val in rc.items()}


def _reg_cols_diff(base, resolved):
    """Overrides that turn ``base`` into ``resolved`` (document form).

    Changed or added terms are written as document nodes; terms ``base``
    has and ``resolved`` lacks are written as ``None``.

    Parameters
    ----------
    base, resolved : dict
        Formula variable -> node (``Side.reg_cols``).

    Returns
    -------
    dict
    """
    diff = {}
    for var, node in resolved.items():
        if base.get(var) != node:
            diff[var] = node.model_dump(mode="json")
    for var in base:
        if var not in resolved:
            diff[var] = None
    return diff


_AUTO_WRAP_DAYS = 90


def _meas_warrants_sim_wrap(start, end):
    """Whether a measured window from ``start`` to ``end`` needs the sim wrapped.

    True when the window's midpoint is within ``_AUTO_WRAP_DAYS`` of New Year,
    or when the window spans two calendar years. The midpoint band catches the
    usual 5-90 day test that crosses New Year or sits beside it; the year-span
    check catches a longer window that crosses New Year with its midpoint
    outside the band. A window centred mid-year does neither, so the sim keeps
    its calendar year and a sim window crossing July 1 stays contiguous.

    Both tests use local wall time: a zone-aware window is compared in its own
    zone, as the naive typical-year sim data is.

    Parameters
    ----------
    start, end : pandas.Timestamp
        First and last measured timestamps, both naive or both zone-aware.

    Returns
    -------
    bool
    """
    midpoint = start + (end - start) / 2
    if midpoint.tz is not None:
        midpoint = midpoint.tz_localize(None)
    year_start = pd.Timestamp(year=midpoint.year, month=1, day=1)
    next_year_start = pd.Timestamp(year=midpoint.year + 1, month=1, day=1)
    to_new_year = min(midpoint - year_start, next_year_start - midpoint)
    return to_new_year <= pd.Timedelta(days=_AUTO_WRAP_DAYS) or spans_year(start, end)


def load_config(path, key="captest"):
    """Load and lightly validate the captest sub-mapping from a yaml file.

    Parameters
    ----------
    path : str or Path
        Path to the yaml file. Relative paths in ``meas_path`` / ``sim_path``
        are resolved by callers using ``Path(path).parent`` as the base.
    key : str, default 'captest'
        Top-level key whose value is the CapTest configuration sub-mapping.

    Returns
    -------
    dict
        The sub-mapping at ``key``, as written. ``rep_conditions.func``
        values stay ``"perc_N"`` strings (the document form). Does NOT
        validate against ``CapTest`` param types; ``CapTest.from_yaml`` does
        that.

    Raises
    ------
    KeyError
        If ``key`` is not present at the top level of the yaml file.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(
            f"Top level of yaml file {path!s} must be a mapping; got {type(raw).__name__}."
        )
    if key not in raw:
        available = sorted(raw.keys())
        suggestion = difflib.get_close_matches(key, available, n=1)
        hint = f" Did you mean {suggestion[0]!r}?" if suggestion else ""
        raise KeyError(
            f"Top-level key {key!r} not found in {path!s}. "
            f"Top-level keys present: {available}.{hint}"
        )
    sub = raw[key]
    if not isinstance(sub, dict):
        raise ValueError(
            f"Value at {key!r} must be a mapping; got {type(sub).__name__}."
        )
    return sub


def _is_uri_or_absolute_path(val):
    """Return True if ``val`` should be treated as an absolute location.

    A string is "absolute" in this context if it either:

    * carries a URI scheme (e.g. ``s3://bucket/key``, ``gs://...``,
      ``file:///...``) -- ``"://"`` substring check, or
    * is an absolute filesystem path per :meth:`pathlib.Path.is_absolute`,
      or a rooted path without a drive (``/data/x.csv`` on Windows, which
      depends only on the current drive).

    The scheme check is required because on posix systems
    ``Path("s3://bucket/key").is_absolute()`` returns False (the colon
    becomes part of the first path component), so relying on Path alone
    would incorrectly treat S3 URIs as relative and mangle them during
    path joining.
    """
    s = str(val)
    if "://" in s:
        return True
    # A rooted path without a drive ("/data/x.csv" on Windows) is not
    # is_absolute() there. It depends only on the current drive, not the
    # working directory, so it is left as written rather than joined onto a
    # base directory (a known limitation: a drive change between build and
    # reload changes which file it names).
    p = Path(s)
    return p.is_absolute() or bool(p.root)


def _join_base_and_relative(base_dir, relative):
    """Join a relative path to a base directory, preserving URI schemes.

    Local ``base_dir`` values are joined via :class:`pathlib.Path`.
    URI-scheme ``base_dir`` values (e.g. ``s3://bucket/prefix``) are
    joined by string concatenation because ``Path("s3://...")`` mangles
    the double slash after the scheme.
    """
    base_str = str(base_dir)
    if "://" in base_str:
        return base_str.rstrip("/") + "/" + str(relative).lstrip("/")
    return str(Path(base_str) / relative)


# --- CapTest class --------------------------------------------------------

# PR-test scalar params. They are test-level configuration that only a PR test
# reads; a regression test ignores (and never writes) them.
_PR_SCALAR_KEYS = (
    "dc_nameplate",
    "reference_source",
    "reference_granularity",
    "expected_pr",
    "expected_pr_monthly",
    "t_ref",
    "t_ref_monthly",
    "meas_numerator_kind",
    "sim_numerator_kind",
    "meas_numerator_units",
    "sim_numerator_units",
    "meas_power_units",
    "sim_power_units",
    "degradation_rate",
    "degradation_years",
    "availability",
)
# The subset describing the modeled side, unused with a fixed reference.
_PR_SIM_SCALAR_KEYS = (
    "sim_numerator_kind",
    "sim_numerator_units",
    "sim_power_units",
)
# Per-side validity-check pipelines of a PR test.
_PR_CHECK_KEYS = ("meas_checks", "sim_checks")
# Scalar params every mapping writes, in order. A PR mapping skips
# ``rc_source``: reporting conditions do not apply to a PR test.
_GENERIC_SCALAR_KEYS = (
    "rc_source",
    "ac_nameplate",
    "inv_ac_nameplate",
    "test_tolerance",
    "sim_days",
    "shade_filter_start",
    "shade_filter_end",
    "min_irr",
    "max_irr",
    "clipping_irr",
    "rep_irr_filter",
    "fshdbm",
    "irrad_stability",
    "irrad_stability_threshold",
    "hrs_req",
    "bifaciality",
    "bifacial_frac",
    "rear_shade",
    "power_temp_coeff",
    "base_temp",
    "module_type",
    "racking",
    "spectral_module_type",
    "airmass_model",
    "altitude_override",
)

# Keys of ``captest.captest.CapTest`` params that may appear directly under the
# yaml captest sub-mapping. Used by ``from_yaml`` for unknown-key detection.
_CAPTEST_YAML_KEYS = frozenset(
    {
        "test_setup",
        "reg_fml",
        "reg_cols_meas",
        "reg_cols_sim",
        "rep_conditions",
        "rc_source",
        "sim_days",
        "shade_filter_start",
        "shade_filter_end",
        "ac_nameplate",
        "inv_ac_nameplate",
        "test_tolerance",
        "min_irr",
        "max_irr",
        "clipping_irr",
        "rep_irr_filter",
        "fshdbm",
        "irrad_stability",
        "irrad_stability_threshold",
        "hrs_req",
        "bifaciality",
        "bifacial_frac",
        "rear_shade",
        "power_temp_coeff",
        "base_temp",
        "module_type",
        "racking",
        "spectral_module_type",
        "airmass_model",
        "altitude_override",
        "meas_load_kwargs",
        "sim_load_kwargs",
        "meas_path",
        "sim_path",
        "overrides",
        "meas_filters",
        "sim_filters",
        "meas_prep",
        "sim_prep",
        "reporting_conditions_values",
        *_PR_SCALAR_KEYS,
        # Per-side check pipelines; stored pending until setup() adopts them.
        *_PR_CHECK_KEYS,
    }
)

# Keys that may appear under the ``overrides`` sub-mapping.
_CAPTEST_OVERRIDE_KEYS = frozenset(
    {
        "reg_cols_meas",
        "reg_cols_sim",
        "reg_fml",
        "rep_conditions",
        "params",
        "scatter_plots",
    }
)

# Keys whose ``None`` (yaml ``null``) value is a distinct, meaningful value
# rather than a request to fall back to the param default. These are NOT
# stripped by ``from_mapping`` so the value round-trips through ``to_yaml`` /
# ``from_yaml``. ``altitude_override`` has a non-None default (0, the
# sea-level convention) but allows ``None`` to mean "respect the site's own
# altitude"; ``rc_source`` defaults to ``'meas'`` and is ``None`` after
# ``clear_rc()``.
_CAPTEST_NONE_MEANINGFUL_KEYS = frozenset({"altitude_override", "rc_source"})


def _warn_repcond_values(rc_source, configs):
    """Warn about ``RepCond(values=...)`` steps that may not set the test RC.

    Scans serialized filter configs, so it covers a config nothing has run
    yet. Warns per values step under a manual ``rc_source`` (propagation is
    suppressed, so the setter's RC outranks the step) and once, naming every
    RepCond step, when a values step sits beside another RepCond on either
    side (the later step overwrites the earlier one's reporting conditions).

    Parameters
    ----------
    rc_source : str or None
        The test's ``rc_source``.
    configs : mapping
        Lists of filter-config dicts keyed by side.
    """
    steps = [
        (f"{side} step {i}", step.get("values") is not None)
        for side, config in configs.items()
        for i, step in enumerate(config or [])
        if step.get("type") == "RepCond"
    ]
    if not any(has_values for _, has_values in steps):
        return
    if rc_source == "manual":
        for label, has_values in steps:
            if has_values:
                warnings.warn(
                    f"RepCond values on {label} are ignored because rc_source "
                    "is 'manual'; call clear_rc() to let the step set the "
                    "reporting conditions."
                )
    if rc_source != "manual" and len(steps) > 1:
        names = " and ".join(
            f"{label} ({'values' if has_values else 'computed'})"
            for label, has_values in steps
        )
        warnings.warn(
            f"RepCond on {names}: the step that runs later overwrites the "
            "reporting conditions of the one before it, so typed-in values "
            "can be lost. Keep one RepCond step."
        )


def _reject_rc_steps(configs):
    """Refuse reporting-conditions steps in the pipelines of a PR test.

    A PR test has no reporting conditions, so a ``RepCond`` step, or an
    ``Irradiance`` step whose ``ref_val`` is ``"rep_irr"`` (or its legacy
    alias ``"self_val"``), cannot run in it.

    Parameters
    ----------
    configs : mapping
        Lists of filter-config dicts keyed by side.

    Raises
    ------
    ValueError
        Naming the side and step index of every such step.
    """
    found = []
    for side, config in configs.items():
        for i, step in enumerate(config):
            kind = step.get("type")
            if kind == "RepCond":
                found.append(f"{side} step {i} (RepCond)")
            elif kind == "Irradiance" and step.get("ref_val") in (
                "rep_irr",
                "self_val",
            ):
                found.append(
                    f"{side} step {i} (Irradiance with ref_val={step['ref_val']!r})"
                )
    if found:
        raise ValueError(
            "Reporting conditions do not apply to a PR test, so its filter "
            "pipelines cannot hold a RepCond step or an Irradiance step with "
            f"ref_val 'rep_irr' / 'self_val'. Remove {', '.join(found)} from "
            "the applied chain (tst.<side>.filters) or the pending config "
            "(tst.<side>_filters_pending)."
        )


def _own_loader_id(loader):
    """Return the ``loader_id`` label ``loader`` carries as its own, else None.

    A label set by :func:`captest.io.loader_id` records the decorated object
    as its target. A label copied elsewhere (``functools.wraps``,
    ``functools.update_wrapper``, ``functools.lru_cache``) still points at
    the original, and a hand-set class attribute has no target, so neither
    counts. A bound method reads its function's attributes; it keeps the
    label only when the decorated function is the plain method its
    instance's class defines under that name (decorated in the class body).
    A function bound to an arbitrary object with ``types.MethodType``, or a
    ``classmethod``, reads as unlabelled.
    """
    lid = getattr(loader, "loader_id", None)
    if lid is None:
        return None
    target = getattr(loader, "_loader_id_target", None)
    if target is loader:
        return lid
    if inspect.ismethod(loader) and target is loader.__func__:
        func = loader.__func__
        defined = inspect.getattr_static(
            type(loader.__self__), getattr(func, "__name__", ""), None
        )
        if defined is func:
            return lid
    return None


def _default_meas_loader():
    """Return the default measured-data loader (``captest.io.load_data``).

    Imported lazily so that callers who construct ``CapTest`` without
    supplying a ``meas_path`` do not need the ``io`` submodule and its
    transitive dependencies loaded.
    """
    from captest.io import load_data

    return load_data


def _default_sim_loader():
    """Return the default modeled-data loader (``captest.io.load_pvsyst``).

    Lazy-imported for the same reason as ``_default_meas_loader``.
    """
    from captest.io import load_pvsyst

    return load_pvsyst


class CapTest(param.Parameterized):
    """Config + state container for an ASTM E2848 capacity test.

    ``CapTest`` binds a measured ``CapData`` and a modeled ``CapData`` to a
    named regression preset from ``TEST_SETUPS`` and holds all test-level
    configuration in one place. It is intentionally a config + state
    container rather than a runner: users still invoke
    ``tst.meas.filter_*(...)``, ``tst.meas.rep_cond(...)``, and
    ``tst.meas.fit_regression()`` by hand.

    Typical workflows
    -----------------
    1. Programmatic::

        tst = CapTest.from_params(
            test_setup="e2848_default",
            meas=meas_cd,
            sim=sim_cd,
            ac_nameplate=125_000,
            test_tolerance="- 4",
        )
        # ``from_params`` runs ``setup()`` automatically because both meas
        # and sim were supplied as pre-built CapData instances.

    2. From a yaml file::

        tst = CapTest.from_yaml("./config.yaml")

    3. Bare + manual::

        tst = CapTest(test_setup="bifi_e2848_etotal_rear_shade_sim", bifaciality=0.15)
        tst.meas = my_meas_cd
        tst.sim = my_sim_cd
        tst.setup()

    Parameters
    ----------
    meas : CapData or None
        Measured-data ``CapData`` instance. Assigned via ``from_params``,
        ``from_yaml``, or directly.
    sim : CapData or None
        Modeled-data ``CapData`` instance.
    test_setup : str
        Key into ``TEST_SETUPS`` or the literal ``"custom"``. Default
        ``"e2848_default"``.
    reg_fml : str or None
        If set, overrides the preset's regression formula at ``setup()``.
    reg_cols_meas, reg_cols_sim : dict or None
        Formula variable -> node in document form (see
        :mod:`captest.setup`), merged key by key onto the preset's measured /
        modeled regression columns at ``setup()``: a present key replaces
        that variable's whole node, an absent key keeps the preset's node,
        and a value of ``None`` removes the variable. Under
        ``test_setup="custom"`` both sides must be complete.
    rep_conditions : dict or None
        If set, partial-merged onto the preset's ``rep_conditions`` at
        ``setup()``. Top-level keys replace; the nested ``func`` dict is
        merged one level deep so users can override only a single
        variable's aggregation.
    params : dict or None
        Required test-level parameter values (see
        :attr:`captest.setup.TestSetup.params`); replaces the preset's
        ``params`` wholesale. Checked against the effective value each
        calculation would receive at ``setup()``.
    scatter_plots_name : str or None
        Name in ``SCATTER_REGISTRY`` overriding the preset's scatter plot.
        Written to yaml as ``overrides.scatter_plots``.
    rc_source : {"meas", "sim"}
        Which ``CapData`` provides reporting conditions. Used by
        ``captest_results`` and wired onto both ``meas`` and ``sim`` at
        ``setup()`` so ``filter_irr(ref_val='rep_irr')`` resolves against the
        same instance regardless of which dataset is being filtered. Default
        ``"meas"``.
    sim_days : int
        Days of simulated data used for the test. Default 30.
    shade_filter_start, shade_filter_end : str or None
        ``"HH:MM"`` between-time strings for shade filtering.
    ac_nameplate : float or None
        Nameplate AC power in watts.
    test_tolerance : str
        Tolerance string forwarded to pass/fail logic. Default ``"- 4"``.
    min_irr, max_irr, clipping_irr : float
        Irradiance filter bounds (W/m^2).
    rep_irr_filter : float
        Fractional reporting-irradiance filter band in ``[0, 1]``.
    fshdbm : float
        Shade filter threshold in ``[0, 1]``.
    irrad_stability : {"std", "filter_clearsky", "contract"}
        Irradiance stability strategy.
    irrad_stability_threshold : float
        Threshold value for ``irrad_stability``.
    hrs_req : float
        Hours of data required for a complete test. Default 12.5.
    bifaciality, bifacial_frac, power_temp_coeff, base_temp, altitude_override : float
        Numeric calc-params scalars propagated to both CapData instances at
        setup(). See ``_downstream_attrs``.
    module_type, racking, airmass_model, spectral_module_type : str
        String calc-params options propagated to both CapData instances at
        setup(). ``module_type``/``racking`` feed the Sandia temperature
        model (``calcparams.bom_temp`` / ``calcparams.cell_temp``);
        ``airmass_model`` feeds ``calcparams.absolute_airmass``;
        ``spectral_module_type`` feeds
        ``calcparams.spectral_factor_firstsolar``.
    rear_shade : float
        Fraction of rear irradiance lost to shading, propagated to the
        measured CapData instance only (see ``_downstream_attrs_meas_only``).
        Applied by ``calcparams.e_total`` on the measured side; the modeled
        side handles rear shading through its own ``reg_cols_sim`` definition.
        Belongs with the ``*_rear_shade_meas`` presets. The
        ``*_rear_shade_sim`` presets already carry rear shading in the modeled
        rear irradiance (``rpoa_pvsyst``) and declare ``params: {rear_shade:
        0}``, so ``setup()`` raises :class:`~captest.setup.SetupFitError` for
        a non-zero ``rear_shade`` rather than double-counting the loss.
    meas_loader, sim_loader : callable or None
        Programmatic-only data-loader callables. Default resolution when
        ``None``: ``captest.io.load_data`` and ``captest.io.load_pvsyst``
        respectively. Not serialized to yaml.
    meas_load_kwargs, sim_load_kwargs : dict or None
        Plain-dict kwargs splatted into the loaders.
    meas_prep, sim_prep : list of dict
        Serialized data-preparation pipelines (``CapData.prep_to_config``
        dicts) replayed onto the corresponding ``CapData`` immediately after
        every load — ``from_params``/``from_mapping``/``from_yaml`` when the
        side is built from a path, and ``reload``. Prep mutates ``data`` and
        is not idempotent, so ``setup()`` and ``run_test()`` never replay it,
        and a side supplied as a pre-built ``CapData`` keeps its config but
        does not apply it (a ``UserWarning`` names the skipped steps).

    Attributes
    ----------
    resolved_setup : captest.setup.TestSetup or None
        The complete setup resolved from ``test_setup`` plus the overrides
        by the last ``setup()``; ``None`` before ``setup()`` has run.

    See Also
    --------
    rep_irr_filter_low : Lower reporting-irradiance fraction bound.
    rep_irr_filter_high : Upper reporting-irradiance fraction bound.

    Notes
    -----
    The lhs key of the regression formula is always ``"power"`` across
    shipped presets, even when the formula regresses a derived quantity
    (e.g. temperature-corrected power).
    """

    # --- parameter declarations ------------------------------------------

    # Bound CapData instances
    meas = param.ClassSelector(
        class_=CapData, default=None, doc="Measured CapData instance."
    )
    sim = param.ClassSelector(
        class_=CapData, default=None, doc="Modeled CapData instance."
    )

    # Regression setup
    test_setup = param.String(
        default="e2848_default",
        doc="Key into TEST_SETUPS or the literal 'custom'.",
    )
    reg_fml = param.String(
        default=None,
        allow_None=True,
        doc="If set, overrides the preset regression formula.",
    )
    reg_cols_meas = param.Dict(
        default=None,
        allow_None=True,
        doc="Merged key by key onto the preset's measured regression columns; "
        "a value of None removes that term.",
    )
    reg_cols_sim = param.Dict(
        default=None,
        allow_None=True,
        doc="Merged key by key onto the preset's modeled regression columns; "
        "a value of None removes that term.",
    )
    params = param.Dict(
        default=None,
        allow_None=True,
        doc="Required test-level parameter values for this setup (see "
        "captest.setup.TestSetup.params). Replaces the preset's wholesale.",
    )
    scatter_plots_name = param.String(
        default=None,
        allow_None=True,
        doc="Name in SCATTER_REGISTRY overriding the preset's scatter plot. "
        "Written to yaml as overrides.scatter_plots.",
    )
    resolved_setup = param.ClassSelector(
        class_=(TestSetup, PrSetup),
        default=None,
        allow_None=True,
        doc="The complete setup document resolved by setup(); None before setup().",
    )
    rep_conditions = param.Dict(
        default=None,
        allow_None=True,
        doc="If set, partial-merged onto the preset rep_conditions at setup().",
    )
    rc_source = param.Selector(
        objects=["meas", "sim", "manual"],
        default="meas",
        allow_None=True,
        doc="Provenance of the single test RC (CapTest.rc): 'meas'/'sim' when "
        "computed from that dataset's rep_cond, 'manual' when set directly, or "
        "None after clear_rc() (no reporting conditions and no producing side; "
        "replay_filters then replays a side whose pipeline has a RepCond "
        "first). Seeds the default 'which' for rep_cond. This is a provenance "
        "label managed alongside CapTest.rc by the sanctioned mutation paths "
        "(rep_cond / the tst.rc setter, both routed through _set_rc, and "
        "clear_rc) and is "
        "accepted as a construction-time config input; assigning it directly "
        "afterward relabels provenance without changing the stored rc and is "
        "not recommended.",
    )
    rc_kind = param.Selector(
        objects=["computed", "manual"],
        default=None,
        allow_None=True,
        doc="How the single test RC (CapTest.rc) was produced: 'computed' from "
        "data by a RepCond step, 'manual' when typed in (RepCond(values=...), "
        "the tst.rc setter or a stored reporting_conditions_values), or None "
        "with no RC. An output like a computed rc: written by _set_rc and "
        "clear_rc, re-derived by a replay and never written by to_mapping.",
    )

    # Test scope / time
    sim_days = param.Integer(
        default=30,
        bounds=(1, 365),
        doc="Days of simulated data used for the test.",
    )
    shade_filter_start = param.String(
        default=None,
        allow_None=True,
        doc="HH:MM start time for between-time shade filtering.",
    )
    shade_filter_end = param.String(
        default=None,
        allow_None=True,
        doc="HH:MM end time for between-time shade filtering.",
    )

    # Measurement / nameplate
    ac_nameplate = param.Number(
        default=None,
        allow_None=True,
        doc="Nameplate AC power in W.",
    )
    inv_ac_nameplate = param.Number(
        default=None,
        allow_None=True,
        bounds=(0, None),
        doc="Per-inverter AC nameplate rating, kW. Plant metadata and a "
        "prefill source for per-inverter clipping filters; never a hidden "
        "input to results (serialized filter steps record resolved "
        "thresholds).",
    )
    test_tolerance = param.String(
        default="- 4",
        doc="Tolerance string forwarded to pass/fail logic.",
    )

    auto_wrap_sim = param.Boolean(
        default=True,
        doc="When True, automatically apply wrap_year_end to sim.data during "
        "setup() if the midpoint of the measured data is within 90 days of "
        "New Year or the measured data spans two calendar years. "
        "Set False to opt out and restore any prior auto-wrap.",
    )

    # Filter parameters
    min_irr = param.Number(default=400, doc="Minimum POA irradiance (W/m^2).")
    max_irr = param.Number(default=1400, doc="Maximum POA irradiance (W/m^2).")
    clipping_irr = param.Number(
        default=1000, doc="POA irradiance threshold for clipping filter (W/m^2)."
    )
    rep_irr_filter = param.Number(
        default=0.2,
        bounds=(0.0, 1.0),
        doc="Fractional reporting-irradiance filter band.",
    )
    fshdbm = param.Number(
        default=1.0,
        bounds=(0.0, 1.0),
        doc="Shade filter threshold (fraction).",
    )
    irrad_stability = param.Selector(
        objects=["std", "filter_clearsky", "contract"],
        default="std",
        doc="Irradiance stability strategy.",
    )
    irrad_stability_threshold = param.Number(
        default=30,
        doc="Threshold value for irradiance stability.",
    )
    hrs_req = param.Number(
        default=12.5,
        doc="Hours of data required for a complete test.",
    )

    # Calc-params scalars propagated to the CapData instances at setup().
    # All are propagated onto both meas and sim except rear_shade, which is
    # meas-only (see _downstream_attrs_meas_only).
    bifaciality = param.Number(
        default=0.0,
        bounds=(0.0, 1.0),
        doc="Bifaciality factor propagated onto both CapData instances.",
    )
    bifacial_frac = param.Number(
        default=1.0,
        bounds=(0.0, 1.0),
        doc=(
            "Fraction of array nameplate power that is bifacial, passed to "
            "calcparams.e_total. Propagated onto both CapData instances."
        ),
    )
    rear_shade = param.Number(
        default=0.0,
        bounds=(0.0, 1.0),
        doc=(
            "Fraction of rear irradiance lost due to shading, passed to "
            "calcparams.e_total. Propagated onto the measured CapData "
            "instance only (see _downstream_attrs_meas_only). Set a non-zero "
            "value only with the '*_rear_shade_meas' presets; the "
            "'*_rear_shade_sim' presets carry rear shading in the modeled rear "
            "irradiance and declare params: {rear_shade: 0}, so setup() raises "
            "SetupFitError for a non-zero value with them."
        ),
    )
    power_temp_coeff = param.Number(
        default=-0.32,
        doc="Power temperature coefficient (percent per degree C).",
    )
    base_temp = param.Number(
        default=25,
        doc="Base temperature for temperature correction (deg C).",
    )
    module_type = param.String(
        default="glass_cell_poly",
        doc=(
            "Module construction passed to the Sandia temperature model via "
            "calcparams.bom_temp and calcparams.cell_temp. One of "
            "'glass_cell_poly', 'glass_cell_glass', or 'poly_tf_steel'. "
            "Propagated onto both CapData instances at setup(). Distinct from "
            "spectral_module_type, which feeds "
            "calcparams.spectral_factor_firstsolar."
        ),
    )
    racking = param.String(
        default="open_rack",
        doc=(
            "Racking configuration passed to the Sandia temperature model via "
            "calcparams.bom_temp and calcparams.cell_temp. One of 'open_rack', "
            "'close_roof_mount', or 'insulated_back'. Propagated onto both "
            "CapData instances at setup()."
        ),
    )
    spectral_module_type = param.String(
        default="cdte",
        doc=(
            "Module type passed to pvlib.spectrum.spectral_factor_firstsolar "
            "via calcparams.spectral_factor_firstsolar. Propagated onto both "
            "CapData instances at setup() so it is auto-injected by "
            "CapData.custom_param. Named to avoid collision with the "
            "'module_type' kwarg of calcparams.bom_temp and "
            "calcparams.cell_temp."
        ),
    )
    airmass_model = param.String(
        default="kastenyoung1989",
        doc=(
            "Relative airmass model passed to calcparams.absolute_airmass "
            "(pvlib.atmosphere.get_relative_airmass). Propagated onto both "
            "CapData instances at setup()."
        ),
    )
    altitude_override = param.Number(
        default=0,
        allow_None=True,
        doc=(
            "Altitude (m) used when building the pvlib.Location in "
            "calcparams.apparent_zenith / apparent_zenith_pvsyst. Defaults to "
            "0 (sea level) per the First Solar spectral-correction reference; "
            "set to None to respect the site's own altitude. Propagated onto "
            "both CapData instances at setup()."
        ),
    )

    # PR test (kind: pr) parameters; ignored by a regression test.
    dc_nameplate = param.Number(
        default=None,
        allow_None=True,
        doc="Nameplate DC capacity in W (the P_nom of the PR equation). "
        "Required by a PR test.",
    )
    reference_source = param.Selector(
        default="derived",
        objects=["derived", "fixed"],
        doc="PR test reference: 'derived' computes the expected PR from the "
        "modeled data; 'fixed' uses the contract-stated expected_pr / t_ref "
        "values and needs no modeled data.",
    )
    reference_granularity = param.Selector(
        default="single",
        objects=["single", "monthly"],
        doc="One reference value for the whole test or one per calendar month.",
    )
    expected_pr = param.Number(
        default=None,
        allow_None=True,
        doc="Fixed-reference expected PR (single granularity).",
    )
    expected_pr_monthly = param.List(
        default=None,
        allow_None=True,
        doc="Fixed-reference expected PR per calendar month (12 values, "
        "January first, None for a month not stated).",
    )
    t_ref = param.Number(
        default=None,
        allow_None=True,
        doc="Fixed-reference temperature (deg C) of a temperature-corrected "
        "PR test (single granularity).",
    )
    t_ref_monthly = param.List(
        default=None,
        allow_None=True,
        doc="Fixed-reference temperature (deg C) per calendar month.",
    )
    meas_numerator_kind = param.Selector(
        default="power",
        objects=["power", "energy"],
        doc="What the measured side's PR numerator holds: interval 'power' "
        "or interval 'energy'.",
    )
    sim_numerator_kind = param.Selector(
        default="power",
        objects=["power", "energy"],
        doc="What the modeled side's PR numerator holds.",
    )
    meas_numerator_units = param.String(
        default="W",
        doc="Units of the measured numerator: W, kW, MW for a power numerator; "
        "Wh, kWh, MWh for an energy numerator.",
    )
    sim_numerator_units = param.String(
        default="W", doc="Units of the modeled numerator, as meas_numerator_units."
    )
    meas_power_units = param.String(
        default="W",
        doc="Units of the measured 'power' role (W, kW or MW). For a power "
        "numerator this must equal meas_numerator_units.",
    )
    sim_power_units = param.String(
        default="W", doc="Units of the modeled 'power' role."
    )
    degradation_rate = param.Number(
        default=None,
        allow_None=True,
        doc="Annual degradation rate in %/yr; set together with degradation_years.",
    )
    degradation_years = param.Number(
        default=None,
        allow_None=True,
        doc="Years of degradation applied to the expected PR; set together "
        "with degradation_rate.",
    )
    availability = param.Number(
        default=1.0,
        doc="Scalar measured-side availability factor (0 to 1). Use an "
        "'availability' role instead for a per-interval factor.",
    )

    # Data-loader injection (programmatic-only; never serialized to yaml).
    meas_loader = param.Callable(
        default=None,
        allow_None=True,
        doc="Callable used to build meas from meas_path. Defaults to load_data.",
    )
    meas_load_kwargs = param.Dict(
        default=None,
        allow_None=True,
        doc="Extra kwargs splatted into meas_loader.",
    )
    sim_loader = param.Callable(
        default=None,
        allow_None=True,
        doc="Callable used to build sim from sim_path. Defaults to load_pvsyst.",
    )
    sim_load_kwargs = param.Dict(
        default=None,
        allow_None=True,
        doc="Extra kwargs splatted into sim_loader.",
    )

    # Declared data-preparation pipelines. Serialized to yaml, replayed once
    # per load (never by setup() or run_test(): prep is not idempotent).
    meas_prep = param.List(
        default=[],
        doc=(
            "Serialized prep-step configs replayed onto `meas` immediately "
            "after every load, before setup()."
        ),
    )
    sim_prep = param.List(
        default=[],
        doc=(
            "Serialized prep-step configs replayed onto `sim` immediately "
            "after every load, before setup()."
        ),
    )

    # Param names copied onto the CapData instances during setup(); the same
    # list the TestSetup ``params`` tier-1 check uses. Names also listed in
    # _downstream_attrs_meas_only are copied onto meas only; all others onto
    # both. Every name in _downstream_attrs_meas_only MUST also appear in
    # _downstream_attrs (guarded by a subset test).
    _downstream_attrs = DOWNSTREAM_PARAMS
    _downstream_attrs_meas_only = ("rear_shade",)

    def __init__(self, **kwargs):  # noqa: D107
        super().__init__(**kwargs)
        # Construction-time paths. Not ``param.*`` because they are strings
        # that only matter for ``to_yaml`` round-trip; tracking them here
        # lets ``from_params``/``from_yaml`` remember what paths the class
        # was built from without cluttering the param surface.
        self._meas_path = None
        self._sim_path = None
        # One load-provenance snapshot per side; see _record_load_snapshot.
        self._load_snapshots = {}
        self._run_fingerprint = None
        self._run_fingerprint_error = "no run_test of both sides has completed"
        self._last_results = None
        # Weak references to the meas / sim CapData the last completed run
        # used, by side (weak, so a replaced side's data is not kept alive).
        self._run_capdata = None
        # Directory from_mapping resolved relative paths against; reload
        # resolves the stored raw spelling against it too.
        self._base_dir = None
        # The single test reporting-conditions DataFrame (or None). Plain attr,
        # not a param.*, so the `rc` property setter can validate and the
        # `_set_rc` write point can manage provenance. `_loading` is True only
        # during run_test pipeline replay with rc_source='manual', to keep the
        # manual RC authoritative.
        self._rc = None
        self._loading = False
        # Per-side "last setup() finished" flag; written only by setup().
        self._setup_completed = {"meas": False, "sim": False}
        # Serialized filter pipelines stored at load (from_mapping) and not
        # yet applied; consumed by run_test (spec R2). Plain lists of
        # filter-config dicts, public so users can inspect or edit them.
        self.meas_filters_pending = []
        self.sim_filters_pending = []
        # Serialized validity-check configs (PR tests) stored at load and
        # adopted by the next setup() into a side's empty ``checks``.
        self.meas_checks_pending = []
        self.sim_checks_pending = []
        # Manual reporting-conditions values stashed at load when setup()
        # has not run yet; consumed by the next full setup() (spec R1).
        self._pending_manual_rc = None
        # Transient set of sides ('meas'/'sim') whose pipeline re-run is still
        # ahead of an RC write; those sides are excluded from the RC-staleness
        # warning in `_set_rc`. Registered by orchestrated replays (run_test)
        # and always cleared in a `finally`, so it never outlives the call.
        self._rc_pending_sides = set()

    @property
    def rc(self):
        """The single test reporting-conditions DataFrame, or ``None``.

        Sourced from ``meas``/``sim`` via :meth:`rep_cond` or set manually via
        the property setter; provenance is tracked by :attr:`rc_source` and
        :attr:`rc_kind`. See the
        RC-ownership design spec for the full lifecycle.
        """
        return self._rc

    @rc.setter
    def rc(self, value):
        """Set the test reporting conditions manually (``rc_source='manual'``).

        This is the only public way to supply reporting conditions directly —
        e.g. for sensitivity analysis or to check results against a reviewing
        party's values. Computed conditions go through :meth:`rep_cond` instead.

        Parameters
        ----------
        value : pandas.DataFrame or pandas.Series or dict
            One-row reporting conditions. A Series or dict maps each regression
            variable to its value; a DataFrame is used as given. Must provide a
            value for every right-hand-side variable of the (shared meas/sim)
            regression formula. Extra columns are preserved.

        Raises
        ------
        RuntimeError
            If ``meas`` or ``sim`` is missing, or lacks a regression formula.
        ValueError
            If ``meas`` and ``sim`` have different regression formulas, if
            ``value`` coerces to more than one row, or if ``value`` omits a
            required right-hand-side variable.
        TypeError
            If ``value`` is not a DataFrame, Series, or dict.
        """
        self._set_rc(
            self._coerce_and_validate_manual_rc(value), "manual", kind="manual"
        )

    def clear_rc(self):
        """Clear the test reporting conditions and their provenance.

        Sets :attr:`rc`, :attr:`rc_source` and :attr:`rc_kind` to ``None`` —
        e.g. after the RepCond step that produced them is removed — and
        discards manual values stashed by a load-only
        ``from_mapping(..., run_setup=False)``, so a later :meth:`setup`
        does not restore them. Silent. Each side's
        own ``rc`` and the applied filter chains are left as they are; steps
        that resolved against the cleared RC keep their results until
        replayed. The next RC write (:meth:`rep_cond`, a replayed RepCond
        step, or the ``rc`` setter) establishes a new RC and source without
        a source-change warning, and :meth:`replay_filters` replays a side
        whose pipeline contains a RepCond step first.

        Returns
        -------
        None
        """
        self._rc = None
        self.rc_source = None
        self.rc_kind = None
        self._pending_manual_rc = None

    def _coerce_and_validate_manual_rc(self, value):
        """Validate and coerce a candidate manual reporting-conditions value.

        Shared by the public :attr:`rc` setter and the ``from_mapping`` load
        path so that a hand-edited YAML with a missing required regression
        variable fails fast (at load) rather than silently at predict/rep_irr.

        Parameters
        ----------
        value : pandas.DataFrame or pandas.Series or dict
            Candidate reporting conditions. A Series or dict maps each
            regression variable to its value; a DataFrame is used as given.
            Must supply a value for every right-hand-side variable of the
            (shared meas/sim) regression formula.

        Returns
        -------
        pandas.DataFrame
            A validated, one-row reporting-conditions DataFrame.

        Raises
        ------
        RuntimeError
            If ``meas`` or ``sim`` is missing, or lacks a regression formula.
        ValueError
            If ``meas`` and ``sim`` have different regression formulas, if
            ``value`` coerces to more than one row, or if ``value`` omits a
            required right-hand-side variable.
        TypeError
            If ``value`` is not a DataFrame, Series, or dict.
        """
        self._require_regression_formula()
        meas_fml = self.meas.regression_formula
        sim_fml = self.sim.regression_formula
        if meas_fml != sim_fml:
            raise ValueError(
                "Cannot set reporting conditions manually: meas and sim have "
                f"different regression formulas ({meas_fml!r} vs {sim_fml!r})."
            )
        _, rhs = util.parse_regression_formula(meas_fml)
        return util.validate_manual_rc(value, rhs)

    def _set_rc(self, rc, source, kind=None, *, warn=True):
        """Single internal write point for ``_rc``, ``rc_source``, ``rc_kind``.

        With ``warn`` True and an RC already set, emits at most ONE
        ``UserWarning`` per write, merging (a) a source-change notice when
        ``source`` differs from the current ``rc_source`` and (b) an
        RC-staleness notice naming applied RC-dependent steps
        (``ref_val`` of ``'rep_irr'``/``'self_val'``) that resolved against
        the previous RC and are not excluded — sides in
        ``self._rc_pending_sides`` (registered by ``run_test`` for chains it
        is about to re-run) are excluded. Silent on first establishment and
        on a same-source write of an unchanged RC, whatever ``kind`` is.
        ``warn=False`` (config load) suppresses both.

        Parameters
        ----------
        rc : pandas.DataFrame
            One-row reporting-conditions DataFrame.
        source : {'meas', 'sim', 'manual'}
            Provenance to record in ``rc_source``.
        kind : {'computed', 'manual'} or None, default None
            How the RC was produced, recorded in ``rc_kind``.
        warn : bool, default True
            Suppress the merged warning when False (used during load).
        """
        if warn and self._rc is not None:
            parts = []
            if source != self.rc_source:
                parts.append(
                    f"Test reporting conditions rc_source changed from "
                    f"'{self.rc_source}' to '{source}'."
                )
            if not self._rc.equals(rc):
                stale = self._stale_rc_dependent_steps()
                if stale:
                    parts.append(
                        "The test reporting conditions changed; these applied "
                        "filter steps resolved against the previous reporting "
                        "conditions and must be re-run: " + ", ".join(stale) + "."
                    )
            if parts:
                warnings.warn(" ".join(parts))
        self._rc = rc
        self.rc_source = source
        self.rc_kind = kind

    def _stale_rc_dependent_steps(self):
        """Applied steps whose ``ref_val`` resolves against the test RC.

        Scans both sides' applied chains for steps configured with
        ``ref_val`` in ``{'rep_irr', 'self_val'}`` (the param preserves the
        user's original token), skipping sides registered in
        ``self._rc_pending_sides``. Returns display labels like
        ``"sim.filters[2] (Irradiance)"``.
        """
        stale = []
        for side in ("meas", "sim"):
            if side in self._rc_pending_sides:
                continue
            cd = getattr(self, side)
            if cd is None:
                continue
            for i, step in enumerate(cd.filters):
                if getattr(step, "ref_val", None) in ("rep_irr", "self_val"):
                    stale.append(f"{side}.filters[{i}] ({type(step).__name__})")
        return stale

    def _on_capdata_rep_cond(self, cd):
        """Update the test RC after a member CapData set its own ``rc``.

        Called by :meth:`CapData._calc_rep_cond` and
        :meth:`CapData._set_rep_cond_values` when the CapData belongs to this
        test. Behavior is last-writer-wins: the calling side's ``rc`` becomes
        ``tst.rc`` and ``rc_source``, and its ``rc_kind`` becomes
        :attr:`rc_kind` (a source-change ``UserWarning`` is emitted by
        :meth:`_set_rc`). ``_loading`` exists solely for ``run_test``'s
        manual-RC replay: with ``rc_source='manual'`` the manual reporting
        conditions stay authoritative, so propagation from replayed RepCond
        steps is suppressed entirely (the step still sets that side's local
        ``cd.rc``).

        Parameters
        ----------
        cd : CapData
            The member CapData that just (re)set its ``rc``.
        """
        if self._loading:
            return
        side = "meas" if cd is self.meas else "sim"
        self._set_rc(cd.rc.copy(), side, kind=cd.rc_kind, warn=True)

    # --- data preparation -------------------------------------------------

    def _replay_prep(self, side):
        """Replay ``<side>_prep`` onto the freshly-loaded CapData for ``side``.

        Called immediately after a load and before ``setup()``. Prep mutates
        ``data`` and is not idempotent, so this is the only place a stored
        prep config is applied — ``setup()`` and ``run_test()`` never run it.

        Parameters
        ----------
        side : {'meas', 'sim'}
            Which side's stored prep config to replay. A no-op when that
            config is empty or the side's ``CapData`` is unset.

        Returns
        -------
        None

        Raises
        ------
        RuntimeError
            Propagated from ``CapData.run_prep`` if the target ``CapData``
            already has an applied prep chain.
        """
        config = self.meas_prep if side == "meas" else self.sim_prep
        capdata = getattr(self, side)
        if not config or capdata is None:
            return
        capdata.run_prep(config)

    def _warn_prep_not_applied(self, side):
        """Warn that a stored prep config was skipped for a pre-built CapData.

        A pre-built ``CapData`` may already have been prepped by the caller,
        and prep is not idempotent, so the config is kept (it still
        round-trips through ``to_yaml``) but never applied.

        Parameters
        ----------
        side : {'meas', 'sim'}
            Which side was supplied pre-built. A no-op when that side's
            stored prep config is empty.

        Returns
        -------
        None
        """
        config = self.meas_prep if side == "meas" else self.sim_prep
        if not config:
            return
        warnings.warn(
            f"{len(config)} stored '{side}_prep' steps were not applied — "
            f"'{side}' was supplied as a pre-built CapData, not loaded from a "
            "path. Apply them explicitly with: "
            f"tst.{side}.run_prep(tst.{side}_prep)",
            # warn -> this helper -> from_params -> the user's call site.
            stacklevel=3,
        )

    # --- constructors ----------------------------------------------------

    @classmethod
    def from_params(cls, run_setup=True, verbose=True, **kwargs):
        """Construct a CapTest from parameter kwargs.

        Recognizes the non-param kwargs ``meas``, ``sim``, ``meas_path``,
        ``sim_path`` in addition to every declared ``param.*``. If both
        ``meas`` and ``meas_path`` are supplied the pre-built instance
        wins and a warning is emitted (same for ``sim`` / ``sim_path``).

        A side built from a path has its declared prep pipeline
        (``meas_prep`` / ``sim_prep``) replayed onto the loaded ``CapData``
        immediately, before any ``setup()`` — including when
        ``run_setup=False``. A side supplied as a pre-built ``CapData``
        keeps its prep config but does not apply it (prep is not idempotent
        and the object may already be prepped); a ``UserWarning`` names the
        skipped steps.

        When both ``meas`` and ``sim`` end up populated and ``run_setup``
        is True, ``setup()`` is called automatically. A PR test with
        ``reference_source='fixed'`` needs no ``sim``, so ``meas`` alone
        triggers it. Otherwise the partially-initialized instance is
        returned and the caller finishes the workflow manually.

        Parameters
        ----------
        run_setup : bool, default True
            When False, skip the automatic ``setup()`` even when the sides it
            needs are populated (load-only construction).
            Nothing setup produces is present: no scalar propagation, no
            derived-parameter calculation, no regression-column
            processing, no ``_captest`` back-references. A later
            ``tst.setup()`` or ``tst.run_test()`` proceeds normally.
        verbose : bool, default True
            Forwarded to the automatic ``setup()``.
        **kwargs
            Any declared CapTest parameter, plus ``meas``, ``sim``,
            ``meas_path``, ``sim_path``.

        Returns
        -------
        CapTest
        """
        meas = kwargs.pop("meas", None)
        sim = kwargs.pop("sim", None)
        meas_path = kwargs.pop("meas_path", None)
        sim_path = kwargs.pop("sim_path", None)

        inst = cls(**kwargs)
        inst._meas_path = meas_path
        inst._sim_path = sim_path
        # A relative local path is loaded against the current directory now;
        # anchor it so reload() reads the same file after a chdir.
        inst._anchor_relative_paths()

        # Resolve loaders lazily so tests don't need the io module unless
        # they actually load data from paths.
        def _meas_loader():
            return inst.meas_loader or _default_meas_loader()

        def _sim_loader():
            return inst.sim_loader or _default_sim_loader()

        # Wire up meas.
        if meas is not None:
            if meas_path is not None:
                warnings.warn(
                    "Both 'meas' and 'meas_path' supplied; using the pre-built "
                    "meas CapData and ignoring meas_path.",
                    stacklevel=2,
                )
            inst.meas = meas
            inst._warn_prep_not_applied("meas")
            inst._record_load_snapshot(
                "meas",
                reason="side meas was built from a prebuilt CapData; "
                "load provenance unknown",
            )
        elif meas_path is not None:
            load_kwargs = inst.meas_load_kwargs or {}
            loader = _meas_loader()
            inst.meas = loader(meas_path, **load_kwargs)
            inst._replay_prep("meas")
            inst._record_load_snapshot("meas", loader)

        # Wire up sim.
        if sim is not None:
            if sim_path is not None:
                warnings.warn(
                    "Both 'sim' and 'sim_path' supplied; using the pre-built "
                    "sim CapData and ignoring sim_path.",
                    stacklevel=2,
                )
            inst.sim = sim
            inst._warn_prep_not_applied("sim")
            inst._record_load_snapshot(
                "sim",
                reason="side sim was built from a prebuilt CapData; "
                "load provenance unknown",
            )
        elif sim_path is not None:
            load_kwargs = inst.sim_load_kwargs or {}
            loader = _sim_loader()
            inst.sim = loader(sim_path, **load_kwargs)
            inst._replay_prep("sim")
            inst._record_load_snapshot("sim", loader)

        fixed_pr = inst.test_kind == "pr" and inst.reference_source == "fixed"
        if run_setup and inst.meas is not None and (inst.sim is not None or fixed_pr):
            inst.setup(verbose=verbose)

        return inst

    @classmethod
    def from_yaml(
        cls, path, key="captest", meas_loader=None, sim_loader=None, run_setup=True
    ):
        """Construct a CapTest from a yaml config file.

        Reads the sub-mapping at the given top-level ``key`` of the yaml
        file and delegates to :meth:`from_mapping` with
        ``base_dir=path.parent`` so relative ``meas_path`` / ``sim_path``
        values resolve against the yaml's directory. Serialized filter
        pipelines are stored as :attr:`meas_filters_pending` /
        :attr:`sim_filters_pending`, not applied; run them with
        :meth:`run_test` (or per side via ``CapData.run_pipeline``).
        Serialized ``meas_prep`` / ``sim_prep`` pipelines, by contrast, are
        applied at load — see :meth:`from_params` — and serialized
        ``meas_checks`` / ``sim_checks`` are adopted by the construction-time
        ``setup()`` (see :meth:`from_mapping`).

        Parameters
        ----------
        path : str or Path
            Path to a yaml file.
        key : str, default 'captest'
            Top-level key whose value is the CapTest sub-mapping.
        meas_loader, sim_loader : callable or None, optional
            Programmatic-only loader callables that override the default
            resolution (``captest.io.load_data`` / ``captest.io.load_pvsyst``).
            Supplied here because loader callables cannot be represented in
            yaml. Useful for downstream wrappers that drive yaml-based
            construction but need a custom measured-data loader.
            When ``None`` the default resolution applies.
        run_setup : bool, default True
            Forwarded to :meth:`from_mapping`. When False, only the data
            is loaded (see :meth:`from_params`).

        Returns
        -------
        CapTest
        """
        path = Path(path)
        sub = load_config(path, key=key)
        return cls.from_mapping(
            sub,
            key=key,
            base_dir=path.parent,
            meas_loader=meas_loader,
            sim_loader=sim_loader,
            run_setup=run_setup,
        )

    @classmethod
    def from_mapping(
        cls,
        sub,
        *,
        key="captest",
        base_dir=None,
        meas_loader=None,
        sim_loader=None,
        run_setup=True,
    ):
        """Construct a CapTest from an already-parsed captest sub-mapping.

        Direct-handoff constructor used by downstream wrappers that mutate
        the captest sub-mapping in memory -- applying project-specific
        defaults, promoting fields, injecting paths -- before asking captest
        to validate and build the ``CapTest``. Exposes the same
        validate-and-construct pipeline that ``from_yaml`` runs after
        reading the file, without the file read.

        Serialized ``meas_filters`` / ``sim_filters`` pipelines are stored
        as :attr:`meas_filters_pending` / :attr:`sim_filters_pending` —
        nothing is replayed at load. Serialized ``meas_checks`` /
        ``sim_checks`` are stored as :attr:`meas_checks_pending` /
        :attr:`sim_checks_pending` and adopted into the side's ``checks`` by
        the construction-time ``setup()`` on each side it set up (on a
        regression test too, whose mapping never writes them back); with
        ``run_setup=False``, or for a side that setup skipped, they stay
        pending until the next ``setup()`` of that side. Run the filter
        pipelines with :meth:`run_test` (or per side via
        ``CapData.run_pipeline``). Serialized ``meas_prep`` /
        ``sim_prep`` pipelines are the exception: they reach
        :meth:`from_params` as parameters and are applied to each
        path-loaded side at load, before any ``setup()``. Manual
        reporting-conditions values (``reporting_conditions_values`` with
        ``rc_source='manual'``) are validated and seeded during the
        construction-time ``setup()``; with ``run_setup=False`` they are
        stashed and consumed by the next full ``setup()``.

        Parameters
        ----------
        sub : dict
            Captest sub-mapping. Typically obtained from
            :func:`load_config` or assembled by a downstream wrapper. Must
            contain ``test_setup``. Supported keys are declared by
            ``_CAPTEST_YAML_KEYS`` / ``_CAPTEST_OVERRIDE_KEYS``. ``sub``
            is not mutated.
        key : str, default 'captest'
            Purely used in error messages (e.g. "Unknown key 'x' under the
            'captest' sub-mapping"). Match the top-level yaml key under
            which this sub-mapping would normally live so error messages
            point users at the right place in their config file.
        base_dir : str, Path, or None, default None
            Base directory used to resolve relative ``meas_path`` /
            ``sim_path`` values in ``sub``. If the sub-mapping contains
            any relative path and ``base_dir`` is ``None``, raises
            ``ValueError``. URI-scheme values in the sub-mapping (e.g.
            ``s3://bucket/path``) are treated as absolute and skip
            resolution even though ``pathlib.Path.is_absolute()`` returns
            False for them. URI-scheme ``base_dir`` values are joined to
            relative paths via string concatenation so the scheme is
            preserved; local ``base_dir`` values are joined via
            :class:`pathlib.Path`.
        meas_loader, sim_loader : callable or None, optional
            Programmatic-only loader callables that override the default
            resolution (``captest.io.load_data`` / ``captest.io.load_pvsyst``).
            Same semantics as :meth:`from_yaml`.
        run_setup : bool, default True
            Forwarded to :meth:`from_params`. When False, only the data
            is loaded — no ``setup()``, nothing seeded (load-only).

        Returns
        -------
        CapTest
        """
        kwargs = _lift_mapping(sub, key)

        # Resolve relative paths. URI-scheme paths (e.g. s3://) are treated
        # as absolute; Path.is_absolute() alone is not enough because on
        # posix systems Path("s3://...").is_absolute() returns False.
        for path_key in ("meas_path", "sim_path"):
            val = kwargs.get(path_key)
            if val is None:
                continue
            val_str = str(val)
            if _is_uri_or_absolute_path(val_str):
                continue
            if base_dir is None:
                raise ValueError(
                    f"Relative {path_key}={val_str!r} in the {key!r} sub-mapping "
                    f"but no base_dir was supplied to from_mapping. Pass "
                    f"base_dir= explicitly, or use absolute paths / URIs in "
                    f"the mapping."
                )
            kwargs[path_key] = _join_base_and_relative(base_dir, val_str)

        # ``null`` (None) in yaml is equivalent to omitting the key, except
        # for keys where None is a distinct, meaningful value (see
        # _CAPTEST_NONE_MEANINGFUL_KEYS) and must survive the round trip.
        kwargs = {
            k: v
            for k, v in kwargs.items()
            if v is not None or k in _CAPTEST_NONE_MEANINGFUL_KEYS
        }

        # Inject programmatic-only loader callables. Explicit kwargs win
        # over any value that happened to slip through the sub-mapping
        # (loaders are ``param.Callable`` so yaml would coerce-fail before
        # reaching here, but be defensive).
        if meas_loader is not None:
            kwargs["meas_loader"] = meas_loader
        if sim_loader is not None:
            kwargs["sim_loader"] = sim_loader

        inst = cls.from_params(run_setup=run_setup, **kwargs)
        # reload() resolves the raw relative paths restored below against
        # the same base_dir the construction-time load used.
        if base_dir is not None:
            base_str = str(base_dir)
            inst._base_dir = (
                base_str
                if _is_uri_or_absolute_path(base_str)
                else os.path.abspath(base_str)
            )
        # Preserve the raw relative-or-absolute paths the user wrote in
        # the sub-mapping so a later ``to_yaml`` round-trips them.
        # ``from_params`` overwrites ``_meas_path`` / ``_sim_path`` with
        # the resolved absolute paths; restore the original literal values
        # here.
        raw_meas_path = sub.get("meas_path")
        raw_sim_path = sub.get("sim_path")
        if raw_meas_path is not None:
            inst._meas_path = raw_meas_path
        if raw_sim_path is not None:
            inst._sim_path = raw_sim_path
        # Re-spell the load snapshot's path the same way, so a later
        # to_mapping() round-trips the raw spelling too.
        for side, raw in (("meas", raw_meas_path), ("sim", raw_sim_path)):
            snap = inst._load_snapshots.get(side)
            if raw is not None and snap is not None and snap["keys"] is not None:
                snap["keys"][f"{side}_path"] = str(raw)
        # Serialized filter pipelines are stored pending, never replayed at
        # load; run_test consumes them (spec R2). Manual RC values are seeded
        # by the construction-time setup() when it ran, else stashed for the
        # next full setup().
        meas_filters = sub.get("meas_filters")
        sim_filters = sub.get("sim_filters")
        rc_values = sub.get("reporting_conditions_values")

        def _has_repcond(cfg):
            return any(d.get("type") == "RepCond" for d in (cfg or []))

        # The dual-RepCond ambiguity warning scans the serialized configs,
        # so it fires at load regardless of whether setup() ran.
        if (
            inst.rc_source in ("meas", "sim")
            and _has_repcond(meas_filters)
            and _has_repcond(sim_filters)
        ):
            warnings.warn(
                "Config defines a RepCond step in both meas_filters and "
                "sim_filters with a computed rc_source "
                f"('{inst.rc_source}'): this is ambiguous and unsupported "
                "— on a re-run the non-rc_source side's RepCond will "
                "overwrite the test reporting conditions and flip "
                "rc_source. Remove the RepCond step from the non-rc_source "
                "pipeline."
            )
        _warn_repcond_values(inst.rc_source, {"meas": meas_filters, "sim": sim_filters})

        inst.meas_filters_pending = list(meas_filters or [])
        inst.sim_filters_pending = list(sim_filters or [])
        inst.meas_checks_pending = list(sub.get("meas_checks") or [])
        inst.sim_checks_pending = list(sub.get("sim_checks") or [])
        # The construction-time setup() ran before the pending checks were
        # filled; adopt them now on each side it completed, as it would have.
        for side in ("meas", "sim"):
            if getattr(inst, side) is not None and inst._setup_completed[side]:
                inst._adopt_pending_checks(side)
        if inst.rc_source == "manual" and rc_values is not None:
            if inst.resolved_setup is not None:
                df = inst._coerce_and_validate_manual_rc(rc_values)
                inst._set_rc(df, "manual", kind="manual", warn=False)
            else:
                inst._pending_manual_rc = dict(rc_values)
        return inst

    def reload(self, side, path=None, verbose=True):
        """Re-load one side's data and re-run per-side setup.

        Re-invokes the stored loader (``meas_loader``/``sim_loader`` or the
        module defaults) on the side's data path with the stored
        ``*_load_kwargs``, replaces that ``CapData``, then runs per-side
        ``setup(side=side)``. Pass ``path`` to point the side at a new data
        file first — the new path replaces the stored one, so later
        ``reload`` calls and ``to_yaml``/``to_mapping`` use it. A relative
        local path (stored or passed) resolves against the directory the
        test was built in, not the current working directory: the
        ``base_dir`` given to :meth:`from_mapping` / :meth:`from_yaml` (the
        yaml file's directory; a relative ``base_dir`` is made absolute at
        construction), else the working directory at the time
        :meth:`from_params` (or the first ``reload`` given a relative path)
        read it. A later ``chdir`` therefore never changes which file a
        reload reads. The stored path keeps the spelling it was written with.

        Clears :attr:`last_results` and :attr:`run_fingerprint` once the
        arguments are validated, before the ``side`` is re-loaded: a reload
        that fails partway (the loader or the prep replay raising) still
        leaves both unset, since whatever data and setup ``side`` was left in
        no longer matches the last completed run. A reload rejected by its
        argument checks (``ValueError``) changes nothing.

        The outgoing side's applied filter chain is preserved: its config is
        snapshot into ``<side>_filters_pending`` before the data is
        replaced, so a follow-up ``run_test(side=side)`` re-applies the same
        filters against the fresh data. When the outgoing chain is empty, an
        existing pending config is left untouched. The outgoing side's
        registered validity checks are stashed the same way, into
        ``<side>_checks_pending``, and the per-side ``setup()`` re-adopts them
        onto the fresh ``CapData``.

        The outgoing side's applied prep chain is preserved the same way,
        into ``<side>_prep``, and — unlike the filters — is replayed
        immediately onto the freshly loaded data, before the per-side
        ``setup()``. A reload is the supported way to re-prep, since the
        loader supplies a fresh un-prepped frame. Note that the stash
        rewrites ``<side>_prep`` in place: a hand-written config of partial
        step dicts is replaced by the fully-expanded ``to_config()`` form
        (every step param, defaults included). The two are behaviorally
        equivalent, but the expanded form is what a later ``to_yaml`` and
        any read of ``tst.<side>_prep`` will show.

        Parameters
        ----------
        side : {'meas', 'sim'}
            Which side to re-load.
        path : str or Path, optional
            New data file for this side. Stored (replacing the remembered
            ``meas_path``/``sim_path``) before loading.
        verbose : bool, default True
            Forwarded to ``setup``.

        Returns
        -------
        CapTest
            ``self``, for fluent chaining
            (``tst.reload('sim', path='new.CSV').run_test(side='sim')``).

        Raises
        ------
        ValueError
            If ``side`` is invalid, ``side='sim'`` on a PR test with a fixed
            reference, or no path is stored for that side and none was passed
            (instance constructed from pre-built ``CapData`` objects).
        """
        if side not in ("meas", "sim"):
            raise ValueError(f"side must be 'meas' or 'sim', got {side!r}.")
        self._require_pr_side(side)
        if path is None and getattr(self, f"_{side}_path") is None:
            raise ValueError(
                f"CapTest holds no stored data path for '{side}'. Pass "
                "path=... or construct from meas_path/sim_path (from_params, "
                "from_yaml, or from_mapping)."
            )
        # From here on the side is changing: forget the last run first, so a
        # loader or prep-replay failure below still leaves it cleared.
        self._invalidate_run(
            f"side {side} was reloaded after the last run; re-run run_test()"
        )
        if path is not None:
            setattr(self, f"_{side}_path", str(path))
        stored_path = getattr(self, f"_{side}_path")
        # The stored spelling is kept as written (snapshot and to_mapping use
        # it); a relative one is read against the directory the test was
        # built in (anchored now if nothing anchored it yet).
        self._anchor_relative_paths()
        if self._base_dir is not None and not _is_uri_or_absolute_path(stored_path):
            load_path = _join_base_and_relative(self._base_dir, stored_path)
        else:
            load_path = stored_path
        outgoing = getattr(self, side)
        if outgoing is not None and outgoing.filters:
            setattr(self, f"{side}_filters_pending", outgoing.filters_to_config())
        if outgoing is not None and outgoing.checks:
            setattr(self, f"{side}_checks_pending", outgoing.checks_to_config())
        if outgoing is not None and outgoing.prep:
            setattr(self, f"{side}_prep", outgoing.prep_to_config())
        if side == "meas":
            loader = self.meas_loader or _default_meas_loader()
            self.meas = loader(load_path, **(self.meas_load_kwargs or {}))
        else:
            loader = self.sim_loader or _default_sim_loader()
            self.sim = loader(load_path, **(self.sim_load_kwargs or {}))
        self._replay_prep(side)
        self._record_load_snapshot(side, loader)
        self.setup(verbose=verbose, side=side)
        return self

    def _anchor_relative_paths(self):
        """Pin ``_base_dir`` to the current directory for relative paths.

        Only when no ``base_dir`` is set yet (``from_mapping`` sets its own)
        and a stored ``meas`` / ``sim`` path is a relative local path, so
        :meth:`reload` reads the file that path meant when it was given.
        """
        if self._base_dir is not None:
            return
        for stored in (self._meas_path, self._sim_path):
            if stored is not None and not _is_uri_or_absolute_path(stored):
                self._base_dir = os.getcwd()
                return

    def to_yaml(self, path, key="captest", merge_into_existing=True):
        """Serialize the curated CapTest configuration to a yaml file.

        The written sub-mapping is :meth:`to_mapping`'s return value. It
        lives under the top-level ``key`` (default
        ``"captest"``) and contains every scalar ``param.*`` plus
        ``test_setup``, an ``overrides`` sub-mapping (see below),
        ``meas_path`` / ``sim_path`` (when the instance was constructed from
        paths), and non-empty ``meas_load_kwargs`` / ``sim_load_kwargs``.

        The filter pipelines of ``meas`` and ``sim`` are written as
        ``meas_filters`` / ``sim_filters`` (lists of filter-step config dicts
        from :meth:`CapData.filters_to_config`, or the side's pending config
        when its chain is empty), each only when non-empty; ``from_yaml``
        stores them as pending pipelines that :meth:`run_test` replays. The
        prep pipelines are written the same way as ``meas_prep`` /
        ``sim_prep``; ``from_yaml`` applies those at load.
        ``overrides.rep_conditions`` is written whenever
        :attr:`rep_conditions` is set, also beside a ``RepCond`` step or a
        manual ``rc_source``: it is part of the resolved setup's identity,
        and loading never applies it (a replayed ``RepCond`` step uses its
        own arguments, and a manual rc is restored from
        ``reporting_conditions_values``).

        ``overrides`` is written in document form. For a named preset,
        ``reg_cols_meas`` / ``reg_cols_sim`` hold only the difference from
        the preset (changed formula variables as nodes, ``null`` for a
        variable the preset has and the resolved setup lacks) and
        ``reg_fml`` only when it differs; under ``test_setup: custom`` both
        sides and the formula are written in full. ``params`` and
        ``scatter_plots`` (from :attr:`scatter_plots_name`) are written when
        set. ``from_yaml`` merging the file back onto the same preset
        reproduces the resolved setup. ``meas``, ``sim``,
        ``regression_results``, :attr:`resolved_setup`, and the loader
        callables are never serialized.

        A PR test (``test_kind == 'pr'``) writes the same load keys,
        pipelines and generic scalars, plus every PR parameter (the
        fixed-reference ``expected_pr`` / ``t_ref`` values and tables as
        ``null`` when unset) and the registered validity checks as
        ``meas_checks`` / ``sim_checks`` (the live checks, else the pending
        configs, each only when non-empty). It never writes ``rc_source``,
        ``reporting_conditions_values`` or the ``reg_fml`` /
        ``rep_conditions`` / ``scatter_plots`` overrides; ``overrides`` holds
        only the ``reg_cols_*`` differences from the preset and ``params``.
        With ``reference_source='fixed'`` nothing of the modeled side is
        written: no ``sim_path`` / ``sim_load_kwargs`` / ``sim_prep``,
        ``sim_filters``, ``sim_checks``, ``overrides.reg_cols_sim`` or
        ``sim_numerator_kind`` / ``sim_numerator_units`` /
        ``sim_power_units``. A regression test never writes the PR keys, and
        validity checks are saved only for a PR test: a regression test's
        checks are omitted with a ``UserWarning``.

        Parameters
        ----------
        path : str or Path
            Destination yaml file.
        key : str, default 'captest'
            Top-level key under which the captest sub-mapping is written.
            Parametrizing this lets a single yaml hold multiple captest
            flavors (e.g. ``captest_e2848`` and ``captest_bifi``).
        merge_into_existing : bool, default True
            When True and the destination file already exists and parses as
            a mapping, preserve the other top-level keys and overwrite only
            the sub-tree at ``key``. When False, the destination is
            unconditionally replaced with a fresh mapping containing only
            ``key``.

        Returns
        -------
        None
        """
        path = Path(path)

        sub = self.to_mapping()

        # Merge with an existing file on disk when requested.
        root_doc = {}
        if merge_into_existing and path.exists():
            try:
                with path.open("r", encoding="utf-8") as fh:
                    existing = yaml.safe_load(fh)
                if isinstance(existing, dict):
                    root_doc = existing
            except (OSError, yaml.YAMLError):  # pragma: no cover - rare IO/parse
                root_doc = {}
        root_doc[key] = sub

        with path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(root_doc, fh, sort_keys=False)

    def to_mapping(self):
        """Return the curated config mapping ``to_yaml`` writes under ``key``.

        The public dict counterpart of :meth:`to_yaml` and the symmetric
        inverse of :meth:`from_mapping`. Emits the same programmatic-only
        attribute warning as ``to_yaml`` (loader callables).

        Validity checks are saved only for a PR test. On a regression test,
        checks registered on ``meas`` / ``sim`` (live or pending) are not
        written, and a ``UserWarning`` says so.

        Returns
        -------
        dict
            The captest sub-mapping (scalars, overrides, paths, pipelines;
            for a PR test also the PR params and check pipelines, see
            :meth:`to_yaml`).

        Raises
        ------
        ValueError
            If the setup cannot be resolved, or a PR test's settings are
            invalid (see :meth:`setup`).
        """
        self._warn_unserializable()
        self._warn_unsaved_checks()
        return self._build_yaml_sub_mapping()

    def _warn_unsaved_checks(self):
        """Warn when a regression test holds checks the mapping omits.

        Warns
        -----
        UserWarning
            Naming each side with live or pending validity checks; only a PR
            test writes ``meas_checks`` / ``sim_checks``.
        """
        if self.test_kind == "pr":
            return
        sides = [
            side
            for side in ("meas", "sim")
            if getattr(self, f"{side}_checks_pending")
            or (getattr(self, side) is not None and getattr(self, side).checks)
        ]
        if sides:
            names = " and ".join(f"tst.{side}" for side in sides)
            warnings.warn(
                f"The validity checks on {names} are not saved: to_mapping() / "
                "to_yaml() write checks only for a PR test. Register them "
                "again after loading.",
                UserWarning,
                # warn -> this helper -> to_mapping -> the user's call site.
                stacklevel=3,
            )

    def _warn_unserializable(self):
        """Warn once for any non-yaml-serializable user overrides.

        Loader callables cannot be represented in the yaml config; name them
        in a single ``UserWarning`` so the omission is visible at export time.
        """
        unserializable = []
        if self.meas_loader is not None:
            unserializable.append("meas_loader")
        if self.sim_loader is not None:
            unserializable.append("sim_loader")
        if unserializable:
            warnings.warn(
                "The following CapTest attributes are programmatic-only and "
                "will be omitted from the yaml file: "
                f"{sorted(unserializable)}",
                stacklevel=2,
            )

    def _side_load_keys(self, side):
        """The load keys ``to_mapping()`` writes for ``side``.

        ``<side>_path`` (the remembered raw path), ``<side>_load_kwargs``
        (when non-empty) and ``<side>_prep`` (the applied prep chain when
        non-empty, else the stored config, else omitted). Shared by
        :meth:`_build_yaml_sub_mapping` and the load snapshots so both use
        one normal form.

        Parameters
        ----------
        side : {'meas', 'sim'}

        Returns
        -------
        dict
            A fresh, independent copy.
        """
        path = self._meas_path if side == "meas" else self._sim_path
        load_kwargs = getattr(self, f"{side}_load_kwargs")
        cd = getattr(self, side)
        # Deep-copied either way: a step's to_config() may share nested
        # objects with the live step (prep.Custom shallow-copies its args).
        prep = copy.deepcopy(
            cd.prep_to_config()
            if cd is not None and cd.prep
            else getattr(self, f"{side}_prep")
        )
        keys = {}
        if path is not None:
            keys[f"{side}_path"] = str(path)
        if load_kwargs:
            keys[f"{side}_load_kwargs"] = copy.deepcopy(load_kwargs)
        if prep:
            keys[f"{side}_prep"] = prep
        return keys

    def _record_load_snapshot(self, side, loader=None, reason=None):
        """Remember how ``side`` was loaded, for :attr:`run_fingerprint`.

        Parameters
        ----------
        side : {'meas', 'sim'}
        loader : callable or None
            The loader that produced the side's data. Its own ``loader_id``
            label (see :func:`captest.io.loader_id`) is recorded; without
            one, no load keys are kept. A label copied onto a wrapper does
            not count (see :func:`_own_loader_id`).
        reason : str or None
            Why provenance is unknown when there is no loader (a pre-built
            ``CapData``).
        """
        # Provenance boundary: nothing here (loader metadata lookups, the
        # serializer) may fail the load it describes. Recorded, not dropped.
        try:
            lid = _own_loader_id(loader) if loader is not None else None
            impl = None
            if loader is not None:
                impl = (
                    f"{getattr(loader, '__module__', None)}:"
                    f"{getattr(loader, '__qualname__', type(loader).__qualname__)}"
                )
            if loader is not None and lid is None:
                reason = f"side {side} was loaded by a loader without a loader_id"
                if getattr(loader, "loader_id", None) is not None:
                    reason += (
                        " of its own (a label copied from another object, e.g. "
                        "by functools.wraps or functools.lru_cache, does not "
                        "count; decorate the wrapper itself with loader_id)"
                    )
            keys = self._side_load_keys(side) if lid is not None else None
        except Exception as exc:  # noqa: BLE001 - recorded in reason
            lid, impl, keys = None, None, None
            reason = (
                f"side {side} load snapshot could not be recorded: "
                f"{type(exc).__name__}: {exc}"
            )
        self._load_snapshots[side] = {
            "capdata": getattr(self, side),
            "keys": keys,
            "loader_id": lid,
            "implementation": impl if lid is not None else None,
            "reason": None if lid is not None else reason,
        }

    @property
    def load_provenance(self):
        """``loader_id`` of the loader behind each side's current data.

        ``None`` for a side that was supplied pre-built, loaded by a loader
        without a ``loader_id`` of its own (a label copied onto a wrapper
        does not count; see :func:`captest.io.loader_id`), or replaced after
        loading.

        Returns
        -------
        dict
            ``{"meas": str | None, "sim": str | None}``.
        """
        out = {}
        for side in ("meas", "sim"):
            snap = self._load_snapshots.get(side)
            live = snap is not None and snap["capdata"] is getattr(self, side)
            out[side] = snap["loader_id"] if live else None
        return out

    @property
    def run_fingerprint(self):
        """Fingerprint of the configuration that produced the last results.

        Set only by a ``run_test(side='both')`` that completes: the sha256
        hex of ``canonical_json`` of ``to_mapping()`` taken at the end of that
        run, with each used side's load keys (path, ``*_load_kwargs``,
        ``*_prep``) replaced by what was in force when that side's data was
        loaded. The used sides are ``meas`` and ``sim``, or ``meas`` alone for
        a fixed-reference PR test. It equals :meth:`mapping_fingerprint`
        exactly when nothing that feeds the results has changed since,
        including load settings that need a reload to take effect. ``None``
        otherwise, including once a used side has been replaced by a
        different ``CapData`` since the run; see
        :attr:`run_fingerprint_error`.

        Returns
        -------
        str or None
        """
        if self._replaced_since_run() is not None:
            return None
        return self._run_fingerprint

    @property
    def run_fingerprint_error(self):
        """Why :attr:`run_fingerprint` is ``None``, else ``None``.

        Returns
        -------
        str or None
        """
        replaced = self._replaced_since_run()
        if replaced is not None:
            return replaced
        return self._run_fingerprint_error

    @property
    def last_results(self):
        """The results the last completed ``run_test()`` returned.

        The same object, not a recomputation. Cleared when any ``run_test``
        starts and on :meth:`reload`, and reads ``None`` while a side the run
        used (``meas`` and ``sim``; ``meas`` alone for a fixed-reference PR
        test) is a different ``CapData`` from the one the run used, so it
        always describes the current data. ``None`` after a single-side or
        failed run. A copied ``CapTest`` (``copy.deepcopy``) does not carry
        the run over; re-run ``run_test()`` on the copy.

        Returns
        -------
        CapTestResults, captest.prtest.PrTestResults or None
        """
        if self._replaced_since_run() is not None:
            return None
        return self._last_results

    def _invalidate_run(self, reason):
        """Forget the last run's results and fingerprint, recording why."""
        self._last_results = None
        self._run_capdata = None
        self._run_fingerprint = None
        self._run_fingerprint_error = reason

    @staticmethod
    def _replaced_message(side):
        """The reason recorded when ``side`` no longer holds its loaded data."""
        return f"side {side} was replaced after it was loaded; load provenance unknown"

    def _side_replaced_error(self, side, expected):
        """Message when ``side`` no longer holds ``expected``, else ``None``."""
        if expected is getattr(self, side):
            return None
        return self._replaced_message(side)

    def _replaced_since_run(self):
        """Why the last run no longer describes the live sides, else ``None``."""
        if self._run_capdata is None:
            return None
        # The sides the run used: both for a regression test, those a PR
        # test evaluates for a PR test.
        for side, ref in self._run_capdata.items():
            used = ref()
            if used is None:
                # The run's CapData is gone, so the side cannot still hold it.
                return self._replaced_message(side)
            error = self._side_replaced_error(side, used)
            if error is not None:
                return error
        return None

    def mapping_fingerprint(self):
        """sha256 hex of ``canonical_json`` of the mapping ``to_mapping()`` returns.

        Computed without ``to_mapping()``'s unserializable-loader warning.
        Compare with :attr:`run_fingerprint` to check that the last results
        still describe the current configuration.

        Returns
        -------
        str

        Raises
        ------
        TypeError, ValueError
            The mapping holds a value canonical JSON cannot represent.
        """
        return hashlib.sha256(
            canonical_json(self._build_yaml_sub_mapping()).encode("utf-8")
        ).hexdigest()

    def _set_run_fingerprint(self, sides=("meas", "sim")):
        """Compute :attr:`run_fingerprint` after a completed full run.

        Never raises: an unknown provenance, an execution option the mapping
        cannot carry, or a mapping that cannot be canonicalised leaves the
        fingerprint ``None`` with the reason in :attr:`run_fingerprint_error`.

        Parameters
        ----------
        sides : tuple of {'meas', 'sim'}, default ('meas', 'sim')
            The sides the run used; only their load snapshots are checked and
            substituted (a fixed-reference PR test uses meas alone).
        """
        self._run_fingerprint = None
        if "sim" in sides and not self.auto_wrap_sim:
            self._run_fingerprint_error = (
                "auto_wrap_sim=False is not serialized by to_mapping(), so the "
                "results cannot be reproduced from the mapping"
            )
            return
        for side in sides:
            snap = self._load_snapshots.get(side)
            if snap is None:
                self._run_fingerprint_error = (
                    f"side {side} was never loaded; load provenance unknown"
                )
                return
            replaced = self._side_replaced_error(side, snap["capdata"])
            if replaced is not None:
                self._run_fingerprint_error = replaced
                return
            if snap["keys"] is None:
                self._run_fingerprint_error = snap["reason"]
                return
        try:
            mapping = self._build_yaml_sub_mapping()
            for side in sides:
                for k in (f"{side}_path", f"{side}_load_kwargs", f"{side}_prep"):
                    mapping.pop(k, None)
                mapping.update(copy.deepcopy(self._load_snapshots[side]["keys"]))
            digest = hashlib.sha256(canonical_json(mapping).encode("utf-8")).hexdigest()
        except (TypeError, ValueError, KeyError) as exc:
            self._run_fingerprint_error = (
                f"the test mapping cannot be canonicalised: {exc}"
            )
            return
        # Provenance boundary: anything else (a __deepcopy__ or encoder that
        # raises) must not turn a completed run into an exception. Recorded.
        except Exception as exc:  # noqa: BLE001 - recorded in run_fingerprint_error
            self._run_fingerprint_error = (
                f"the run fingerprint could not be computed: "
                f"{type(exc).__name__}: {exc}"
            )
            return
        self._run_fingerprint = digest
        self._run_fingerprint_error = None

    @property
    def loader_implementations(self):
        """``"<module>:<qualname>"`` of the loader behind each live side.

        Captured when the side was loaded, so reassigning ``meas_loader`` /
        ``sim_loader`` afterwards does not change it. ``None`` wherever
        :attr:`load_provenance` is ``None``.

        Returns
        -------
        dict
            ``{"meas": str | None, "sim": str | None}``.
        """
        out = {}
        for side in ("meas", "sim"):
            snap = self._load_snapshots.get(side)
            live = snap is not None and snap["capdata"] is getattr(self, side)
            out[side] = snap["implementation"] if live else None
        return out

    def _build_yaml_sub_mapping(self):
        """Build the dict written under ``key:`` by :meth:`to_yaml`.

        Kept separate from ``to_yaml`` so it is testable in isolation and
        so the merge/write step stays short. Embeds each side's pipeline as
        ``meas_filters``/``sim_filters``: the applied filter chain when
        non-empty, else the side's pending config (so a load → save without
        running is lossless), else the key is omitted. Embeds each side's
        path, load kwargs and prep pipeline (``meas_prep``/``sim_prep``
        under the same three-way rule: applied prep chain, else the stored
        ``meas_prep``/``sim_prep`` config, else the key is omitted) via
        :meth:`_side_load_keys`, shared with the load snapshots so both use
        one normal form. Writes ``overrides.rep_conditions`` whenever
        :attr:`rep_conditions` is set, including beside a ``RepCond`` step or
        a manual ``rc_source``, so the reloaded ``resolved_setup`` keeps the
        original's ``content_digest``. A PR setup is written by
        :meth:`_build_pr_sub_mapping`.
        """
        # Always resolve from the *current* params, never from the cached
        # ``resolved_setup``: an override edited after setup() must be what
        # gets written, and a changed ``test_setup`` must not be paired with
        # the previous preset's document.
        resolved = resolve_test_setup(self.test_setup, self._collect_overrides())
        if isinstance(resolved, PrSetup):
            return self._build_pr_sub_mapping(resolved)

        sub = {"test_setup": self.test_setup}

        # Path, load kwargs and prep are written only when present; see
        # _side_load_keys for the exact rule.
        sub.update(self._side_load_keys("meas"))
        sub.update(self._side_load_keys("sim"))

        overrides = {}
        if self.test_setup == "custom":
            overrides["reg_cols_meas"] = resolved.meas.model_dump(mode="json")[
                "reg_cols"
            ]
            overrides["reg_cols_sim"] = resolved.sim.model_dump(mode="json")["reg_cols"]
            overrides["reg_fml"] = resolved.reg_fml
        else:
            preset = TEST_SETUPS[self.test_setup]
            for side in ("meas", "sim"):
                diff = _reg_cols_diff(
                    getattr(preset, side).reg_cols, getattr(resolved, side).reg_cols
                )
                if diff:
                    overrides[f"reg_cols_{side}"] = diff
            if resolved.reg_fml != preset.reg_fml:
                overrides["reg_fml"] = resolved.reg_fml
        if self.params is not None:
            overrides["params"] = {k: to_native(v) for k, v in self.params.items()}
        if self.scatter_plots_name is not None:
            overrides["scatter_plots"] = self.scatter_plots_name
        meas_filters = (
            self.meas.filters_to_config()
            if self.meas is not None and self.meas.filters
            else list(self.meas_filters_pending)
        )
        sim_filters = (
            self.sim.filters_to_config()
            if self.sim is not None and self.sim.filters
            else list(self.sim_filters_pending)
        )
        # Written even beside a RepCond step or a manual rc: it is part of
        # the resolved setup's identity (content_digest), and nothing applies
        # it on load. Replayed RepCond steps carry their own kwargs and a
        # manual rc is restored from reporting_conditions_values, so it only
        # feeds resolved_setup and the defaults of a later tst.rep_cond().
        if self.rep_conditions is not None:
            overrides["rep_conditions"] = _serialize_rep_conditions(self.rep_conditions)
        if overrides:
            sub["overrides"] = overrides

        # Remaining scalar params (always written).
        for name in _GENERIC_SCALAR_KEYS:
            sub[name] = getattr(self, name)

        if meas_filters:
            sub["meas_filters"] = meas_filters
        if sim_filters:
            sub["sim_filters"] = sim_filters

        # Manual reporting conditions are data, not config: serialize their
        # values so from_yaml can restore them (computed RC is recomputed by
        # replaying the source pipeline's RepCond step). Numpy scalars are
        # coerced to native python types for yaml.safe_dump. Values stashed
        # by a load-only construction (run_setup=False) round-trip too.
        if self.rc_source == "manual":
            if self._rc is not None:
                row = self._rc.iloc[0]
                sub["reporting_conditions_values"] = {
                    str(col): to_native(val) for col, val in row.items()
                }
            elif self._pending_manual_rc is not None:
                sub["reporting_conditions_values"] = dict(self._pending_manual_rc)

        return sub

    def _build_pr_sub_mapping(self, resolved):
        """Build the :meth:`to_yaml` sub-mapping of a PR test.

        Writes only the sides the test evaluates (:meth:`_pr_sides`): the
        modeled side's load keys, ``overrides.reg_cols_sim``,
        ``sim_filters``, ``sim_checks`` and the ``_PR_SIM_SCALAR_KEYS``
        appear only with a derived reference. Keys, in order:
        ``test_setup``; each side's load keys (:meth:`_side_load_keys`);
        ``overrides`` (``reg_cols_<side>`` differences from the preset and
        ``params`` when set); every generic scalar except ``rc_source``;
        every PR scalar (the fixed-reference values too, ``None`` when
        unset); ``<side>_filters`` (the live chain, else the pending config,
        each only when non-empty); ``<side>_checks`` (the live checks'
        ``checks_to_config()``, else the pending configs, each only when
        non-empty). Reporting conditions are never written.

        Parameters
        ----------
        resolved : captest.setup.PrSetup
            The setup resolved from the current params.

        Returns
        -------
        dict

        Raises
        ------
        ValueError
            If the PR settings are invalid, so an invalid configuration is
            never written. Whether ``sim`` is set is not checked: it is data,
            not configuration.
        """
        self._validate_pr_settings(resolved)
        sides = self._pr_sides()
        sub = {"test_setup": self.test_setup}
        for side in sides:
            sub.update(self._side_load_keys(side))

        overrides = {}
        preset = TEST_SETUPS[self.test_setup]
        for side in sides:
            diff = _reg_cols_diff(
                getattr(preset, side).reg_cols, getattr(resolved, side).reg_cols
            )
            if diff:
                overrides[f"reg_cols_{side}"] = diff
        if self.params is not None:
            overrides["params"] = {k: to_native(v) for k, v in self.params.items()}
        if overrides:
            sub["overrides"] = overrides

        for name in _GENERIC_SCALAR_KEYS:
            if name != "rc_source":
                sub[name] = getattr(self, name)
        for name in _PR_SCALAR_KEYS:
            if "sim" in sides or name not in _PR_SIM_SCALAR_KEYS:
                sub[name] = copy.deepcopy(getattr(self, name))

        filters = self._select_replay_configs(sides)
        for side in sides:
            if filters[side]:
                sub[f"{side}_filters"] = filters[side]
        for side in sides:
            cd = getattr(self, side)
            checks = (
                cd.checks_to_config()
                if cd is not None and cd.checks
                else list(getattr(self, f"{side}_checks_pending"))
            )
            if checks:
                sub[f"{side}_checks"] = checks
        return sub

    # --- workflow methods ------------------------------------------------

    def _propagate_sim_site(self):
        """Deep-copy ``meas.site`` onto ``sim.site`` with a fixed-offset tz.

        PVsyst data is not DST-aware, so presets that call
        :func:`captest.calcparams.apparent_zenith_pvsyst` need
        ``sim.site['loc']['tz']`` to be an ``Etc/GMT±N`` fixed-offset string.
        When ``sim.site`` is unset and ``meas.site`` is available, this
        helper deep-copies the latter and converts the tz to the nearest
        fixed offset (using the January 1 offset so DST never biases the
        conversion). Emits a ``UserWarning`` describing what was done.

        If ``sim.site`` is already set by the user, leaves it untouched.
        """
        meas_site = getattr(self.meas, "site", None)
        sim_site = getattr(self.sim, "site", None)
        if meas_site is None or sim_site is not None:
            return

        new_site = copy.deepcopy(meas_site)
        tz = new_site.get("loc", {}).get("tz")
        if isinstance(tz, str):
            try:
                import zoneinfo
                from datetime import datetime

                zi = zoneinfo.ZoneInfo(tz)
                # Use Jan 1 to avoid DST; PVsyst timestamps are non-DST.
                offset = datetime(2000, 1, 1, tzinfo=zi).utcoffset()
                offset_hours = int(offset.total_seconds() // 3600)
                # Etc/GMT uses inverted signs: UTC-6 is 'Etc/GMT+6'.
                etc_tz = f"Etc/GMT{-offset_hours:+d}"
                new_site["loc"]["tz"] = etc_tz
                warnings.warn(
                    f"Propagating meas.site onto sim.site and converting tz "
                    f"from {tz!r} to {etc_tz!r} (PVsyst data is not DST-aware).",
                    stacklevel=2,
                )
            except Exception:  # pragma: no cover - tz lookup failure is rare
                warnings.warn(
                    f"Propagating meas.site onto sim.site but could not "
                    f"convert tz {tz!r} to an Etc/GMT±N fixed offset; "
                    f"leaving tz unchanged.",
                    stacklevel=2,
                )
        self.sim.site = new_site

    def _maybe_wrap_sim_year_end(self):
        """Auto-apply ``wrap_year_end`` to ``self.sim.data`` when warranted.

        Wraps the typical year into a contiguous July 1 -> June 30 year when
        the measured midpoint is within 90 days (``_AUTO_WRAP_DAYS``) of New
        Year or the measured window spans two calendar years (see
        ``_meas_warrants_sim_wrap``), so a sim window crossing New Year keeps
        its December and its January rows.

        Idempotent and reversible: a prior wrap is restored from
        ``self.sim._pre_wrap_data`` before each check, so re-running
        ``setup()`` — or toggling ``self.auto_wrap_sim`` to False and
        re-running — leaves ``sim.data`` in the correct state. The snapshot
        lives on the sim CapData itself so a future ``reload_sim`` that
        replaces ``self.sim`` automatically discards the stale snapshot.
        """
        if self.sim is None:
            return

        snapshot = getattr(self.sim, "_pre_wrap_data", None)
        if snapshot is not None:
            self.sim.data = snapshot.copy()
            self.sim.filters = []
            self.sim._pre_wrap_data = None

        if not self.auto_wrap_sim:
            return
        if self.meas is None:
            return
        meas_idx = self.meas.data.index
        sim_idx = self.sim.data.index
        if not isinstance(meas_idx, pd.DatetimeIndex):
            return
        if not isinstance(sim_idx, pd.DatetimeIndex):
            return
        if len(meas_idx) == 0 or len(sim_idx) == 0:
            return

        if not _meas_warrants_sim_wrap(meas_idx.min(), meas_idx.max()):
            return

        # Use a fixed July 1 -> June 30 window so the wrapped sim is a
        # contiguous full year centered on the Jan 1 boundary, regardless of
        # where the measured test falls. Years are derived from sim_year
        # (1989/1990 for pvsyst data, which load_pvsyst normalizes to 1990).
        sim_year = sim_idx[0].year
        start = pd.Timestamp(year=sim_year - 1, month=7, day=1, hour=0, minute=0)
        end = pd.Timestamp(year=sim_year, month=6, day=30, hour=23, minute=59)

        self.sim._pre_wrap_data = self.sim.data.copy()
        wrapped = wrap_year_end(self.sim.data, start, end)
        if "index" in wrapped.columns:
            wrapped = wrapped.drop(columns="index")
        self.sim.data = wrapped
        self.sim.filters = []

    @property
    def test_kind(self):
        """Kind of the selected setup: ``"pr"`` or ``"regression"``.

        Returns
        -------
        {"pr", "regression"}
            ``"pr"`` when ``test_setup`` names a :class:`captest.setup.PrSetup`
            preset; everything else, including ``"custom"``, is a regression
            test.
        """
        if isinstance(TEST_SETUPS.get(self.test_setup), PrSetup):
            return "pr"
        return "regression"

    def _pr_sides(self):
        """Sides a PR test evaluates.

        Returns
        -------
        tuple of str
            ``("meas", "sim")`` for a derived reference, ``("meas",)`` for a
            fixed one.
        """
        if self.reference_source == "derived":
            return ("meas", "sim")
        return ("meas",)

    def _warn_pr_params_on_regression(self):
        """Warn about PR-only params that differ from their default.

        Warns
        -----
        UserWarning
            Naming every PR-only parameter that is set on a regression test,
            where it is ignored and not saved.
        """
        changed = [
            name
            for name in _PR_SCALAR_KEYS
            if getattr(self, name) != self.param[name].default
        ]
        if changed:
            warnings.warn(
                f"PR-only parameter(s) {', '.join(changed)} are ignored on a "
                "regression test and not saved.",
                UserWarning,
                # warn -> this helper -> setup -> the user's call site.
                stacklevel=3,
            )

    def _validate_pr_settings(self, resolved):
        """Check the PR parameters against a resolved PR setup.

        Collects every problem and raises one error listing them. Does not
        look at data.

        Parameters
        ----------
        resolved : captest.setup.PrSetup
            The resolved PR setup.

        Raises
        ------
        ValueError
            One message listing each invalid or inconsistent PR setting.
        """
        problems = []
        sides = self._pr_sides()
        corrected = resolved.temp_corrected

        nameplate = self.dc_nameplate
        if nameplate is None or not np.isfinite(nameplate) or nameplate <= 0:
            problems.append(
                f"dc_nameplate must be a finite number greater than 0 (W); "
                f"got {nameplate!r}."
            )
        try:
            prtest.parse_pr_tolerance(self.test_tolerance)
        except ValueError as exc:
            problems.append(str(exc))

        for side in sides:
            kind = getattr(self, f"{side}_numerator_kind")
            units = getattr(self, f"{side}_numerator_units")
            power_units = getattr(self, f"{side}_power_units")
            table = prtest.POWER_UNITS if kind == "power" else prtest.ENERGY_UNITS
            if units not in table:
                problems.append(
                    f"{side}_numerator_units {units!r} is not valid for a "
                    f"{kind} numerator; use one of {', '.join(table)}."
                )
            if power_units not in prtest.POWER_UNITS:
                problems.append(
                    f"{side}_power_units {power_units!r} is not valid; use one "
                    f"of {', '.join(prtest.POWER_UNITS)}."
                )
            elif kind == "power" and units in table and units != power_units:
                problems.append(
                    f"{side}_numerator_units {units!r} must equal "
                    f"{side}_power_units {power_units!r} for a power numerator."
                )
            roles = getattr(resolved, side).reg_cols
            if kind not in roles:
                problems.append(
                    f"the {side} side has no {kind!r} role, which the "
                    f"{side}_numerator_kind={kind!r} numerator needs."
                )
            if (
                kind == "energy"
                and "power" not in roles
                and (
                    _references_column(roles, "energy_to_power")
                    or any(
                        isinstance(node, Calc) and node.calc == "energy_to_power"
                        for _, node in walk_nodes(roles)
                    )
                )
            ):
                problems.append(
                    f"the {side} side derives its 'power' role as a column "
                    "named 'energy_to_power', but one of its roles also "
                    "reads or writes a column of that name."
                )

        if self.reference_source == "derived":
            if corrected and "cell_temp" not in resolved.sim.reg_cols:
                problems.append(
                    "a derived temperature-corrected reference requires a "
                    "'cell_temp' role on the sim side."
                )
            fixed_values = {
                "expected_pr": self.expected_pr,
                "expected_pr_monthly": self.expected_pr_monthly,
                "t_ref": self.t_ref,
                "t_ref_monthly": self.t_ref_monthly,
            }
            given = [name for name, value in fixed_values.items() if value is not None]
            if given:
                problems.append(
                    f"derived and fixed reference values cannot be mixed; "
                    f"{', '.join(given)} set with reference_source='derived'."
                )
        else:
            try:
                prtest.fixed_reference(
                    temp_corrected=corrected,
                    granularity=self.reference_granularity,
                    expected_pr=self.expected_pr,
                    t_ref=self.t_ref,
                    expected_pr_monthly=self.expected_pr_monthly,
                    t_ref_monthly=self.t_ref_monthly,
                )
            except (ValueError, TypeError) as exc:
                problems.append(f"fixed reference: {exc}")

        if corrected:
            try:
                prtest.validate_power_temp_coeff(self.power_temp_coeff)
            except ValueError as exc:
                problems.append(str(exc))

        try:
            prtest.validate_availability(self.availability)
        except ValueError as exc:
            problems.append(str(exc))
        else:
            if self.availability != 1 and "availability" in resolved.meas.reg_cols:
                problems.append(
                    "availability is set to a scalar but the meas side also has "
                    "an availability role; use one or the other."
                )

        rate, years = self.degradation_rate, self.degradation_years
        if (rate is None) != (years is None):
            problems.append(
                "degradation_rate and degradation_years must be set together; "
                "got only one."
            )
        elif rate is not None:
            try:
                prtest.degradation_factor(rate, years)
            except ValueError as exc:
                problems.append(f"degradation: {exc}")

        if problems:
            raise ValueError("Invalid PR test settings:\n- " + "\n- ".join(problems))

    def _collect_overrides(self):
        """The setup overrides currently set on this instance.

        ``None`` values are skipped, and so are empty ``reg_cols_meas`` /
        ``reg_cols_sim`` / ``rep_conditions`` mappings (merging nothing is
        no change), so an untouched test resolves to the preset itself (same
        provenance and digest). An empty ``params`` is kept: it replaces the
        preset's constraints wholesale, removing them.

        Returns
        -------
        dict
            Keyword overrides for :func:`resolve_test_setup`.
        """
        names = (
            "reg_cols_meas",
            "reg_cols_sim",
            "reg_fml",
            "rep_conditions",
            "params",
            "scatter_plots_name",
        )
        return _setup_overrides({n: getattr(self, n) for n in names})

    def _side_roles(self, resolved, side):
        """The PR roles of one side, with the derived ``power`` role added.

        A side whose numerator kind is ``energy`` and that has no ``power``
        role gets ``power`` as an ``energy_to_power`` calculation over its
        energy role, in the side's ``*_numerator_units`` and ``*_power_units``.
        The added node lives only in the returned mapping (and so in
        ``CapData.regression_cols``); ``resolved`` is not changed.

        Parameters
        ----------
        resolved : captest.setup.PrSetup
            The resolved PR setup.
        side : {"meas", "sim"}
            Which side.

        Returns
        -------
        dict
            Role name -> node.
        """
        roles = dict(getattr(resolved, side).reg_cols)
        if getattr(self, f"{side}_numerator_kind") == "energy" and "power" not in roles:
            roles["power"] = Calc(
                calc="energy_to_power",
                args={
                    "energy": roles["energy"],
                    "energy_units": getattr(self, f"{side}_numerator_units"),
                    "power_units": getattr(self, f"{side}_power_units"),
                },
            )
        return roles

    def _fit_setup(self, resolved, side):
        """The setup tier 2 checks for ``side``.

        ``resolved`` itself for a regression test; for a PR test a copy whose
        ``side`` holds the roles :meth:`_side_roles` yields, so the derived
        ``power`` node is checked too.

        Parameters
        ----------
        resolved : captest.setup.TestSetup or captest.setup.PrSetup
            The resolved setup.
        side : {"meas", "sim"}
            Which side is checked.

        Returns
        -------
        captest.setup.TestSetup or captest.setup.PrSetup
        """
        if not isinstance(resolved, PrSetup):
            return resolved
        roles = self._side_roles(resolved, side)
        return resolved.model_copy(update={side: Side(reg_cols=roles)})

    def _require_pr_side(self, side):
        """Raise when ``side='sim'`` is asked of a fixed-reference PR test.

        Parameters
        ----------
        side : {"both", "meas", "sim"}

        Raises
        ------
        ValueError
            If this is a PR test with ``reference_source='fixed'`` and
            ``side == 'sim'``.
        """
        if self.test_kind == "pr" and side == "sim" and "sim" not in self._pr_sides():
            raise ValueError(
                "side='sim' is not evaluated by a PR test with "
                "reference_source='fixed'; only meas is set up."
            )

    def _adopt_pending_checks(self, side):
        """Move a side's pending check configs into its empty ``checks``.

        Runs for regression and PR tests alike. When ``checks`` is not empty
        nothing is adopted and the pending list is left as it was.

        Parameters
        ----------
        side : {"meas", "sim"}
            Which side.
        """
        pending = getattr(self, f"{side}_checks_pending")
        cd = getattr(self, side)
        if pending and not cd.checks:
            cd.set_checks(pending)
            setattr(self, f"{side}_checks_pending", [])

    def _prepare_sides(self, sides):
        """Propagate downstream params and ``meas.site`` onto ``sides``.

        The preparation :meth:`setup` performs before tier 2 and evaluation:
        names in ``_downstream_attrs`` are copied onto each targeted
        ``CapData`` (``_downstream_attrs_meas_only`` onto meas only), and for
        sim-side setup ``meas.site`` is copied onto ``sim`` with a fixed-offset
        tz for PVsyst. Neither touches ``data``.
        """
        for name in self._downstream_attrs:
            if "meas" in sides:
                setattr(self.meas, name, getattr(self, name))
            if "sim" in sides and name not in self._downstream_attrs_meas_only:
                setattr(self.sim, name, getattr(self, name))
        # Reads meas.site but mutates only sim, so it runs for sim-side setup.
        if "sim" in sides and self.meas is not None:
            self._propagate_sim_site()

    def check_fit(self, side="both"):
        """Tier-2 project-fit findings for the resolved setup, without running setup.

        Resolves the preset and overrides, propagates the downstream
        parameters onto the targeted ``CapData`` instances exactly as
        :meth:`setup` would, and returns
        :func:`captest.setup.check_project_fit`'s findings for each side.
        Nothing is written to ``data`` and ``resolved_setup`` is untouched.
        On a PR test only the sides the test evaluates are checked (meas for
        a fixed reference, both for a derived one), and a side whose
        ``power`` role is derived is checked with that derived node.

        Parameters
        ----------
        side : {"both", "meas", "sim"}
            Which side(s) to check.

        Returns
        -------
        list of captest.setup.FitError
            Empty when every checked side fits.

        Raises
        ------
        ValueError
            If ``side`` is invalid, or the setup cannot be resolved.
        RuntimeError
            If a ``CapData`` targeted by ``side`` is unset.
        """
        if side not in ("meas", "sim", "both"):
            raise ValueError(f"side must be 'meas', 'sim', or 'both', got {side!r}.")
        sides = ("meas", "sim") if side == "both" else (side,)
        self._require_pr_side(side)
        resolved = resolve_test_setup(self.test_setup, self._collect_overrides())
        if isinstance(resolved, PrSetup):
            sides = tuple(s for s in sides if s in self._pr_sides())
        for s in sides:
            if getattr(self, s) is None:
                raise RuntimeError(f"CapTest.{s} must be set before check_fit().")
        self._prepare_sides(sides)
        errors = []
        for s in sides:
            fit_setup = self._fit_setup(resolved, s)
            errors.extend(check_project_fit(fit_setup, s, getattr(self, s)))
        return errors

    def setup(self, verbose=True, side="both"):
        """Resolve the setup, propagate scalars, check fit, process regression cols.

        Resolves ``test_setup`` plus the overrides (``reg_cols_meas`` /
        ``reg_cols_sim`` merged key by key, ``reg_fml``, ``rep_conditions``,
        ``params``, ``scatter_plots_name``) to a
        :class:`captest.setup.TestSetup`, propagates the downstream params,
        runs the tier-2 project-fit check on each targeted side, then
        evaluates the regression columns. Raises ``RuntimeError`` if any
        ``CapData`` targeted by ``side`` is unset. Assigns the resolved setup
        to :attr:`resolved_setup` and returns ``self`` for fluent chaining.

        A full setup (``side='both'``) also consumes manual
        reporting-conditions values stashed by a load-only
        ``from_mapping(run_setup=False)``, validating and seeding them as
        ``rc_source='manual'``; per-side setup leaves the stash untouched
        (validation needs both sides' regression formulas). A PR test never
        seeds reporting conditions: its setup (any side) silently discards
        the stash.

        With ``side='meas'`` or ``side='sim'`` only the target ``CapData``
        is re-wired; the other side's data, filter chain, and regression
        state are left untouched. Sim-side setup may *read* meas (the
        year-wrap span check and site propagation) but mutates only sim;
        meas-side setup never touches sim — in particular the year-end
        auto-wrap (``_maybe_wrap_sim_year_end``), which mutates ``sim.data``
        while reading the meas span, is skipped for ``side='meas'``.
        :attr:`resolved_setup` is still replaced by the setup resolved from
        the current overrides, which describes both sides: if the overrides
        changed since the other side was wired, that side's
        ``regression_cols`` / ``regression_formula`` no longer match
        ``resolved_setup`` until it is set up again (``setup()`` or
        ``setup(side=<other side>)``).

        When the tier-2 check fails, nothing is evaluated: ``resolved_setup``
        and each side's regression state stay those of the last successful
        ``setup()``, so the pair remains consistent (the downstream params
        and the year-end wrap have already been applied).

        Parameters
        ----------
        verbose : bool, default True
            Forwarded to ``CapData.process_regression_columns``.
        side : {'both', 'meas', 'sim'}, default 'both'
            Which CapData instance(s) to (re)wire.

        Returns
        -------
        CapTest
            ``self``, for fluent chaining.

        Raises
        ------
        ValueError
            If ``side`` is not ``'meas'``, ``'sim'``, or ``'both'``, the
            setup cannot be resolved, a PR test's settings are invalid, or
            ``side='sim'`` is requested on a PR test with a fixed reference.
        captest.setup.SetupFitError
            If the resolved setup does not fit a targeted side's project
            (tier 2); raised before any column is written.
        RuntimeError
            If a ``CapData`` targeted by ``side`` is unset (on a derived PR
            test, an unset ``sim`` says to use ``reference_source='fixed'``).

        Notes
        -----
        On a PR test (``test_kind == 'pr'``) the targeted sides are the
        requested ones that the test evaluates: ``meas`` only for a fixed
        reference, both for a derived one. The PR settings are validated
        first (:meth:`_validate_pr_settings`; ``side='meas'`` on a derived
        test does not require ``sim`` to be set, while a setup targeting sim
        raises ``RuntimeError`` without it); each side's roles are then
        checked against its project and evaluated, a side with an energy
        numerator and no ``power`` role getting ``power`` derived by
        ``energy_to_power`` (in ``CapData.regression_cols`` only;
        :attr:`resolved_setup` is unchanged). Each side's
        ``regression_formula`` is ``PR_PLOT_FORMULA`` (``"power ~ poa"``) so
        scatter and plot lookups resolve, and nothing is computed for
        reporting conditions.

        On either kind of test a side's pending checks
        (:attr:`meas_checks_pending` / :attr:`sim_checks_pending`) are adopted
        into its ``checks`` when that is empty.
        """
        if side not in ("meas", "sim", "both"):
            raise ValueError(f"side must be 'meas', 'sim', or 'both', got {side!r}.")
        sides = ("meas", "sim") if side == "both" else (side,)
        is_pr = self.test_kind == "pr"
        self._require_pr_side(side)
        if is_pr:
            sides = tuple(s for s in sides if s in self._pr_sides())
        # A processed side is incomplete until its processing finishes below;
        # a side this call does not process keeps its flag.
        for s in sides:
            self._setup_completed[s] = False
        for s in sides:
            if getattr(self, s) is None:
                if is_pr and s == "sim":
                    raise RuntimeError(
                        "CapTest.sim must be set before setup(); a derived "
                        "reference requires tst.sim; use reference_source='fixed' "
                        "to run without it."
                    )
                raise RuntimeError(f"CapTest.{s} must be set before setup().")

        # Resolve first: a resolution error must leave sim.data untouched.
        resolved = resolve_test_setup(self.test_setup, self._collect_overrides())
        if is_pr:
            self._validate_pr_settings(resolved)
        else:
            self._warn_pr_params_on_regression()

        # Auto-wrap sim.data when the measured midpoint is within 90 days of
        # New Year or measured spans two years. Idempotent and reversible —
        # re-running setup() or toggling auto_wrap_sim restores the
        # appropriate state. The wrap mutates
        # sim.data while reading the meas span, so it is skipped for
        # side='meas' (meas-side setup must not touch sim).
        if "sim" in sides and self.meas is not None:
            self._maybe_wrap_sim_year_end()

        self._prepare_sides(sides)

        # Tier 2 runs against the prepared CapData and before any column is
        # written, so a setup that does not fit leaves ``data`` untouched.
        fit_errors = []
        for s in sides:
            fit_setup = self._fit_setup(resolved, s)
            fit_errors.extend(check_project_fit(fit_setup, s, getattr(self, s)))
        if fit_errors:
            raise SetupFitError(fit_errors)
        self.resolved_setup = resolved

        # Wire per-CapData regression state on each targeted side. A shallow
        # copy suffices: the node tree is immutable, and
        # process_regression_columns replaces (never mutates) the values.
        for s in sides:
            cd = getattr(self, s)
            if is_pr:
                cd.regression_cols = self._side_roles(resolved, s)
                cd.regression_formula = PR_PLOT_FORMULA
            else:
                cd.regression_cols = dict(getattr(resolved, s).reg_cols)
                cd.regression_formula = resolved.reg_fml
            cd.tolerance = self.test_tolerance
            cd.process_regression_columns(verbose=verbose)
            self._adopt_pending_checks(s)
            # Wire the CapData back to this CapTest so
            # filter_irr(ref_val='rep_irr') resolves against the single test
            # RC (ct.rc) and cd.rep_cond can update it. Runtime reference
            # only; capdata.py never imports captest.
            cd._captest = self
            self._setup_completed[s] = True

        # Consume manual reporting-conditions values stashed by a load-only
        # from_mapping (run_setup=False). Only a full setup can seed them:
        # validation needs both sides' regression formulas, wired just above.
        if is_pr:
            # Reporting conditions do not apply to a PR test.
            self._pending_manual_rc = None
        elif side == "both" and self._pending_manual_rc is not None:
            df = self._coerce_and_validate_manual_rc(self._pending_manual_rc)
            self._set_rc(df, "manual", kind="manual", warn=False)
            self._pending_manual_rc = None

        return self

    def setup_completed(self, side="both"):
        """Report whether the last :meth:`setup` on a side ran to completion.

        ``setup`` clears the flag of each side it processes on entry and sets
        it only once that side's regression columns are processed, so a
        ``setup`` (direct, or inside ``run_test``) that raised part-way
        reads ``False`` even though ``regression_formula`` was already
        assigned. A side that ``setup(side=...)`` did not process keeps its
        flag. ``False`` on a fresh ``CapTest``.

        Parameters
        ----------
        side : {'both', 'meas', 'sim'}, default 'both'
            Which side(s) to check; ``'both'`` is true only when both are
            (on a PR test, both of the sides it evaluates: meas alone for a
            fixed reference).

        Returns
        -------
        bool

        Raises
        ------
        ValueError
            If ``side`` is not ``'meas'``, ``'sim'``, or ``'both'``.
        """
        if side not in ("meas", "sim", "both"):
            raise ValueError(f"side must be 'meas', 'sim', or 'both', got {side!r}.")
        if side == "both":
            sides = self._pr_sides() if self.test_kind == "pr" else ("meas", "sim")
        else:
            sides = (side,)
        return all(self._setup_completed[s] for s in sides)

    def scatter_plots(self, which="meas", **kwargs):
        """Create the scatter plot for the active capacity-test setup.

        This method is intended primarily to plot a power vs irradiance scatter
        plot that fits with a preset capacity test from the ``TEST_SETUPS``
        defined in the ``captest`` module.

        To create manual scatter plots and to see the complete list of
        accepted kwargs and their behavior, see the docstrings for
        :class:`captest.plotting.ScatterPlot` and
        :class:`captest.plotting.ScatterBifiPowerTc`. ``ScatterBifiPowerTc``
        inherits most options from ``ScatterPlot`` but ignores ``tc_power``
        because the ``bifi_power_tc`` regression power term is already
        temperature corrected.

        The selected ``test_setup`` controls which plotting function is used.
        During :meth:`setup`, the named setup is resolved from ``TEST_SETUPS``;
        that resolved setup's ``scatter_plots`` field names a function in
        :data:`SCATTER_REGISTRY` matched to the setup's regression formula.
        This method picks ``self.meas`` or ``self.sim`` and forwards it, plus
        any keyword arguments, to that registered function. A PR setup names
        no scatter function: a PR test always uses the ``"default"`` entry
        (:func:`scatter_default`), which plots ``power`` against ``poa``
        through the ``PR_PLOT_FORMULA`` that :meth:`setup` gives each side.

        Built-in setup behavior:

        - ``e2848_default``, ``bifi_e2848_etotal_rear_shade_sim``,
          ``bifi_e2848_etotal_rear_shade_meas``, and
          ``e2848_spec_corrected_poa`` use ``ScatterPlot`` through the
          ``scatter_default`` / ``scatter_etotal`` wrappers. These create a
          formula-driven scatter of the regression left-hand-side variable
          against the first right-hand-side variable.
        - ``bifi_power_tc`` uses ``ScatterBifiPowerTc`` through the
          ``scatter_bifi_power_tc`` wrapper. This creates one panel for each
          right-hand-side variable in the bifacial temperature-corrected
          regression, typically ``power vs poa`` and ``power vs rpoa``.

        All keyword arguments are forwarded to the underlying plotting class.
        The most commonly used options are:

        - ``filtered``: use ``data_filtered`` when True, otherwise ``data``.
        - ``split_day`` and ``split_time``: split points into AM and PM groups.
        - ``am_color``, ``pm_color``, ``am_marker``, and ``pm_marker``:
          customize AM / PM glyph style.
        - ``tc_power``, ``tc_mode``, ``tc_power_calc``, and
          ``tc_force_recompute``: show temperature-corrected power for setups
          whose regression still uses raw power. ``tc_mode`` can be
          ``"replace"``, ``"add_panel"``, or ``"overlay"``.
        - ``timeseries``: add a linked timeseries panel below the scatter.
        - ``height`` and ``width``: set plot dimensions.

        Parameters
        ----------
        which : {'meas', 'sim'}
            Which :class:`captest.capdata.CapData` instance to plot.
        **kwargs
            Plotting options forwarded to the registered scatter function.

        Returns
        -------
        holoviews.Layout
            Scatter plot layout for the selected measured or modeled data.

        Examples
        --------
        Plot measured data with the default options::

            tst.scatter_plots()

        Plot modeled data, split points into AM and PM groups, and add a
        linked timeseries panel::

            tst.scatter_plots(which="sim", split_day=True, timeseries=True)

        Add a temperature-corrected power panel for a setup that uses raw
        power in the regression::

            tst.scatter_plots(tc_power=True, tc_mode="add_panel")
        """
        cd = self._pick_cd(which)
        self._require_setup()
        if isinstance(self.resolved_setup, PrSetup):
            return SCATTER_REGISTRY["default"](cd, **kwargs)
        return SCATTER_REGISTRY[self.resolved_setup.scatter_plots](cd, **kwargs)

    def rep_cond(self, which=None, **overrides):
        """Call ``cd.rep_cond`` with the resolved preset's rep_conditions.

        The resolved setup's ``rep_conditions`` (after any
        ``self.rep_conditions`` overrides from ``setup()``) is used as the
        default kwargs. ``overrides`` is partial-merged on top: top-level keys
        replace, the nested ``func`` dict merges one level deep. ``func``
        values may be ``"mean"``, ``"median"`` or ``"perc_N"`` strings;
        ``"perc_N"`` is resolved to ``perc_wrap(N)`` before the call.

        See :meth:`~captest.capdata.CapData.rep_cond` for details on the reporting conditions calculation
        options.

        Parameters
        ----------
        which : {'meas', 'sim', None}, default None
            Which CapData to compute reporting conditions on. When None, defaults
            to the current ``rc_source`` if it is ``'meas'``/``'sim'``, otherwise
            ``'meas'``. The computed conditions become the test ``rc`` (and set
            ``rc_source`` to ``which``) via the last-writer-wins sync.
        **overrides
            Partial-merged onto the resolved ``rep_conditions`` dict. Keys are
            the :class:`captest.setup.RepConditions` fields plus
            ``custom_name``.

        Returns
        -------
        None
            ``cd.rep_cond`` writes to ``cd.rc``.

        Raises
        ------
        ValueError
            If this is a PR test (reporting conditions do not apply to it), or
            an override key is not a ``CapData.rep_cond`` option.
        """
        if self.test_kind == "pr":
            raise ValueError(
                "Reporting conditions do not apply to a PR test; tst.rep_cond() "
                "is for regression tests."
            )
        if which is None:
            which = self.rc_source if self.rc_source in ("meas", "sim") else "meas"
        cd = self._pick_cd(which)
        self._require_setup()
        allowed = set(RepConditions.model_fields) | {"custom_name"}
        for key in overrides:
            if key not in allowed:
                raise ValueError(
                    f"Unknown rep_cond override {key!r}."
                    f"{_suggest_unknown_key(key, allowed)}"
                )
        resolved_rc = _merge_rep_conditions(
            self.resolved_setup.rep_conditions.model_dump(mode="json"), overrides
        )
        # An empty func mapping means "mean of every rhs variable", which
        # CapData.rep_cond spells func=None.
        resolved_rc["func"] = util._resolve_func_strings(resolved_rc["func"]) or None
        return cd.rep_cond(**resolved_rc)

    # --- ported cross-CapData methods ------------------------------------

    def determine_pass_or_fail(self, cap_ratio):
        """Determine a pass/fail result from a capacity ratio.

        Uses ``self.test_tolerance`` and ``self.ac_nameplate``. Replaces the
        pre-CapTest module-level ``capdata.determine_pass_or_fail``.

        Parameters
        ----------
        cap_ratio : float
            Ratio of the measured-data regression result to the modeled-data
            regression result.

        Returns
        -------
        tuple of (bool, str)
            Pass/fail flag and the tolerance bounds string.
        """
        sign = self.test_tolerance.split(sep=" ")[0]
        error = float(self.test_tolerance.split(sep=" ")[1]) / 100

        nameplate_plus_error = self.ac_nameplate * (1 + error)
        nameplate_minus_error = self.ac_nameplate * (1 - error)

        if sign in ("+/-", "-/+"):
            return (
                round(np.abs(1 - cap_ratio), ndigits=6) <= error,
                f"{nameplate_minus_error}, {nameplate_plus_error}",
            )
        if sign == "-":
            return (cap_ratio >= 1 - error, f"{nameplate_minus_error}, None")
        warnings.warn("Sign must be '-', '+/-', or '-/+'.")
        return None

    def captest_results(self, print_res=True):
        """Compute the capacity test results for ``self.meas`` vs ``self.sim``.

        Predicts both regressions at the single test reporting conditions
        ``self.rc`` (set via :meth:`rep_cond` or the ``rc`` setter);
        ``self.rc_source`` is reported for provenance. Raises ``ValueError``
        if ``self.rc`` is ``None``. Uses ``self.ac_nameplate`` for the
        tested capacity and ``self.test_tolerance`` (via
        ``self.determine_pass_or_fail``) for the pass/fail result. The ratio
        always comes from the full regression: no coefficient is dropped or
        zeroed.

        Parameters
        ----------
        print_res : bool, default True
            When True, prints the formatted results (``str(results)``).

        Returns
        -------
        CapTestResults or None
            Structured results object. Returns ``None`` (after a
            ``UserWarning``) when the two regression formulas differ.

        Raises
        ------
        ValueError
            If the test is a PR test; use :meth:`pr_results`.
        """
        if self.test_kind == "pr":
            raise ValueError(
                "captest_results applies to regression tests; this is a PR "
                "test, use tst.pr_results()."
            )
        self._require_meas_and_sim()
        if self.meas.regression_formula != self.sim.regression_formula:
            warnings.warn("CapData objects do not have the same regression formula.")
            return None

        rc = self.rc
        if rc is None:
            raise ValueError(
                "captest_results requires test reporting conditions. Call "
                "tst.rep_cond(which) or assign tst.rc = df first."
            )

        # predict_at_rc is a single-CapData helper that stays in
        # capdata.py. Imported lazily to avoid importing holoviews-heavy
        # capdata internals at module-load time for callers that never
        # compute cap ratios (e.g. notebooks that only use setup + plots).
        from captest.capdata import predict_at_rc, regression_statistics

        actual = predict_at_rc(self.meas, rc=rc)
        expected = predict_at_rc(self.sim, rc=rc)
        cap_ratio = actual / expected
        if cap_ratio < 0.01:
            cap_ratio *= 1000
            actual *= 1000
            warnings.warn(
                "Capacity ratio and actual capacity multiplied by 1000"
                " because the capacity ratio was less than 0.01."
            )
        test_passed = self.determine_pass_or_fail(cap_ratio)
        if test_passed is None:
            test_passed = (False, "")
        capacity = self.ac_nameplate * cap_ratio

        def _points_used(cd):
            if cd.filters:
                return cd.filters[-1].pts_after
            return len(cd.data)

        def _reg_table(cd):
            r = cd.regression_results
            ci = r.conf_int(alpha=0.05)
            return pd.DataFrame(
                {
                    "coef": r.params,
                    "pvalue": r.pvalues,
                    "std_err": r.bse,
                    "t": r.tvalues,
                    "ci_low": ci[0],
                    "ci_high": ci[1],
                }
            )

        results = CapTestResults(
            cap_ratio=cap_ratio,
            passed=bool(test_passed[0]),
            tolerance=self.test_tolerance,
            bounds=test_passed[1],
            expected_capacity=expected,
            actual_capacity=actual,
            tested_capacity=capacity,
            points_used={
                "meas": _points_used(self.meas),
                "sim": _points_used(self.sim),
            },
            regression_tables={
                "meas": _reg_table(self.meas),
                "sim": _reg_table(self.sim),
            },
            rc=rc.copy(),
            rc_source=self.rc_source,
            rc_kind=self.rc_kind,
            regression_stats={
                "meas": regression_statistics(self.meas.regression_results, rc),
                "sim": regression_statistics(self.sim.regression_results, rc),
            },
        )
        if print_res:
            print(results)
        return results

    def _pr_side_inputs(self, side):
        """Gather one side's PR inputs from its filtered data.

        Parameters
        ----------
        side : {"meas", "sim"}
            Which side.

        Returns
        -------
        tuple
            ``(frame, rows, energy_wh, dt)``: the numeric input columns of
            the kept rows, the :class:`captest.prtest.RowSet`, the interval
            energy in Wh of the complete rows and the unfiltered timestep in
            hours.

        Raises
        ------
        ValueError
            If ``data_filtered`` is empty (the message says whether the
            filters removed every row or ``data`` itself is empty), or no kept
            row has every input finite.
        """
        cd = getattr(self, side)
        roles = cd.regression_cols
        kind = getattr(self, f"{side}_numerator_kind")
        columns = {"energy": roles[kind], "poa": roles["poa"]}
        if self.resolved_setup.temp_corrected and (
            side == "meas" or self.reference_source == "derived"
        ):
            columns["cell_temp"] = roles["cell_temp"]
        if side == "meas" and "availability" in roles:
            columns["availability"] = roles["availability"]
        data = cd.data_filtered
        if data.empty:
            if cd.filters:
                raise ValueError(
                    f"tst.{side}.data_filtered is empty: the filters removed "
                    "every row, so no PR row remains; loosen or remove a filter."
                )
            raise ValueError(f"tst.{side}.data is empty, so no PR row remains.")
        frame = pd.DataFrame({name: data[col] for name, col in columns.items()})
        rows = prtest.complete_rows(frame, label=side)
        if rows.index.empty:
            raise ValueError(
                f"no complete rows remain for side {side!r}: {rows.dropped_nan} "
                f"row(s) dropped for NaN or missing inputs and "
                f"{rows.dropped_nonfinite} for non-finite (inf) inputs."
            )
        frame = frame.loc[rows.index]
        dt = prtest.dt_hours(cd.data.index)
        energy_wh = prtest.to_energy_wh(
            frame["energy"],
            kind=kind,
            units=getattr(self, f"{side}_numerator_units"),
            dt_hours=dt,
        )
        return frame, rows, energy_wh, dt

    def pr_results(self, print_res=False):
        """Compute the performance ratio test result.

        Uses each side's filtered data (``data_filtered``), restricted to the
        rows where every input is finite, and ``self.dc_nameplate``,
        ``self.test_tolerance``, the degradation and availability settings.
        The expected PR comes from the modeled rows (``reference_source ==
        'derived'``) or from the stated values (``'fixed'``); a monthly
        reference is combined by the measured insolation of each month.

        Parameters
        ----------
        print_res : bool, default False
            When True, prints ``str(results)``.

        Returns
        -------
        captest.prtest.PrTestResults
            Measured and expected PR, judgement, per-side counts and checks.
            ``valid`` is True when every registered validity check passed
            (also with none registered) and is independent of ``passed``.
            ``checks`` holds each wired side's check results keyed
            ``"meas: <label>"`` / ``"sim: <label>"``; measured checks that
            read the test period use the first to last calendar day holding a
            kept measured row (``tst.meas.data_filtered``), modeled checks the
            span of the filtered sim data.
            ``monthly`` is set only for monthly granularity: the measured
            monthly table with the undegraded ``expected_pr`` of each month
            and, on a temperature-corrected test, its ``t_ref``.

        Raises
        ------
        ValueError
            If this is not a PR test, a side's ``data_filtered`` is empty or
            has no complete row, a monthly reference lacks a month of the
            test, or the total measured or expected energy, a ratio or a
            reference temperature is not finite.
        RuntimeError
            If a side the test evaluates (meas alone for a fixed reference,
            both for a derived one) is unset or has not been set up; run
            :meth:`setup`.

        Warns
        -----
        UserWarning
            Naming the side and the counts of rows dropped for NaN, missing
            or non-finite inputs.
        """
        if self.test_kind != "pr":
            raise ValueError(
                "pr_results applies to PR tests; this is a regression test, "
                "use tst.captest_results()."
            )
        sides = self._pr_sides()
        if not all(getattr(self, s) is not None for s in sides) or not all(
            self.setup_completed(s) for s in sides
        ):
            names = " and ".join(f"tst.{s}" for s in sides)
            raise RuntimeError(
                f"pr_results requires {names} to be set up; call tst.setup() first."
            )
        corrected = self.resolved_setup.temp_corrected
        power_temp_coeff = self.power_temp_coeff if corrected else None

        inputs = {side: self._pr_side_inputs(side) for side in sides}
        meas_frame, _, meas_energy, meas_dt = inputs["meas"]
        monthly = self.reference_granularity == "monthly"

        if self.reference_source == "derived":
            sim_frame, sim_rows, sim_energy, sim_dt = inputs["sim"]
            reference = prtest.derive_reference(
                sim_energy,
                sim_frame["poa"],
                dc_nameplate=self.dc_nameplate,
                dt_hours=sim_dt,
                cell_temp=sim_frame["cell_temp"] if corrected else None,
                monthly=monthly,
                unfiltered_index=self.sim.data.index,
            )
        else:
            reference = prtest.fixed_reference(
                temp_corrected=corrected,
                granularity=self.reference_granularity,
                expected_pr=self.expected_pr,
                t_ref=self.t_ref,
                expected_pr_monthly=self.expected_pr_monthly,
                t_ref_monthly=self.t_ref_monthly,
            )
        reference.require_months(
            meas_frame.index.month.unique(), temp_corrected=corrected
        )

        availability = self.availability
        if "availability" in meas_frame:
            availability = meas_frame["availability"]
        measured = prtest.measured_pr(
            meas_energy,
            meas_frame["poa"],
            dc_nameplate=self.dc_nameplate,
            dt_hours=meas_dt,
            reference=reference,
            cell_temp=meas_frame["cell_temp"] if corrected else None,
            power_temp_coeff=power_temp_coeff,
            availability=availability,
        )

        expected_undegraded = prtest.weighted_expected_pr(
            reference, measured.monthly["insolation_wh_m2"]
        )
        rate, years = self.degradation_rate, self.degradation_years
        degradation = None
        factor = 1.0
        if rate is not None:
            factor = prtest.degradation_factor(rate, years)
            degradation = {"rate": rate, "years": years, "factor": factor}
        expected_ratio = expected_undegraded * factor

        quantities = {
            "total measured energy": meas_energy.sum(),
            "total expected energy": measured.intervals["expected_wh"].sum(),
            "ratio": measured.ratio,
            "expected ratio": expected_ratio,
        }
        if corrected:
            # A sum is non-finite when any applied Tref is NaN or infinite.
            quantities["reference temperature"] = measured.intervals["t_ref"].sum()
        for name, value in quantities.items():
            if not np.isfinite(value):
                raise ValueError(f"The {name} is not finite ({value}).")

        judgement = prtest.judge(
            measured.ratio,
            expected_ratio,
            prtest.parse_pr_tolerance(self.test_tolerance),
        )

        # The test period spans the days holding a kept measured row
        # (data_filtered), not only the complete PR rows.
        kept = self.meas.data_filtered.index
        first, last = kept.min(), kept.max()
        period = tuple(
            t.normalize().tz_localize(None) if t.tzinfo else t.normalize()
            for t in (first, last)
        )
        checks = {}
        for side in sides:
            _, rows, _, dt = inputs[side]
            results = getattr(self, side).evaluate_checks(
                dt_hours=dt,
                pr_rows=rows.index,
                period=period if side == "meas" else None,
            )
            checks.update({f"{side}: {key}": value for key, value in results.items()})

        monthly_table = None
        if monthly:
            monthly_table = measured.monthly.assign(
                expected_pr=measured.monthly.index.map(reference.pr)
            )
            if corrected:
                monthly_table["t_ref"] = measured.monthly.index.map(reference.t_ref)

        results = prtest.PrTestResults(
            ratio=measured.ratio,
            ratio_without_availability=measured.ratio_without_availability,
            temp_corrected=corrected,
            dc_nameplate=self.dc_nameplate,
            power_temp_coeff=power_temp_coeff,
            intervals=measured.intervals,
            points_used={s: len(inputs[s][1].index) for s in sides},
            dropped_nan={s: inputs[s][1].dropped_nan for s in sides},
            dropped_nonfinite={s: inputs[s][1].dropped_nonfinite for s in sides},
            dt_hours={s: inputs[s][3] for s in sides},
            numerator={
                s: {
                    "kind": getattr(self, f"{s}_numerator_kind"),
                    "units": getattr(self, f"{s}_numerator_units"),
                }
                for s in sides
            },
            t_ref=reference.t_ref if corrected and not monthly else None,
            expected_ratio=expected_ratio,
            expected_ratio_undegraded=expected_undegraded,
            degradation=degradation,
            tolerance=self.test_tolerance,
            threshold=judgement.threshold,
            margin=judgement.margin,
            ratio_to_threshold=judgement.ratio_to_threshold,
            ratio_to_expected=judgement.ratio_to_expected,
            passed=judgement.passed,
            valid=all(result.passed for result in checks.values()),
            checks=checks,
            reference_source=self.reference_source,
            granularity=self.reference_granularity,
            monthly=monthly_table,
        )
        if print_res:
            print(results)
        return results

    def _select_replay_configs(self, sides, configs=None):
        """Choose the filter pipeline each side replays.

        Per side: ``configs[side]`` when supplied; otherwise the live chain
        when non-empty (snapshotted via ``filters_to_config`` — interactive
        edits are authoritative), else the side's pending config.

        Parameters
        ----------
        sides : list of {'meas', 'sim'}
            Sides to select a pipeline for.
        configs : mapping, optional
            Pipelines (lists of filter-config dicts) keyed by side.

        Returns
        -------
        dict
            A new list of filter-config dicts per side.
        """
        selected = {}
        for s in sides:
            if configs is not None and s in configs:
                selected[s] = list(configs[s])
                continue
            cd = getattr(self, s)
            if cd is not None and cd.filters:
                selected[s] = cd.filters_to_config()
            else:
                selected[s] = list(getattr(self, f"{s}_filters_pending"))
        return selected

    def _replay_order(self, side, configs):
        """Order in which :meth:`replay_filters` replays the sides.

        The ``rc_source`` side goes first so its RepCond step populates the
        test RC before the other side's RC-dependent filters resolve. With
        ``rc_source=None`` (after :meth:`clear_rc`) the producer goes first:
        sim when only the sim pipeline in ``configs`` has a RepCond step,
        otherwise meas.
        """
        if side != "both":
            return [side]
        if self.rc_source == "sim":
            return ["sim", "meas"]
        if self.rc_source is None:
            has_rep_cond = {
                s: any(d.get("type") == "RepCond" for d in configs[s])
                for s in ("meas", "sim")
            }
            if has_rep_cond["sim"] and not has_rep_cond["meas"]:
                return ["sim", "meas"]
        return ["meas", "sim"]

    def replay_filters(self, side="both", configs=None):
        """Replay the filter pipelines with :meth:`run_test`'s semantics.

        The filter phase of :meth:`run_test` on its own: it never calls
        :meth:`setup` and never fits a regression, so the sides must already
        be set up. Each side's pipeline is replayed with
        :meth:`CapData.run_pipeline`, which resets that side's applied chain
        first.

        - **Source.** ``configs[side]`` when supplied; otherwise the live
          chain when non-empty, else the side's pending config
          (``meas_filters_pending`` / ``sim_filters_pending``).
        - **Order.** The ``rc_source`` side first, so its RepCond step
          populates the test RC before the other side's RC-dependent
          filters (``ref_val='rep_irr'``) resolve. With ``rc_source=None``
          (after :meth:`clear_rc`) the side whose pipeline contains a
          RepCond step goes first; when neither does, or under
          ``'manual'``, meas goes first.
        - **Manual RC.** With ``rc_source='manual'`` the manual reporting
          conditions stay authoritative: replayed RepCond steps, values
          steps included, set side-local RCs only and never overwrite
          ``tst.rc``. A values step warns that it is ignored.
        - **Pending configs.** A side's pending list is consumed after its
          replay succeeds and, when the replay fails, holds the full failed
          pipeline so it can be edited and replayed again.

        For ``side='both'`` the not-yet-replayed side is excluded from the
        RC-staleness warning while the replay runs, and a warning is emitted
        when both pipelines contain a RepCond step under a computed or
        ``None`` ``rc_source`` (the side replayed last would set the RC). A
        values step beside any other RepCond step, on either side, warns on
        every replay, naming the steps.

        Parameters
        ----------
        side : {'both', 'meas', 'sim'}, default 'both'
            Which side(s) to replay. On a PR test ``'both'`` means the sides
            the test evaluates: meas alone for ``reference_source='fixed'``.
        configs : mapping, optional
            Pipelines to replay instead of the live chain / pending config,
            as lists of filter-config dicts (the
            :meth:`CapData.filters_to_config` format) keyed by ``'meas'`` /
            ``'sim'``. A replayed side missing from ``configs`` uses the
            default source.

        Returns
        -------
        CapTest
            ``self``.

        Raises
        ------
        ValueError
            If ``side`` is not ``'meas'``, ``'sim'``, or ``'both'``,
            ``configs`` has a key for a side that is not being replayed,
            ``side='sim'`` is asked of a PR test with
            ``reference_source='fixed'``, or, on a PR test, a pipeline to
            replay holds a ``RepCond`` step or an
            ``Irradiance`` step with ``ref_val`` ``'rep_irr'`` / ``'self_val'``
            (raised before any replay, naming the side and step index).
        RuntimeError
            If a side to replay is unset or :meth:`setup` has not wired it to
            this test.
        Exception
            Any exception raised by a filter step propagates after that
            side's replay is rolled back; on Python 3.11+ it carries a note
            naming the retained pending config.
        """
        if side not in ("meas", "sim", "both"):
            raise ValueError(f"side must be 'meas', 'sim', or 'both', got {side!r}.")
        self._require_pr_side(side)
        requested = side
        if self.test_kind == "pr" and side == "both" and "sim" not in self._pr_sides():
            # A fixed-reference PR test evaluates meas alone.
            side = "meas"
        sides = ["meas", "sim"] if side == "both" else [side]
        if configs is not None:
            unknown = sorted(set(configs) - set(sides))
            if unknown:
                raise ValueError(
                    f"configs has pipelines for {unknown}, but side={requested!r} "
                    f"replays only {sides}."
                )
        for s in sides:
            cd = getattr(self, s)
            if cd is None or cd._captest is not self:
                raise RuntimeError(
                    f"tst.{s} is not set up for this test; call tst.setup() "
                    "(or tst.run_test()) before replay_filters()."
                )
        configs = self._select_replay_configs(sides, configs)
        if self.test_kind == "pr":
            _reject_rc_steps(configs)
        run_sides = self._replay_order(side, configs)
        both_rep_cond = side == "both" and all(
            any(d.get("type") == "RepCond" for d in configs[s]) for s in ("meas", "sim")
        )
        if both_rep_cond and self.rc_source in ("meas", "sim"):
            warnings.warn(
                "Both pipelines contain a RepCond step with a computed "
                f"rc_source ('{self.rc_source}'): this is ambiguous and "
                "unsupported — the non-rc_source side's RepCond will "
                "overwrite the test reporting conditions and flip "
                "rc_source. Remove the RepCond step from the non-rc_source "
                "pipeline."
            )
        elif both_rep_cond and self.rc_source is None:
            warnings.warn(
                "Both pipelines contain a RepCond step with rc_source=None: "
                "this is ambiguous and unsupported — the sim RepCond replays "
                "last and sets the test reporting conditions, after the meas "
                "steps resolved against the meas RC. Remove the RepCond step "
                "from one pipeline."
            )
        _warn_repcond_values(self.rc_source, configs)

        if side == "both":
            self._rc_pending_sides = set(run_sides)
        # A manual RC is authoritative: suppress live RepCond propagation
        # during the replay (mirroring from_mapping's manual-RC replay
        # semantics) so a replayed RepCond step still computes that side's
        # local cd.rc but never overwrites ct.rc or flips rc_source.
        # Computed sources keep live propagation — the staleness
        # machinery depends on it.
        manual_rc = self.rc_source == "manual"
        if manual_rc:
            self._loading = True
        try:
            for s in run_sides:
                # Consume the pending registration as this side's replay
                # begins: the currently-replaying side is never in its
                # own exclusion set.
                self._rc_pending_sides.discard(s)
                if configs[s]:
                    try:
                        getattr(self, s).run_pipeline(configs[s])
                    except Exception as e:
                        # Keep the failed pipeline's definition editable:
                        # the live chain was reset, so after the rollback the
                        # pending list is the only copy of a live-chain
                        # snapshot (spec R2 rule 3).
                        setattr(self, f"{s}_filters_pending", configs[s])
                        if hasattr(e, "add_note"):
                            e.add_note(
                                f"The {s} filter pipeline failed and was "
                                "rolled back. Its definition is retained "
                                f"in tst.{s}_filters_pending — edit the "
                                "failing step's dict and re-run "
                                "tst.run_test() or tst.replay_filters() (or "
                                f"tst.{s}.run_pipeline(tst.{s}_filters_pending"
                                ")), or edit the yaml config and reload."
                            )
                        raise
                else:
                    # An empty selected pipeline (an explicit ``[]``, or an
                    # empty live chain with nothing pending) means "no
                    # filters": reset the side's chain rather than keep it.
                    getattr(self, s).filters = []
                # A completed pass makes the live chain the single source
                # of truth for this side; the pending config is consumed
                # regardless of which source was replayed (spec R2).
                setattr(self, f"{s}_filters_pending", [])
        finally:
            self._rc_pending_sides = set()
            if manual_rc:
                self._loading = False
        return self

    def run_test(self, side="both", print_res=False):
        """Run the full capacity test (or one side of it) end to end.

        Canonical sequence: (1) ``setup(side=side)``; (2)
        :meth:`replay_filters` — each side's filter pipeline, the
        ``rc_source`` side first so its RepCond step populates the test RC
        before the other side's RC-dependent filters resolve; (3)
        ``fit_regression`` per side; then, for ``side='both'`` only, (4)
        verify the rc_source pipeline computed the RC this run and (5)
        return :class:`CapTestResults`.

        Each side's replay source is chosen before setup clears the chains:
        the live chain when non-empty (snapshotted via ``filters_to_config``
        — interactive edits win), else the side's pending config
        (``meas_filters_pending`` / ``sim_filters_pending``, stored by
        ``from_yaml`` / ``from_mapping``). The call is re-entrant. A side's
        pending list is consumed after its replay succeeds — a later
        ``reset_filter()`` + ``run_test`` means "no filters", not
        "resurrect the config's filters" — and retained (holding the full
        failed pipeline) when the replay fails. See :meth:`replay_filters`
        for the replay rules, including manual-RC protection and the
        RC-staleness exclusions of a full run; per-side runs register no
        exclusions, so an RC-changing recompute warns about the other
        side's applied RC-dependent steps. The
        ``process_regression_columns`` lost-filters warning is suppressed
        for this intentional orchestrated clearing.

        A PR test (``test_kind == 'pr'``) runs a different sequence; see
        the Notes.

        Parameters
        ----------
        side : {'both', 'meas', 'sim'}, default 'both'
        print_res : bool, default False
            Forwarded to :meth:`captest_results` (:meth:`pr_results` on a PR
            test); ``side='both'`` only.

        Returns
        -------
        CapTestResults, captest.prtest.PrTestResults or CapTest
            Results for ``side='both'`` (:class:`captest.prtest.PrTestResults`
            on a PR test); ``self`` for per-side runs.

        Raises
        ------
        ValueError
            If ``side`` is not ``'meas'``, ``'sim'``, or ``'both'``. On a PR
            test, also for ``side='sim'`` with ``reference_source='fixed'``,
            and when a targeted pipeline holds a ``RepCond`` step or an
            ``Irradiance`` step with ``ref_val`` ``'rep_irr'`` / ``'self_val'``
            (raised before any setup or replay, naming the side and step
            index).
        RuntimeError
            For ``side='both'``: a computed ``rc_source`` whose replayed
            pipeline contains no RepCond step, ``rc_source='manual'``
            with no reporting conditions set, or ``rc_source=None`` with no
            RepCond step in either pipeline. Exceptions raised in any
            stage carry a ``[CapTest.run_test stage: ...]`` note on
            Python 3.11+.

        Notes
        -----
        A completed ``side='both'`` run sets :attr:`last_results` to the
        returned results and, when the mapping can reproduce
        it, :attr:`run_fingerprint`. Any other outcome — a per-side run, a
        raised exception, or a run whose configuration cannot be reproduced
        from the mapping — clears both; see :attr:`run_fingerprint_error`.

        On a PR test the targeted sides are the requested ones the test
        evaluates (meas alone for ``reference_source='fixed'``, so
        ``side='both'`` targets meas only there). Their pipelines are
        selected as above and checked for reporting-conditions steps, then
        ``setup`` and :meth:`replay_filters` run on those sides only; an
        untargeted side's data, chain and pending config are untouched. No
        regression is fitted and no reporting conditions are computed or
        verified. ``side='both'`` returns :meth:`pr_results` and records
        :attr:`last_results` / :attr:`run_fingerprint` over the evaluated
        sides; ``side='meas'`` / ``'sim'`` only replays and returns ``self``.
        """
        if side not in ("meas", "sim", "both"):
            raise ValueError(f"side must be 'meas', 'sim', or 'both', got {side!r}.")
        self._invalidate_run(
            "the last run_test did not complete"
            if side == "both"
            else f"the last run_test was single-side (side={side!r})"
        )
        if self.test_kind == "pr":
            return self._run_pr_test(side, print_res)
        run_sides = ["meas", "sim"] if side == "both" else [side]
        # Select each side's replay source BEFORE setup:
        # process_regression_columns clears each targeted side's applied
        # chain.
        configs = self._select_replay_configs(run_sides)

        stage = "setup"
        try:
            with warnings.catch_warnings():
                # setup()'s chain-clearing is intentional here (the chains
                # were snapshotted above); keep the lost-filters warning for
                # direct interactive process_regression_columns calls.
                warnings.filterwarnings(
                    "ignore",
                    message="The data_filtered attribute has been overwritten",
                )
                self.setup(verbose=False, side=side)

            stage = "filter pipelines"
            self.replay_filters(side=side, configs=configs)

            stage = "fit_regression"
            for s in run_sides:
                getattr(self, s).fit_regression(summary=False)

            if side != "both":
                return self

            stage = "reporting conditions"
            if self.rc_source in ("meas", "sim"):
                # Verification, not computation: run_pipeline truncated the
                # chain first, so a RepCond in the applied chain proves the
                # step executed and wrote ct.rc THIS run (a bare rc-is-set
                # check would accept a stale RC from a prior run).
                src_cd = getattr(self, self.rc_source)
                if not any(type(st).__name__ == "RepCond" for st in src_cd.filters):
                    raise RuntimeError(
                        f"rc_source='{self.rc_source}' but the "
                        f"{self.rc_source} pipeline contains no RepCond "
                        "step; the test reporting conditions were not "
                        "computed this run."
                    )
            elif self.rc_source is None and self._rc is None:
                raise RuntimeError(
                    "rc_source is None (cleared by tst.clear_rc()) and neither "
                    "pipeline contains a RepCond step, so no reporting "
                    "conditions were computed; add a RepCond step or assign "
                    "tst.rc = df before run_test()."
                )
            elif self._rc is None:
                raise RuntimeError(
                    "rc_source='manual' but no reporting conditions are "
                    "set; assign tst.rc = df before run_test()."
                )

            stage = "results"
            results = self.captest_results(print_res=print_res)
            self._last_results = results
            self._run_capdata = {
                "meas": weakref.ref(self.meas),
                "sim": weakref.ref(self.sim),
            }
            self._set_run_fingerprint()
            return results
        except Exception as e:
            if hasattr(e, "add_note"):
                e.add_note(f"[CapTest.run_test stage: {stage}]")
            raise

    def _run_pr_test(self, side, print_res):
        """The PR branch of :meth:`run_test`, after the run is invalidated.

        The targeted sides are the requested ones the test evaluates
        (:meth:`_pr_sides`). Their pipelines are selected and checked for
        reporting-conditions steps before :meth:`setup` and
        :meth:`replay_filters` run on those sides only; an untargeted side's
        data, chain and pending config are left as they were. Only
        ``side='both'`` computes :meth:`pr_results` and records the run.

        Parameters
        ----------
        side : {'both', 'meas', 'sim'}
        print_res : bool
            Forwarded to :meth:`pr_results`.

        Returns
        -------
        captest.prtest.PrTestResults or CapTest
        """
        self._require_pr_side(side)
        requested = ("meas", "sim") if side == "both" else (side,)
        targets = tuple(s for s in requested if s in self._pr_sides())
        target_side = "both" if len(targets) == 2 else targets[0]
        configs = self._select_replay_configs(targets)
        _reject_rc_steps(configs)

        stage = "setup"
        try:
            with warnings.catch_warnings():
                # The chains were snapshotted above; see run_test.
                warnings.filterwarnings(
                    "ignore",
                    message="The data_filtered attribute has been overwritten",
                )
                self.setup(verbose=False, side=target_side)

            stage = "filter pipelines"
            self.replay_filters(side=target_side, configs=configs)

            if side != "both":
                return self

            stage = "results"
            results = self.pr_results(print_res=print_res)
            self._last_results = results
            self._run_capdata = {s: weakref.ref(getattr(self, s)) for s in targets}
            self._set_run_fingerprint(sides=targets)
            return results
        except Exception as e:
            if hasattr(e, "add_note"):
                e.add_note(f"[CapTest.run_test stage: {stage}]")
            raise

    def get_summary(self):
        """Concatenate the filter summaries of the test's sides.

        On a regression test, ``self.meas.get_summary()`` then
        ``self.sim.get_summary()``. On a PR test, the sides the test
        evaluates: meas alone for ``reference_source='fixed'``, meas then sim
        for a derived reference.

        Returns
        -------
        pandas.DataFrame
            Filter history of each side, stacked.

        Raises
        ------
        RuntimeError
            If a side the summary reads is unset.
        """
        if self.test_kind == "pr":
            sides = self._pr_sides()
            for side in sides:
                if getattr(self, side) is None:
                    raise RuntimeError(f"CapTest.{side} must be set.")
        else:
            self._require_meas_and_sim()
            sides = ("meas", "sim")
        return pd.concat([getattr(self, side).get_summary() for side in sides])

    def overlay_scatters(self, expected_label="PVsyst"):
        """Overlay the final scatter plot from ``self.meas`` and ``self.sim``.

        Builds the scatter plot for each CapData instance via the
        :data:`SCATTER_REGISTRY` function the resolved setup's
        ``scatter_plots`` names (the ``"default"`` entry,
        :func:`scatter_default`, on a PR test, as :meth:`scatter_plots`
        uses), then overlays the two first-panel scatters with labels.

        Parameters
        ----------
        expected_label : str, default "PVsyst"
            Label used for the modeled-data scatter.

        Returns
        -------
        hv.Overlay

        Raises
        ------
        ImportError
            If holoviews is not installed.
        RuntimeError
            If :meth:`setup` has not been run, or ``meas`` or ``sim`` is unset
            (a derived PR test set up on meas alone).
        ValueError
            On a PR test with ``reference_source='fixed'``, which has no
            modeled data to overlay; use ``tst.scatter_plots()`` instead.
        """
        if hv is None:
            raise ImportError(
                "holoviews is required for overlay_scatters. Install with "
                "`uv add holoviews` or equivalent."
            )
        self._require_setup()
        if isinstance(self.resolved_setup, PrSetup):
            if "sim" not in self._pr_sides():
                raise ValueError(
                    "overlay_scatters needs modeled data, but a PR test with "
                    "reference_source='fixed' has no sim side; use "
                    "tst.scatter_plots() for the measured scatter."
                )
            scatter_fn = SCATTER_REGISTRY["default"]
        else:
            scatter_fn = SCATTER_REGISTRY[self.resolved_setup.scatter_plots]
        self._require_meas_and_sim()
        meas_layout = scatter_fn(self.meas)
        sim_layout = scatter_fn(self.sim)
        # scatter_fn returns an hv.Layout whose first element is an hv.Scatter.
        meas_scatter = list(meas_layout)[0].relabel("Measured")
        sim_scatter = list(sim_layout)[0].relabel(expected_label)
        overlay = (meas_scatter * sim_scatter).opts(
            hv.opts.Overlay(legend_position="right")
        )
        return overlay

    def residual_plot(self):
        """Overlayed residual plots for ``self.meas`` and ``self.sim``.

        Each regression exogenous variable gets its own panel showing the
        residuals of both CapData instances overlaid. The single-CapData
        helper ``plotting.get_resid_exog_frame`` stays where it is.

        Returns
        -------
        hv.Layout
        """
        if hv is None:
            raise ImportError(
                "holoviews is required for residual_plot. Install with "
                "`uv add holoviews` or equivalent."
            )
        self._require_meas_and_sim()
        from captest.plotting import get_resid_exog_frame

        meas_exog_names, meas_resid_exog = get_resid_exog_frame(self.meas)
        _sim_exog_names, sim_resid_exog = get_resid_exog_frame(self.sim)

        resid_plots = []
        for exog_id in meas_exog_names:
            meas_plot = (
                hv.Scatter(meas_resid_exog, [exog_id], ["resid", "Timestamp", "source"])
                .redim(x=exog_id)
                .relabel(meas_resid_exog["source"][0])
            )
            sim_plot = (
                hv.Scatter(sim_resid_exog, [exog_id], ["resid", "Timestamp", "source"])
                .redim(x=exog_id)
                .relabel(sim_resid_exog["source"][0])
            )
            resid_plots.append(meas_plot * sim_plot)

        return hv.Layout(resid_plots).opts(
            hv.opts.Overlay(width=500, height=500),
            hv.opts.Scatter(tools=["hover"]),
        )

    # --- derived properties ----------------------------------------------

    @property
    def rep_irr_filter_low(self):
        """Lower irradiance fraction bound derived from ``rep_irr_filter``.

        Read-only. Equal to ``1 - rep_irr_filter``; for example, when
        ``rep_irr_filter=0.2`` this is ``0.8``. Updates automatically whenever
        ``rep_irr_filter`` is reassigned. Pass as the ``low`` argument to
        ``CapData.filter_irr`` with a ``ref_val`` to filter within the
        reporting-irradiance band.
        """
        return 1 - self.rep_irr_filter

    @property
    def rep_irr_filter_high(self):
        """Upper irradiance fraction bound derived from ``rep_irr_filter``.

        Read-only. Equal to ``1 + rep_irr_filter``; for example, when
        ``rep_irr_filter=0.2`` this is ``1.2``. Updates automatically whenever
        ``rep_irr_filter`` is reassigned. Pass as the ``high`` argument to
        ``CapData.filter_irr`` with a ``ref_val`` to filter within the
        reporting-irradiance band.
        """
        return 1 + self.rep_irr_filter

    # --- internal helpers ------------------------------------------------

    def _require_setup(self):
        if self.resolved_setup is None:
            raise RuntimeError("CapTest.setup() must be called first.")

    def _require_meas_and_sim(self):
        if self.meas is None:
            raise RuntimeError("CapTest.meas must be set.")
        if self.sim is None:
            raise RuntimeError("CapTest.sim must be set.")

    def _require_regression_formula(self):
        """Require meas/sim present and each carrying a regression formula.

        Looser than :meth:`_require_setup`: the manual ``rc`` setter only needs
        the regression formula (to validate RHS coverage and the meas/sim
        match), not a fully resolved ``test_setup``. This lets the "prepare each
        CapData, then wrap them in a CapTest" workflow set reporting conditions
        without calling :meth:`setup`.
        """
        self._require_meas_and_sim()
        if self.meas.regression_formula is None or self.sim.regression_formula is None:
            raise RuntimeError(
                "Setting reporting conditions requires a regression formula on "
                "meas and sim. Call CapTest.setup(), or set regression columns "
                "on each CapData, first."
            )

    def _pick_cd(self, which):
        if which == "meas":
            return self.meas
        if which == "sim":
            return self.sim
        raise ValueError(f"which must be 'meas' or 'sim'; got {which!r}.")


# Silence ruff F401: these are public API; re-imported by `capdata.py`.
__all__ = [
    "CapTest",
    "CapTestResults",
    "SCATTER_REGISTRY",
    "SETUPS_DIR",
    "TEST_SETUPS",
    "highlight_pvals",
    "load_config",
    "load_presets",
    "perc_wrap",
    "resolve_test_setup",
    "scatter_bifi_power_tc",
    "scatter_default",
    "scatter_etotal",
    "test_setups",
]
