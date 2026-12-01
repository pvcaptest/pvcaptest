"""Tests for captest.captest module.

Covers the TEST_SETUPS registry, the resolve_test_setup / load_config
helpers, the three shipped scatter-plot callables, and the
``CapTest`` orchestrator class itself (Units 4 and 6 of the implementation
plan).
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import yaml

from captest import (
    CapTest,
    captest as ct,
    columngroups as cg,
    load_pvsyst,
    prtest,
    util,
)
from captest.capdata import CapData
from captest.captest import CapTestResults
from captest.filters import Irradiance, RepCond, step_from_config
from captest.io import loader_id
from captest.setup import SetupFitError
from tests.pr_fixtures import (
    DC_NAMEPLATE,
    FIXED_T_REF,
    MEAS_PR_FACTOR,
    SIM_PR_FACTOR,
    make_pr_pair,
)
from tests.setup_fixtures import build_meas_default, build_sim_default

# Presets that the shipped meas_cd_default / sim_cd_default fixtures cover
# end-to-end through CapTest.setup(). Extend this list when you add a preset
# whose required column_groups and site attributes are satisfied by the
# default fixtures; otherwise add a dedicated fixture and a targeted test.
_DEFAULT_FIXTURE_PRESETS = [
    p
    for p in ct.regression_setups()
    if p
    not in {
        "e2848_spec_corrected_poa",
        "bifi_power_tc_meas_tbom",
        "bifi_e2848_etotal_rear_shade_sim_spec_corrected",
        "bifi_e2848_etotal_rear_shade_meas_spec_corrected",
        "bifi_power_tc_etotal_rear_shade_sim",
        "bifi_power_tc_etotal_rear_shade_meas",
    }
]

# Maximum of the ``E_Grid`` column (W) in the shipped PVsyst example files,
# used by the prep tests to prove a Scale step actually ran.
_E_GRID_RAW_MAX = 5898420.0


@pytest.fixture
def pvsyst_file():
    """Absolute path to the shipped PVsyst example CSV."""
    return str(Path("./tests/data/pvsyst_example_HourlyRes_2.CSV").resolve())


@pytest.fixture
def other_pvsyst_file():
    """Absolute path to a second PVsyst example CSV (excel-style dates)."""
    return str(Path("./tests/data/pvsyst_example_HourlyRes_2_xls_dates.csv").resolve())


_PR_DOC = {
    "kind": "pr",
    "name": "pr_tmp",
    "description": "temporary PR setup",
    "temp_corrected": False,
    "meas": {"reg_cols": {"power": {"column": "p"}, "poa": {"column": "g"}}},
    "sim": {"reg_cols": {"power": {"column": "p"}, "poa": {"column": "g"}}},
}


@pytest.fixture
def pr_tmp(monkeypatch):
    """Register a temporary PR setup named ``pr_tmp`` in ``TEST_SETUPS``."""
    from captest.setup import PrSetup

    setup = PrSetup.model_validate(_PR_DOC)
    monkeypatch.setitem(ct.TEST_SETUPS, "pr_tmp", setup)
    return setup


class TestPrRegistry:
    def test_load_presets_returns_both_kinds(self, tmp_path):
        from captest.setup import PrSetup, TestSetup

        reg = ct.TEST_SETUPS["e2848_default"].to_dict()
        (tmp_path / "e2848_default.yaml").write_text(yaml.safe_dump(reg))
        (tmp_path / "pr_tmp.yaml").write_text(yaml.safe_dump(_PR_DOC))
        presets = ct.load_presets(tmp_path)
        assert isinstance(presets["e2848_default"], TestSetup)
        assert isinstance(presets["pr_tmp"], PrSetup)

    def test_load_presets_pr_name_must_equal_stem(self, tmp_path):
        (tmp_path / "other.yaml").write_text(yaml.safe_dump(_PR_DOC))
        with pytest.raises(ValueError, match="file stem"):
            ct.load_presets(tmp_path)

    def test_names_by_kind(self, pr_tmp):
        assert "pr_tmp" in ct.pr_setups()
        assert "pr_tmp" not in ct.regression_setups()
        assert "e2848_default" in ct.regression_setups()

    @pytest.mark.parametrize(
        "key, value",
        [
            ("reg_fml", "power ~ poa"),
            ("rep_conditions", {"percent_filter": 20}),
            ("scatter_plots", "default"),
        ],
    )
    def test_regression_only_override_rejected(self, pr_tmp, key, value):
        with pytest.raises(ValueError, match=f"{key}.*kind: pr"):
            ct.resolve_test_setup("pr_tmp", {key: value})

    def test_reg_cols_override_derives_pr_setup(self, pr_tmp):
        from captest.setup import PrSetup

        got = ct.resolve_test_setup(
            "pr_tmp", {"reg_cols_meas": {"poa": {"column": "x"}}}
        )
        assert isinstance(got, PrSetup)
        assert got.derived_from == "pr_tmp"
        assert got.meas.reg_cols["poa"].column == "x"

    def test_unknown_role_is_value_error(self, pr_tmp):
        with pytest.raises(ValueError):
            ct.resolve_test_setup(
                "pr_tmp", {"reg_cols_meas": {"bogus": {"column": "x"}}}
            )

    def test_empty_overrides_return_the_preset(self, pr_tmp):
        assert ct.resolve_test_setup("pr_tmp", {}) is pr_tmp

    def test_no_change_override_returns_the_preset(self, pr_tmp):
        same = {"poa": {"column": "g"}}
        assert ct.resolve_test_setup("pr_tmp", {"reg_cols_meas": same}) is pr_tmp

    def test_test_setups_lists_kind(self, capsys):
        ct.test_setups()
        assert "e2848_default [regression]" in capsys.readouterr().out

    def test_captest_results_guard_does_not_resolve_the_setup(
        self, pr_tmp, monkeypatch
    ):
        def fail(*args, **kwargs):
            raise AssertionError("resolve_test_setup must not be called")

        monkeypatch.setattr(ct, "resolve_test_setup", fail)
        tst = CapTest(test_setup="pr_tmp", meas=CapData("m"), sim=CapData("s"))
        with pytest.raises(ValueError, match="regression tests.*pr_results"):
            tst.captest_results()

    def test_params_override_derives_pr_setup(self, pr_tmp):
        got = ct.resolve_test_setup("pr_tmp", {"params": {"rear_shade": 0}})
        assert got.params == {"rear_shade": 0}
        assert got.derived_from == "pr_tmp"

    def test_test_setups_descriptions_with_pr_entry(self, pr_tmp, capsys):
        ct.test_setups(descriptions=True)
        out = capsys.readouterr().out
        assert "pr_tmp [pr]" in out
        assert "temporary PR setup" in out


def pr_setup_doc(temp_corrected=False):
    """A PR setup document with power, poa (and cell_temp when corrected)."""
    side = {
        "power": {"column": "p"},
        "poa": {"group": "irr_poa", "agg": "mean"},
    }
    if temp_corrected:
        side["cell_temp"] = {"column": "tc"}
    return {
        "kind": "pr",
        "name": "pr_params",
        "description": "PR params test setup",
        "temp_corrected": temp_corrected,
        "meas": {"reg_cols": dict(side)},
        "sim": {"reg_cols": dict(side)},
    }


def _register_pr(monkeypatch, doc=None, *, temp_corrected=False):
    from captest.setup import PrSetup

    setup = PrSetup.model_validate(doc or pr_setup_doc(temp_corrected))
    monkeypatch.setitem(ct.TEST_SETUPS, "pr_params", setup)
    return setup


def _pr_tst(monkeypatch, doc=None, *, temp_corrected=False, **params):
    setup = _register_pr(monkeypatch, doc, temp_corrected=temp_corrected)
    kwargs = {"dc_nameplate": 5e6}
    kwargs.update(params)
    tst = CapTest(test_setup="pr_params", meas=CapData("m"), sim=CapData("s"), **kwargs)
    return tst, setup


class TestPrParams:
    def test_defaults(self):
        tst = CapTest()
        assert tst.dc_nameplate is None
        assert tst.reference_source == "derived"
        assert tst.reference_granularity == "single"
        assert tst.expected_pr is None and tst.t_ref is None
        assert tst.expected_pr_monthly is None and tst.t_ref_monthly is None
        assert tst.meas_numerator_kind == tst.sim_numerator_kind == "power"
        assert tst.meas_numerator_units == tst.sim_numerator_units == "W"
        assert tst.meas_power_units == tst.sim_power_units == "W"
        assert tst.degradation_rate is None and tst.degradation_years is None
        assert tst.availability == 1.0

    def test_yaml_keys_include_pr_keys(self):
        assert set(ct._PR_SCALAR_KEYS) <= ct._CAPTEST_YAML_KEYS
        assert set(ct._PR_CHECK_KEYS) <= ct._CAPTEST_YAML_KEYS
        assert set(ct._PR_SIM_SCALAR_KEYS) <= set(ct._PR_SCALAR_KEYS)

    def test_test_kind(self, monkeypatch):
        assert CapTest(test_setup="e2848_default").test_kind == "regression"
        assert CapTest(test_setup="custom").test_kind == "regression"
        _register_pr(monkeypatch)
        assert CapTest(test_setup="pr_params").test_kind == "pr"

    def test_pr_sides(self):
        assert CapTest()._pr_sides() == ("meas", "sim")
        assert CapTest(reference_source="fixed")._pr_sides() == ("meas",)

    def test_valid_derived_passes(self, monkeypatch):
        tst, setup = _pr_tst(monkeypatch)
        tst._validate_pr_settings(setup)

    def test_valid_fixed_passes(self, monkeypatch):
        tst, setup = _pr_tst(monkeypatch, reference_source="fixed", expected_pr=0.8)
        tst._validate_pr_settings(setup)

    @pytest.mark.parametrize("value", [None, 0, -5.0, float("nan"), float("inf")])
    def test_dc_nameplate_invalid(self, monkeypatch, value):
        tst, setup = _pr_tst(monkeypatch, dc_nameplate=value)
        with pytest.raises(ValueError, match="dc_nameplate"):
            tst._validate_pr_settings(setup)

    @pytest.mark.parametrize(
        "tol, phrase", [("+/- 4", "two-sided"), ("4", "form"), ("- 100", "form")]
    )
    def test_tolerance_rejected(self, monkeypatch, tol, phrase):
        tst, setup = _pr_tst(monkeypatch, test_tolerance=tol)
        with pytest.raises(ValueError, match=f"test_tolerance.*{phrase}"):
            tst._validate_pr_settings(setup)

    def test_numerator_unit_wrong_for_kind(self, monkeypatch):
        tst, setup = _pr_tst(
            monkeypatch, meas_numerator_kind="energy", meas_numerator_units="kW"
        )
        with pytest.raises(ValueError, match="meas_numerator_units"):
            tst._validate_pr_settings(setup)

    def test_numerator_role_missing(self, monkeypatch):
        tst, setup = _pr_tst(monkeypatch, meas_numerator_kind="energy")
        with pytest.raises(ValueError, match="'energy' role.*meas"):
            tst._validate_pr_settings(setup)

    def test_sim_role_not_needed_when_fixed(self, monkeypatch):
        tst, setup = _pr_tst(
            monkeypatch,
            reference_source="fixed",
            expected_pr=0.8,
            sim_numerator_kind="energy",
            sim_numerator_units="kWh",
        )
        tst._validate_pr_settings(setup)

    def test_derived_without_sim(self, monkeypatch):
        setup = _register_pr(monkeypatch)
        tst = CapTest(test_setup="pr_params", meas=CapData("m"), dc_nameplate=5e6)
        tst._validate_pr_settings(setup)
        with pytest.raises(RuntimeError, match=r"derived reference requires tst\.sim"):
            tst.setup(verbose=False)

    def test_derived_corrected_needs_sim_cell_temp(self, monkeypatch):
        doc = pr_setup_doc(temp_corrected=True)
        del doc["sim"]["reg_cols"]["cell_temp"]
        tst, setup = _pr_tst(monkeypatch, doc)
        with pytest.raises(ValueError, match="cell_temp"):
            tst._validate_pr_settings(setup)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"expected_pr": 0.8},
            {"expected_pr_monthly": [0.8] * 12},
            {"t_ref": 20.0},
            {"t_ref_monthly": [20.0] * 12},
        ],
    )
    def test_derived_and_fixed_values_mixed(self, monkeypatch, kwargs):
        tst, setup = _pr_tst(monkeypatch, **kwargs)
        with pytest.raises(ValueError, match="cannot be mixed"):
            tst._validate_pr_settings(setup)

    def test_fixed_reference_error_included(self, monkeypatch):
        tst, setup = _pr_tst(monkeypatch, reference_source="fixed")
        with pytest.raises(ValueError, match="expected_pr is required"):
            tst._validate_pr_settings(setup)

    def test_corrected_power_temp_coeff(self, monkeypatch):
        tst, setup = _pr_tst(monkeypatch, temp_corrected=True, power_temp_coeff=0.32)
        with pytest.raises(ValueError, match="power_temp_coeff must be negative"):
            tst._validate_pr_settings(setup)

    @pytest.mark.parametrize("value", [-0.1, 1.5, float("nan")])
    def test_availability_range(self, monkeypatch, value):
        tst, setup = _pr_tst(monkeypatch, availability=value)
        with pytest.raises(ValueError, match="availability"):
            tst._validate_pr_settings(setup)

    def test_scalar_availability_with_role(self, monkeypatch):
        doc = pr_setup_doc()
        doc["meas"]["reg_cols"]["availability"] = {"column": "a"}
        tst, setup = _pr_tst(monkeypatch, doc, availability=0.9)
        with pytest.raises(ValueError, match="availability role"):
            tst._validate_pr_settings(setup)

    def test_availability_role_with_default_scalar_passes(self, monkeypatch):
        doc = pr_setup_doc()
        doc["meas"]["reg_cols"]["availability"] = {"column": "a"}
        tst, setup = _pr_tst(monkeypatch, doc)
        tst._validate_pr_settings(setup)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"degradation_rate": 0.5},
            {"degradation_years": 2.0},
            {"degradation_rate": 200.0, "degradation_years": 1.0},
        ],
    )
    def test_degradation_invalid(self, monkeypatch, kwargs):
        tst, setup = _pr_tst(monkeypatch, **kwargs)
        with pytest.raises(ValueError, match="degradation"):
            tst._validate_pr_settings(setup)

    def test_degradation_pair_passes(self, monkeypatch):
        tst, setup = _pr_tst(monkeypatch, degradation_rate=0.5, degradation_years=2.0)
        tst._validate_pr_settings(setup)

    def test_power_numerator_units_must_match_power_units(self, monkeypatch):
        tst, setup = _pr_tst(
            monkeypatch, meas_numerator_units="MW", meas_power_units="W"
        )
        with pytest.raises(ValueError, match="meas_numerator_units.*meas_power_units"):
            tst._validate_pr_settings(setup)

    def test_power_numerator_mw_matches(self, monkeypatch):
        tst, setup = _pr_tst(
            monkeypatch,
            meas_numerator_units="MW",
            meas_power_units="MW",
            sim_numerator_units="MW",
            sim_power_units="MW",
        )
        tst._validate_pr_settings(setup)

    def test_energy_numerator_may_differ_from_power_units(self, monkeypatch):
        doc = pr_setup_doc()
        doc["meas"]["reg_cols"]["energy"] = {"column": "e"}
        tst, setup = _pr_tst(
            monkeypatch,
            doc,
            meas_numerator_kind="energy",
            meas_numerator_units="kWh",
            meas_power_units="kW",
        )
        tst._validate_pr_settings(setup)

    @pytest.mark.parametrize(
        "role_node",
        [
            {"column": "energy_to_power"},
            {"calc": "multiply", "args": {"a": {"column": "energy_to_power"}, "b": 2}},
        ],
    )
    def test_energy_to_power_self_reference_column(self, monkeypatch, role_node):
        doc = pr_setup_doc()
        del doc["meas"]["reg_cols"]["power"]
        doc["meas"]["reg_cols"]["energy"] = {"column": "e"}
        doc["meas"]["reg_cols"]["poa"] = role_node
        tst, setup = _pr_tst(
            monkeypatch,
            doc,
            reference_source="fixed",
            expected_pr=0.8,
            meas_numerator_kind="energy",
            meas_numerator_units="kWh",
        )
        with pytest.raises(ValueError, match="energy_to_power"):
            tst._validate_pr_settings(setup)

    @pytest.mark.parametrize("literal", ["energy_to_power", ["a", "energy_to_power"]])
    def test_energy_to_power_self_reference_literal(self, monkeypatch, literal):
        doc = pr_setup_doc()
        del doc["meas"]["reg_cols"]["power"]
        doc["meas"]["reg_cols"]["energy"] = {"column": "e"}
        doc["meas"]["reg_cols"]["poa"] = {
            "calc": "multiply",
            "args": {"a": literal, "b": {"column": "g"}},
        }
        tst, setup = _pr_tst(
            monkeypatch,
            doc,
            reference_source="fixed",
            expected_pr=0.8,
            meas_numerator_kind="energy",
            meas_numerator_units="kWh",
        )
        with pytest.raises(ValueError, match="energy_to_power"):
            tst._validate_pr_settings(setup)

    def test_energy_to_power_not_flagged_when_power_role_present(self, monkeypatch):
        doc = pr_setup_doc()
        doc["meas"]["reg_cols"]["energy"] = {"column": "energy_to_power"}
        tst, setup = _pr_tst(
            monkeypatch,
            doc,
            reference_source="fixed",
            expected_pr=0.8,
            meas_numerator_kind="energy",
            meas_numerator_units="kWh",
            meas_power_units="W",
        )
        tst._validate_pr_settings(setup)

    @pytest.mark.parametrize(
        "kwargs, phrase",
        [
            (
                {"reference_granularity": "single", "expected_pr_monthly": [0.8] * 12},
                "Monthly tables were given",
            ),
            (
                {"reference_granularity": "monthly", "expected_pr": 0.8},
                "given with granularity='monthly'",
            ),
            (
                {"reference_granularity": "monthly", "expected_pr_monthly": [0.8] * 11},
                "12 entries",
            ),
            (
                {"reference_granularity": "monthly"},
                "expected_pr_monthly is required",
            ),
            (
                {"expected_pr": 0.8, "t_ref": 20.0},
                "plain test",
            ),
            (
                {
                    "reference_granularity": "monthly",
                    "expected_pr_monthly": [0.8] * 12,
                    "t_ref_monthly": [20.0] * 12,
                },
                "plain test",
            ),
        ],
    )
    def test_fixed_granularity_mismatches(self, monkeypatch, kwargs, phrase):
        tst, setup = _pr_tst(monkeypatch, reference_source="fixed", **kwargs)
        with pytest.raises(ValueError, match=f"fixed reference:.*{phrase}"):
            tst._validate_pr_settings(setup)

    def test_fixed_monthly_not_stated_months_pass(self, monkeypatch):
        tst, setup = _pr_tst(
            monkeypatch,
            reference_source="fixed",
            reference_granularity="monthly",
            expected_pr_monthly=[0.8, None] + [0.8] * 10,
        )
        tst._validate_pr_settings(setup)

    def test_sim_numerator_units_must_match_power_units(self, monkeypatch):
        tst, setup = _pr_tst(monkeypatch, sim_numerator_units="kW", sim_power_units="W")
        with pytest.raises(ValueError, match="sim_numerator_units.*sim_power_units"):
            tst._validate_pr_settings(setup)

    @pytest.mark.parametrize("side", ["meas", "sim"])
    def test_invalid_power_units(self, monkeypatch, side):
        tst, setup = _pr_tst(monkeypatch, **{f"{side}_power_units": "GW"})
        with pytest.raises(ValueError, match=f"{side}_power_units 'GW' is not valid"):
            tst._validate_pr_settings(setup)

    def test_energy_to_power_self_reference_on_sim_side(self, monkeypatch):
        doc = pr_setup_doc()
        del doc["sim"]["reg_cols"]["power"]
        doc["sim"]["reg_cols"]["energy"] = {"column": "e"}
        doc["sim"]["reg_cols"]["poa"] = {"column": "energy_to_power"}
        tst, setup = _pr_tst(
            monkeypatch,
            doc,
            sim_numerator_kind="energy",
            sim_numerator_units="kWh",
        )
        with pytest.raises(ValueError, match="the sim side.*energy_to_power"):
            tst._validate_pr_settings(setup)

    def test_regression_warning_names_every_changed_param(self):
        tst = CapTest(
            test_setup="e2848_default",
            dc_nameplate=7e6,
            availability=0.9,
            degradation_rate=0.5,
        )
        with pytest.warns(UserWarning) as record:
            tst._warn_pr_params_on_regression()
        text = str(record[0].message)
        for name in ("dc_nameplate", "availability", "degradation_rate"):
            assert name in text
        assert "reference_source" not in text

    def test_all_problems_in_one_message(self, monkeypatch):
        tst, setup = _pr_tst(monkeypatch, dc_nameplate=-1, availability=2.0)
        with pytest.raises(ValueError) as exc:
            tst._validate_pr_settings(setup)
        assert "dc_nameplate" in str(exc.value)
        assert "availability" in str(exc.value)

    def test_pr_param_on_regression_test_warns_and_is_not_written(self):
        from tests.setup_fixtures import PRESET_FIXTURES

        meas_builder, sim_builder, kwargs = PRESET_FIXTURES["e2848_default"]
        baseline = CapTest.from_params(
            test_setup="e2848_default",
            meas=meas_builder(),
            sim=sim_builder(),
            **kwargs,
        ).to_mapping()
        with pytest.warns(UserWarning, match="dc_nameplate.*ignored"):
            tst = CapTest.from_params(
                test_setup="e2848_default",
                meas=meas_builder(),
                sim=sim_builder(),
                dc_nameplate=7e6,
                **kwargs,
            )
        mapping = tst.to_mapping()
        assert not (set(ct._PR_SCALAR_KEYS) & set(mapping))
        assert mapping == baseline

    def test_default_pr_params_do_not_warn_on_regression(self, recwarn):
        tst = CapTest(test_setup="e2848_default")
        tst._warn_pr_params_on_regression()
        assert not [w for w in recwarn if "ignored on a regression" in str(w.message)]


class TestTestSetupsRegistry:
    @pytest.mark.parametrize("preset", sorted(ct.TEST_SETUPS))
    def test_each_preset_is_a_test_setup(self, preset):
        from captest.setup import PrSetup, TestSetup

        assert isinstance(ct.TEST_SETUPS[preset], (TestSetup, PrSetup))
        assert ct.TEST_SETUPS[preset].name == preset

    @pytest.mark.parametrize("preset", ct.regression_setups())
    def test_each_preset_lhs_is_power(self, preset):
        assert ct.TEST_SETUPS[preset].reg_fml.split("~")[0].strip() == "power"

    @pytest.mark.parametrize("preset", ct.regression_setups())
    def test_each_preset_scatter_name_is_registered(self, preset):
        assert ct.TEST_SETUPS[preset].scatter_plots in ct.SCATTER_REGISTRY

    def test_registry_matches_the_files_on_disk(self):
        names = {p.stem for p in ct.SETUPS_DIR.glob("*.yaml")}
        assert names == set(ct.TEST_SETUPS)

    def test_e2848_default_shape(self):
        entry = ct.TEST_SETUPS["e2848_default"]
        assert set(entry.meas.reg_cols) == {"power", "poa", "t_amb", "w_vel"}
        assert set(entry.sim.reg_cols) == {"power", "poa", "t_amb", "w_vel"}

    def test_bifi_e2848_etotal_rear_shade_sim_uses_e_total(self):
        from captest.setup import Calc

        node = ct.TEST_SETUPS["bifi_e2848_etotal_rear_shade_sim"].meas.reg_cols["poa"]
        assert isinstance(node, Calc) and node.calc == "e_total"

    def test_rear_shade_sim_presets_constrain_rear_shade(self):
        for name in (
            "bifi_e2848_etotal_rear_shade_sim",
            "bifi_power_tc_etotal_rear_shade_sim",
            "bifi_e2848_etotal_rear_shade_sim_spec_corrected",
        ):
            assert ct.TEST_SETUPS[name].params == {"rear_shade": 0}, name

    def test_rear_shade_meas_presets_are_unconstrained(self):
        assert ct.TEST_SETUPS["bifi_e2848_etotal_rear_shade_meas"].params == {}

    def test_e2848_spec_corrected_poa_meas_tree_uses_spectral_factor(self):
        poa = ct.TEST_SETUPS["e2848_spec_corrected_poa"].meas.reg_cols["poa"]
        assert poa.calc == "poa_spec_corrected"
        assert poa.args["spectral_correction"].calc == "spectral_factor_firstsolar"

    def test_e2848_spec_corrected_poa_sim_uses_apparent_zenith_pvsyst(self):
        poa = ct.TEST_SETUPS["e2848_spec_corrected_poa"].sim.reg_cols["poa"]
        zenith = (
            poa.args["spectral_correction"]
            .args["absolute_airmass"]
            .args["apparent_zenith"]
        )
        assert zenith.calc == "apparent_zenith_pvsyst"


class TestResolveTestSetup:
    def test_named_preset_no_overrides(self):
        assert ct.resolve_test_setup("e2848_default") == ct.TEST_SETUPS["e2848_default"]

    def test_reg_fml_override(self):
        fml = "power ~ poa + I(poa * poa) + I(poa * t_amb) + I(poa * w_vel)"
        assert ct.resolve_test_setup("e2848_default", {"reg_fml": fml}).reg_fml == fml

    def test_rep_conditions_partial_merge(self):
        out = ct.resolve_test_setup(
            "e2848_default", {"rep_conditions": {"percent_filter": 10}}
        )
        assert out.rep_conditions.percent_filter == 10
        assert out.rep_conditions.irr_bal is False
        assert set(out.rep_conditions.func) == {"poa", "t_amb", "w_vel"}

    def test_rep_conditions_func_partial_merge_takes_strings(self):
        out = ct.resolve_test_setup(
            "e2848_default", {"rep_conditions": {"func": {"poa": "perc_55"}}}
        )
        assert out.rep_conditions.func == {
            "poa": "perc_55",
            "t_amb": "mean",
            "w_vel": "mean",
        }

    def test_reg_cols_override_merges_one_term(self):
        out = ct.resolve_test_setup(
            "e2848_default", {"reg_cols_meas": {"poa": {"group": "irr_ghi"}}}
        )
        assert out.meas.reg_cols["poa"].group == "irr_ghi"
        assert (
            out.meas.reg_cols["power"]
            == ct.TEST_SETUPS["e2848_default"].meas.reg_cols["power"]
        )
        assert out.derived_from == "e2848_default"

    def test_unknown_preset_raises(self):
        with pytest.raises(KeyError, match="Unknown test_setup"):
            ct.resolve_test_setup("nonexistent")

    def test_unknown_scatter_name_raises_with_hint(self):
        with pytest.raises(ValueError, match="etotal"):
            ct.resolve_test_setup("e2848_default", {"scatter_plots": "etotl"})

    def test_custom_requires_all_three_overrides(self):
        with pytest.raises(ValueError, match="test_setup='custom'"):
            ct.resolve_test_setup("custom", overrides={"reg_fml": "y ~ x"})

    def test_custom_with_minimal_overrides(self):
        out = ct.resolve_test_setup(
            "custom",
            overrides={
                "reg_cols_meas": {"power": {"column": "p"}, "poa": {"column": "i"}},
                "reg_cols_sim": {"power": {"column": "p"}, "poa": {"column": "i"}},
                "reg_fml": "power ~ poa",
            },
        )
        assert out.name == "custom"
        assert out.scatter_plots == "default"
        assert out.rep_conditions.func == {}

    def test_custom_accepts_a_description(self):
        side = {"power": {"column": "p"}, "poa": {"column": "i"}}
        out = ct.resolve_test_setup(
            "custom",
            overrides={
                "reg_cols_meas": side,
                "reg_cols_sim": side,
                "reg_fml": "power ~ poa",
                "description": "site-specific form",
            },
        )
        assert out.description == "site-specific form"

    def test_description_is_not_an_override_of_a_named_preset(self):
        with pytest.raises(ValueError, match="Unknown override key"):
            ct.resolve_test_setup("e2848_default", {"description": "x"})

    def test_unknown_override_key_raises(self):
        with pytest.raises(ValueError, match="reg_fmll"):
            ct.resolve_test_setup("e2848_default", {"reg_fmll": "power ~ poa"})


class TestSetupWiring:
    def test_resolved_setup_is_a_test_setup(self, ct_default):
        from captest.setup import TestSetup

        assert isinstance(ct_default.resolved_setup, TestSetup)

    def test_untouched_test_resolves_to_the_preset_itself(
        self, meas_cd_default, sim_cd_default
    ):
        tst = CapTest(test_setup="e2848_default", rep_conditions={}, reg_cols_meas={})
        tst.meas, tst.sim = meas_cd_default, sim_cd_default
        tst.setup(verbose=False)
        preset = ct.TEST_SETUPS["e2848_default"]
        assert tst.resolved_setup == preset
        assert tst.resolved_setup.derived_from is None
        assert tst.resolved_setup.content_digest() == preset.content_digest()

    def test_params_numpy_scalars_write_as_native_yaml(self, tmp_path):
        tst = CapTest(
            test_setup="e2848_default", params={"bifaciality": np.float64(0.7)}
        )
        tst.to_yaml(tmp_path / "c.yaml", merge_into_existing=False)
        with open(tmp_path / "c.yaml") as fh:
            sub = yaml.safe_load(fh)["captest"]
        assert sub["overrides"]["params"] == {"bifaciality": 0.7}

    def test_resolution_error_leaves_sim_data_untouched(self):
        meas_idx = pd.date_range("2023-11-01", "2023-12-15", freq="h")
        tst = _ct_with(meas_idx, _hourly_typical_year(1990).index)
        tst.test_setup = "custom"
        tst.reg_fml = "poa ~ poa - 1"
        sim_before = tst.sim.data.copy()
        with pytest.raises(ValueError, match="custom"):
            tst.setup(verbose=False)
        pd.testing.assert_frame_equal(tst.sim.data, sim_before)
        assert getattr(tst.sim, "_pre_wrap_data", None) is None

    def test_resolved_setup_is_none_before_setup(self):
        tst = CapTest(test_setup="e2848_default")
        assert tst.resolved_setup is None
        with pytest.raises(RuntimeError):
            tst.scatter_plots()

    def test_second_setup_on_the_same_instance(self, ct_default):
        first = ct_default.meas.regression_cols.copy()
        ct_default.setup(verbose=False)
        assert ct_default.meas.regression_cols == first
        assert ct_default.resolved_setup == ct.TEST_SETUPS["e2848_default"]

    def test_rerun_with_a_different_setup_overwrites_calc_output(
        self, meas_cd_default, sim_cd_default
    ):
        tst = CapTest.from_params(
            test_setup="bifi_e2848_etotal_rear_shade_sim",
            meas=meas_cd_default,
            sim=sim_cd_default,
            bifaciality=0.15,
            verbose=False,
        )
        before = tst.meas.data["e_total"].copy()
        tst.reg_cols_meas = {
            "poa": {
                "calc": "e_total",
                "args": {
                    "poa": {"group": "irr_poa", "agg": "mean"},
                    "rpoa": {"group": "irr_rpoa", "agg": "mean"},
                    "bifaciality": 0.5,
                },
            }
        }
        tst.setup(verbose=False)
        after = tst.meas.data["e_total"]
        assert tst.resolved_setup.derived_from == "bifi_e2848_etotal_rear_shade_sim"
        assert not np.allclose(before.dropna(), after.dropna())
        poa = tst.meas.data["irr_poa_mean_agg"]
        rpoa = tst.meas.data["irr_rpoa_mean_agg"]
        pd.testing.assert_series_equal(after, poa + rpoa * 0.5, check_names=False)

    def test_reg_cols_override_merges_one_term(self, meas_cd_default, sim_cd_default):
        tst = CapTest.from_params(
            test_setup="e2848_default",
            meas=meas_cd_default,
            sim=sim_cd_default,
            reg_cols_meas={"poa": {"group": "irr_rpoa"}},
            ac_nameplate=6_000_000,
            verbose=False,
        )
        assert tst.meas.regression_cols["poa"] == "irr_rpoa_mean_agg"
        assert tst.meas.regression_cols["power"] == "real_pwr_mtr_sum_agg"

    def test_tier_two_runs_before_evaluation(self, meas_cd_default, sim_cd_default):
        from captest.setup import SetupFitError

        with pytest.raises(SetupFitError, match="meas.reg_cols.poa.group"):
            CapTest.from_params(
                test_setup="e2848_default",
                meas=meas_cd_default,
                sim=sim_cd_default,
                reg_cols_meas={"poa": {"group": "irr_ghi"}},
                verbose=False,
            )
        assert "irr_ghi_mean_agg" not in meas_cd_default.data.columns

    def test_params_constraint_is_enforced(self, meas_cd_default, sim_cd_default):
        from captest.setup import SetupFitError

        with pytest.raises(SetupFitError, match="rear_shade"):
            CapTest.from_params(
                test_setup="bifi_e2848_etotal_rear_shade_sim",
                meas=meas_cd_default,
                sim=sim_cd_default,
                bifaciality=0.15,
                rear_shade=0.2,
                verbose=False,
            )

    def test_check_fit_lists_errors_without_running_setup(
        self, meas_cd_default, sim_cd_default
    ):
        tst = CapTest.from_params(
            test_setup="e2848_default",
            meas=meas_cd_default,
            sim=sim_cd_default,
            reg_cols_meas={"poa": {"group": "irr_ghi"}},
            run_setup=False,
        )
        errors = tst.check_fit()
        assert [e.path for e in errors] == ["meas.reg_cols.poa.group"]
        assert tst.resolved_setup is None

    def test_rep_cond_resolves_func_strings(self, ct_default):
        ct_default.rep_cond()
        assert ct_default.rc is not None

    def test_rep_cond_rejects_an_unknown_override_key(self, ct_default):
        with pytest.raises(ValueError, match="Did you mean 'percent_filter'"):
            ct_default.rep_cond(percent_filt=10)

    def test_failed_rerun_keeps_the_previous_setup(self, ct_default):
        from captest.setup import SetupFitError

        wired = dict(ct_default.meas.regression_cols)
        ct_default.reg_cols_meas = {"poa": {"group": "irr_ghi"}}
        with pytest.raises(SetupFitError):
            ct_default.setup(verbose=False)
        assert ct_default.resolved_setup == ct.TEST_SETUPS["e2848_default"]
        assert ct_default.meas.regression_cols == wired

    def test_rep_cond_override_takes_perc_string(self, ct_default):
        ct_default.rep_cond(func={"poa": "perc_55"})
        assert ct_default.rc is not None

    def test_scatter_plots_uses_the_registry(self, ct_default, monkeypatch):
        called = {}
        monkeypatch.setitem(
            ct.SCATTER_REGISTRY, "default", lambda cd, **kw: called.update(cd=cd)
        )
        ct_default.scatter_plots()
        assert called["cd"] is ct_default.meas

    def test_rep_cond_then_yaml_round_trip(self, ct_default, tmp_path):
        """The RepCond step's perc_wrap callable still serializes and reloads."""
        ct_default.meas.filter_irr(200, 2000)
        ct_default.rep_cond()
        ct_default.to_yaml(tmp_path / "c.yaml", merge_into_existing=False)
        with open(tmp_path / "c.yaml") as fh:
            sub = yaml.safe_load(fh)["captest"]
        rep_steps = [d for d in sub["meas_filters"] if d["type"] == "RepCond"]
        assert rep_steps and rep_steps[0]["func"]["poa"] == "perc_60"
        CapTest.from_yaml(tmp_path / "c.yaml", run_setup=False)

    def test_edit_after_setup_is_what_gets_written(self, ct_default, tmp_path):
        ct_default.reg_cols_meas = {"poa": {"group": "irr_rpoa", "agg": "mean"}}
        ct_default.to_yaml(tmp_path / "c.yaml", merge_into_existing=False)
        with open(tmp_path / "c.yaml") as fh:
            sub = yaml.safe_load(fh)["captest"]
        assert sub["overrides"]["reg_cols_meas"] == {
            "poa": {"group": "irr_rpoa", "agg": "mean"}
        }


class TestRegColsYamlRoundTrip:
    def _load(self, path):
        with open(path) as fh:
            return yaml.safe_load(fh)["captest"]

    def _assert_round_trip_keeps_identity(self, tst, path):
        """Reloaded test resolves to the original setup by value and digest."""
        original = ct.resolve_test_setup(tst.test_setup, tst._collect_overrides())
        again = CapTest.from_yaml(path, run_setup=False)
        reloaded = ct.resolve_test_setup(again.test_setup, again._collect_overrides())
        assert reloaded == original
        assert reloaded.content_digest() == original.content_digest()
        return original

    @pytest.mark.parametrize(
        "override",
        [
            {"reg_fml": ct.TEST_SETUPS["e2848_default"].reg_fml},
            {"reg_cols_meas": {"poa": {"group": "irr_poa", "agg": "mean"}}},
            {"rep_conditions": {"percent_filter": 20}},
        ],
        ids=["reg_fml", "reg_cols_term", "rep_conditions"],
    )
    def test_redundant_override_keeps_the_preset_identity(self, tmp_path, override):
        tst = CapTest(test_setup="e2848_default", **override)
        tst.to_yaml(tmp_path / "c.yaml", merge_into_existing=False)
        original = self._assert_round_trip_keeps_identity(tst, tmp_path / "c.yaml")
        assert original is ct.TEST_SETUPS["e2848_default"]

    def test_one_overridden_term_writes_only_that_term(self, tmp_path):
        tst = CapTest(
            test_setup="e2848_default",
            reg_cols_meas={"poa": {"group": "irr_ghi", "agg": "mean"}},
        )
        tst.to_yaml(tmp_path / "c.yaml", merge_into_existing=False)
        sub = self._load(tmp_path / "c.yaml")
        assert sub["overrides"]["reg_cols_meas"] == {
            "poa": {"group": "irr_ghi", "agg": "mean"}
        }
        assert "reg_cols_sim" not in sub["overrides"]
        self._assert_round_trip_keeps_identity(tst, tmp_path / "c.yaml")

    def test_removed_term_writes_null_and_reloads_pruned(
        self, tmp_path, meas_cd_default, sim_cd_default
    ):
        fml = "power ~ poa + I(poa * poa) + I(poa * t_amb) - 1"
        tst = CapTest.from_params(
            test_setup="e2848_default",
            meas=meas_cd_default,
            sim=sim_cd_default,
            reg_fml=fml,
            reg_cols_meas={"w_vel": None},
            reg_cols_sim={"w_vel": None},
            verbose=False,
        )
        assert "w_vel" not in tst.resolved_setup.rep_conditions.func
        tst.to_yaml(tmp_path / "c.yaml", merge_into_existing=False)
        sub = self._load(tmp_path / "c.yaml")
        assert sub["overrides"]["reg_cols_meas"] == {"w_vel": None}
        again = CapTest.from_yaml(tmp_path / "c.yaml", run_setup=False)
        again.meas, again.sim = meas_cd_default, sim_cd_default
        again.setup(verbose=False)
        assert again.resolved_setup == tst.resolved_setup
        assert (
            again.resolved_setup.content_digest() == tst.resolved_setup.content_digest()
        )

    def test_custom_writes_both_sides_in_full(self, tmp_path):
        tst = CapTest(
            test_setup="custom",
            reg_fml="power ~ poa",
            reg_cols_meas={"power": {"column": "p"}, "poa": {"column": "i"}},
            reg_cols_sim={"power": {"column": "p"}, "poa": {"column": "i"}},
        )
        tst.to_yaml(tmp_path / "c.yaml", merge_into_existing=False)
        sub = self._load(tmp_path / "c.yaml")
        assert set(sub["overrides"]["reg_cols_meas"]) == {"power", "poa"}
        self._assert_round_trip_keeps_identity(tst, tmp_path / "c.yaml")

    def test_custom_registered_calculation_round_trips(self, tmp_path, monkeypatch):
        from captest.calcparams import CALC_REGISTRY, CalcEntry

        def double(data, col=None):
            return data[col] * 2

        monkeypatch.setitem(CALC_REGISTRY, "double", CalcEntry(double, (), ()))
        tst = CapTest(
            test_setup="e2848_default",
            reg_cols_meas={
                "power": {"calc": "double", "args": {"col": {"column": "meter_power"}}}
            },
        )
        tst.to_yaml(tmp_path / "c.yaml", merge_into_existing=False)
        again = CapTest.from_yaml(tmp_path / "c.yaml", run_setup=False)
        assert again.reg_cols_meas["power"]["calc"] == "double"
        self._assert_round_trip_keeps_identity(tst, tmp_path / "c.yaml")

    def test_params_and_scatter_overrides_round_trip(self, tmp_path):
        tst = CapTest(
            test_setup="e2848_default",
            params={"rear_shade": 0},
            scatter_plots_name="etotal",
        )
        tst.to_yaml(tmp_path / "c.yaml", merge_into_existing=False)
        sub = self._load(tmp_path / "c.yaml")
        assert sub["overrides"]["params"] == {"rear_shade": 0}
        assert sub["overrides"]["scatter_plots"] == "etotal"
        again = CapTest.from_yaml(tmp_path / "c.yaml", run_setup=False)
        assert again.params == {"rear_shade": 0}
        assert again.scatter_plots_name == "etotal"


class TestLoadPresetsErrors:
    _DOC = (
        "name: {name}\n"
        "reg_fml: power ~ poa\n"
        "meas: {{reg_cols: {{power: {{column: p}}, poa: {{column: i}}}}}}\n"
        "sim: {{reg_cols: {{power: {{column: p}}, poa: {{column: i}}}}}}\n"
        "scatter_plots: {scatter}\n"
    )

    def test_name_must_equal_file_stem(self, tmp_path):
        (tmp_path / "one.yaml").write_text(
            self._DOC.format(name="two", scatter="default")
        )
        with pytest.raises(ValueError, match="must equal the file stem"):
            ct.load_presets(tmp_path)

    def test_unknown_scatter_plots_name(self, tmp_path):
        (tmp_path / "one.yaml").write_text(
            self._DOC.format(name="one", scatter="etotl")
        )
        with pytest.raises(ValueError, match="Did you mean 'etotal'"):
            ct.load_presets(tmp_path)

    def test_valid_directory_loads(self, tmp_path):
        (tmp_path / "one.yaml").write_text(
            self._DOC.format(name="one", scatter="default")
        )
        assert list(ct.load_presets(tmp_path)) == ["one"]


class TestLoadConfig:
    def test_happy_path(self, tmp_path):
        yaml_text = "captest:\n  test_setup: e2848_default\n  ac_nameplate: 125000\n"
        p = tmp_path / "cfg.yaml"
        p.write_text(yaml_text)
        sub = ct.load_config(p)
        assert sub["test_setup"] == "e2848_default"
        assert sub["ac_nameplate"] == 125000

    def test_missing_key_raises_with_suggestion(self, tmp_path):
        yaml_text = "captset:\n  test_setup: e2848_default\n"
        p = tmp_path / "cfg.yaml"
        p.write_text(yaml_text)
        with pytest.raises(KeyError, match="captset"):
            ct.load_config(p)

    def test_custom_key(self, tmp_path):
        yaml_text = "captest_bifi:\n  test_setup: bifi_e2848_etotal_rear_shade_sim\n"
        p = tmp_path / "cfg.yaml"
        p.write_text(yaml_text)
        sub = ct.load_config(p, key="captest_bifi")
        assert sub["test_setup"] == "bifi_e2848_etotal_rear_shade_sim"

    def test_top_level_not_a_mapping_raises(self, tmp_path):
        p = tmp_path / "cfg.yaml"
        p.write_text("- just a list\n")
        with pytest.raises(ValueError, match="must be a mapping"):
            ct.load_config(p)

    def test_perc_N_string_stays_a_string_in_overrides(self, tmp_path):
        yaml_text = (
            "captest:\n"
            "  test_setup: e2848_default\n"
            "  overrides:\n"
            "    rep_conditions:\n"
            "      func:\n"
            "        poa: perc_55\n"
            "        t_amb: mean\n"
        )
        p = tmp_path / "cfg.yaml"
        p.write_text(yaml_text)
        sub = ct.load_config(p)
        func = sub["overrides"]["rep_conditions"]["func"]
        assert func == {"poa": "perc_55", "t_amb": "mean"}

    def test_malformed_perc_string_raises_at_resolution(self, tmp_path):
        yaml_text = (
            "captest:\n"
            "  overrides:\n"
            "    rep_conditions:\n"
            "      func:\n"
            "        poa: perc_xx\n"
        )
        p = tmp_path / "cfg.yaml"
        p.write_text(yaml_text)
        sub = ct.load_config(p)
        with pytest.raises(ValueError, match="perc_N"):
            ct.resolve_test_setup("e2848_default", sub["overrides"])


class TestPercWrap:
    def test_returns_callable(self):
        f = ct.perc_wrap(60)
        assert callable(f)

    def test_computes_percentile(self):
        f = ct.perc_wrap(60)
        sample = pd.Series(np.arange(100))
        # method='nearest' returns the nearest existing value; compare against
        # np.percentile with the same method to avoid rounding ambiguity.
        expected = np.percentile(sample, 60, method="nearest")
        assert f(sample) == expected

    def test_name_encodes_percentile(self):
        f = ct.perc_wrap(55)
        assert f.__name__ == "perc_wrap(55)"


class TestScatterCallables:
    """Smoke tests for the shipped scatter callables using a synthetic CapData."""

    def _make_synthetic_cd(self, formula, columns):
        from captest.capdata import CapData

        cd = CapData("test")
        idx = pd.date_range("2024-01-01", periods=50, freq="1min")
        data = {col: np.linspace(1, 50, 50) for col in columns}
        cd.data = pd.DataFrame(data, index=idx)
        cd.column_groups = {col: [col] for col in columns}
        cd.regression_cols = {col: col for col in columns}
        cd.regression_formula = formula
        return cd

    def test_scatter_default_returns_layout(self):
        import holoviews as hv

        cd = self._make_synthetic_cd("power ~ poa - 1", ["power", "poa"])
        layout = ct.scatter_default(cd)
        assert isinstance(layout, hv.Layout)

    def test_scatter_etotal_returns_layout(self):
        import holoviews as hv

        cd = self._make_synthetic_cd("power ~ poa + rpoa", ["power", "poa", "rpoa"])
        layout = ct.scatter_etotal(cd)
        assert isinstance(layout, hv.Layout)

    def test_scatter_bifi_power_tc_has_two_panels(self):
        import holoviews as hv

        cd = self._make_synthetic_cd("power ~ poa + rpoa", ["power", "poa", "rpoa"])
        layout = ct.scatter_bifi_power_tc(cd)
        assert isinstance(layout, hv.Layout)
        assert len(layout) == 2


class TestConstruction:
    """Construction paths for CapTest: bare init, from_params, and kwargs."""

    def test_bare_init_has_defaults(self):
        capt = CapTest()
        assert capt.test_setup == "e2848_default"
        assert capt.meas is None
        assert capt.sim is None
        assert capt.test_tolerance == "- 4"
        assert capt.bifaciality == 0.0
        assert capt.rear_shade == 0.0
        assert capt.power_temp_coeff == -0.32
        assert capt.base_temp == 25
        assert capt.bifacial_frac == 1.0
        assert capt.module_type == "glass_cell_poly"
        assert capt.racking == "open_rack"
        assert capt.airmass_model == "kastenyoung1989"
        assert capt.altitude_override == 0
        assert capt.resolved_setup is None

    def test_bare_init_accepts_kwargs(self):
        capt = CapTest(
            test_setup="bifi_e2848_etotal_rear_shade_sim",
            ac_nameplate=125_000,
            bifaciality=0.15,
        )
        assert capt.test_setup == "bifi_e2848_etotal_rear_shade_sim"
        assert capt.ac_nameplate == 125_000
        assert capt.bifaciality == 0.15

    def test_bare_init_rejects_unknown_kwarg(self):
        with pytest.raises(TypeError):
            CapTest(bogus_kwarg=1)

    def test_class_level_downstream_attrs(self):
        assert CapTest._downstream_attrs == (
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
        assert CapTest._downstream_attrs_meas_only == ("rear_shade",)

    def test_downstream_attrs_meas_only_is_subset(self):
        """meas-only attrs must be a subset of _downstream_attrs; setup()
        iterates _downstream_attrs, so an orphaned meas-only name would never
        propagate to either CapData instance."""
        assert set(CapTest._downstream_attrs_meas_only).issubset(
            CapTest._downstream_attrs
        )

    def test_from_params_with_capdata_instances_triggers_setup(
        self, meas_cd_default, sim_cd_default
    ):
        capt = CapTest.from_params(
            test_setup="e2848_default",
            meas=meas_cd_default,
            sim=sim_cd_default,
            ac_nameplate=6_000_000,
        )
        assert capt.resolved_setup is not None
        # process_regression_columns should have resolved the aggregated poa
        # column name on both CapData instances.
        assert capt.meas.regression_cols["poa"] == "irr_poa_mean_agg"
        assert capt.sim.regression_cols["poa"] == "GlobInc"

    def test_from_params_partial_leaves_unset_defers_setup(self, meas_cd_default):
        capt = CapTest.from_params(
            test_setup="e2848_default",
            meas=meas_cd_default,
        )
        assert capt.resolved_setup is None
        assert capt.meas is meas_cd_default
        assert capt.sim is None

    def test_from_params_pre_built_meas_wins_over_path(
        self, meas_cd_default, sim_cd_default
    ):
        with pytest.warns(UserWarning, match="pre-built"):
            capt = CapTest.from_params(
                test_setup="e2848_default",
                meas=meas_cd_default,
                meas_path="/nonexistent/should/not/be/opened.csv",
                sim=sim_cd_default,
            )
        assert capt.meas is meas_cd_default

    def test_from_params_loads_data_via_custom_loader(self, meas_cd_default):
        meas_loader = MagicMock(return_value=meas_cd_default)
        capt = CapTest.from_params(
            test_setup="e2848_default",
            meas_path="/fake/path",
            meas_loader=meas_loader,
        )
        meas_loader.assert_called_once_with("/fake/path")
        assert capt.meas is meas_cd_default

    def test_rep_irr_filter_low_default(self):
        """rep_irr_filter_low == 1 - rep_irr_filter with the default value."""
        capt = CapTest()
        assert capt.rep_irr_filter_low == pytest.approx(1 - capt.rep_irr_filter)
        assert capt.rep_irr_filter_low == pytest.approx(0.8)

    def test_rep_irr_filter_high_default(self):
        """rep_irr_filter_high == 1 + rep_irr_filter with the default value."""
        capt = CapTest()
        assert capt.rep_irr_filter_high == pytest.approx(1 + capt.rep_irr_filter)
        assert capt.rep_irr_filter_high == pytest.approx(1.2)

    def test_rep_irr_filter_low_high_custom_at_construction(self):
        """Low and high fractions reflect a non-default rep_irr_filter."""
        capt = CapTest(rep_irr_filter=0.1)
        assert capt.rep_irr_filter_low == pytest.approx(0.9)
        assert capt.rep_irr_filter_high == pytest.approx(1.1)

    def test_rep_irr_filter_low_high_update_on_reassignment(self):
        """Reassigning rep_irr_filter updates the derived properties."""
        capt = CapTest(rep_irr_filter=0.2)
        capt.rep_irr_filter = 0.15
        assert capt.rep_irr_filter_low == pytest.approx(0.85)
        assert capt.rep_irr_filter_high == pytest.approx(1.15)


class TestFromYaml:
    """Yaml-driven construction."""

    def _write(self, tmp_path, text, name="cfg.yaml"):
        p = tmp_path / name
        p.write_text(text)
        return p

    def test_happy_path(self, captest_yaml):
        capt = CapTest.from_yaml(captest_yaml)
        assert capt.test_setup == "e2848_default"
        assert capt.ac_nameplate == 6_000_000
        assert capt.test_tolerance == "- 4"

    def test_unknown_key_raises_with_suggestion(self, tmp_path):
        p = self._write(
            tmp_path,
            "captest:\n  test_setup: e2848_default\n  ac_namplate: 1\n",
        )
        with pytest.raises(ValueError, match="ac_namplate"):
            CapTest.from_yaml(p)

    def test_missing_test_setup_raises(self, tmp_path):
        p = self._write(tmp_path, "captest:\n  ac_nameplate: 100\n")
        with pytest.raises(ValueError, match="test_setup"):
            CapTest.from_yaml(p)

    def test_custom_setup_requires_overrides(self, tmp_path):
        p = self._write(tmp_path, "captest:\n  test_setup: custom\n")
        with pytest.raises(ValueError, match="custom"):
            CapTest.from_yaml(p)

    def test_conflicting_reg_fml_raises(self, tmp_path):
        text = (
            "captest:\n"
            "  test_setup: e2848_default\n"
            "  reg_fml: power ~ poa\n"
            "  overrides:\n"
            "    reg_fml: power ~ poa + t_amb\n"
        )
        p = self._write(tmp_path, text)
        with pytest.raises(ValueError, match="reg_fml"):
            CapTest.from_yaml(p)

    def test_null_values_equivalent_to_absence(self, tmp_path):
        text = (
            "captest:\n"
            "  test_setup: e2848_default\n"
            "  ac_nameplate: null\n"
            "  reg_fml: null\n"
        )
        p = self._write(tmp_path, text)
        capt = CapTest.from_yaml(p)
        assert capt.ac_nameplate is None
        assert capt.reg_fml is None

    def test_relative_paths_resolve_to_yaml_dir(
        self, tmp_path, monkeypatch, meas_cd_default
    ):
        """Relative meas_path / sim_path in yaml resolve against yaml dir."""
        text = "captest:\n  test_setup: e2848_default\n  meas_path: ./subdir/meas.csv\n"
        p = self._write(tmp_path, text, name="cfg.yaml")
        received = {}

        def fake_load_data(path, **kwargs):
            received["path"] = path
            return meas_cd_default

        # from_yaml pulls the default loader via _default_meas_loader, which
        # returns captest.io.load_data. Patch that here.
        monkeypatch.setattr("captest.io.load_data", fake_load_data)
        CapTest.from_yaml(p)
        assert received["path"] == str(tmp_path / "subdir" / "meas.csv")

    def test_from_yaml_forwards_meas_loader_kwarg(self, tmp_path, meas_cd_default):
        """A programmatic meas_loader passed to from_yaml wins over the default.

        Downstream wrappers drive yaml-based construction but need to inject
        their own measured-data loader because loader callables cannot be
        represented in yaml.
        """
        text = "captest:\n  test_setup: e2848_default\n  meas_path: ./meas.csv\n"
        p = self._write(tmp_path, text)
        meas_loader = MagicMock(return_value=meas_cd_default)
        capt = CapTest.from_yaml(p, meas_loader=meas_loader)
        meas_loader.assert_called_once_with(str(tmp_path / "meas.csv"))
        assert capt.meas is meas_cd_default

    def test_from_yaml_forwards_sim_loader_kwarg(self, tmp_path, sim_cd_default):
        """A programmatic sim_loader passed to from_yaml wins over the default."""
        text = "captest:\n  test_setup: e2848_default\n  sim_path: ./sim.csv\n"
        p = self._write(tmp_path, text)
        sim_loader = MagicMock(return_value=sim_cd_default)
        capt = CapTest.from_yaml(p, sim_loader=sim_loader)
        sim_loader.assert_called_once_with(str(tmp_path / "sim.csv"))
        assert capt.sim is sim_cd_default

    def test_from_yaml_without_loader_kwargs_uses_default_resolution(
        self, tmp_path, monkeypatch, meas_cd_default
    ):
        """Regression guard: omitting the new kwargs preserves prior behavior."""
        text = "captest:\n  test_setup: e2848_default\n  meas_path: ./meas.csv\n"
        p = self._write(tmp_path, text)
        called = []

        def fake_load_data(path, **kwargs):
            called.append(path)
            return meas_cd_default

        monkeypatch.setattr("captest.io.load_data", fake_load_data)
        CapTest.from_yaml(p)  # no meas_loader/sim_loader kwargs
        assert called == [str(tmp_path / "meas.csv")]


class TestFromMapping:
    """Direct construction from an already-parsed sub-mapping dict.

    Downstream wrappers mutate the captest sub-mapping in memory --
    applying project-specific defaults, promoting fields, absolutizing
    paths -- before constructing the ``CapTest``.
    ``from_mapping`` exposes this handoff directly, avoiding a tempfile
    round-trip through ``from_yaml``. The post-parse pipeline shared with
    ``from_yaml`` (unknown-key detection, overrides flattening,
    test_setup required, reg_fml collision, custom-requires-overrides,
    None-stripping, loader injection, raw-path preservation) lives in
    ``from_mapping`` after this refactor; ``from_yaml`` is a thin file-read
    wrapper that delegates.
    """

    def test_happy_path_returns_capt(self, tmp_path, meas_cd_default, sim_cd_default):
        meas_file = tmp_path / "meas.csv"
        meas_file.write_text("")
        sim_file = tmp_path / "sim.csv"
        sim_file.write_text("")
        sub = {
            "test_setup": "e2848_default",
            "ac_nameplate": 100,
            "meas_path": str(meas_file),
            "sim_path": str(sim_file),
        }
        meas_loader = MagicMock(return_value=meas_cd_default)
        sim_loader = MagicMock(return_value=sim_cd_default)
        capt = CapTest.from_mapping(sub, meas_loader=meas_loader, sim_loader=sim_loader)
        assert capt.ac_nameplate == 100
        meas_loader.assert_called_once_with(str(meas_file))
        sim_loader.assert_called_once_with(str(sim_file))

    def test_requires_test_setup(self):
        with pytest.raises(ValueError, match="test_setup"):
            CapTest.from_mapping({"ac_nameplate": 100})

    def test_rejects_unknown_keys(self):
        with pytest.raises(ValueError, match="ac_namplate"):
            CapTest.from_mapping({"test_setup": "e2848_default", "ac_namplate": 1})

    def test_rejects_non_mapping_sub(self):
        with pytest.raises(TypeError, match="sub"):
            CapTest.from_mapping([("test_setup", "e2848_default")])

    def test_relative_path_without_base_dir_raises(self):
        sub = {
            "test_setup": "e2848_default",
            "meas_path": "./rel/meas.csv",
        }
        with pytest.raises(ValueError, match="base_dir"):
            CapTest.from_mapping(sub)

    def test_relative_path_resolves_against_local_base_dir(
        self, tmp_path, meas_cd_default
    ):
        meas_file = tmp_path / "meas.csv"
        meas_file.write_text("")
        sub = {
            "test_setup": "e2848_default",
            "meas_path": "./meas.csv",
        }
        meas_loader = MagicMock(return_value=meas_cd_default)
        CapTest.from_mapping(sub, base_dir=tmp_path, meas_loader=meas_loader)
        meas_loader.assert_called_once_with(str(tmp_path / "meas.csv"))

    def test_uri_scheme_path_skips_resolution(self, meas_cd_default):
        """``s3://...`` passes through without being joined to base_dir.

        ``Path("s3://bucket/key").is_absolute()`` returns False on posix,
        so a naive Path-based check would mangle the URI. The explicit
        ``"://"`` check in ``_is_uri_or_absolute_path`` handles it.
        """
        sub = {
            "test_setup": "e2848_default",
            "meas_path": "s3://bucket/clients/signal/data/parquet_clean",
        }
        meas_loader = MagicMock(return_value=meas_cd_default)
        CapTest.from_mapping(
            sub,
            base_dir="/irrelevant/local/dir",  # should be ignored
            meas_loader=meas_loader,
        )
        meas_loader.assert_called_once_with(
            "s3://bucket/clients/signal/data/parquet_clean"
        )

    def test_uri_scheme_base_dir_string_concats(self, meas_cd_default):
        """URI-scheme base_dir + relative filename preserves the scheme.

        ``Path("s3://bucket/prefix") / "file"`` would collapse the
        double slash to ``s3:/bucket/prefix/file``; the string-concat
        branch in ``_join_base_and_relative`` avoids this.
        """
        sub = {
            "test_setup": "e2848_default",
            "meas_path": "data/parquet_clean",
        }
        meas_loader = MagicMock(return_value=meas_cd_default)
        CapTest.from_mapping(
            sub,
            base_dir="s3://bucket/clients/signal",
            meas_loader=meas_loader,
        )
        meas_loader.assert_called_once_with(
            "s3://bucket/clients/signal/data/parquet_clean"
        )

    def test_forwards_meas_loader_kwarg(self, tmp_path, meas_cd_default):
        meas_file = tmp_path / "meas.csv"
        meas_file.write_text("")
        sub = {"test_setup": "e2848_default", "meas_path": str(meas_file)}
        meas_loader = MagicMock(return_value=meas_cd_default)
        CapTest.from_mapping(sub, meas_loader=meas_loader)
        meas_loader.assert_called_once_with(str(meas_file))

    def test_forwards_sim_loader_kwarg(self, tmp_path, sim_cd_default):
        sim_file = tmp_path / "sim.csv"
        sim_file.write_text("")
        sub = {"test_setup": "e2848_default", "sim_path": str(sim_file)}
        sim_loader = MagicMock(return_value=sim_cd_default)
        CapTest.from_mapping(sub, sim_loader=sim_loader)
        sim_loader.assert_called_once_with(str(sim_file))

    def test_does_not_mutate_sub(self, tmp_path, meas_cd_default):
        meas_file = tmp_path / "meas.csv"
        meas_file.write_text("")
        sub = {
            "test_setup": "e2848_default",
            "meas_path": "./meas.csv",
        }
        snapshot = dict(sub)
        meas_loader = MagicMock(return_value=meas_cd_default)
        CapTest.from_mapping(sub, base_dir=tmp_path, meas_loader=meas_loader)
        assert sub == snapshot, "from_mapping must not mutate the sub-mapping"

    def test_preserves_raw_meas_path_for_round_trip(self, tmp_path, meas_cd_default):
        """The raw (possibly relative) meas_path is stored on _meas_path so
        a later to_yaml emits what the user originally wrote."""
        meas_file = tmp_path / "meas.csv"
        meas_file.write_text("")
        sub = {
            "test_setup": "e2848_default",
            "meas_path": "./meas.csv",
        }
        meas_loader = MagicMock(return_value=meas_cd_default)
        capt = CapTest.from_mapping(sub, base_dir=tmp_path, meas_loader=meas_loader)
        assert capt._meas_path == "./meas.csv"

    def test_from_yaml_delegates_to_from_mapping(
        self, tmp_path, monkeypatch, meas_cd_default
    ):
        """``from_yaml`` is now a thin wrapper around ``from_mapping``.

        Verifies that after load_config parses the file, ``from_yaml``
        forwards the sub-mapping, key, base_dir, and loader kwargs
        unchanged to ``from_mapping``.
        """
        p = tmp_path / "cfg.yaml"
        p.write_text("captest:\n  test_setup: e2848_default\n  ac_nameplate: 42\n")
        recorded = {}

        real_from_mapping = CapTest.from_mapping

        def spy(sub, *, key, base_dir, meas_loader, sim_loader, run_setup):
            recorded["sub"] = sub
            recorded["key"] = key
            recorded["base_dir"] = base_dir
            recorded["meas_loader"] = meas_loader
            recorded["sim_loader"] = sim_loader
            recorded["run_setup"] = run_setup
            return real_from_mapping.__func__(
                CapTest,
                sub,
                key=key,
                base_dir=base_dir,
                meas_loader=meas_loader,
                sim_loader=sim_loader,
                run_setup=run_setup,
            )

        monkeypatch.setattr(CapTest, "from_mapping", spy)
        CapTest.from_yaml(p)

        assert recorded["key"] == "captest"
        assert recorded["base_dir"] == p.parent
        assert recorded["sub"]["test_setup"] == "e2848_default"
        assert recorded["sub"]["ac_nameplate"] == 42
        assert recorded["meas_loader"] is None
        assert recorded["sim_loader"] is None
        assert recorded["run_setup"] is True


class TestLoadConfigPublicExport:
    """``load_config`` is a public helper on the ``captest`` package root.

    Downstream wrappers parse the captest sub-mapping via this helper,
    apply project-specific defaults, and then hand off to
    ``CapTest.from_params``. Keeping this helper
    publicly importable from the package root (not just the submodule) is
    part of the public API contract.
    """

    def test_importable_from_package_root(self):
        import captest

        assert hasattr(captest, "load_config")
        assert captest.load_config is ct.load_config

    def test_returns_sub_mapping(self, tmp_path):
        p = tmp_path / "cfg.yaml"
        p.write_text(
            "captest:\n  test_setup: bifi_e2848_etotal_rear_shade_sim\n  ac_nameplate: 1234\n"
        )
        import captest

        sub = captest.load_config(p)
        assert sub["test_setup"] == "bifi_e2848_etotal_rear_shade_sim"
        assert sub["ac_nameplate"] == 1234

    def test_missing_key_raises_keyerror_listing_available_keys(self, tmp_path):
        """Missing top-level key surfaces a helpful error for downstream wrappers."""
        p = tmp_path / "cfg.yaml"
        p.write_text("client: barnhart\nsystem: {}\n")
        import captest

        with pytest.raises(KeyError, match="captest"):
            captest.load_config(p)

    def test_absent_optional_keys_are_absent_not_none(self, tmp_path):
        """Post-condition for downstream ``dict.setdefault``: absent keys stay absent.

        Downstream wrappers rely on ``setdefault`` to inject conventional
        values; that breaks if ``load_config`` stamps missing optional keys
        as ``None``.
        """
        p = tmp_path / "cfg.yaml"
        p.write_text("captest:\n  test_setup: e2848_default\n  ac_nameplate: 1000\n")
        import captest

        sub = captest.load_config(p)
        for absent_key in (
            "meas_path",
            "sim_path",
            "meas_load_kwargs",
            "sim_load_kwargs",
            "rep_conditions",
            "overrides",
        ):
            assert absent_key not in sub, (
                f"Expected {absent_key!r} to be absent, got {sub[absent_key]!r}"
            )


class TestSetup:
    """Behavior of CapTest.setup()."""

    def test_setup_requires_meas(self, sim_cd_default):
        capt = CapTest(sim=sim_cd_default)
        with pytest.raises(RuntimeError, match="meas"):
            capt.setup()

    def test_setup_requires_sim(self, meas_cd_default):
        capt = CapTest(meas=meas_cd_default)
        with pytest.raises(RuntimeError, match="sim"):
            capt.setup()

    def test_setup_returns_self(self, ct_default):
        # from_params already invoked setup(); re-run returns self.
        assert ct_default.setup(verbose=False) is ct_default

    def test_setup_propagates_downstream_attrs_to_both_cd(
        self, meas_cd_default, sim_cd_default
    ):
        capt = CapTest.from_params(
            test_setup="bifi_e2848_etotal_rear_shade_sim",
            meas=meas_cd_default,
            sim=sim_cd_default,
            bifaciality=0.22,
            power_temp_coeff=-0.41,
            base_temp=20,
        )
        for attr in CapTest._downstream_attrs:
            assert getattr(capt.meas, attr) == getattr(capt, attr)
            if attr in CapTest._downstream_attrs_meas_only:
                # meas-only attrs must NOT be propagated to sim.
                assert not hasattr(capt.sim, attr)
            else:
                assert getattr(capt.sim, attr) == getattr(capt, attr)

    @pytest.mark.parametrize("preset", _DEFAULT_FIXTURE_PRESETS)
    def test_setup_wires_regression_formula(
        self, preset, meas_cd_default, sim_cd_default
    ):
        capt = CapTest.from_params(
            test_setup=preset,
            meas=meas_cd_default,
            sim=sim_cd_default,
            bifaciality=0.15,
        )
        expected_fml = ct.TEST_SETUPS[preset].reg_fml
        assert capt.meas.regression_formula == expected_fml
        assert capt.sim.regression_formula == expected_fml

    def test_setup_wires_tolerance(self, ct_default):
        assert ct_default.meas.tolerance == "- 4"
        assert ct_default.sim.tolerance == "- 4"

    def test_setup_wires_captest_backref_on_both(self, ct_default):
        """setup() wires _captest back to the CapTest on both CapData."""
        assert ct_default.meas._captest is ct_default
        assert ct_default.sim._captest is ct_default

    def test_setup_assigns_resolved_setup(self, ct_default):
        assert ct_default.resolved_setup == ct.TEST_SETUPS["e2848_default"]

    def test_setup_rerun_resets_data_filtered(self, meas_cd_default, sim_cd_default):
        capt = CapTest.from_params(
            test_setup="e2848_default",
            meas=meas_cd_default,
            sim=sim_cd_default,
        )
        # Simulate a filter step: shrink data_filtered via a real filter.
        idx = capt.meas.data.index
        capt.meas.filter_time(start=idx[0], end=idx[99])
        assert capt.meas.data_filtered.shape[0] == 100
        capt.setup(verbose=False)
        # process_regression_columns clears filters, so data_filtered == data.
        assert capt.meas.data_filtered.shape[0] == capt.meas.data.shape[0]

    def test_setup_verbose_prints_aggregations(
        self, meas_cd_default, sim_cd_default, capsys
    ):
        CapTest.from_params(
            test_setup="e2848_default",
            meas=meas_cd_default,
            sim=sim_cd_default,
        )  # from_params uses verbose default (True).
        captured = capsys.readouterr()
        assert "Aggregating the below" in captured.out

    def test_setup_verbose_false_silent(self, meas_cd_default, sim_cd_default, capsys):
        capt = CapTest(
            test_setup="e2848_default",
            meas=meas_cd_default,
            sim=sim_cd_default,
        )
        capt.setup(verbose=False)
        captured = capsys.readouterr()
        assert "Aggregating the below" not in captured.out

    def test_setup_applies_rep_conditions_override(
        self, meas_cd_default, sim_cd_default
    ):
        capt = CapTest.from_params(
            test_setup="e2848_default",
            meas=meas_cd_default,
            sim=sim_cd_default,
            rep_conditions={"percent_filter": 10},
        )
        resolved_rc = capt.resolved_setup.rep_conditions
        assert resolved_rc.percent_filter == 10
        # Non-overridden preset keys are preserved.
        assert resolved_rc.irr_bal is False
        assert set(resolved_rc.func) == {"poa", "t_amb", "w_vel"}

    def test_setup_side_meas_leaves_sim_untouched(self, ct_default):
        sim_data_before = ct_default.sim.data.copy()
        ct_default.sim.filter_irr(400, 1400)
        ct_default.setup(side="meas", verbose=False)
        # sim chain untouched (meas-side setup must not clear sim's filters)
        assert len(ct_default.sim.filters) == 1
        pd.testing.assert_frame_equal(ct_default.sim.data, sim_data_before)

    def test_setup_side_sim_reprocesses_sim_only(self, ct_default):
        ct_default.meas.filter_irr(400, 1400)
        ct_default.setup(side="sim", verbose=False)
        assert len(ct_default.meas.filters) == 1  # meas chain untouched

    def test_setup_side_requires_target(self):
        ct_ = CapTest(test_setup="e2848_default")
        with pytest.raises(RuntimeError):
            ct_.setup(side="meas")

    def test_setup_invalid_side_raises(self, ct_default):
        with pytest.raises(ValueError):
            ct_default.setup(side="bogus")


class TestReload:
    """Behavior of CapTest.reload(side)."""

    def test_reload_requires_stored_path(self, ct_default):
        with pytest.raises(ValueError, match="no stored data path"):
            ct_default.reload("meas")

    def test_reload_keeps_checks_on_a_regression_test(self, ct_default):
        ct_default._meas_path = "sentinel.csv"
        ct_default.meas.check_duration(400, 2)
        config = ct_default.meas.checks_to_config()
        ct_default.meas_loader = lambda path, **kwargs: build_meas_default()
        ct_default.reload("meas", verbose=False)
        assert ct_default.meas.checks_to_config() == config
        assert ct_default.meas_checks_pending == []

    def test_reload_invalid_side_raises(self, ct_default):
        with pytest.raises(ValueError):
            ct_default.reload("both")

    def test_reload_sim_reloads_and_reruns_setup(self, ct_default):
        ct_default._sim_path = "sentinel.csv"
        fresh = ct_default.sim
        calls = {}

        def fake_loader(path, **kwargs):
            calls["path"] = path
            calls["kwargs"] = kwargs
            return fresh

        ct_default.sim_loader = fake_loader
        ct_default.sim_load_kwargs = {"encoding": "latin1"}
        out = ct_default.reload("sim", verbose=False)
        assert out is ct_default
        # A relative stored path is anchored to the directory it was read in.
        assert calls == {
            "path": os.path.abspath("sentinel.csv"),
            "kwargs": {"encoding": "latin1"},
        }
        assert ct_default._sim_path == "sentinel.csv"
        assert ct_default.sim._captest is ct_default

    def test_reload_path_kwarg_replaces_stored_path(self, ct_default):
        """path= works with no prior stored path and persists for later use."""
        fresh = ct_default.sim
        calls = {}

        def fake_loader(path, **kwargs):
            calls["path"] = path
            return fresh

        ct_default.sim_loader = fake_loader
        ct_default.reload("sim", path="/data/new_run.CSV", verbose=False)
        assert calls["path"] == "/data/new_run.CSV"
        assert ct_default._sim_path == "/data/new_run.CSV"
        # persists: a later plain reload uses the new path
        ct_default.reload("sim", verbose=False)
        assert calls["path"] == "/data/new_run.CSV"
        # and serialization records it
        assert ct_default.to_mapping()["sim_path"] == "/data/new_run.CSV"

    def test_reload_stashes_applied_chain_into_pending(self, ct_default):
        """The outgoing side's applied filters survive as the pending config."""
        ct_default.sim.filter_irr(400, 1400)
        cfg = ct_default.sim.filters_to_config()
        fresh = ct_default.sim
        ct_default.sim_loader = lambda path, **kwargs: fresh
        ct_default.reload("sim", path="new.CSV", verbose=False)
        assert ct_default.sim_filters_pending == cfg

    def test_reload_keeps_pending_when_chain_empty(self, ct_default):
        pending = [{"type": "Irradiance", "low": 400, "high": 1400}]
        ct_default.sim_filters_pending = pending
        fresh = ct_default.sim
        ct_default.sim_loader = lambda path, **kwargs: fresh
        ct_default.reload("sim", path="new.CSV", verbose=False)
        assert ct_default.sim_filters_pending is pending

    def test_reload_then_run_test_replays_filters_on_fresh_data(self, ct_default):
        """The advertised workflow: reload a new file, re-run the same filters."""
        fresh = ct_default.sim.copy()  # unfiltered replacement dataset
        ct_default.sim.filter_irr(400, 1400)
        cfg = ct_default.sim.filters_to_config()
        ct_default.sim_loader = lambda path, **kwargs: fresh
        ct_default.reload("sim", path="new.CSV", verbose=False)
        assert ct_default.sim is fresh
        assert ct_default.sim.filters == []
        ct_default.run_test(side="sim")
        assert ct_default.sim.filters_to_config() == cfg
        assert len(ct_default.sim.data_filtered) < len(ct_default.sim.data)
        assert ct_default.sim_filters_pending == []  # consumed by the run


class TestRepIrrCrossInstance:
    """filter_irr(ref_val='rep_irr') resolving against the ct.rc in a CapTest."""

    def test_sim_rep_irr_resolves_from_ct_rc(self, ct_default):
        """sim.rep_irr reads the test-level ct.rc (set here via _set_rc)."""
        rc = pd.DataFrame({"poa": [777.0], "t_amb": [25.0], "w_vel": [2.0]})
        ct_default._set_rc(rc, "meas")
        assert ct_default.sim.rep_irr == pytest.approx(777.0)
        assert ct_default.meas.rep_irr == pytest.approx(777.0)

    def test_rep_irr_in_test_without_rc_raises(self, ct_default):
        """In a test, rep_irr with ct.rc unset raises directing to rep_cond."""
        assert ct_default.rc is None
        with pytest.raises(ValueError, match="test reporting conditions"):
            ct_default.sim.rep_irr

    def test_sim_filter_irr_rep_irr_uses_ct_rc(self, ct_default):
        """filter_irr(ref_val='rep_irr') on sim filters around ct.rc's poa."""
        rc = pd.DataFrame({"poa": [500.0], "t_amb": [25.0], "w_vel": [2.0]})
        ct_default._set_rc(rc, "meas")
        ct_default.sim.filter_irr(0.8, 1.2, ref_val="rep_irr")
        step = ct_default.sim.filters[-1]
        assert step.ref_val_resolved == pytest.approx(500.0)
        assert step.low_effective == pytest.approx(0.8 * 500.0)

    def test_meas_rep_cond_then_sim_rep_irr_roundtrips(self, ct_default, tmp_path):
        """End-to-end: meas.rep_cond seeds ct.rc, sim filters around it, and the
        pipeline round-trips through to_yaml."""
        import yaml

        ct_default.meas.filter_irr(200, 800)
        ct_default.meas.rep_cond()
        ct_default.sim.filter_irr(0.8, 1.2, ref_val="rep_irr")
        path = tmp_path / "ct.yaml"
        ct_default.to_yaml(path, merge_into_existing=False)
        doc = yaml.safe_load(path.read_text())
        sim_irr = [
            d for d in doc["captest"]["sim_filters"] if d["type"] == "Irradiance"
        ]
        assert sim_irr[-1]["ref_val"] == "rep_irr"


class TestDownstreamPropagation:
    """Calc-params scalars on CapTest flow through to calcparams functions."""

    def test_bifaciality_flows_into_e_total(self, meas_cd_default, sim_cd_default):
        capt = CapTest.from_params(
            test_setup="bifi_e2848_etotal_rear_shade_sim",
            meas=meas_cd_default,
            sim=sim_cd_default,
            bifaciality=0.5,
        )
        # Sanity: e_total = poa + rpoa * bifaciality (bifacial_frac=1,
        # rear_shade=0 by default). Extract the first non-zero row.
        meas_df = capt.meas.data
        mask = meas_df["irr_poa_mean_agg"] > 0
        first = meas_df.loc[mask].iloc[0]
        expected = first["irr_poa_mean_agg"] + first["irr_rpoa_mean_agg"] * 0.5
        assert first["e_total"] == pytest.approx(expected)

    def test_rear_shade_flows_into_e_total(self, meas_cd_default, sim_cd_default):
        capt = CapTest.from_params(
            test_setup="bifi_e2848_etotal_rear_shade_sim",
            meas=meas_cd_default,
            sim=sim_cd_default,
            bifaciality=0.5,
            rear_shade=0.12,
            params={},  # lift the preset's rear_shade=0 constraint
        )
        # Sanity: e_total = poa + rpoa * bifaciality * (1 - rear_shade)
        meas_df = capt.meas.data
        mask = meas_df["irr_poa_mean_agg"] > 0
        first = meas_df.loc[mask].iloc[0]
        expected = first["irr_poa_mean_agg"] + first["irr_rpoa_mean_agg"] * 0.5 * (
            1 - 0.12
        )
        assert first["e_total"] == pytest.approx(expected)

    def test_rear_shade_not_propagated_to_sim(self, meas_cd_default, sim_cd_default):
        """rear_shade is meas-only: set on meas, absent on sim, no sim discount."""
        capt = CapTest.from_params(
            test_setup="bifi_e2848_etotal_rear_shade_sim",
            meas=meas_cd_default,
            sim=sim_cd_default,
            bifaciality=0.5,
            rear_shade=0.12,
            params={},  # lift the preset's rear_shade=0 constraint
        )
        assert capt.meas.rear_shade == 0.12
        assert not hasattr(capt.sim, "rear_shade")
        # Sim e_total uses the e_total default rear_shade=0 (no shade discount).
        # sim rpoa = rpoa_pvsyst(GlobBak, BackShd) = GlobBak (BackShd is 0).
        sim_df = capt.sim.data
        first = sim_df.loc[sim_df["GlobInc"] > 0].iloc[0]
        expected_sim = first["GlobInc"] + first["GlobBak"] * 0.5
        assert first["e_total"] == pytest.approx(expected_sim)

    def test_meas_shade_setup_applies_shade_to_meas_only(
        self, meas_cd_default, sim_cd_default
    ):
        """bifi_e2848_etotal_rear_shade_meas discounts the measured rear by
        rear_shade while mapping sim rpoa directly to GlobBak (no discount).
        """
        capt = CapTest.from_params(
            test_setup="bifi_e2848_etotal_rear_shade_meas",
            meas=meas_cd_default,
            sim=sim_cd_default,
            bifaciality=0.5,
            rear_shade=0.12,
        )
        # Meas: e_total = poa + rpoa * bifaciality * (1 - rear_shade).
        meas_df = capt.meas.data
        m = meas_df.loc[meas_df["irr_poa_mean_agg"] > 0].iloc[0]
        assert m["e_total"] == pytest.approx(
            m["irr_poa_mean_agg"] + m["irr_rpoa_mean_agg"] * 0.5 * (1 - 0.12)
        )
        # Sim: rpoa maps directly to GlobBak with no rear_shade discount.
        assert not hasattr(capt.sim, "rear_shade")
        sim_df = capt.sim.data
        s = sim_df.loc[sim_df["GlobInc"] > 0].iloc[0]
        assert s["e_total"] == pytest.approx(s["GlobInc"] + s["GlobBak"] * 0.5)

    def test_spec_correction_applied_to_front_inside_e_total(
        self, ct_spec_corrected_etotal_sim
    ):
        """Meas e_total front term is poa_spec_corrected (not raw irr_poa),
        and rear is discounted by bifaciality (rear_shade=0 by default)."""
        capt = ct_spec_corrected_etotal_sim
        meas_df = capt.meas.data
        assert "poa_spec_corrected" in meas_df.columns
        # Pick a daytime row with a valid spectral factor; the First Solar model
        # returns NaN near sunrise/sunset (outside its valid airmass/pw range).
        mask = meas_df["poa_spec_corrected"].notna() & (
            meas_df["poa_spec_corrected"] > 0
        )
        first = meas_df.loc[mask].iloc[0]
        expected = first["poa_spec_corrected"] + first["irr_rpoa_mean_agg"] * 0.15
        assert first["e_total"] == pytest.approx(expected)
        # The corrected front differs from the raw front (spectral factor != 1).
        assert first["poa_spec_corrected"] != pytest.approx(first["irr_poa_mean_agg"])

    def test_rear_shade_meas_only_for_spec_corrected_etotal(
        self, meas_cd_spec_corrected, sim_cd_spec_corrected
    ):
        """rear_shade discounts the measured rear but is absent on sim."""
        with pytest.warns(UserWarning, match="Propagating meas.site"):
            capt = CapTest.from_params(
                test_setup="bifi_e2848_etotal_rear_shade_meas_spec_corrected",
                meas=meas_cd_spec_corrected,
                sim=sim_cd_spec_corrected,
                bifaciality=0.5,
                rear_shade=0.12,
            )
        assert capt.meas.rear_shade == 0.12
        assert not hasattr(capt.sim, "rear_shade")
        meas_df = capt.meas.data
        mask = meas_df["poa_spec_corrected"].notna() & (
            meas_df["poa_spec_corrected"] > 0
        )
        m = meas_df.loc[mask].iloc[0]
        expected = m["poa_spec_corrected"] + m["irr_rpoa_mean_agg"] * 0.5 * (1 - 0.12)
        assert m["e_total"] == pytest.approx(expected)

    def test_power_tc_etotal_meas_composition_and_temp_corrected_power(
        self, meas_cd_bom_temp, sim_cd_default
    ):
        """power_tc_etotal _meas: e_total = poa + rpoa*bifaciality*(1-rear_shade),
        temp-corrected power materializes, and rear_shade is meas-only."""
        capt = CapTest.from_params(
            test_setup="bifi_power_tc_etotal_rear_shade_meas",
            meas=meas_cd_bom_temp,
            sim=sim_cd_default,
            bifaciality=0.5,
            rear_shade=0.12,
            power_temp_coeff=-0.32,
            base_temp=25,
        )
        assert capt.meas.rear_shade == 0.12
        assert not hasattr(capt.sim, "rear_shade")
        meas_df = capt.meas.data
        assert "power_temp_correct" in meas_df.columns
        first = meas_df.loc[meas_df["irr_poa_mean_agg"] > 0].iloc[0]
        expected = first["irr_poa_mean_agg"] + first["irr_rpoa_mean_agg"] * 0.5 * (
            1 - 0.12
        )
        assert first["e_total"] == pytest.approx(expected)

    def test_bifacial_frac_flows_into_e_total(self, meas_cd_default, sim_cd_default):
        capt = CapTest.from_params(
            test_setup="bifi_e2848_etotal_rear_shade_sim",
            meas=meas_cd_default,
            sim=sim_cd_default,
            bifaciality=0.5,
            bifacial_frac=0.8,
        )
        # e_total = poa + rpoa * bifaciality * bifacial_frac (rear_shade=0).
        meas_df = capt.meas.data
        first = meas_df.loc[meas_df["irr_poa_mean_agg"] > 0].iloc[0]
        expected = first["irr_poa_mean_agg"] + first["irr_rpoa_mean_agg"] * 0.5 * 0.8
        assert first["e_total"] == pytest.approx(expected)
        # bifacial_frac propagates to both sides; sim e_total reflects it too.
        # sim rpoa = rpoa_pvsyst(GlobBak, BackShd) = GlobBak (BackShd is 0).
        assert capt.sim.bifacial_frac == 0.8
        sim_df = capt.sim.data
        sim_first = sim_df.loc[sim_df["GlobInc"] > 0].iloc[0]
        expected_sim = sim_first["GlobInc"] + sim_first["GlobBak"] * 0.5 * 0.8
        assert sim_first["e_total"] == pytest.approx(expected_sim)

    def test_module_type_and_racking_flow_into_temp_model(
        self, meas_cd_default, sim_cd_default
    ):
        """module_type/racking propagate into the Sandia temp model so a
        non-default racking changes the calculated cell_temp column."""
        ct_open = CapTest.from_params(
            test_setup="bifi_power_tc_calc_tbom",
            meas=meas_cd_default,
            sim=sim_cd_default,
            bifaciality=0.15,
        )
        cell_temp_open = ct_open.meas.data["cell_temp"].copy()
        ct_ins = CapTest.from_params(
            test_setup="bifi_power_tc_calc_tbom",
            meas=meas_cd_default,
            sim=sim_cd_default,
            bifaciality=0.15,
            racking="insulated_back",
        )
        assert ct_ins.meas.racking == "insulated_back"
        assert ct_ins.sim.racking == "insulated_back"
        # open_rack del_tcnd=3 vs insulated_back del_tcnd=0 -> cell_temp differs.
        assert not np.allclose(
            cell_temp_open.to_numpy(), ct_ins.meas.data["cell_temp"].to_numpy()
        )

    def test_airmass_model_flows_into_absolute_airmass(
        self, meas_cd_spec_corrected, sim_cd_spec_corrected
    ):
        """A non-default airmass_model changes the absolute_airmass column."""
        with pytest.warns(UserWarning, match="Propagating meas.site"):
            ct_default_model = CapTest.from_params(
                test_setup="e2848_spec_corrected_poa",
                meas=meas_cd_spec_corrected,
                sim=sim_cd_spec_corrected,
            )
            am_default = ct_default_model.meas.data["absolute_airmass"].copy()
            ct_alt = CapTest.from_params(
                test_setup="e2848_spec_corrected_poa",
                meas=meas_cd_spec_corrected,
                sim=sim_cd_spec_corrected,
                airmass_model="simple",
            )
        assert ct_alt.meas.airmass_model == "simple"
        assert ct_alt.sim.airmass_model == "simple"
        assert not np.allclose(
            am_default.to_numpy(),
            ct_alt.meas.data["absolute_airmass"].to_numpy(),
            equal_nan=True,
        )

    def test_altitude_override_flows_into_apparent_zenith(
        self, meas_cd_spec_corrected, sim_cd_spec_corrected
    ):
        """A non-zero altitude_override changes the apparent_zenith column."""
        with pytest.warns(UserWarning, match="Propagating meas.site"):
            ct_sea = CapTest.from_params(
                test_setup="e2848_spec_corrected_poa",
                meas=meas_cd_spec_corrected,
                sim=sim_cd_spec_corrected,
            )
            zen_sea = ct_sea.meas.data["apparent_zenith"].copy()
            ct_alt = CapTest.from_params(
                test_setup="e2848_spec_corrected_poa",
                meas=meas_cd_spec_corrected,
                sim=sim_cd_spec_corrected,
                altitude_override=5000,
            )
        assert ct_alt.meas.altitude_override == 5000
        assert not np.allclose(
            zen_sea.to_numpy(),
            ct_alt.meas.data["apparent_zenith"].to_numpy(),
            equal_nan=True,
        )

    def test_power_temp_coeff_flows_into_power_temp_correct(
        self, meas_cd_default, sim_cd_default
    ):
        capt = CapTest.from_params(
            test_setup="bifi_power_tc_calc_tbom",
            meas=meas_cd_default,
            sim=sim_cd_default,
            bifaciality=0.15,
            power_temp_coeff=-0.5,
            base_temp=25,
        )
        # The power_temp_correct column lives on sim.data; its formula is
        # power / (1 + (coeff/100) * (cell_temp - base_temp)).
        sim_df = capt.sim.data
        first = sim_df.iloc[10]  # avoid the nighttime zeros at the top
        if first["E_Grid"] == 0:
            # grab a daytime row
            first = sim_df.loc[sim_df["E_Grid"] > 0].iloc[0]
        expected = first["E_Grid"] / (1 + (-0.5 / 100) * (first["TArray"] - 25))
        assert first["power_temp_correct"] == pytest.approx(expected)

    def test_base_temp_flows_into_power_temp_correct(
        self, meas_cd_default, sim_cd_default
    ):
        capt = CapTest.from_params(
            test_setup="bifi_power_tc_calc_tbom",
            meas=meas_cd_default,
            sim=sim_cd_default,
            bifaciality=0.15,
            base_temp=35,
        )
        sim_df = capt.sim.data
        first = sim_df.loc[sim_df["E_Grid"] > 0].iloc[0]
        expected = first["E_Grid"] / (1 + (-0.32 / 100) * (first["TArray"] - 35))
        assert first["power_temp_correct"] == pytest.approx(expected)

    def test_power_temp_coeff_flows_into_power_temp_correct_meas_tbom(
        self, meas_cd_bom_temp, sim_cd_default
    ):
        """For meas_tbom preset, power_temp_coeff flows through to the sim side."""
        capt = CapTest.from_params(
            test_setup="bifi_power_tc_meas_tbom",
            meas=meas_cd_bom_temp,
            sim=sim_cd_default,
            bifaciality=0.15,
            power_temp_coeff=-0.5,
            base_temp=25,
        )
        sim_df = capt.sim.data
        first = sim_df.loc[sim_df["E_Grid"] > 0].iloc[0]
        expected = first["E_Grid"] / (1 + (-0.5 / 100) * (first["TArray"] - 25))
        assert first["power_temp_correct"] == pytest.approx(expected)


class TestCapTestSpectralCorrection:
    """End-to-end behavior of the e2848_spec_corrected_poa preset."""

    def test_meas_poa_spec_corrected_column_exists(
        self, meas_cd_spec_corrected, sim_cd_spec_corrected
    ):
        with pytest.warns(UserWarning, match="Propagating meas.site"):
            capt = CapTest.from_params(
                test_setup="e2848_spec_corrected_poa",
                meas=meas_cd_spec_corrected,
                sim=sim_cd_spec_corrected,
                ac_nameplate=6_000_000,
                test_tolerance="- 4",
            )
        assert "poa_spec_corrected" in capt.meas.data.columns
        # Daytime values should be finite and non-zero.
        daytime = capt.meas.data["poa_spec_corrected"].dropna()
        assert len(daytime) > 0
        assert (daytime[daytime > 0] > 0).all()

    def test_sim_poa_spec_corrected_column_exists(
        self, meas_cd_spec_corrected, sim_cd_spec_corrected
    ):
        with pytest.warns(UserWarning, match="Propagating meas.site"):
            capt = CapTest.from_params(
                test_setup="e2848_spec_corrected_poa",
                meas=meas_cd_spec_corrected,
                sim=sim_cd_spec_corrected,
                ac_nameplate=6_000_000,
            )
        assert "poa_spec_corrected" in capt.sim.data.columns

    def test_sim_site_auto_propagated_with_fixed_offset_tz(
        self, meas_cd_spec_corrected, sim_cd_spec_corrected
    ):
        assert getattr(sim_cd_spec_corrected, "site", None) is None
        with pytest.warns(UserWarning, match="Propagating meas.site"):
            capt = CapTest.from_params(
                test_setup="e2848_spec_corrected_poa",
                meas=meas_cd_spec_corrected,
                sim=sim_cd_spec_corrected,
            )
        assert capt.sim.site is not None
        tz = capt.sim.site["loc"]["tz"]
        assert tz.startswith("Etc/GMT")
        # America/Chicago standard offset is UTC-6 -> Etc/GMT+6.
        assert tz == "Etc/GMT+6"
        # Caller's meas.site tz is not mutated.
        assert meas_cd_spec_corrected.site["loc"]["tz"] == "America/Chicago"

    def test_user_set_sim_site_is_not_overwritten(
        self, meas_cd_spec_corrected, sim_cd_spec_corrected
    ):
        user_site = {
            "loc": {
                "latitude": 33.0,
                "longitude": -99.5,
                "altitude": 0,
                "tz": "Etc/GMT+5",
            },
            "sys": {"surface_tilt": 0, "surface_azimuth": 180, "albedo": 0.2},
        }
        sim_cd_spec_corrected.site = user_site
        capt = CapTest.from_params(
            test_setup="e2848_spec_corrected_poa",
            meas=meas_cd_spec_corrected,
            sim=sim_cd_spec_corrected,
        )
        assert capt.sim.site is user_site

    def test_spectral_module_type_propagates_to_both_cd(
        self, meas_cd_spec_corrected, sim_cd_spec_corrected
    ):
        with pytest.warns(UserWarning, match="Propagating meas.site"):
            capt = CapTest.from_params(
                test_setup="e2848_spec_corrected_poa",
                meas=meas_cd_spec_corrected,
                sim=sim_cd_spec_corrected,
                spectral_module_type="monosi",
            )
        assert capt.meas.spectral_module_type == "monosi"
        assert capt.sim.spectral_module_type == "monosi"


class TestSpecCorrectedEtotalColumns:
    """Both poa_spec_corrected and e_total materialize on meas and sim."""

    def test_sim_variant_materializes_both_columns(self, ct_spec_corrected_etotal_sim):
        capt = ct_spec_corrected_etotal_sim
        for cd in (capt.meas, capt.sim):
            assert "poa_spec_corrected" in cd.data.columns
            assert "e_total" in cd.data.columns

    def test_meas_variant_materializes_both_columns(
        self, ct_spec_corrected_etotal_meas
    ):
        capt = ct_spec_corrected_etotal_meas
        for cd in (capt.meas, capt.sim):
            assert "poa_spec_corrected" in cd.data.columns
            assert "e_total" in cd.data.columns


class TestPowerTcEtotalColumns:
    """power_temp_correct and e_total materialize on meas and sim."""

    def test_sim_variant_materializes_both_columns(self, ct_power_tc_etotal_sim):
        capt = ct_power_tc_etotal_sim
        for cd in (capt.meas, capt.sim):
            assert "power_temp_correct" in cd.data.columns
            assert "e_total" in cd.data.columns

    def test_meas_variant_materializes_both_columns(self, ct_power_tc_etotal_meas):
        capt = ct_power_tc_etotal_meas
        for cd in (capt.meas, capt.sim):
            assert "power_temp_correct" in cd.data.columns
            assert "e_total" in cd.data.columns


class TestLoaderInjection:
    """Loader callable defaults, overrides, and kwarg splatting."""

    def test_default_meas_loader_is_load_data(self):
        from captest.io import load_data

        assert ct._default_meas_loader() is load_data

    def test_default_sim_loader_is_load_pvsyst(self):
        from captest.io import load_pvsyst

        assert ct._default_sim_loader() is load_pvsyst

    def test_custom_meas_loader_called_with_path_and_kwargs(self, meas_cd_default):
        loader = MagicMock(return_value=meas_cd_default)
        CapTest.from_params(
            test_setup="e2848_default",
            meas_path="/fake/path",
            meas_loader=loader,
            meas_load_kwargs={"period": "2024-01", "groups": ["a", "b"]},
        )
        loader.assert_called_once_with(
            "/fake/path", period="2024-01", groups=["a", "b"]
        )

    def test_custom_sim_loader_called_with_path_and_kwargs(self, sim_cd_default):
        loader = MagicMock(return_value=sim_cd_default)
        CapTest.from_params(
            test_setup="e2848_default",
            sim_path="/fake/sim/path",
            sim_loader=loader,
            sim_load_kwargs={"egrid_unit_adj_factor": 1000},
        )
        loader.assert_called_once_with("/fake/sim/path", egrid_unit_adj_factor=1000)


class TestRepCondConvenience:
    """CapTest.rep_cond and CapTest.scatter_plots convenience methods."""

    def test_rep_cond_requires_setup(self):
        capt = CapTest()
        with pytest.raises(RuntimeError, match="setup"):
            capt.rep_cond()

    def test_rep_cond_calls_cd_rep_cond_with_resolved_defaults(self, ct_default):
        # Patch cd.rep_cond to capture the kwargs passed through.
        received = {}

        def fake_rep_cond(**kwargs):
            received.update(kwargs)

        ct_default.meas.rep_cond = fake_rep_cond
        ct_default.rep_cond()
        preset_rc = ct.TEST_SETUPS["e2848_default"].rep_conditions
        assert received["percent_filter"] == preset_rc.percent_filter
        assert received["irr_bal"] == preset_rc.irr_bal
        assert set(received["func"].keys()) == set(preset_rc.func)
        # The document's "perc_60" string reaches CapData as perc_wrap(60).
        assert received["func"]["poa"].__name__ == "perc_wrap(60)"

    def test_rep_cond_partial_merge_overrides(self, ct_default):
        received = {}

        def fake_rep_cond(**kwargs):
            received.update(kwargs)

        ct_default.meas.rep_cond = fake_rep_cond
        ct_default.rep_cond(percent_filter=10)
        assert received["percent_filter"] == 10
        # Preset keys preserved.
        assert received["irr_bal"] is False
        assert set(received["func"].keys()) == {"poa", "t_amb", "w_vel"}

    def test_rep_cond_func_partial_merge(self, ct_default):
        received = {}

        def fake_rep_cond(**kwargs):
            received.update(kwargs)

        new_poa_fn = ct.perc_wrap(55)
        ct_default.meas.rep_cond = fake_rep_cond
        ct_default.rep_cond(func={"poa": new_poa_fn})
        assert received["func"]["poa"] is new_poa_fn
        # Preserved from preset.
        assert received["func"]["t_amb"] == "mean"
        assert received["func"]["w_vel"] == "mean"

    def test_rep_cond_which_sim(self, ct_default):
        received = {}

        def fake_sim_rep_cond(**kwargs):
            received["target"] = "sim"
            received.update(kwargs)

        def fake_meas_rep_cond(**kwargs):
            received["target"] = "meas"
            received.update(kwargs)

        ct_default.meas.rep_cond = fake_meas_rep_cond
        ct_default.sim.rep_cond = fake_sim_rep_cond
        ct_default.rep_cond(which="sim")
        assert received["target"] == "sim"

    def test_rep_cond_which_invalid(self, ct_default):
        with pytest.raises(ValueError, match="must be 'meas' or 'sim'"):
            ct_default.rep_cond(which="bogus")

    def test_rep_conditions_override_from_init_partial_merges(
        self, meas_cd_default, sim_cd_default
    ):
        capt = CapTest.from_params(
            test_setup="e2848_default",
            meas=meas_cd_default,
            sim=sim_cd_default,
            rep_conditions={"percent_filter": 10},
        )
        resolved_rc = capt.resolved_setup.rep_conditions
        assert resolved_rc.percent_filter == 10
        assert resolved_rc.irr_bal is False
        assert resolved_rc.func == {"poa": "perc_60", "t_amb": "mean", "w_vel": "mean"}

    @pytest.mark.parametrize("preset", _DEFAULT_FIXTURE_PRESETS)
    def test_each_preset_rep_conditions_round_trips_through_rep_cond(
        self, preset, meas_cd_default, sim_cd_default
    ):
        capt = CapTest.from_params(
            test_setup=preset,
            meas=meas_cd_default,
            sim=sim_cd_default,
            bifaciality=0.15,
        )
        # Should not raise.
        capt.rep_cond()
        assert isinstance(capt.meas.rc, pd.DataFrame)

    def test_scatter_plots_requires_setup(self):
        capt = CapTest()
        with pytest.raises(RuntimeError, match="setup"):
            capt.scatter_plots()

    def test_scatter_plots_dispatches_to_resolved_callable(self, ct_default):
        import holoviews as hv

        layout = ct_default.scatter_plots()
        assert isinstance(layout, hv.Layout)

    def test_scatter_plots_which_sim(self, ct_default):
        import holoviews as hv

        layout = ct_default.scatter_plots(which="sim")
        assert isinstance(layout, hv.Layout)


class TestResolvedSetupProperty:
    def test_param_is_none_before_setup(self):
        assert CapTest().resolved_setup is None

    def test_param_holds_the_resolved_test_setup(self, ct_default):
        from captest.setup import TestSetup

        assert isinstance(ct_default.resolved_setup, TestSetup)
        assert ct_default.resolved_setup.name == "e2848_default"


# --- Cross-CapData methods ported from capdata module-level functions ----


class TestPortedMethods:
    """Tests for CapTest methods ported from the former module-level
    ``capdata.captest_results``, ``determine_pass_or_fail``, ``get_summary``,
    ``overlay_scatters``, and ``plotting.residual_plot``.
    """

    def _build_capdata_with_fit(self):
        """Return a (meas, sim) pair with fitted regression results and rc."""
        import statsmodels.formula.api as smf

        np.random.seed(9876789)
        nsample = 100
        e = np.random.normal(size=nsample)
        a = np.linspace(0, 10, nsample)
        b = a / 2.0
        c = a + 3.0

        das_y = a + (a**2) + (a * b) + (a * c) + e
        sim_y = a + (a**2 * 0.9) + (a * b * 1.1) + (a * c * 0.8) + e
        das_df = pd.DataFrame({"power": das_y, "poa": a, "t_amb": b, "w_vel": c})
        sim_df = pd.DataFrame({"power": sim_y, "poa": a, "t_amb": b, "w_vel": c})

        from captest.capdata import CapData

        meas = CapData("meas")
        sim = CapData("sim")
        meas.data = das_df
        sim.data = sim_df
        meas.rc = pd.DataFrame({"poa": [6], "t_amb": [5], "w_vel": [3]})
        sim.rc = pd.DataFrame({"poa": [6], "t_amb": [5], "w_vel": [3]})

        fml = "power ~ poa + I(poa * poa) + I(poa * t_amb) + I(poa * w_vel) - 1"
        meas.regression_results = smf.ols(formula=fml, data=das_df).fit()
        sim.regression_results = smf.ols(formula=fml, data=sim_df).fit()
        return meas, sim

    def _build_ct(self):
        meas, sim = self._build_capdata_with_fit()
        capt = CapTest(test_tolerance="+/- 5", ac_nameplate=100)
        capt.meas = meas
        capt.sim = sim
        return capt

    def test_determine_pass_or_fail_uses_ct_attrs(self):
        capt = CapTest(test_tolerance="+/- 4", ac_nameplate=100)
        passed, bounds = capt.determine_pass_or_fail(0.96)
        assert passed is True or passed == np.True_
        assert bounds == "96.0, 104.0"

    def test_determine_pass_or_fail_minus_sign(self):
        capt = CapTest(test_tolerance="- 4", ac_nameplate=100)
        passed, bounds = capt.determine_pass_or_fail(0.95)
        # 0.95 is below 1 - 0.04 = 0.96, so this is a fail.
        assert passed is False or passed == np.False_
        assert bounds == "96.0, None"

    def test_determine_pass_or_fail_warns_on_bad_sign(self):
        capt = CapTest(test_tolerance="+ 4", ac_nameplate=100)
        with pytest.warns(UserWarning, match=r"Sign must be"):
            result = capt.determine_pass_or_fail(1.04)
        assert result is None

    def test_captest_results_requires_meas_and_sim(self):
        capt = CapTest(test_tolerance="+/- 5", ac_nameplate=100)
        with pytest.raises(RuntimeError, match="meas"):
            capt.captest_results(print_res=False)

    def test_captest_results_predicts_at_ct_rc(self):
        capt = self._build_ct()
        rc = pd.DataFrame({"poa": [6], "t_amb": [5], "w_vel": [3]})
        capt._set_rc(rc, "meas")
        expected_actual = capt.meas.regression_results.predict(rc)[0]
        expected_expected = capt.sim.regression_results.predict(rc)[0]
        expected_ratio = expected_actual / expected_expected

        res = capt.captest_results(print_res=False)

        assert res.cap_ratio == pytest.approx(expected_ratio, rel=1e-10)

    def test_captest_results_uses_ct_rc_values_regardless_of_source(self):
        capt = self._build_ct()
        # Distinct RC values; both meas and sim predict at the SAME ct.rc.
        rc = pd.DataFrame({"poa": [8], "t_amb": [4], "w_vel": [2]})
        capt._set_rc(rc, "sim")
        expected_ratio = (
            capt.meas.regression_results.predict(rc)[0]
            / capt.sim.regression_results.predict(rc)[0]
        )

        res = capt.captest_results(print_res=False)

        assert res.cap_ratio == pytest.approx(expected_ratio, rel=1e-10)

    def test_captest_results_returns_results_object(self):
        capt = self._build_ct()
        rc = pd.DataFrame({"poa": [6], "t_amb": [5], "w_vel": [3]})
        capt._set_rc(rc, "meas")
        res = capt.captest_results(print_res=False)
        assert isinstance(res, CapTestResults)
        meas_pred = capt.meas.regression_results.predict(rc)[0]
        sim_pred = capt.sim.regression_results.predict(rc)[0]
        assert res.cap_ratio == pytest.approx(meas_pred / sim_pred, rel=1e-10)
        assert res.actual_capacity == pytest.approx(meas_pred, rel=1e-10)
        assert res.expected_capacity == pytest.approx(sim_pred, rel=1e-10)
        assert res.tested_capacity == pytest.approx(
            capt.ac_nameplate * res.cap_ratio, rel=1e-10
        )
        assert res.rc_source == capt.rc_source
        assert isinstance(res.passed, bool)
        assert res.tolerance == capt.test_tolerance
        assert set(res.points_used) == {"meas", "sim"}
        assert set(res.regression_tables) == {"meas", "sim"}
        assert list(res.regression_tables["meas"].columns) == [
            "coef",
            "pvalue",
            "std_err",
            "t",
            "ci_low",
            "ci_high",
        ]
        pd.testing.assert_frame_equal(res.rc, rc)

    def test_captest_results_summary_contains_printed_fields(self):
        capt = self._build_ct()
        capt._set_rc(pd.DataFrame({"poa": [6], "t_amb": [5], "w_vel": [3]}), "meas")
        res = capt.captest_results(print_res=False)
        text = str(res)
        for token in (
            "Capacity Test Result:",
            "Modeled test output:",
            "Actual test output:",
            "Tested output ratio:",
            "Tested Capacity:",
            "Bounds:",
        ):
            assert token in text
        assert res.summary() == text

    def test_captest_results_print_res_prints_summary(self, capsys):
        capt = self._build_ct()
        capt._set_rc(pd.DataFrame({"poa": [6], "t_amb": [5], "w_vel": [3]}), "meas")
        res = capt.captest_results(print_res=True)
        captured = capsys.readouterr()
        assert captured.out == str(res) + "\n"

    def test_styled_pvalues_reproducible_from_object(self):
        capt = self._build_ct()
        capt._set_rc(pd.DataFrame({"poa": [6], "t_amb": [5], "w_vel": [3]}), "meas")
        res = capt.captest_results(print_res=False)
        styled = res.styled_pvalues()
        assert set(styled.data.columns) == {
            "das_pvals",
            "sim_pvals",
            "das_params",
            "sim_params",
        }

    def test_captest_results_raises_when_ct_rc_none(self):
        capt = self._build_ct()
        assert capt.rc is None
        with pytest.raises(ValueError, match="requires test reporting conditions"):
            capt.captest_results(print_res=False)

    def test_captest_results_warns_on_mismatched_formulas(self):
        capt = self._build_ct()
        capt.sim.regression_formula = "power ~ poa + t_amb"
        with pytest.warns(UserWarning, match="regression formula"):
            res = capt.captest_results(print_res=False)
        assert res is None

    def test_the_ratio_is_bit_identical_to_the_plain_one(self):
        from captest.capdata import predict_at_rc

        capt = self._build_ct()
        rc = pd.DataFrame({"poa": [6], "t_amb": [5], "w_vel": [3]})
        capt._set_rc(rc, "meas")

        res = capt.captest_results(print_res=False)

        expected = predict_at_rc(capt.meas, res.rc) / predict_at_rc(capt.sim, res.rc)
        assert res.cap_ratio == expected
        assert res.actual_capacity == predict_at_rc(capt.meas, res.rc)
        assert res.expected_capacity == predict_at_rc(capt.sim, res.rc)

    def test_the_report_names_no_checked_ratio(self):
        capt = self._build_ct()
        capt._set_rc(pd.DataFrame({"poa": [6], "t_amb": [5], "w_vel": [3]}), "meas")
        res = capt.captest_results(print_res=False)
        assert "check" not in str(res).lower()

    def test_captest_results_styled_pvalues_returns_styled_df(self):
        capt = self._build_ct()
        capt._set_rc(pd.DataFrame({"poa": [6], "t_amb": [5], "w_vel": [3]}), "meas")
        styled = capt.captest_results(print_res=False).styled_pvalues()
        # Styler objects expose the underlying data via the .data attribute.
        underlying = styled.data
        assert isinstance(underlying, pd.DataFrame)
        assert set(underlying.columns) == {
            "das_pvals",
            "sim_pvals",
            "das_params",
            "sim_params",
        }

    def test_get_summary_concatenates_meas_and_sim(
        self, meas_cd_default, sim_cd_default
    ):
        capt = CapTest.from_params(
            test_setup="e2848_default",
            meas=meas_cd_default,
            sim=sim_cd_default,
            ac_nameplate=6_000_000,
        )
        # Apply a filter to each CapData so get_summary has rows.
        capt.meas.filter_irr(200, 800)
        capt.sim.filter_irr(200, 800)
        combined = capt.get_summary()
        assert isinstance(combined, pd.DataFrame)
        # Combined summary has rows from both CapData instances.
        names = combined.index.get_level_values(0).unique().tolist()
        assert capt.meas.name in names
        assert capt.sim.name in names

    def test_get_summary_concats_empty_summaries(self, meas_cd_default, sim_cd_default):
        """With no filters, each summary is empty; concat must not raise.

        Each CapData.get_summary() returns an empty DataFrame (not None), so
        pd.concat of the two succeeds and yields an empty DataFrame.
        """
        capt = CapTest.from_params(
            test_setup="e2848_default",
            meas=meas_cd_default,
            sim=sim_cd_default,
            ac_nameplate=6_000_000,
        )
        capt.meas.reset_filter()
        capt.sim.reset_filter()
        combined = capt.get_summary()
        assert isinstance(combined, pd.DataFrame)
        assert combined.empty

    def test_get_summary_requires_meas_and_sim(self):
        capt = CapTest()
        with pytest.raises(RuntimeError, match="meas"):
            capt.get_summary()

    def test_overlay_scatters_requires_setup(self, meas_cd_default, sim_cd_default):
        capt = CapTest()
        capt.meas = meas_cd_default
        capt.sim = sim_cd_default
        with pytest.raises(RuntimeError, match="setup"):
            capt.overlay_scatters()

    def test_overlay_scatters_returns_overlay(self, ct_default):
        import holoviews as hv

        overlay = ct_default.overlay_scatters()
        assert isinstance(overlay, hv.Overlay)

    def test_overlay_scatters_uses_expected_label(self, ct_default):
        overlay = ct_default.overlay_scatters(expected_label="My PVsyst")
        # Both children of the overlay get labeled via .relabel; verify the
        # second one (sim) got the custom label.
        labels = [child.label for child in overlay]
        assert "My PVsyst" in labels
        assert "Measured" in labels

    def test_residual_plot_returns_layout(self):
        import holoviews as hv

        capt = self._build_ct()
        # residual_plot needs a .data_filtered index aligned with the fitted
        # model's exog; the _build_capdata_with_fit helper uses the full data
        # as data_filtered, so alignment holds.
        layout = capt.residual_plot()
        assert isinstance(layout, hv.Layout)

    def test_residual_plot_requires_meas_and_sim(self):
        capt = CapTest()
        with pytest.raises(RuntimeError, match="meas"):
            capt.residual_plot()


# --- to_yaml / round-trip / key parametrization --------------------------


class TestToYamlAndRoundTrip:
    """Serialization of CapTest state to yaml and round-trip through yaml."""

    def _load(self, path):
        with open(path) as fh:
            return yaml.safe_load(fh)

    def test_to_yaml_writes_curated_scalar_set(self, tmp_path):
        p = tmp_path / "cfg.yaml"
        capt = CapTest(
            test_setup="e2848_default",
            ac_nameplate=125_000,
            test_tolerance="- 4",
            bifaciality=0.12,
        )
        capt.to_yaml(p, merge_into_existing=False)
        doc = self._load(p)
        sub = doc["captest"]
        # Scalar params round-trip.
        assert sub["test_setup"] == "e2848_default"
        assert sub["ac_nameplate"] == 125_000
        assert sub["test_tolerance"] == "- 4"
        assert sub["bifaciality"] == 0.12
        # ``meas``, ``sim``, and loader callables are never written.
        for forbidden in ("meas", "sim", "meas_loader", "sim_loader"):
            assert forbidden not in sub

    def test_to_yaml_omits_paths_when_not_constructed_from_paths(self, tmp_path):
        p = tmp_path / "cfg.yaml"
        capt = CapTest(test_setup="e2848_default")
        capt.to_yaml(p, merge_into_existing=False)
        sub = self._load(p)["captest"]
        assert "meas_path" not in sub
        assert "sim_path" not in sub

    def test_to_yaml_writes_paths_when_constructed_from_paths(
        self, tmp_path, meas_cd_default, sim_cd_default
    ):
        # Pre-built CapData stand in for the loaded files; we're only testing
        # path round-trip.
        p = tmp_path / "cfg.yaml"
        capt = CapTest.from_params(
            test_setup="e2848_default",
            meas_path="/some/meas/path.csv",
            meas_loader=lambda path, **kwargs: meas_cd_default,
            sim_path="/some/sim/path.csv",
            sim_loader=lambda path, **kwargs: sim_cd_default,
        )
        with pytest.warns(UserWarning, match=r"meas_loader"):
            capt.to_yaml(p, merge_into_existing=False)
        sub = self._load(p)["captest"]
        assert sub["meas_path"] == "/some/meas/path.csv"
        assert sub["sim_path"] == "/some/sim/path.csv"

    def test_to_yaml_omits_overrides_when_user_did_not_set_them(self, tmp_path):
        p = tmp_path / "cfg.yaml"
        capt = CapTest(test_setup="e2848_default")
        capt.to_yaml(p, merge_into_existing=False)
        sub = self._load(p)["captest"]
        assert "overrides" not in sub

    def test_to_yaml_writes_overrides_when_user_set_them(self, tmp_path):
        p = tmp_path / "cfg.yaml"
        capt = CapTest(
            test_setup="e2848_default",
            reg_fml="power ~ poa + I(poa * poa) + I(poa * t_amb) + I(poa * w_vel)",
        )
        capt.to_yaml(p, merge_into_existing=False)
        sub = self._load(p)["captest"]
        assert "overrides" in sub
        assert sub["overrides"]["reg_fml"].startswith("power ~ poa")

    def test_to_yaml_omits_reg_fml_override_equal_to_preset(self, tmp_path):
        p = tmp_path / "cfg.yaml"
        preset_fml = ct.TEST_SETUPS["e2848_default"].reg_fml
        capt = CapTest(test_setup="e2848_default", reg_fml=preset_fml)
        capt.to_yaml(p, merge_into_existing=False)
        sub = self._load(p)["captest"]
        assert "overrides" not in sub

    def test_nested_calc_override_round_trips_in_document_form(self, tmp_path):
        """A changed nested calc tree is written as document nodes, no code."""
        p = tmp_path / "cfg.yaml"
        preset = ct.TEST_SETUPS["e2848_spec_corrected_poa"]
        poa = preset.meas.reg_cols["poa"].model_dump(mode="json")
        poa["args"]["poa"] = {"group": "irr_poa", "agg": "median"}
        capt = CapTest(
            test_setup="e2848_spec_corrected_poa", reg_cols_meas={"poa": poa}
        )
        capt.to_yaml(p, merge_into_existing=False)

        written = self._load(p)["captest"]["overrides"]["reg_cols_meas"]
        assert set(written) == {"poa"}
        assert written["poa"]["calc"] == "poa_spec_corrected"
        assert (
            written["poa"]["args"]["spectral_correction"]["calc"]
            == "spectral_factor_firstsolar"
        )
        capt2 = CapTest.from_yaml(p, run_setup=False)
        assert capt2.reg_cols_meas == written

    def test_tuple_grammar_reg_cols_is_rejected(self):
        """The retired ``(group, agg)`` pair form is a literal, not a node."""
        sub = {
            "test_setup": "e2848_default",
            "overrides": {"reg_cols_meas": {"power": ["real_pwr_mtr", "max"]}},
        }
        capt = CapTest.from_mapping(sub)
        with pytest.raises(ValueError, match="not a literal"):
            capt.to_mapping()

    def test_python_callable_in_reg_cols_is_rejected(self, tmp_path):
        def local_calc(data, poa=None, verbose=True):
            return data[poa]

        capt = CapTest(
            test_setup="e2848_default",
            reg_cols_meas={"poa": (local_calc, {"poa": "irr_poa"})},
        )
        with pytest.raises(ValueError, match="meas.reg_cols.poa"):
            capt.to_yaml(tmp_path / "cfg.yaml", merge_into_existing=False)

    def test_to_yaml_writes_load_kwargs_only_when_non_empty(self, tmp_path):
        p_empty = tmp_path / "empty.yaml"
        capt_empty = CapTest(test_setup="e2848_default")
        capt_empty.to_yaml(p_empty, merge_into_existing=False)
        sub_empty = self._load(p_empty)["captest"]
        assert "meas_load_kwargs" not in sub_empty
        assert "sim_load_kwargs" not in sub_empty

        p_full = tmp_path / "full.yaml"
        capt_full = CapTest(
            test_setup="e2848_default",
            meas_load_kwargs={"sep": ";"},
            sim_load_kwargs={"egrid_unit_adj_factor": 1000},
        )
        capt_full.to_yaml(p_full, merge_into_existing=False)
        sub_full = self._load(p_full)["captest"]
        assert sub_full["meas_load_kwargs"] == {"sep": ";"}
        assert sub_full["sim_load_kwargs"] == {"egrid_unit_adj_factor": 1000}

    def test_to_yaml_round_trip(self, tmp_path):
        yaml_src = (
            "captest:\n"
            "  test_setup: e2848_default\n"
            "  ac_nameplate: 6000000\n"
            "  test_tolerance: '- 4'\n"
            "  overrides:\n"
            "    rep_conditions:\n"
            "      percent_filter: 15\n"
            "      func:\n"
            "        poa: perc_55\n"
            "        t_amb: mean\n"
            "        w_vel: mean\n"
        )
        p1 = tmp_path / "cfg1.yaml"
        p1.write_text(yaml_src)
        capt = CapTest.from_yaml(p1)
        p2 = tmp_path / "cfg2.yaml"
        capt.to_yaml(p2, merge_into_existing=False)
        doc1 = self._load(p1)["captest"]
        doc2 = self._load(p2)["captest"]
        # Round-trip preserves test_setup and the nameplate/tolerance scalars.
        assert doc2["test_setup"] == doc1["test_setup"]
        assert doc2["ac_nameplate"] == doc1["ac_nameplate"]
        assert doc2["test_tolerance"] == doc1["test_tolerance"]
        # Override rep_conditions round-trips; 'perc_55' stays a string.
        assert (
            doc2["overrides"]["rep_conditions"]["percent_filter"]
            == doc1["overrides"]["rep_conditions"]["percent_filter"]
        )
        assert (
            doc2["overrides"]["rep_conditions"]["func"]["poa"]
            == doc1["overrides"]["rep_conditions"]["func"]["poa"]
            == "perc_55"
        )
        # A second from_yaml on the written file succeeds.
        capt2 = CapTest.from_yaml(p2)
        assert capt2.ac_nameplate == 6_000_000

    def test_to_yaml_round_trips_calc_param_scalars(self, tmp_path):
        """New calc-param scalars + rear_shade survive a to_yaml/from_yaml trip."""
        p = tmp_path / "cfg.yaml"
        capt = CapTest(
            test_setup="bifi_e2848_etotal_rear_shade_sim",
            bifaciality=0.3,
            bifacial_frac=0.8,
            rear_shade=0.12,
            module_type="glass_cell_glass",
            racking="close_roof_mount",
            airmass_model="kasten1966",
            altitude_override=500,
        )
        capt.to_yaml(p, merge_into_existing=False)
        loaded = CapTest.from_yaml(p)
        assert loaded.bifaciality == 0.3
        assert loaded.bifacial_frac == 0.8
        assert loaded.rear_shade == 0.12
        assert loaded.module_type == "glass_cell_glass"
        assert loaded.racking == "close_roof_mount"
        assert loaded.airmass_model == "kasten1966"
        assert loaded.altitude_override == 500

    def test_inv_ac_nameplate_round_trips(self, tmp_path, ct_default):
        ct_default.inv_ac_nameplate = 2500.0
        path = tmp_path / "ct.yaml"
        ct_default.to_yaml(path)
        sub = yaml.safe_load(path.read_text())["captest"]
        assert sub["inv_ac_nameplate"] == 2500.0

    def test_inv_ac_nameplate_none_round_trips(self, tmp_path, ct_default):
        path = tmp_path / "ct.yaml"
        ct_default.to_yaml(path)
        sub = yaml.safe_load(path.read_text())["captest"]
        assert sub["inv_ac_nameplate"] is None

    def test_to_yaml_round_trips_altitude_override_none(self, tmp_path):
        """altitude_override=None (respect site altitude) survives the round
        trip as None rather than being coerced to the default of 0."""
        p = tmp_path / "cfg.yaml"
        capt = CapTest(test_setup="e2848_default", altitude_override=None)
        capt.to_yaml(p, merge_into_existing=False)
        loaded = CapTest.from_yaml(p)
        assert loaded.altitude_override is None

    def test_to_yaml_warns_when_loader_callable_set(self, tmp_path):
        p = tmp_path / "cfg.yaml"

        def fake_loader(path, **kwargs):
            return None

        capt = CapTest(test_setup="e2848_default", meas_loader=fake_loader)
        with pytest.warns(UserWarning, match="meas_loader"):
            capt.to_yaml(p, merge_into_existing=False)


class TestToMapping:
    """CapTest.to_mapping — public dict counterpart of to_yaml."""

    def test_to_mapping_matches_to_yaml_bytes(self, tmp_path, ct_default):
        path = tmp_path / "ct.yaml"
        ct_default.to_yaml(path, merge_into_existing=False)
        dumped = yaml.safe_dump({"captest": ct_default.to_mapping()}, sort_keys=False)
        assert dumped == path.read_text()

    def test_from_mapping_round_trips_to_mapping(self, ct_default):
        sub = ct_default.to_mapping()
        ct2 = CapTest.from_mapping(
            sub,
            meas_loader=lambda p, **k: ct_default.meas,
            sim_loader=lambda p, **k: ct_default.sim,
        )
        assert ct2.test_setup == ct_default.test_setup
        assert ct2.ac_nameplate == ct_default.ac_nameplate

    def test_to_mapping_warns_on_unserializable_loader(self, ct_default):
        ct_default.meas_loader = lambda p, **k: None
        with pytest.warns(UserWarning, match="programmatic-only"):
            ct_default.to_mapping()


class TestYamlPercShorthand:
    """perc_N strings are the document form: kept as strings through yaml."""

    def test_perc_N_string_stays_a_string_on_from_yaml(self, tmp_path):
        yaml_src = (
            "captest:\n"
            "  test_setup: e2848_default\n"
            "  overrides:\n"
            "    rep_conditions:\n"
            "      func:\n"
            "        poa: perc_55\n"
            "        t_amb: mean\n"
            "        w_vel: mean\n"
        )
        p = tmp_path / "cfg.yaml"
        p.write_text(yaml_src)
        capt = CapTest.from_yaml(p)
        assert capt.rep_conditions["func"] == {
            "poa": "perc_55",
            "t_amb": "mean",
            "w_vel": "mean",
        }
        resolved = ct.resolve_test_setup("e2848_default", capt._collect_overrides())
        assert resolved.rep_conditions.func["poa"] == "perc_55"

    def test_to_yaml_writes_perc_N_strings(self, tmp_path):
        p = tmp_path / "cfg.yaml"
        capt = CapTest(
            test_setup="e2848_default",
            rep_conditions={
                "percent_filter": 20,
                "func": {
                    "poa": "perc_65",
                    "t_amb": "mean",
                    "w_vel": "mean",
                },
            },
        )
        capt.to_yaml(p, merge_into_existing=False)
        doc = yaml.safe_load(p.read_text())
        func_dict = doc["captest"]["overrides"]["rep_conditions"]["func"]
        assert func_dict["poa"] == "perc_65"
        assert func_dict["t_amb"] == "mean"
        assert func_dict["w_vel"] == "mean"

    def test_invalid_perc_string_raises_at_resolution(self, tmp_path):
        yaml_src = (
            "captest:\n"
            "  test_setup: e2848_default\n"
            "  overrides:\n"
            "    rep_conditions:\n"
            "      func:\n"
            "        poa: perc_bogus\n"
        )
        p = tmp_path / "cfg.yaml"
        p.write_text(yaml_src)
        capt = CapTest.from_yaml(p)
        with pytest.raises(ValueError, match="perc_N"):
            capt.to_mapping()


class TestYamlKeyParametrization:
    """``key=`` parametrizes the top-level mapping for multi-flavor yaml files."""

    def test_from_yaml_reads_under_captest_key_by_default(self, tmp_path):
        p = tmp_path / "cfg.yaml"
        p.write_text(
            "captest:\n  test_setup: bifi_e2848_etotal_rear_shade_sim\n  ac_nameplate: 1\n"
        )
        capt = CapTest.from_yaml(p)
        assert capt.test_setup == "bifi_e2848_etotal_rear_shade_sim"
        assert capt.ac_nameplate == 1

    def test_from_yaml_reads_under_custom_key(self, tmp_path):
        p = tmp_path / "cfg.yaml"
        p.write_text(
            "captest_bifi:\n  test_setup: bifi_e2848_etotal_rear_shade_sim\n  ac_nameplate: 2\n"
        )
        capt = CapTest.from_yaml(p, key="captest_bifi")
        assert capt.test_setup == "bifi_e2848_etotal_rear_shade_sim"
        assert capt.ac_nameplate == 2

    def test_from_yaml_missing_key_lists_available_keys(self, tmp_path):
        p = tmp_path / "cfg.yaml"
        p.write_text("captest_alt:\n  test_setup: e2848_default\n")
        with pytest.raises(KeyError, match="captest_alt"):
            CapTest.from_yaml(p)  # default key='captest' not present

    def test_to_yaml_writes_under_custom_key(self, tmp_path):
        p = tmp_path / "cfg.yaml"
        capt = CapTest(test_setup="e2848_default")
        capt.to_yaml(p, key="captest_bifi", merge_into_existing=False)
        doc = yaml.safe_load(p.read_text())
        assert "captest_bifi" in doc
        assert "captest" not in doc
        assert doc["captest_bifi"]["test_setup"] == "e2848_default"

    def test_to_yaml_merge_into_existing_preserves_other_top_level_keys(self, tmp_path):
        p = tmp_path / "cfg.yaml"
        # Pre-populate with project-level keys plus an orthogonal captest
        # sub-map.
        p.write_text(
            "client: barnhart\n"
            "loc:\n"
            "  latitude: 42.28\n"
            "  longitude: -84.65\n"
            "captest:\n"
            "  test_setup: e2848_default\n"
            "  ac_nameplate: 10\n"
        )
        capt = CapTest(test_setup="bifi_e2848_etotal_rear_shade_sim", ac_nameplate=20)
        capt.to_yaml(p, key="captest_bifi", merge_into_existing=True)
        doc = yaml.safe_load(p.read_text())
        # Other top-level keys preserved.
        assert doc["client"] == "barnhart"
        assert doc["loc"] == {"latitude": 42.28, "longitude": -84.65}
        # Original captest sub-map untouched.
        assert doc["captest"]["test_setup"] == "e2848_default"
        assert doc["captest"]["ac_nameplate"] == 10
        # New captest_bifi sub-map written.
        assert doc["captest_bifi"]["test_setup"] == "bifi_e2848_etotal_rear_shade_sim"
        assert doc["captest_bifi"]["ac_nameplate"] == 20

    def test_to_yaml_merge_false_overwrites_existing_file(self, tmp_path):
        p = tmp_path / "cfg.yaml"
        p.write_text("unrelated_key: keep_me\n")
        capt = CapTest(test_setup="e2848_default")
        capt.to_yaml(p, merge_into_existing=False)
        doc = yaml.safe_load(p.read_text())
        assert "unrelated_key" not in doc
        assert "captest" in doc


# --- End-to-end integration tests (Unit 9) -------------------------------

# Time window covering the example measured data's 5-day range. ``filter_time``
# is applied to the simulated CapData so its one-year PVsyst export is
# narrowed to the same span before ``rep_cond`` is computed.
_SIM_WINDOW = ("1990-10-09", "1990-10-13 23:55:00")


class TestIntegration:
    """End-to-end runs through each shipped ``TEST_SETUPS`` preset.

    Each test exercises the canonical filter-sequence ->
    reporting-conditions -> fit -> ``captest_results`` path using the
    ``ct_*`` fixtures from ``conftest.py``. Asserts a plausible capacity
    ratio and that any preset-specific calculated columns were materialized
    by ``setup()``.
    """

    @staticmethod
    def _run_canonical_sequence(capt):
        """Apply filter_irr (both), filter_shade+filter_time (sim), rep_cond,
        fit_regression. Mirrors the canonical capacity-test workflow a user
        drives manually between ``setup()`` and ``captest_results()``.
        """
        capt.meas.filter_irr(capt.min_irr, capt.max_irr)
        capt.sim.filter_irr(capt.min_irr, capt.max_irr)
        # ``filter_shade`` keys off PVsyst's ``FShdBm`` column, so it is only
        # applicable to the sim CapData.
        capt.sim.filter_shade(fshdbm=capt.fshdbm)
        capt.sim.filter_time(start=_SIM_WINDOW[0], end=_SIM_WINDOW[1])
        # Single test RC from the rc_source side (default 'meas'). Under
        # last-writer-wins a second rep_cond(which='sim') would flip rc_source
        # to 'sim' and change captest_results; the canonical workflow uses one
        # source.
        capt.rep_cond()
        capt.meas.fit_regression(summary=False)
        capt.sim.fit_regression(summary=False)

    def test_end_to_end_e2848_default(self, ct_default):
        """Default ASTM E2848 preset runs end-to-end to a plausible cap ratio."""
        self._run_canonical_sequence(ct_default)
        cap_ratio = ct_default.captest_results(print_res=False).cap_ratio
        assert 0.8 < cap_ratio < 1.2
        # Regression-column resolution on setup() wires the aggregated names.
        assert ct_default.meas.regression_cols["poa"] == "irr_poa_mean_agg"
        assert ct_default.sim.regression_cols["poa"] == "GlobInc"

    def test_end_to_end_bifi_e2848_etotal_rear_shade_sim(self, ct_etotal):
        """Bifacial e_total preset runs end-to-end; e_total column materialized."""
        # setup() (called by from_params) already ran process_regression_columns
        # which adds the e_total column to both CapData instances.
        assert "e_total" in ct_etotal.meas.data.columns
        assert "e_total" in ct_etotal.sim.data.columns

        self._run_canonical_sequence(ct_etotal)
        cap_ratio = ct_etotal.captest_results(print_res=False).cap_ratio
        assert 0.8 < cap_ratio < 1.2
        # The regression uses e_total as the "poa" column for both sides.
        assert ct_etotal.meas.regression_cols["poa"] == "e_total"
        assert ct_etotal.sim.regression_cols["poa"] == "e_total"

    def test_end_to_end_bifi_power_tc(self, ct_bifi_power_tc):
        """Bifacial power-temp-corrected preset runs end-to-end.

        Verifies that the ``power_temp_correct`` calculated column was added to
        both CapData instances during ``setup()``, that the scatter layout has
        two panels (one per rhs variable: ``poa`` and ``rpoa``), and that the
        cap ratio is plausible.
        """
        assert "power_temp_correct" in ct_bifi_power_tc.meas.data.columns
        assert "power_temp_correct" in ct_bifi_power_tc.sim.data.columns

        # scatter_plots delegates to the preset's scatter_bifi_power_tc
        # callable, which returns a 2-panel Layout (one for each rhs term).
        layout = ct_bifi_power_tc.scatter_plots()
        import holoviews as hv

        assert isinstance(layout, hv.Layout)
        assert len(layout) == 2

        self._run_canonical_sequence(ct_bifi_power_tc)
        cap_ratio = ct_bifi_power_tc.captest_results(print_res=False).cap_ratio
        assert 0.8 < cap_ratio < 1.2

    def test_end_to_end_bifi_power_tc_meas_tbom(self, ct_bifi_power_tc_meas_tbom):
        """bifi_power_tc_meas_tbom preset runs end-to-end.

        Verifies that the ``power_temp_correct`` calculated column was added to
        both CapData instances during ``setup()`` using the measured BOM
        temperature on the meas side, and that the scatter layout has two
        panels. Cap ratio is checked for plausibility.
        """
        assert "power_temp_correct" in ct_bifi_power_tc_meas_tbom.meas.data.columns
        assert "power_temp_correct" in ct_bifi_power_tc_meas_tbom.sim.data.columns

        layout = ct_bifi_power_tc_meas_tbom.scatter_plots()
        import holoviews as hv

        assert isinstance(layout, hv.Layout)
        assert len(layout) == 2

        self._run_canonical_sequence(ct_bifi_power_tc_meas_tbom)
        cap_ratio = ct_bifi_power_tc_meas_tbom.captest_results(
            print_res=False
        ).cap_ratio
        assert 0.8 < cap_ratio < 1.2

    def test_end_to_end_spec_corrected_etotal_sim(self, ct_spec_corrected_etotal_sim):
        """Spectral-corrected e_total (_sim) runs end-to-end to a plausible ratio."""
        capt = ct_spec_corrected_etotal_sim
        assert "e_total" in capt.meas.data.columns
        assert "poa_spec_corrected" in capt.meas.data.columns
        self._run_canonical_sequence(capt)
        cap_ratio = capt.captest_results(print_res=False).cap_ratio
        assert 0.8 < cap_ratio < 1.2
        assert capt.meas.regression_cols["poa"] == "e_total"
        assert capt.sim.regression_cols["poa"] == "e_total"

    def test_end_to_end_spec_corrected_etotal_meas(self, ct_spec_corrected_etotal_meas):
        """Spectral-corrected e_total (_meas) runs end-to-end to a plausible ratio."""
        capt = ct_spec_corrected_etotal_meas
        assert "e_total" in capt.meas.data.columns
        assert "poa_spec_corrected" in capt.meas.data.columns
        self._run_canonical_sequence(capt)
        cap_ratio = capt.captest_results(print_res=False).cap_ratio
        assert 0.8 < cap_ratio < 1.2
        assert capt.meas.regression_cols["poa"] == "e_total"
        assert capt.sim.regression_cols["poa"] == "e_total"

    def test_end_to_end_power_tc_etotal_sim(self, ct_power_tc_etotal_sim):
        """power_tc e_total (_sim) runs end-to-end to a plausible cap ratio."""
        capt = ct_power_tc_etotal_sim
        assert "power_temp_correct" in capt.meas.data.columns
        assert "e_total" in capt.meas.data.columns
        self._run_canonical_sequence(capt)
        cap_ratio = capt.captest_results(print_res=False).cap_ratio
        assert 0.8 < cap_ratio < 1.2
        assert capt.meas.regression_cols["poa"] == "e_total"
        assert capt.sim.regression_cols["poa"] == "e_total"

    def test_end_to_end_power_tc_etotal_meas(self, ct_power_tc_etotal_meas):
        """power_tc e_total (_meas) runs end-to-end to a plausible cap ratio."""
        capt = ct_power_tc_etotal_meas
        assert "power_temp_correct" in capt.meas.data.columns
        assert "e_total" in capt.meas.data.columns
        self._run_canonical_sequence(capt)
        cap_ratio = capt.captest_results(print_res=False).cap_ratio
        assert 0.8 < cap_ratio < 1.2
        assert capt.meas.regression_cols["poa"] == "e_total"
        assert capt.sim.regression_cols["poa"] == "e_total"


class TestRunTest:
    """``CapTest.run_test`` orchestrator (spec G2)."""

    @staticmethod
    def _fresh_meas():
        """Rebuild the ``meas_cd_default`` fixture CapData from disk.

        Used as a ``meas_loader`` so ``from_yaml(...).run_test()`` runs on a
        genuinely fresh instance rather than the fixture objects the
        hand-sequenced run mutated.
        """
        cd = CapData("meas")
        df = pd.read_csv(
            "./tests/data/example_measured_data.csv",
            index_col=0,
            parse_dates=True,
        )
        df["met1_rpoa"] = df["met1_poa_pyranometer"] * 0.15
        df["met2_rpoa"] = df["met2_poa_pyranometer"] * 0.15
        cd.data = df
        cd.column_groups = cg.ColumnGroups(
            {
                "real_pwr_mtr": ["meter_power"],
                "irr_poa": ["met1_poa_pyranometer", "met2_poa_pyranometer"],
                "irr_rpoa": ["met1_rpoa", "met2_rpoa"],
                "temp_amb": ["met1_amb_temp", "met2_amb_temp"],
                "wind_speed": ["met1_windspeed", "met2_windspeed"],
            }
        )
        return cd

    @staticmethod
    def _fresh_sim():
        """Rebuild the ``sim_cd_default`` fixture CapData from disk."""
        cd = load_pvsyst(path="./tests/data/pvsyst_example_HourlyRes_2.CSV")
        cd.data["GlobBak"] = cd.data["GlobInc"] * 0.15
        cd.data["BackShd"] = 0.0
        return cd

    def _hand_sequenced(self, capt):
        """Run the canonical sequence by hand (mirrors TestIntegration)."""
        capt.meas.filter_irr(capt.min_irr, capt.max_irr)
        capt.sim.filter_irr(capt.min_irr, capt.max_irr)
        capt.sim.filter_shade(fshdbm=capt.fshdbm)
        capt.sim.filter_time(start=_SIM_WINDOW[0], end=_SIM_WINDOW[1])
        capt.rep_cond()
        capt.meas.fit_regression(summary=False)
        capt.sim.fit_regression(summary=False)

    @pytest.fixture
    def tst_res(self, ct_default):
        self._hand_sequenced(ct_default)
        return ct_default, ct_default.run_test()

    def test_run_test_carries_the_regression_record(self, tst_res):
        _, res = tst_res
        for side in ("meas", "sim"):
            assert res.regression_stats[side]["nobs"] == res.points_used[side]
            table = res.regression_tables[side]
            assert list(table.columns) == [
                "coef",
                "pvalue",
                "std_err",
                "t",
                "ci_low",
                "ci_high",
            ]
            assert (table["ci_low"] < table["coef"]).all()
            assert (table["coef"] < table["ci_high"]).all()

    def test_regression_curve_meets_reported_capacity(self, tst_res):
        tst, res = tst_res
        rc = res.rc
        poa = float(rc["poa"].iloc[0])
        assert tst.meas.regression_curve(rc, [poa])[0] == pytest.approx(
            res.actual_capacity
        )
        assert tst.sim.regression_curve(rc, [poa])[0] == pytest.approx(
            res.expected_capacity
        )

    def test_run_test_reproduces_hand_sequenced_results(self, ct_default, tmp_path):
        self._hand_sequenced(ct_default)
        res1 = ct_default.captest_results(print_res=False)
        # The fixture CapData were built in memory, so no paths were stored;
        # inject placeholder paths so to_yaml serializes them and from_yaml
        # invokes the loaders (which rebuild the fixture data and ignore the
        # path argument).
        ct_default._meas_path = "meas.csv"
        ct_default._sim_path = "sim.csv"
        path = tmp_path / "ct.yaml"
        ct_default.to_yaml(path)
        ct2 = CapTest.from_yaml(
            path,
            meas_loader=lambda p, **k: self._fresh_meas(),
            sim_loader=lambda p, **k: self._fresh_sim(),
        )
        res2 = ct2.run_test()
        assert res2.cap_ratio == pytest.approx(res1.cap_ratio, rel=1e-10)
        assert res2.expected_capacity == pytest.approx(
            res1.expected_capacity, rel=1e-10
        )
        assert res2.passed == res1.passed

    def test_run_test_is_reentrant_and_silent(self, ct_default):
        self._hand_sequenced(ct_default)
        res1 = ct_default.run_test()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res2 = ct_default.run_test()
        assert res2.cap_ratio == pytest.approx(res1.cap_ratio, rel=1e-10)

    def test_run_test_per_side_leaves_other_side_untouched(self, ct_default):
        self._hand_sequenced(ct_default)
        ct_default.run_test()
        sim_filters = ct_default.sim.filters
        sim_data = ct_default.sim.data.copy()
        out = ct_default.run_test(side="meas")
        assert out is ct_default
        assert ct_default.sim.filters is sim_filters
        pd.testing.assert_frame_equal(ct_default.sim.data, sim_data)

    def test_run_test_preserves_manual_rc(self, ct_default):
        self._hand_sequenced(ct_default)
        manual_rc = ct_default.rc.copy()
        manual_rc.iloc[0, 0] = manual_rc.iloc[0, 0] * 1.01
        with warnings.catch_warnings():
            # Both the source-change and the RC-staleness warnings fire on a
            # manual assignment over a computed RC with applied filters.
            warnings.simplefilter("ignore")
            ct_default.rc = manual_rc
        assert ct_default.rc_source == "manual"
        manual_values = ct_default.rc.copy()

        res = ct_default.run_test()

        assert ct_default.rc_source == "manual"
        pd.testing.assert_frame_equal(ct_default.rc, manual_values)
        assert res.rc_source == "manual"
        # Replay still ran the meas RepCond step; only its propagation to the
        # test-level RC was suppressed.
        assert any(type(st).__name__ == "RepCond" for st in ct_default.meas.filters)

    def test_run_test_stage_identified_on_error(self, ct_default):
        # no RepCond anywhere and rc_source computed -> stage
        # 'reporting conditions' error
        ct_default.meas.filter_irr(400, 1400)
        ct_default.sim.filter_irr(400, 1400)
        with pytest.raises(RuntimeError, match="no RepCond step"):
            ct_default.run_test()

    def test_stage_note_attached(self, ct_default):
        ct_default.meas.filter_irr(400, 1400)
        ct_default.sim.filter_irr(400, 1400)
        with pytest.raises(RuntimeError) as excinfo:
            ct_default.run_test()
        assert any(
            "run_test stage" in n for n in getattr(excinfo.value, "__notes__", [])
        )

    def test_run_test_invalid_side(self, ct_default):
        with pytest.raises(ValueError):
            ct_default.run_test(side="bogus")

    def test_legacy_module_run_test_removed(self):
        from captest import capdata as cd_mod

        assert not hasattr(cd_mod, "run_test")


class TestReplayFilters:
    """``CapTest.replay_filters``: run_test's filter phase on its own."""

    _hand_sequenced = TestRunTest._hand_sequenced

    @staticmethod
    def _irr_config(low=200, high=900, ref_val=None):
        return Irradiance(low=low, high=high, ref_val=ref_val).to_config()

    @staticmethod
    def _types(cd):
        return [type(st).__name__ for st in cd.filters]

    def test_replay_filters_replays_live_chain_without_setup_or_fit(
        self, ct_default, monkeypatch
    ):
        self._hand_sequenced(ct_default)
        meas_types = self._types(ct_default.meas)
        sim_types = self._types(ct_default.sim)
        rc = ct_default.rc.copy()

        def fail(*args, **kwargs):
            raise AssertionError("must not be called")

        monkeypatch.setattr(CapTest, "setup", fail)
        monkeypatch.setattr(CapData, "fit_regression", fail)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            out = ct_default.replay_filters()

        assert out is ct_default
        assert self._types(ct_default.meas) == meas_types
        assert self._types(ct_default.sim) == sim_types
        pd.testing.assert_frame_equal(ct_default.rc, rc)
        assert ct_default.rc_source == "meas"

    def test_replay_filters_uses_supplied_configs(self, ct_default):
        self._hand_sequenced(ct_default)
        ct_default.meas_filters_pending = [self._irr_config(100, 1000)]
        ct_default.replay_filters(side="meas", configs={"meas": [self._irr_config()]})
        assert self._types(ct_default.meas) == ["Irradiance"]
        assert ct_default.meas.filters[0].low == 200
        assert ct_default.meas_filters_pending == []

    def test_replay_filters_configs_missing_side_falls_back(self, ct_default):
        self._hand_sequenced(ct_default)
        sim_types = self._types(ct_default.sim)
        configs = {"meas": [self._irr_config(), RepCond().to_config()]}
        ct_default.replay_filters(configs=configs)
        assert self._types(ct_default.meas) == ["Irradiance", "RepCond"]
        assert self._types(ct_default.sim) == sim_types

    def test_replay_filters_falls_back_to_pending(self, ct_default):
        ct_default.meas_filters_pending = [self._irr_config()]
        ct_default.replay_filters(side="meas")
        assert self._types(ct_default.meas) == ["Irradiance"]
        assert ct_default.meas_filters_pending == []

    def test_replay_filters_manual_rc_suppressed(self, ct_default):
        self._hand_sequenced(ct_default)
        manual_rc = ct_default.rc.copy()
        manual_rc.iloc[0, 0] = manual_rc.iloc[0, 0] * 1.01
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ct_default.rc = manual_rc
        manual_values = ct_default.rc.copy()

        ct_default.replay_filters()

        assert ct_default.rc_source == "manual"
        pd.testing.assert_frame_equal(ct_default.rc, manual_values)
        assert "RepCond" in self._types(ct_default.meas)
        assert ct_default._loading is False

    def test_replay_filters_failure_keeps_pending_and_notes(
        self, ct_default, monkeypatch
    ):
        configs = {"meas": [self._irr_config()]}
        monkeypatch.setattr(
            Irradiance,
            "_execute",
            lambda self, capdata: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        with pytest.raises(RuntimeError, match="boom") as excinfo:
            ct_default.replay_filters(side="meas", configs=configs)
        assert ct_default.meas_filters_pending == configs["meas"]
        assert ct_default.meas.filters == []
        assert ct_default._rc_pending_sides == set()
        assert ct_default._loading is False
        notes = getattr(excinfo.value, "__notes__", [])
        assert any("meas_filters_pending" in n for n in notes)
        assert not any("run_test stage" in n for n in notes)

    def test_replay_filters_requires_setup(self, meas_cd_default):
        tst = CapTest.from_params(test_setup="e2848_default", meas=meas_cd_default)
        with pytest.raises(RuntimeError, match=r"setup\(\)"):
            tst.replay_filters(side="meas")

    def test_replay_filters_rejects_unknown_config_side(self, ct_default):
        with pytest.raises(ValueError, match="sim"):
            ct_default.replay_filters(side="meas", configs={"sim": []})
        with pytest.raises(ValueError, match="bogus"):
            ct_default.replay_filters(configs={"bogus": []})

    def test_replay_filters_invalid_side(self, ct_default):
        with pytest.raises(ValueError, match="side"):
            ct_default.replay_filters(side="x")

    def test_replay_order_producer_first_when_rc_source_none(
        self, ct_default, monkeypatch
    ):
        configs = {
            "meas": [self._irr_config(0.5, 1.5, ref_val="rep_irr")],
            "sim": [self._irr_config(400, 1400), RepCond().to_config()],
        }
        order = []
        orig = CapData.run_pipeline

        def spy(cd, cfg):
            order.append(cd)
            return orig(cd, cfg)

        monkeypatch.setattr(CapData, "run_pipeline", spy)
        ct_default.clear_rc()
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            ct_default.replay_filters(configs=configs)
        assert order[0] is ct_default.sim and order[1] is ct_default.meas
        assert ct_default.rc_source == "sim"
        assert ct_default.meas.filters[0].ref_val_resolved == pytest.approx(
            ct_default.rc["poa"].iloc[0]
        )

    def test_replay_order_meas_first_when_rc_source_none(self, ct_default):
        configs = {
            "meas": [self._irr_config(400, 1400), RepCond().to_config()],
            "sim": [self._irr_config(0.5, 1.5, ref_val="rep_irr")],
        }
        ct_default.clear_rc()
        ct_default.replay_filters(configs=configs)
        assert ct_default.rc_source == "meas"
        assert ct_default.sim.filters[0].ref_val_resolved == pytest.approx(
            ct_default.rc["poa"].iloc[0]
        )

    def test_both_rep_cond_warns_when_rc_source_none(self, ct_default):
        configs = {
            "meas": [RepCond().to_config()],
            "sim": [RepCond().to_config()],
        }
        ct_default.clear_rc()
        with pytest.warns(UserWarning, match="rc_source=None"):
            ct_default.replay_filters(configs=configs)
        assert ct_default.rc_source == "sim"

    def test_run_test_after_clear_rc_recomputes(self, ct_default):
        self._hand_sequenced(ct_default)
        res1 = ct_default.run_test()
        ct_default.clear_rc()
        res2 = ct_default.run_test()
        assert res2.rc_source == "meas"
        assert res2.cap_ratio == pytest.approx(res1.cap_ratio, rel=1e-10)

    def test_run_test_rc_source_none_without_producer_raises(self, ct_default):
        ct_default.meas.filter_irr(400, 1400)
        ct_default.sim.filter_irr(400, 1400)
        ct_default.clear_rc()
        with pytest.raises(RuntimeError, match="rc_source is None") as excinfo:
            ct_default.run_test()
        assert "manual" not in str(excinfo.value)

    def test_run_test_delegates_to_replay_filters(self, ct_default, monkeypatch):
        self._hand_sequenced(ct_default)
        calls = []
        orig = CapTest.replay_filters

        def spy(self, side="both", configs=None):
            calls.append((side, configs))
            return orig(self, side=side, configs=configs)

        monkeypatch.setattr(CapTest, "replay_filters", spy)
        ct_default.run_test()
        assert len(calls) == 1
        side, configs = calls[0]
        assert side == "both"
        assert set(configs) == {"meas", "sim"}
        assert [d["type"] for d in configs["meas"]] == ["Irradiance", "RepCond"]


def _hourly_typical_year(year=1990):
    """1-year hourly DataFrame indexed by ``year``."""
    idx = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h")
    return pd.DataFrame({"poa": np.arange(len(idx), dtype=float)}, index=idx)


def _ct_with(meas_idx, sim_idx, **kwargs):
    """A CapTest with minimal meas/sim CapData attached for wrap testing."""
    ct = CapTest(**kwargs)
    meas = CapData("meas")
    meas.data = pd.DataFrame({"poa": np.zeros(len(meas_idx))}, index=meas_idx)
    sim = CapData("sim")
    sim.data = pd.DataFrame(
        {"poa": np.arange(len(sim_idx), dtype=float)}, index=sim_idx
    )
    ct.meas = meas
    ct.sim = sim
    return ct


class TestAutoWrapSim:
    def test_default_is_true(self):
        assert CapTest().auto_wrap_sim is True

    def test_no_wrap_when_meas_centered_in_year(self):
        meas_idx = pd.date_range("2023-05-01", "2023-08-31", freq="h")
        sim_idx = _hourly_typical_year(1990).index
        ct = _ct_with(meas_idx, sim_idx)
        before = ct.sim.data.copy()
        ct._maybe_wrap_sim_year_end()
        pd.testing.assert_frame_equal(ct.sim.data, before)
        assert getattr(ct.sim, "_pre_wrap_data", None) is None

    def test_wraps_when_meas_starts_near_year_start(self):
        meas_idx = pd.date_range("2023-01-15", "2023-02-15", freq="h")
        sim = _hourly_typical_year(1990)
        ct = _ct_with(meas_idx, sim.index)
        ct._maybe_wrap_sim_year_end()
        assert ct.sim.data.index.min() < pd.Timestamp("1990-01-01")
        assert ct.sim.data.index.max() == pd.Timestamp("1990-06-30 23:00")
        assert "index" not in ct.sim.data.columns
        assert getattr(ct.sim, "_pre_wrap_data", None) is not None
        assert ct.sim.filters == []

    def test_wraps_when_meas_ends_near_year_end(self):
        # meas Nov 1 -> Dec 15; end is within 60 days of Dec 31.
        # The fixed window prepends 1989-shifted data so min < 1990-01-01.
        meas_idx = pd.date_range("2023-11-01", "2023-12-15", freq="h")
        sim = _hourly_typical_year(1990)
        ct = _ct_with(meas_idx, sim.index)
        ct._maybe_wrap_sim_year_end()
        assert ct.sim.data.index.min() < pd.Timestamp("1990-01-01")
        assert getattr(ct.sim, "_pre_wrap_data", None) is not None

    def test_disabled_does_not_wrap(self):
        meas_idx = pd.date_range("2023-01-15", "2023-02-15", freq="h")
        sim = _hourly_typical_year(1990)
        ct = _ct_with(meas_idx, sim.index, auto_wrap_sim=False)
        before = ct.sim.data.copy()
        ct._maybe_wrap_sim_year_end()
        pd.testing.assert_frame_equal(ct.sim.data, before)
        assert getattr(ct.sim, "_pre_wrap_data", None) is None

    def test_disabling_after_wrap_restores(self):
        meas_idx = pd.date_range("2023-01-15", "2023-02-15", freq="h")
        sim = _hourly_typical_year(1990)
        ct = _ct_with(meas_idx, sim.index)
        ct._maybe_wrap_sim_year_end()
        wrapped_min = ct.sim.data.index.min()
        ct.auto_wrap_sim = False
        ct._maybe_wrap_sim_year_end()
        assert len(ct.sim.data) == len(sim)
        assert wrapped_min < pd.Timestamp("1990-01-01")  # wrap shifted into 1989
        assert ct.sim.data.index.min() >= pd.Timestamp("1990-01-01")  # restored
        assert getattr(ct.sim, "_pre_wrap_data", None) is None

    def test_idempotent_repeated_runs(self):
        meas_idx = pd.date_range("2023-01-15", "2023-02-15", freq="h")
        sim = _hourly_typical_year(1990)
        ct = _ct_with(meas_idx, sim.index)
        ct._maybe_wrap_sim_year_end()
        first = ct.sim.data.copy()
        ct._maybe_wrap_sim_year_end()
        pd.testing.assert_frame_equal(ct.sim.data, first)

    def test_returns_early_when_meas_or_sim_missing(self):
        ct = CapTest()
        ct.meas = None
        ct.sim = None
        ct._maybe_wrap_sim_year_end()  # must not raise

    def test_returns_early_for_non_datetime_index(self):
        ct = CapTest()
        ct.meas = CapData("meas")
        ct.meas.data = pd.DataFrame({"poa": [0, 1, 2]})  # RangeIndex
        ct.sim = CapData("sim")
        sim = _hourly_typical_year(1990)
        ct.sim.data = sim
        ct._maybe_wrap_sim_year_end()
        assert getattr(ct.sim, "_pre_wrap_data", None) is None

    def test_leap_day_meas_start_does_not_raise(self):
        # The wrap fires for a leap-day measured test; the fixed window
        # (July 1 -> June 30) does not raise because it never uses the measured day.
        meas_idx = pd.date_range("2024-02-29", "2024-03-15", freq="h")
        sim = _hourly_typical_year(1990)
        ct = _ct_with(meas_idx, sim.index)
        ct._maybe_wrap_sim_year_end()
        assert getattr(ct.sim, "_pre_wrap_data", None) is not None

    def test_leap_day_meas_end_does_not_raise(self):
        # The wrap fires for a leap-day measured test; the fixed window
        # (July 1 -> June 30) does not raise because it never uses the measured day.
        meas_idx = pd.date_range("2024-01-15", "2024-02-29 23:00", freq="h")
        sim = _hourly_typical_year(1990)
        ct = _ct_with(meas_idx, sim.index)
        ct._maybe_wrap_sim_year_end()
        assert getattr(ct.sim, "_pre_wrap_data", None) is not None

    def test_wrapped_frame_has_8760_rows(self):
        # Fixed July 1 1989 -> June 30 1990 window is a full, contiguous year.
        meas_idx = pd.date_range("2023-11-01", "2023-12-15", freq="h")
        sim = _hourly_typical_year(1990)
        ct = _ct_with(meas_idx, sim.index)
        ct._maybe_wrap_sim_year_end()
        assert len(ct.sim.data) == 8760
        assert ct.sim.data.index.min() == pd.Timestamp("1989-07-01 00:00")
        assert ct.sim.data.index.max() == pd.Timestamp("1990-06-30 23:00")
        assert ct.sim.data.index.is_monotonic_increasing
        assert not ct.sim.data.index.has_duplicates


class TestSetupAutoWrap:
    def _make_ct(self, meas_idx, sim_idx, **kwargs):
        ct = _ct_with(meas_idx, sim_idx, **kwargs)
        ct.test_setup = "custom"
        ct.reg_cols_meas = {"poa": {"column": "poa"}}
        ct.reg_cols_sim = {"poa": {"column": "poa"}}
        ct.reg_fml = "poa ~ poa - 1"
        return ct

    def test_setup_calls_wrap_when_meas_near_year_end(self):
        meas_idx = pd.date_range("2023-11-01", "2023-12-15", freq="h")
        sim_idx = _hourly_typical_year(1990).index
        ct = self._make_ct(meas_idx, sim_idx)
        ct.setup(verbose=False)
        assert getattr(ct.sim, "_pre_wrap_data", None) is not None
        # Wrap prepends 1989-shifted Nov-Dec; min < 1990-01-01 confirms it.
        assert ct.sim.data.index.min() < pd.Timestamp("1990-01-01")

    def test_setup_skips_wrap_when_disabled(self):
        meas_idx = pd.date_range("2023-11-01", "2023-12-15", freq="h")
        sim_idx = _hourly_typical_year(1990).index
        ct = self._make_ct(meas_idx, sim_idx, auto_wrap_sim=False)
        ct.setup(verbose=False)
        assert getattr(ct.sim, "_pre_wrap_data", None) is None
        assert ct.sim.data.index.min() >= pd.Timestamp("1990-01-01")
        assert ct.sim.data.index.max() <= pd.Timestamp("1990-12-31 23:00")

    def test_setup_keeps_december_and_january_sim_rows(self):
        # Measured Dec 10 -> Jan 20 crosses New Year; the sim window around
        # Dec 25 must keep both its December and its January rows.
        meas_idx = pd.date_range("2025-12-10", "2026-01-20", freq="h")
        sim_idx = _hourly_typical_year(1990).index
        tst = self._make_ct(meas_idx, sim_idx)
        tst.setup(verbose=False)
        tst.sim.filter_time(days=30, test_date="1990-12-25")
        kept = tst.sim.data_filtered.index
        assert (kept.month == 12).any()
        assert (kept.month == 1).any()
        assert len(kept) == 30 * 24 + 1

    def test_preset_setup_on_fixture_data_wraps(self):
        # The measured fixture (Oct 9-13) has its midpoint 82 days from New
        # Year, so a real preset's setup() runs on the wrapped sim year.
        tst = CapTest.from_params(
            test_setup="e2848_default",
            meas=build_meas_default(),
            sim=build_sim_default(),
            ac_nameplate=6_000_000,
        )
        assert getattr(tst.sim, "_pre_wrap_data", None) is not None
        idx = tst.sim.data.index
        assert idx.min() == pd.Timestamp("1989-07-01 00:00")
        assert idx.max() == pd.Timestamp("1990-06-30 23:00")
        assert idx.is_monotonic_increasing
        assert not idx.has_duplicates
        assert len(idx) == len(tst.sim._pre_wrap_data)
        reg_data = tst.sim.data[list(tst.sim.regression_cols.values())]
        assert reg_data.notna().sum().gt(0).all()
        tst.sim.fit_regression(filter=False, summary=False)
        assert tst.sim.regression_results is not None

    def test_setup_with_tz_aware_meas_wraps(self):
        meas_idx = pd.date_range(
            "2025-12-10", "2026-01-20", freq="h", tz="America/Denver"
        )
        sim_idx = _hourly_typical_year(1990).index
        tst = self._make_ct(meas_idx, sim_idx)
        tst.setup(verbose=False)
        assert getattr(tst.sim, "_pre_wrap_data", None) is not None
        tst.sim.filter_time(days=30, test_date="1990-01-05")
        kept = tst.sim.data_filtered.index
        assert (kept.month == 12).any()
        assert (kept.month == 1).any()


def _centred_window(mid, half_days=15, tz=None):
    """Hourly measured index whose midpoint is exactly ``mid``."""
    mid = pd.Timestamp(mid)
    half = pd.Timedelta(days=half_days)
    return pd.date_range(mid - half, mid + half, freq="h", tz=tz)


def _wraps(meas_idx):
    """Whether ``_maybe_wrap_sim_year_end`` wraps a 1990 sim for ``meas_idx``."""
    tst = _ct_with(meas_idx, _hourly_typical_year(1990).index)
    tst._maybe_wrap_sim_year_end()
    return getattr(tst.sim, "_pre_wrap_data", None) is not None


class TestAutoWrapDetection:
    """When the measured window warrants wrapping the typical sim year.

    The rule: wrap when the measured midpoint is within 90 days of New Year,
    or when the measured window spans two calendar years.
    """

    @pytest.mark.parametrize(
        "start, end",
        [
            pytest.param("2025-12-28", "2026-01-03", id="short-week"),
            pytest.param("2025-12-17", "2026-01-16", id="30-days"),
            pytest.param("2025-12-10", "2026-01-20", id="dec10-jan20"),
            pytest.param("2025-11-15", "2026-02-15", id="nov15-feb15"),
            pytest.param("2025-11-16", "2026-02-14", id="90-days"),
            pytest.param("2025-10-20", "2026-01-02", id="asymmetric-mostly-dec"),
            pytest.param("2025-12-30", "2026-03-20", id="asymmetric-mostly-jan"),
            pytest.param("2025-08-01", "2026-01-31", id="long-aug-jan"),
            pytest.param("2025-06-01", "2026-01-10", id="long-mid-outside-band-dec"),
            pytest.param("2025-12-20", "2026-08-31", id="long-mid-outside-band-jan"),
        ],
    )
    def test_window_crossing_new_year_wraps(self, start, end):
        assert _wraps(pd.date_range(start, end, freq="h"))

    @pytest.mark.parametrize(
        "mid, expected",
        [
            pytest.param("2025-10-03 00:00", True, id="dec-side-90-days"),
            pytest.param("2025-10-02 23:00", False, id="dec-side-90-days-1-hour"),
            pytest.param("2025-11-20", True, id="dec-side-well-inside"),
            pytest.param("2026-04-01 00:00", True, id="jan-side-90-days"),
            pytest.param("2026-04-01 01:00", False, id="jan-side-90-days-1-hour"),
            pytest.param("2026-02-10", True, id="jan-side-well-inside"),
            pytest.param("2024-03-31 00:00", True, id="leap-jan-side-90-days"),
            pytest.param("2024-04-01 00:00", False, id="leap-jan-side-91-days"),
        ],
    )
    def test_midpoint_band(self, mid, expected):
        assert _wraps(_centred_window(mid)) is expected

    @pytest.mark.parametrize(
        "start, end",
        [
            pytest.param("2026-05-01", "2026-08-31", id="summer-over-90-days"),
            pytest.param("2026-06-15", "2026-07-15", id="crosses-jul-1-seam"),
            pytest.param("2026-07-20", "2026-09-10", id="late-summer"),
            pytest.param("2026-02-20", "2026-05-20", id="starts-near-year-start"),
            pytest.param("2026-08-15", "2026-11-10", id="ends-near-year-end"),
        ],
    )
    def test_mid_year_window_does_not_wrap(self, start, end):
        assert not _wraps(pd.date_range(start, end, freq="h"))

    @pytest.mark.parametrize(
        "start, end, expected",
        [
            pytest.param("2025-12-31 12:00", "2025-12-31 12:00", True, id="one-dec"),
            pytest.param("2026-07-01 12:00", "2026-07-01 12:00", False, id="one-jul"),
            pytest.param("2025-01-01", "2025-12-31 23:00", False, id="calendar-year"),
            pytest.param("2025-07-01", "2026-06-30 23:00", True, id="jul-jun-year"),
            pytest.param("2025-03-15", "2026-03-14 23:00", True, id="mar-mar-year"),
        ],
    )
    def test_single_interval_and_full_year(self, start, end, expected):
        assert _wraps(pd.date_range(start, end, freq="h")) is expected

    @pytest.mark.parametrize(
        "start, end, tz, expected",
        [
            pytest.param("2025-12-10", "2026-01-20", "America/Denver", True, id="den"),
            pytest.param("2025-12-10", "2026-01-20", "UTC", True, id="utc"),
            pytest.param("2026-05-01", "2026-07-31", "America/Denver", False, id="sum"),
        ],
    )
    def test_tz_aware_meas(self, start, end, tz, expected):
        assert _wraps(pd.date_range(start, end, freq="h", tz=tz)) is expected

    def test_midpoint_band_uses_local_wall_time(self):
        # Local midpoint 2025-10-03 00:00 is 90 days from New Year; in UTC it
        # is 2025-10-02 14:00, outside the band.
        assert _wraps(_centred_window("2025-10-03", tz="Etc/GMT-10"))
        # Local midpoint 2025-10-02 23:00 is outside; in UTC it is inside.
        assert not _wraps(_centred_window("2025-10-02 23:00", tz="Etc/GMT+10"))

    def test_year_span_uses_local_wall_time(self):
        # Ends 2026-01-01 05:00 local (2025-12-31 19:00 UTC); the midpoint is
        # outside the band, so only the local-time year span wraps it.
        meas_idx = pd.date_range(
            "2025-06-01", "2026-01-01 05:00", freq="h", tz="Etc/GMT-10"
        )
        assert _wraps(meas_idx)

    @pytest.mark.parametrize(
        "start, end",
        [
            pytest.param("2025-12-10", "2026-01-20", id="dec10-jan20"),
            pytest.param("2025-11-16", "2026-02-14", id="90-days-crossing"),
            pytest.param("2025-12-25", "2026-02-08", id="pr-45-days-crossing"),
            pytest.param("2025-12-29", "2026-01-03", id="pr-5-days-crossing"),
            pytest.param("2026-01-05", "2026-02-10", id="january"),
            pytest.param("2026-11-10", "2026-12-20", id="november-december"),
            pytest.param("2026-06-01", "2026-07-30", id="crosses-jul-1-seam"),
            pytest.param("2026-02-20", "2026-05-20", id="spring"),
        ],
    )
    def test_sim_window_matching_meas_keeps_every_row(self, start, end):
        # A sim time filter over the measured window, moved into the typical
        # year, keeps a contiguous window whichever side of either seam it is.
        meas_idx = pd.date_range(start, end, freq="h")
        tst = _ct_with(meas_idx, _hourly_typical_year(1990).index)
        tst._maybe_wrap_sim_year_end()
        mid = meas_idx[0] + (meas_idx[-1] - meas_idx[0]) / 2
        days = (meas_idx[-1] - meas_idx[0]).days // 2 * 2
        tst.sim.filter_time(days=days, test_date=mid.replace(year=1990))
        assert len(tst.sim.data_filtered) == days * 24 + 1


class TestPipelineYaml:
    def _capt(self, meas_cd_default, sim_cd_default):
        return CapTest.from_params(
            test_setup="e2848_default",
            meas=meas_cd_default,
            sim=sim_cd_default,
            ac_nameplate=6_000_000,
        )

    def test_sub_mapping_embeds_filter_pipelines(self, meas_cd_default, sim_cd_default):
        capt = self._capt(meas_cd_default, sim_cd_default)
        capt.meas.filter_irr(200, 800)
        capt.sim.filter_irr(200, 800)
        sub = capt._build_yaml_sub_mapping()
        assert sub["meas_filters"][0]["type"] == "Irradiance"
        assert sub["meas_filters"][0]["low"] == 200
        assert sub["sim_filters"][0]["type"] == "Irradiance"

    def test_no_filters_omits_pipeline_keys(self, meas_cd_default, sim_cd_default):
        capt = self._capt(meas_cd_default, sim_cd_default)
        sub = capt._build_yaml_sub_mapping()
        assert "meas_filters" not in sub
        assert "sim_filters" not in sub

    def test_rep_cond_step_keeps_overrides_rep_conditions(
        self, meas_cd_default, sim_cd_default
    ):
        """The override is part of the setup's identity, so it is written
        even when a RepCond step carries the reporting-condition arguments."""
        capt = self._capt(meas_cd_default, sim_cd_default)
        capt.rep_conditions = {"func": {"poa": "mean"}}
        capt.rep_cond(which="meas")  # creates a RepCond step in meas.filters
        sub = capt._build_yaml_sub_mapping()
        assert any(d["type"] == "RepCond" for d in sub["meas_filters"])
        assert sub["overrides"]["rep_conditions"]["func"]["poa"] == "mean"

    def test_rep_conditions_kept_without_rep_cond_step(
        self, meas_cd_default, sim_cd_default
    ):
        capt = self._capt(meas_cd_default, sim_cd_default)
        capt.rep_conditions = {"func": {"poa": "mean"}}
        sub = capt._build_yaml_sub_mapping()
        assert sub["overrides"]["rep_conditions"]["func"]["poa"] == "mean"

    def test_from_mapping_stores_pending_and_run_test_replays(
        self, tmp_path, meas_cd_default, sim_cd_default
    ):
        meas_file = tmp_path / "meas.csv"
        meas_file.write_text("x")
        sim_file = tmp_path / "sim.csv"
        sim_file.write_text("x")
        sub = {
            "test_setup": "e2848_default",
            "meas_path": str(meas_file),
            "sim_path": str(sim_file),
            "meas_filters": [
                {
                    "type": "Irradiance",
                    "low": 200,
                    "high": 800,
                    "ref_val": None,
                    "col_name": None,
                    "custom_name": None,
                }
            ],
            "sim_filters": [
                {
                    "type": "Irradiance",
                    "low": 200,
                    "high": 800,
                    "ref_val": None,
                    "col_name": None,
                    "custom_name": None,
                }
            ],
        }
        capt = CapTest.from_mapping(
            sub,
            meas_loader=MagicMock(return_value=meas_cd_default),
            sim_loader=MagicMock(return_value=sim_cd_default),
        )
        # Nothing replayed at load: pipelines are stored pending.
        assert capt.meas.filters == [] and capt.sim.filters == []
        assert [d["type"] for d in capt.meas_filters_pending] == ["Irradiance"]
        assert [d["type"] for d in capt.sim_filters_pending] == ["Irradiance"]
        # Per-side run_test replays and consumes each side's pending config.
        capt.run_test(side="meas")
        capt.run_test(side="sim")
        assert [type(s).__name__ for s in capt.meas.filters] == ["Irradiance"]
        assert [type(s).__name__ for s in capt.sim.filters] == ["Irradiance"]
        assert capt.meas_filters_pending == [] and capt.sim_filters_pending == []

    def test_to_yaml_from_yaml_file_roundtrip(
        self, tmp_path, meas_cd_default, sim_cd_default
    ):
        """End-to-end: filters written by to_yaml land as pending pipelines
        on from_yaml and are applied by run_test."""
        capt = self._capt(meas_cd_default, sim_cd_default)
        clean_meas, clean_sim = capt.meas.copy(), capt.sim.copy()  # pre-filter
        capt.meas.filter_irr(200, 800)
        capt.sim.filter_irr(200, 800)
        capt._meas_path = str(tmp_path / "meas.csv")
        capt._sim_path = str(tmp_path / "sim.csv")
        path = tmp_path / "config.yaml"
        capt.to_yaml(path)

        reloaded = CapTest.from_yaml(
            path,
            meas_loader=MagicMock(return_value=clean_meas),
            sim_loader=MagicMock(return_value=clean_sim),
        )
        assert reloaded.meas.filters == [] and reloaded.sim.filters == []
        assert [d["type"] for d in reloaded.meas_filters_pending] == ["Irradiance"]
        assert [d["type"] for d in reloaded.sim_filters_pending] == ["Irradiance"]
        reloaded.run_test(side="meas")
        reloaded.run_test(side="sim")
        assert [type(s).__name__ for s in reloaded.meas.filters] == ["Irradiance"]
        assert [type(s).__name__ for s in reloaded.sim.filters] == ["Irradiance"]

    def test_file_roundtrip_with_rep_cond_step_reconstitutes_rc(
        self, tmp_path, meas_cd_default, sim_cd_default
    ):
        """A RepCond step round-trips and recomputes rc when run_test replays
        the pending pipeline; overrides.rep_conditions in the file is not
        applied on top of it."""
        capt = self._capt(meas_cd_default, sim_cd_default)
        clean_meas, clean_sim = capt.meas.copy(), capt.sim.copy()
        capt.rep_conditions = {"func": {"poa": "mean"}}
        capt.rep_cond(which="meas")  # creates a RepCond step on meas
        capt._meas_path = str(tmp_path / "meas.csv")
        capt._sim_path = str(tmp_path / "sim.csv")
        path = tmp_path / "config.yaml"
        capt.to_yaml(path)

        reloaded = CapTest.from_yaml(
            path,
            meas_loader=MagicMock(return_value=clean_meas),
            sim_loader=MagicMock(return_value=clean_sim),
        )
        assert reloaded.rc is None  # computed source: nothing seeded at load
        reloaded.run_test()
        assert any(type(s).__name__ == "RepCond" for s in reloaded.meas.filters)
        assert reloaded.meas.rc is not None
        # The test-level ct.rc is reconstituted from the replayed RepCond step.
        assert reloaded.rc is not None
        assert reloaded.rc_source == "meas"

    def test_from_mapping_partial_stores_pending_without_setup(
        self, tmp_path, meas_cd_default, recwarn
    ):
        """Partial CapTest (only meas) can't run setup(); serialized pipelines
        are stored pending — never dropped, no warning needed."""
        meas_file = tmp_path / "meas.csv"
        meas_file.write_text("x")
        sub = {
            "test_setup": "e2848_default",
            "meas_path": str(meas_file),
            "meas_filters": [
                {
                    "type": "Irradiance",
                    "low": 200,
                    "high": 800,
                    "ref_val": None,
                    "col_name": None,
                    "custom_name": None,
                }
            ],
        }
        capt = CapTest.from_mapping(
            sub, meas_loader=MagicMock(return_value=meas_cd_default)
        )
        assert capt.resolved_setup is None
        assert [d["type"] for d in capt.meas_filters_pending] == ["Irradiance"]
        assert not any("were not applied" in str(w.message) for w in recwarn)


class TestTestRc:
    """CapTest.rc storage, _set_rc write point, and source-change warning."""

    def _rc_df(self, poa=800.0):
        return pd.DataFrame({"poa": [poa], "t_amb": [25.0], "w_vel": [2.0]})

    def test_rc_defaults_none_and_source_meas(self):
        ct = CapTest()
        assert ct.rc is None
        assert ct.rc_source == "meas"
        assert ct._loading is False

    def test_set_rc_first_set_is_silent_and_records_source(self, recwarn):
        ct = CapTest()
        df = self._rc_df()
        ct._set_rc(df, "sim")
        assert ct.rc is df
        assert ct.rc_source == "sim"
        assert len(recwarn) == 0

    def test_set_rc_same_source_is_silent(self, recwarn):
        ct = CapTest()
        ct._set_rc(self._rc_df(), "meas")
        ct._set_rc(self._rc_df(810.0), "meas")
        assert ct.rc_source == "meas"
        assert len(recwarn) == 0

    def test_set_rc_source_change_warns(self):
        ct = CapTest()
        ct._set_rc(self._rc_df(), "meas")
        with pytest.warns(UserWarning, match="rc_source changed from 'meas' to 'sim'"):
            ct._set_rc(self._rc_df(), "sim")
        assert ct.rc_source == "sim"

    def test_set_rc_warn_false_suppresses(self, recwarn):
        ct = CapTest()
        ct._set_rc(self._rc_df(), "meas")
        ct._set_rc(self._rc_df(), "manual", warn=False)
        assert ct.rc_source == "manual"
        assert len(recwarn) == 0

    def test_rc_source_accepts_manual(self):
        ct = CapTest()
        ct.rc_source = "manual"  # must not raise (Selector now allows it)
        assert ct.rc_source == "manual"

    def test_rc_source_accepts_none(self):
        ct = CapTest()
        ct.rc_source = None
        assert ct.rc_source is None


class TestClearRc:
    """``CapTest.clear_rc``: drop the test RC and its provenance."""

    _hand_sequenced = TestRunTest._hand_sequenced

    def test_clear_rc_clears_rc_and_source(self, ct_default, recwarn):
        self._hand_sequenced(ct_default)
        meas_rc = ct_default.meas.rc.copy()
        n_filters = len(ct_default.meas.filters)
        recwarn.clear()
        ct_default.clear_rc()
        assert ct_default.rc is None
        assert ct_default.rc_source is None
        assert not [w for w in recwarn if issubclass(w.category, UserWarning)]
        pd.testing.assert_frame_equal(ct_default.meas.rc, meas_rc)
        assert len(ct_default.meas.filters) == n_filters

    def test_rep_irr_after_clear_rc_raises(self, ct_default):
        self._hand_sequenced(ct_default)
        ct_default.clear_rc()
        with pytest.raises(ValueError, match="test reporting conditions"):
            ct_default.meas.filter_irr(0.5, 1.5, ref_val="rep_irr")

    def test_rc_after_clear_rc_recomputes_silently(self, ct_default):
        self._hand_sequenced(ct_default)
        ct_default.clear_rc()
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            ct_default.rep_cond("sim")
        assert ct_default.rc_source == "sim"
        assert ct_default.rc is not None

    def test_clear_rc_discards_pending_manual_rc(
        self, meas_cd_default, sim_cd_default, tmp_path
    ):
        sub, loaders = TestManualRcStaging._build(
            self, meas_cd_default, sim_cd_default, tmp_path
        )
        tst = CapTest.from_mapping(sub, run_setup=False, **loaders)
        tst.clear_rc()
        tst.setup()
        assert tst.rc is None
        assert tst.rc_source is None

    def test_clear_rc_round_trips_rc_source_none(
        self, meas_cd_default, sim_cd_default, tmp_path
    ):
        sub, loaders = TestManualRcStaging._build(
            self, meas_cd_default, sim_cd_default, tmp_path
        )
        tst = CapTest.from_mapping(sub, **loaders)
        tst.clear_rc()
        sub2 = tst.to_mapping()
        assert sub2["rc_source"] is None
        assert "reporting_conditions_values" not in sub2
        tst2 = CapTest.from_mapping(sub2, run_setup=False, **loaders)
        assert tst2.rc_source is None

        path = tmp_path / "cleared.yaml"
        tst.to_yaml(path)
        assert yaml.safe_load(path.read_text())["captest"]["rc_source"] is None
        tst3 = CapTest.from_yaml(path, **loaders)
        assert tst3.rc_source is None
        assert tst3.rc is None


class TestManualRc:
    """The public ct.rc = df manual-override setter (rc_source='manual')."""

    def _full_rc(self, poa=805.0):
        return pd.DataFrame({"poa": [poa], "t_amb": [25.0], "w_vel": [2.0]})

    def test_set_rc_dataframe_sets_manual_source(self, ct_default):
        df = self._full_rc()
        ct_default.rc = df
        assert ct_default.rc_source == "manual"
        assert ct_default.rc["poa"].iloc[0] == pytest.approx(805.0)

    def test_set_rc_accepts_dict(self, ct_default):
        ct_default.rc = {"poa": 700.0, "t_amb": 20.0, "w_vel": 1.5}
        assert ct_default.rc_source == "manual"
        assert ct_default.rc["poa"].iloc[0] == pytest.approx(700.0)

    def test_set_rc_accepts_series(self, ct_default):
        ct_default.rc = pd.Series({"poa": 650.0, "t_amb": 18.0, "w_vel": 1.0})
        assert ct_default.rc_source == "manual"
        assert ct_default.rc["poa"].iloc[0] == pytest.approx(650.0)

    def test_set_rc_preserves_extra_columns(self, ct_default):
        ct_default.rc = {"poa": 805.0, "t_amb": 25.0, "w_vel": 2.0, "note": 1.0}
        assert "note" in ct_default.rc.columns

    def test_set_rc_series_preserves_extra_columns(self, ct_default):
        """Extra fields survive the Series -> one-row DataFrame coercion."""
        s = pd.Series({"poa": 805.0, "t_amb": 25.0, "w_vel": 2.0, "note": 9.0})
        ct_default.rc = s
        assert "note" in ct_default.rc.columns
        assert ct_default.rc["note"].iloc[0] == pytest.approx(9.0)

    def test_required_vars_are_unwrapped_interaction_components(self, ct_default):
        """Coverage keys off RHS *component* variables (poa, t_amb, w_vel), not
        the I(...) interaction terms, for the default formula. Guards against a
        parse_regression_formula change silently weakening validation."""
        _, rhs = util.parse_regression_formula(ct_default.meas.regression_formula)
        assert sorted(rhs) == ["poa", "t_amb", "w_vel"]
        # A df with only the component vars (no I(poa*poa) columns) is accepted.
        ct_default.rc = {"poa": 805.0, "t_amb": 25.0, "w_vel": 2.0}
        assert ct_default.rc_source == "manual"

    def test_set_rc_multirow_raises(self, ct_default):
        """A multi-row DataFrame is rejected with a clear error at set time."""
        df = pd.DataFrame(
            {"poa": [805.0, 810.0], "t_amb": [25.0, 26.0], "w_vel": [2.0, 2.1]}
        )
        with pytest.raises(ValueError, match="single row"):
            ct_default.rc = df

    def test_set_rc_missing_rhs_var_raises_listing_names(self, ct_default):
        with pytest.raises(ValueError, match=r"missing required regression"):
            ct_default.rc = pd.DataFrame({"poa": [805.0]})

    def test_set_rc_missing_var_message_names_the_missing(self, ct_default):
        with pytest.raises(ValueError) as exc:
            ct_default.rc = {"poa": 805.0, "t_amb": 25.0}  # w_vel missing
        assert "w_vel" in str(exc.value)

    def test_set_rc_requires_meas_and_sim(self):
        ct = CapTest()  # bare, no meas/sim
        with pytest.raises(RuntimeError, match="meas"):
            ct.rc = pd.DataFrame({"poa": [805.0], "t_amb": [25.0], "w_vel": [2.0]})

    def test_set_rc_without_setup_when_formula_present(
        self, meas_cd_default, sim_cd_default
    ):
        """ts.rc = df works on a bare CapTest (no setup) when meas/sim carry a
        regression formula — the 'prepare each CapData, then wrap them' flow."""
        ct = CapTest(meas=meas_cd_default, sim=sim_cd_default)
        assert ct.resolved_setup is None  # setup() not run
        ct.rc = pd.DataFrame({"poa": [805.0], "t_amb": [25.0], "w_vel": [2.0]})
        assert ct.rc_source == "manual"
        assert ct.rc["poa"].iloc[0] == pytest.approx(805.0)

    def test_set_rc_requires_regression_formula(self, meas_cd_default, sim_cd_default):
        """A missing regression formula on a member is a clear RuntimeError."""
        ct = CapTest(meas=meas_cd_default, sim=sim_cd_default)
        ct.meas.regression_formula = None
        with pytest.raises(RuntimeError, match="regression formula"):
            ct.rc = pd.DataFrame({"poa": [805.0], "t_amb": [25.0], "w_vel": [2.0]})

    def test_set_rc_formula_mismatch_raises(self, ct_default):
        ct_default.sim.regression_formula = "power ~ poa"
        with pytest.raises(ValueError, match="different regression formulas"):
            ct_default.rc = self._full_rc()

    def test_set_rc_bad_type_raises(self, ct_default):
        with pytest.raises(TypeError, match="DataFrame"):
            ct_default.rc = [805.0, 25.0, 2.0]

    def test_set_rc_first_set_is_silent(self, ct_default, recwarn):
        ct_default.rc = self._full_rc()
        assert len(recwarn) == 0

    def test_set_rc_over_computed_source_warns(self, ct_default):
        ct_default._set_rc(self._full_rc(), "meas")  # seed a computed source
        with pytest.warns(UserWarning, match="changed from 'meas' to 'manual'"):
            ct_default.rc = self._full_rc(810.0)

    def test_set_rc_over_manual_is_silent(self, ct_default, recwarn):
        ct_default.rc = self._full_rc()  # first -> manual (silent)
        ct_default.rc = self._full_rc(810.0)  # manual -> manual (silent)
        assert len(recwarn) == 0


class TestRepCondSync:
    """cd.rep_cond updates ct.rc (last-writer-wins); standalone is unaffected."""

    def test_meas_rep_cond_sets_ct_rc_from_meas(self, ct_default):
        ct_default.meas.rep_cond()
        assert ct_default.rc_source == "meas"
        assert ct_default.rc is not None
        assert ct_default.rc["poa"].iloc[0] == pytest.approx(
            ct_default.meas.rc["poa"].iloc[0]
        )

    def test_meas_rep_cond_first_set_is_silent(self, ct_default, recwarn):
        ct_default.meas.rep_cond()
        assert not any("rc_source changed" in str(w.message) for w in recwarn)

    def test_sim_rep_cond_after_meas_flips_source_and_warns(self, ct_default):
        ct_default.meas.rep_cond()
        with pytest.warns(UserWarning, match="changed from 'meas' to 'sim'"):
            ct_default.sim.rep_cond()
        assert ct_default.rc_source == "sim"
        assert ct_default.rc["poa"].iloc[0] == pytest.approx(
            ct_default.sim.rc["poa"].iloc[0]
        )

    def test_same_source_recompute_is_silent(self, ct_default, recwarn):
        ct_default.meas.rep_cond()
        ct_default.meas.filter_irr(200, 800)
        ct_default.meas.rep_cond()  # still 'meas' -> no source-change warning
        assert ct_default.rc_source == "meas"
        assert not any("rc_source changed" in str(w.message) for w in recwarn)

    def test_ct_rc_is_a_copy_not_aliased(self, ct_default):
        ct_default.meas.rep_cond()
        # Mutating meas.rc must not change ct.rc.
        ct_default.meas.rc.loc[ct_default.meas.rc.index[0], "poa"] = -999.0
        assert ct_default.rc["poa"].iloc[0] != -999.0

    def test_standalone_rep_cond_does_not_sync_or_warn(self, pvsyst, recwarn):
        assert pvsyst._captest is None
        pvsyst.filter_irr(200, 800)
        pvsyst.rep_cond()  # must not raise (the _captest guard) and not warn
        assert pvsyst.rc is not None
        assert not any("rc_source changed" in str(w.message) for w in recwarn)

    def test_rep_cond_freq_does_not_sync_to_ct_rc(self, ct_default):
        """rep_cond_freq is intentionally NOT synced: it can produce a multi-row
        seasonal RC that a single-row ct.rc cannot hold, and it sets self.rc on a
        path that bypasses _calc_rep_cond. It must leave ct.rc/rc_source alone."""
        ct_default.meas.rep_cond_freq(freq="ME")
        assert ct_default.meas.rc is not None  # member CapData rc is set
        assert ct_default.rc is None  # test rc untouched
        assert ct_default.rc_source == "meas"  # default, unchanged

    def test_ct_rep_cond_default_which_follows_rc_source(self, ct_default, recwarn):
        ct_default.sim.rep_cond()  # rc_source -> 'sim'
        ct_default.rep_cond()  # which=None -> should pick 'sim'
        assert ct_default.rc_source == "sim"
        # If the default had picked 'meas', this would flip+warn.
        assert not any("rc_source changed" in str(w.message) for w in recwarn)

    def test_ct_rep_cond_explicit_which_sim(self, ct_default):
        ct_default.rep_cond("sim")
        assert ct_default.rc_source == "sim"
        assert ct_default.rc is not None

    def test_ct_rep_cond_default_which_meas_when_rc_source_manual(self, ct_default):
        # Seed a manual source, then default rep_cond should fall back to 'meas'.
        ct_default.rc = pd.DataFrame({"poa": [800.0], "t_amb": [25.0], "w_vel": [2.0]})
        assert ct_default.rc_source == "manual"
        ct_default.rep_cond()  # which=None, rc_source='manual' -> 'meas'
        assert ct_default.rc_source == "meas"


class TestManualRcSerialization:
    """to_yaml serializes manual RC values; computed RC is not value-serialized."""

    def _capt(self, meas_cd_default, sim_cd_default):
        return CapTest.from_params(
            test_setup="e2848_default",
            meas=meas_cd_default,
            sim=sim_cd_default,
            ac_nameplate=6_000_000,
        )

    def test_manual_rc_serializes_native_values(self, meas_cd_default, sim_cd_default):
        capt = self._capt(meas_cd_default, sim_cd_default)
        capt.rc = pd.DataFrame({"poa": [805.0], "t_amb": [25.0], "w_vel": [2.0]})
        sub = capt._build_yaml_sub_mapping()
        assert sub["rc_source"] == "manual"
        vals = sub["reporting_conditions_values"]
        assert vals["poa"] == pytest.approx(805.0)
        assert {"poa", "t_amb", "w_vel"} <= set(vals)
        # Values must be native python types so yaml.safe_dump can represent them.
        assert type(vals["poa"]) is float

    def test_computed_rc_omits_values(self, meas_cd_default, sim_cd_default):
        capt = self._capt(meas_cd_default, sim_cd_default)
        capt.rep_cond(which="meas")  # rc_source='meas' (computed)
        sub = capt._build_yaml_sub_mapping()
        assert sub["rc_source"] == "meas"
        assert "reporting_conditions_values" not in sub

    def test_no_rc_omits_values(self, meas_cd_default, sim_cd_default):
        capt = self._capt(meas_cd_default, sim_cd_default)
        sub = capt._build_yaml_sub_mapping()
        assert "reporting_conditions_values" not in sub

    def test_manual_rc_keeps_overrides_rep_conditions(
        self, meas_cd_default, sim_cd_default
    ):
        """A manual rc_source serializes reporting_conditions_values as the
        authoritative RC and still writes overrides.rep_conditions, which is
        part of the resolved setup's identity."""
        capt = self._capt(meas_cd_default, sim_cd_default)
        capt.rep_conditions = {"func": {"poa": "mean"}}
        capt.rc = pd.DataFrame({"poa": [805.0], "t_amb": [25.0], "w_vel": [2.0]})
        sub = capt._build_yaml_sub_mapping()
        assert "reporting_conditions_values" in sub
        assert sub["overrides"]["rep_conditions"]["func"]["poa"] == "mean"


class TestRcOwnershipRoundTrip:
    """to_yaml/from_yaml round-trips of the single test RC across sources."""

    def _capt(self, meas_cd_default, sim_cd_default, **kw):
        return CapTest.from_params(
            test_setup="e2848_default",
            meas=meas_cd_default,
            sim=sim_cd_default,
            ac_nameplate=6_000_000,
            **kw,
        )

    def _roundtrip(self, capt, tmp_path, clean_meas, clean_sim):
        capt._meas_path = str(tmp_path / "meas.csv")
        capt._sim_path = str(tmp_path / "sim.csv")
        path = tmp_path / "config.yaml"
        capt.to_yaml(path, merge_into_existing=False)
        return CapTest.from_yaml(
            path,
            meas_loader=MagicMock(return_value=clean_meas),
            sim_loader=MagicMock(return_value=clean_sim),
        )

    def test_roundtrip_computed_meas_recomputes_ct_rc(
        self, tmp_path, meas_cd_default, sim_cd_default
    ):
        capt = self._capt(meas_cd_default, sim_cd_default)
        clean_meas, clean_sim = capt.meas.copy(), capt.sim.copy()
        capt.meas.filter_irr(200, 800)
        capt.rep_cond(which="meas")
        expected_poa = capt.rc["poa"].iloc[0]

        reloaded = self._roundtrip(capt, tmp_path, clean_meas, clean_sim)
        assert reloaded.rc is None  # nothing replayed at load
        reloaded.run_test()

        assert reloaded.rc_source == "meas"
        assert reloaded.rc is not None
        assert reloaded.rc["poa"].iloc[0] == pytest.approx(expected_poa)

    def test_roundtrip_manual_rc_restores_values(
        self, tmp_path, meas_cd_default, sim_cd_default
    ):
        capt = self._capt(meas_cd_default, sim_cd_default)
        clean_meas, clean_sim = capt.meas.copy(), capt.sim.copy()
        capt.rc = pd.DataFrame({"poa": [805.0], "t_amb": [25.0], "w_vel": [2.0]})

        reloaded = self._roundtrip(capt, tmp_path, clean_meas, clean_sim)

        assert reloaded.rc_source == "manual"
        assert reloaded.rc["poa"].iloc[0] == pytest.approx(805.0)

    def test_roundtrip_rep_cond_step_keeps_setup_identity(
        self, tmp_path, meas_cd_default, sim_cd_default
    ):
        """A rep_conditions override beside a RepCond step survives the round
        trip (same resolved setup and digest) and is not applied a second
        time: replay yields one RepCond step and the same rc."""
        capt = self._capt(
            meas_cd_default, sim_cd_default, rep_conditions={"func": {"poa": "perc_50"}}
        )
        clean_meas, clean_sim = capt.meas.copy(), capt.sim.copy()
        capt.rep_cond(which="meas")
        expected_rc = capt.rc.copy()

        reloaded = self._roundtrip(capt, tmp_path, clean_meas, clean_sim)
        assert reloaded.resolved_setup.rep_conditions.func["poa"] == "perc_50"
        assert reloaded.resolved_setup == capt.resolved_setup
        assert (
            reloaded.resolved_setup.content_digest()
            == capt.resolved_setup.content_digest()
        )
        assert reloaded.rc is None
        reloaded.run_test()
        rep_cond_steps = [
            s for s in reloaded.meas.filters if type(s).__name__ == "RepCond"
        ]
        assert len(rep_cond_steps) == 1
        pd.testing.assert_frame_equal(reloaded.rc, expected_rc)

    def test_roundtrip_manual_rc_keeps_setup_identity(
        self, tmp_path, meas_cd_default, sim_cd_default
    ):
        """A rep_conditions override beside a manual rc survives the round
        trip, and the manual rc (not a recomputed one) is restored."""
        capt = self._capt(
            meas_cd_default, sim_cd_default, rep_conditions={"func": {"poa": "perc_50"}}
        )
        clean_meas, clean_sim = capt.meas.copy(), capt.sim.copy()
        capt.rc = pd.DataFrame({"poa": [805.0], "t_amb": [25.0], "w_vel": [2.0]})

        reloaded = self._roundtrip(capt, tmp_path, clean_meas, clean_sim)
        assert reloaded.resolved_setup == capt.resolved_setup
        assert (
            reloaded.resolved_setup.content_digest()
            == capt.resolved_setup.content_digest()
        )
        assert reloaded.rc_source == "manual"
        assert reloaded.rc["poa"].iloc[0] == pytest.approx(805.0)
        assert reloaded.meas.filters == [] and reloaded.sim.filters == []

    def test_roundtrip_rc_source_sim_replays_sim_first(
        self, tmp_path, meas_cd_default, sim_cd_default
    ):
        # The OTHER side (meas) carries the rep_irr filter; sim is the source.
        # This fails under a fixed meas-before-sim replay order in run_test.
        capt = self._capt(meas_cd_default, sim_cd_default, rc_source="sim")
        clean_meas, clean_sim = capt.meas.copy(), capt.sim.copy()
        capt.sim.filter_irr(200, 800)
        capt.rep_cond(which="sim")  # ct.rc from sim, rc_source='sim'
        capt.meas.filter_irr(0.8, 1.2, ref_val="rep_irr")  # anchors on sim rep irr

        reloaded = self._roundtrip(capt, tmp_path, clean_meas, clean_sim)
        reloaded.run_test()

        assert reloaded.rc_source == "sim"
        meas_irr = [
            s for s in reloaded.meas.filters if type(s).__name__ == "Irradiance"
        ][-1]
        assert meas_irr.ref_val_resolved == pytest.approx(reloaded.rc["poa"].iloc[0])

    def test_load_stores_pending_and_stays_silent(
        self, tmp_path, meas_cd_default, sim_cd_default, recwarn
    ):
        capt = self._capt(meas_cd_default, sim_cd_default)
        clean_meas, clean_sim = capt.meas.copy(), capt.sim.copy()
        capt.rep_cond(which="sim")  # sim RepCond step (rc_source -> 'sim')
        capt.rep_cond(which="meas")  # meas RepCond step (rc_source -> 'meas')
        assert capt.rc_source == "meas"
        recwarn.clear()

        reloaded = self._roundtrip(capt, tmp_path, clean_meas, clean_sim)

        # Nothing replayed at load: rc_source comes from the config scalar,
        # both RepCond-carrying pipelines are held pending, rc is unseeded.
        assert reloaded.rc_source == "meas"
        assert reloaded.rc is None
        assert reloaded.meas.filters == [] and reloaded.sim.filters == []
        # No source-change warning during load (the dual-RepCond ambiguity
        # warning is expected instead).
        assert not any("rc_source changed" in str(w.message) for w in recwarn)
        assert any("ambiguous" in str(w.message) for w in recwarn)

    def test_corrupted_manual_rc_in_yaml_raises_on_load(
        self, tmp_path, meas_cd_default, sim_cd_default
    ):
        """from_yaml with a corrupted manual RC (missing required RHS variable)
        must raise ValueError at load time, not silently succeed and fail later
        at predict/rep_irr."""
        capt = self._capt(meas_cd_default, sim_cd_default)
        clean_meas, clean_sim = capt.meas.copy(), capt.sim.copy()
        capt.rc = pd.DataFrame({"poa": [805.0], "t_amb": [25.0], "w_vel": [2.0]})
        capt._meas_path = str(tmp_path / "meas.csv")
        capt._sim_path = str(tmp_path / "sim.csv")
        path = tmp_path / "config.yaml"
        capt.to_yaml(path, merge_into_existing=False)

        # Hand-edit: drop w_vel from reporting_conditions_values to simulate
        # a corrupted or hand-edited YAML file.
        with open(path) as f:
            doc = yaml.safe_load(f)
        del doc["captest"]["reporting_conditions_values"]["w_vel"]
        with open(path, "w") as f:
            yaml.safe_dump(doc, f)

        with pytest.raises(ValueError, match="missing required regression"):
            CapTest.from_yaml(
                path,
                meas_loader=MagicMock(return_value=clean_meas),
                sim_loader=MagicMock(return_value=clean_sim),
            )


class TestRcStalenessWarning:
    """_set_rc warns once on RC-changing writes, naming stale rep_irr steps."""

    def _ct_with_rc_band(self, ct_default):
        """Full canonical run: rep_cond on meas, rc-band filter on sim."""
        ct_default.meas.filter_irr(400, 1400)
        ct_default.rep_cond("meas")
        ct_default.sim.filter_irr(0.8, 1.2, ref_val="rep_irr")
        return ct_default

    def test_same_source_recompute_warns_about_other_side(self, ct_default):
        ct = self._ct_with_rc_band(ct_default)
        # Narrow the meas data so the recomputed RC changes.
        ct.meas.filter_time(start="1990-10-10", end="1990-10-11 23:55")
        with pytest.warns(UserWarning, match="must be re-run"):
            ct.rep_cond("meas")

    def test_same_source_recompute_warning_names_the_stale_step(self, ct_default):
        ct = self._ct_with_rc_band(ct_default)
        ct.meas.filter_time(start="1990-10-10", end="1990-10-11 23:55")
        with pytest.warns(UserWarning, match=r"sim\.filters\[\d+\] \(Irradiance\)"):
            ct.rep_cond("meas")

    def test_unchanged_rc_recompute_is_silent(self, ct_default):
        ct = self._ct_with_rc_band(ct_default)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ct.rep_cond("meas")  # identical inputs -> identical RC

    def test_manual_assignment_merges_source_and_staleness(self, ct_default):
        ct = self._ct_with_rc_band(ct_default)
        new_rc = ct.rc.copy()
        new_rc.iloc[0, 0] = new_rc.iloc[0, 0] + 100
        with pytest.warns(UserWarning) as rec:
            ct.rc = new_rc
        assert len(rec) == 1
        msg = str(rec[0].message)
        assert "rc_source changed" in msg and "must be re-run" in msg

    def test_pending_side_is_excluded(self, ct_default):
        ct = self._ct_with_rc_band(ct_default)
        ct._rc_pending_sides = {"sim"}
        try:
            ct.meas.filter_time(start="1990-10-10", end="1990-10-11 23:55")
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                ct.rep_cond("meas")
        finally:
            ct._rc_pending_sides = set()

    def test_self_val_alias_detected(self, ct_default):
        ct = ct_default
        ct.meas.filter_irr(400, 1400)
        ct.rep_cond("meas")
        ct.sim.filter_irr(0.8, 1.2, ref_val="self_val")
        ct.meas.filter_time(start="1990-10-10", end="1990-10-11 23:55")
        with pytest.warns(UserWarning, match="must be re-run"):
            ct.rep_cond("meas")

    def test_load_path_stays_silent(self, ct_default, recwarn):
        """warn=False (the _loading config-replay path) suppresses everything."""
        ct = self._ct_with_rc_band(ct_default)
        new_rc = ct.rc.copy()
        new_rc.iloc[0, 0] = new_rc.iloc[0, 0] + 100
        recwarn.clear()
        ct._set_rc(new_rc, "manual", warn=False)
        assert len(recwarn) == 0


class TestDualRepCondLoadWarning:
    """from_mapping warns when both pipelines carry RepCond under a computed
    rc_source."""

    def test_from_mapping_warns_on_dual_repcond(self, ct_default, tmp_path):
        clean_meas, clean_sim = ct_default.meas.copy(), ct_default.sim.copy()
        ct_default.meas.filter_irr(400, 1400)
        ct_default.rep_cond("meas")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ct_default.sim.rep_cond()  # RepCond now in BOTH pipelines
        ct_default._meas_path = str(tmp_path / "meas.csv")
        ct_default._sim_path = str(tmp_path / "sim.csv")
        path = tmp_path / "dual.yaml"
        ct_default.to_yaml(path)
        with pytest.warns(UserWarning, match="ambiguous"):
            CapTest.from_yaml(
                path,
                meas_loader=MagicMock(return_value=clean_meas),
                sim_loader=MagicMock(return_value=clean_sim),
            )

    def test_single_repcond_load_emits_no_dual_warning(
        self, ct_default, tmp_path, recwarn
    ):
        clean_meas, clean_sim = ct_default.meas.copy(), ct_default.sim.copy()
        ct_default.meas.filter_irr(400, 1400)
        ct_default.rep_cond("meas")
        ct_default._meas_path = str(tmp_path / "meas.csv")
        ct_default._sim_path = str(tmp_path / "sim.csv")
        path = tmp_path / "single.yaml"
        ct_default.to_yaml(path)
        recwarn.clear()
        CapTest.from_yaml(
            path,
            meas_loader=MagicMock(return_value=clean_meas),
            sim_loader=MagicMock(return_value=clean_sim),
        )
        assert not any("ambiguous" in str(w.message) for w in recwarn)

    def test_dual_repcond_warns_even_without_setup(self, tmp_path, meas_cd_default):
        """The ambiguity warning scans the serialized configs, so it fires at
        load even when setup() cannot run (only one side loaded)."""
        meas_file = tmp_path / "meas.csv"
        meas_file.write_text("x")
        sub = {
            "test_setup": "e2848_default",
            "meas_path": str(meas_file),
            "meas_filters": [{"type": "RepCond"}],
            "sim_filters": [{"type": "RepCond"}],
        }
        with pytest.warns(UserWarning, match="ambiguous"):
            capt = CapTest.from_mapping(
                sub, meas_loader=MagicMock(return_value=meas_cd_default)
            )
        assert capt.resolved_setup is None


class TestLifecycleStaging:
    """Spec R1/R2: load stores pipelines pending; run_test replays them."""

    def _build(self, meas_cd_default, sim_cd_default, tmp_path):
        """Build a computed-source mapping with applied chains (RepCond on
        meas) plus loaders that return clean CapData copies."""
        clean_meas = meas_cd_default.copy()
        clean_sim = sim_cd_default.copy()
        capt = CapTest.from_params(
            test_setup="e2848_default",
            meas=meas_cd_default,
            sim=sim_cd_default,
            ac_nameplate=6_000_000,
        )
        capt.meas.filter_irr(400, 1400)
        capt.rep_cond("meas")
        capt.sim.filter_irr(400, 1400)
        capt._meas_path = str(tmp_path / "meas.csv")
        capt._sim_path = str(tmp_path / "sim.csv")
        sub = capt.to_mapping()
        loaders = {
            "meas_loader": MagicMock(return_value=clean_meas),
            "sim_loader": MagicMock(return_value=clean_sim),
        }
        return sub, loaders

    def test_from_mapping_stores_pending_and_does_not_replay(
        self, meas_cd_default, sim_cd_default, tmp_path
    ):
        sub, loaders = self._build(meas_cd_default, sim_cd_default, tmp_path)
        ct2 = CapTest.from_mapping(sub, **loaders)
        assert ct2.meas.filters == [] and ct2.sim.filters == []
        assert [d["type"] for d in ct2.meas_filters_pending] == [
            d["type"] for d in sub["meas_filters"]
        ]
        assert [d["type"] for d in ct2.sim_filters_pending] == [
            d["type"] for d in sub["sim_filters"]
        ]
        assert ct2.rc is None  # computed source
        assert ct2.resolved_setup is not None  # setup DID run

    def test_run_setup_false_loads_only(
        self, meas_cd_default, sim_cd_default, tmp_path
    ):
        sub, loaders = self._build(meas_cd_default, sim_cd_default, tmp_path)
        ct2 = CapTest.from_mapping(sub, run_setup=False, **loaders)
        assert ct2.resolved_setup is None
        assert ct2.meas.regression_cols in (None, {})
        assert ct2.meas._captest is None
        assert ct2.meas_filters_pending  # still stored

    def test_run_test_replays_pending_once_and_consumes(
        self, meas_cd_default, sim_cd_default, tmp_path, monkeypatch
    ):
        sub, loaders = self._build(meas_cd_default, sim_cd_default, tmp_path)
        ct2 = CapTest.from_mapping(sub, **loaders)
        calls = []
        orig = CapData.run_pipeline

        def counting(self, cfg):
            calls.append(len(cfg))
            return orig(self, cfg)

        monkeypatch.setattr(CapData, "run_pipeline", counting)
        results = ct2.run_test()
        assert results is not None
        assert len(calls) == 2  # one replay per side
        assert ct2.meas_filters_pending == [] and ct2.sim_filters_pending == []
        assert len(ct2.meas.filters) == len(sub["meas_filters"])
        assert len(ct2.sim.filters) == len(sub["sim_filters"])

    def test_live_chain_wins_over_pending(
        self, meas_cd_default, sim_cd_default, tmp_path
    ):
        sub, loaders = self._build(meas_cd_default, sim_cd_default, tmp_path)
        ct2 = CapTest.from_mapping(sub, **loaders)
        # Apply ONE filter by hand on meas: the live chain, not the pending
        # config, is what run_test replays.
        ct2.meas.filter_irr(200, 900)
        ct2.run_test(side="meas")
        assert len(ct2.meas.filters) == 1
        assert ct2.meas.filters[0].low == 200
        # sim untouched by the per-side run; its pending list survives.
        assert ct2.sim.filters == []
        assert ct2.sim_filters_pending

    def test_reset_then_run_after_prior_run_applies_no_filters(
        self, meas_cd_default, sim_cd_default, tmp_path
    ):
        sub, loaders = self._build(meas_cd_default, sim_cd_default, tmp_path)
        ct2 = CapTest.from_mapping(sub, **loaders)
        ct2.run_test()
        ct2.meas.reset_filter()
        ct2.run_test(side="meas")
        assert ct2.meas.filters == []  # pending not resurrected

    def test_pending_retained_and_error_guides_on_failure(
        self, meas_cd_default, sim_cd_default, tmp_path, monkeypatch
    ):
        sub, loaders = self._build(meas_cd_default, sim_cd_default, tmp_path)
        ct2 = CapTest.from_mapping(sub, **loaders)
        monkeypatch.setattr(
            Irradiance,
            "_execute",
            lambda self, capdata: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        with pytest.raises(RuntimeError, match="boom") as excinfo:
            ct2.run_test()
        # Chain restored empty by the transactional rollback; pending retained.
        assert ct2.meas.filters == []
        assert [d["type"] for d in ct2.meas_filters_pending] == [
            d["type"] for d in sub["meas_filters"]
        ]
        notes = getattr(excinfo.value, "__notes__", [])
        assert any("meas_filters_pending" in n for n in notes)

    def test_to_mapping_serializes_pending_when_chains_empty(
        self, meas_cd_default, sim_cd_default, tmp_path
    ):
        sub, loaders = self._build(meas_cd_default, sim_cd_default, tmp_path)
        ct2 = CapTest.from_mapping(sub, **loaders)
        sub2 = ct2.to_mapping()  # before any run
        assert sub2["meas_filters"] == sub["meas_filters"]
        assert sub2["sim_filters"] == sub["sim_filters"]


class TestManualRcStaging:
    """Spec R1: manual-RC seeding moves into setup(); stash with run_setup=False."""

    def _build(self, meas_cd_default, sim_cd_default, tmp_path):
        clean_meas = meas_cd_default.copy()
        clean_sim = sim_cd_default.copy()
        capt = CapTest.from_params(
            test_setup="e2848_default",
            meas=meas_cd_default,
            sim=sim_cd_default,
            ac_nameplate=6_000_000,
        )
        capt.rc = pd.DataFrame({"poa": [805.0], "t_amb": [25.0], "w_vel": [2.0]})
        capt._meas_path = str(tmp_path / "meas.csv")
        capt._sim_path = str(tmp_path / "sim.csv")
        sub = capt.to_mapping()
        loaders = {
            "meas_loader": MagicMock(return_value=clean_meas),
            "sim_loader": MagicMock(return_value=clean_sim),
        }
        return sub, loaders

    def test_manual_rc_seeded_by_construction_setup(
        self, meas_cd_default, sim_cd_default, tmp_path
    ):
        sub, loaders = self._build(meas_cd_default, sim_cd_default, tmp_path)
        ct2 = CapTest.from_mapping(sub, **loaders)
        assert ct2.rc_source == "manual" and ct2.rc is not None
        assert ct2.rc["poa"].iloc[0] == pytest.approx(805.0)
        assert ct2._pending_manual_rc is None  # consumed

    def test_manual_rc_stashed_with_run_setup_false(
        self, meas_cd_default, sim_cd_default, tmp_path
    ):
        sub, loaders = self._build(meas_cd_default, sim_cd_default, tmp_path)
        ct2 = CapTest.from_mapping(sub, run_setup=False, **loaders)
        assert ct2.rc is None
        assert ct2._pending_manual_rc == sub["reporting_conditions_values"]
        ct2.setup()
        assert ct2.rc_source == "manual" and ct2.rc is not None
        assert ct2._pending_manual_rc is None


class TestCapTestPrep:
    """``meas_prep`` / ``sim_prep``: replay at load and config round-trip."""

    scale_config = [{"type": "Scale", "columns": ["E_Grid"], "factor": 0.001}]

    def test_prep_replays_after_load(self, pvsyst_file):
        tst = CapTest.from_params(
            test_setup="e2848_default",
            sim_path=pvsyst_file,
            sim_prep=self.scale_config,
            run_setup=False,
        )
        assert len(tst.sim.prep) == 1
        assert tst.sim.data["E_Grid"].max() == pytest.approx(_E_GRID_RAW_MAX / 1000)

    def test_prep_not_rerun_by_setup(self, pvsyst_file):
        tst = CapTest.from_params(
            test_setup="e2848_default",
            sim_path=pvsyst_file,
            sim_prep=self.scale_config,
            run_setup=False,
        )
        after_load = tst.sim.data["E_Grid"].copy()
        tst.setup(side="sim", verbose=False)
        pd.testing.assert_series_equal(tst.sim.data["E_Grid"], after_load)
        assert len(tst.sim.prep) == 1

    def test_reload_replays_prep(self, pvsyst_file, other_pvsyst_file):
        tst = CapTest.from_params(
            test_setup="e2848_default",
            sim_path=pvsyst_file,
            sim_prep=self.scale_config,
            run_setup=False,
        )
        tst.reload("sim", path=other_pvsyst_file, verbose=False)
        assert len(tst.sim.prep) == 1
        assert tst.sim.data["E_Grid"].max() == pytest.approx(_E_GRID_RAW_MAX / 1000)

    def _reloaded_onto_other_file(self, pvsyst_file, other_pvsyst_file, sim_prep):
        """Build the issue-2.2 scenario and reload it onto the second file.

        The sim pipeline filters power against a kW nameplate, so it only
        keeps rows if ``E_Grid`` has been scaled from W to kW by prep.

        Parameters
        ----------
        pvsyst_file, other_pvsyst_file : str
            Paths to the first and second PVsyst example CSVs.
        sim_prep : list of dict
            Prep config for the sim side; empty models the pre-feature
            behavior where the adjustment was hand-written and lost.

        Returns
        -------
        CapTest
            Reloaded onto ``other_pvsyst_file``, filters pending.
        """
        tst = CapTest.from_params(
            test_setup="e2848_default",
            sim_path=pvsyst_file,
            sim_prep=sim_prep,
            ac_nameplate=6000.0,  # kW, matching the scaled E_Grid column
            run_setup=False,
        )
        tst.sim.filter_irr(200, 800)
        tst.sim.filter_power(tst.ac_nameplate, percent=0.05)
        tst.reload("sim", path=other_pvsyst_file, verbose=False)
        return tst

    def test_reload_then_run_test_reaches_a_fitted_regression(
        self, pvsyst_file, other_pvsyst_file
    ):
        """End-to-end regression test for the feature's motivating failure.

        Integration issue 2.2: the W -> kW division of ``E_Grid`` was a
        hand-written notebook statement, so ``reload`` discarded it, the
        kW-scaled power filter emptied the frame, and the run died inside
        ``fit_regression``. With prep declared, the same sequence has to run
        all the way to a fitted regression on real reloaded data.
        """
        tst = self._reloaded_onto_other_file(
            pvsyst_file, other_pvsyst_file, self.scale_config
        )
        assert len(tst.sim.prep) == 1  # replayed against the freshly loaded file
        assert tst.sim.data["E_Grid"].max() == pytest.approx(_E_GRID_RAW_MAX / 1000)

        tst.run_test(side="sim")

        assert tst.sim.regression_results is not None
        assert tst.sim.regression_results.nobs > 0
        assert not tst.sim.data_filtered.empty
        assert "poa" in tst.sim.regression_results.params.index

    def test_without_prep_the_same_reload_still_dies_in_the_regression(
        self, pvsyst_file, other_pvsyst_file
    ):
        """Pins the failure prep fixes, so the test above cannot go vacuous.

        Same pipeline with no ``sim_prep``: ``E_Grid`` comes back in W, the
        power filter removes every row, and ``fit_regression`` raises the
        zero-size reduction error quoted in the design spec.
        """
        tst = self._reloaded_onto_other_file(pvsyst_file, other_pvsyst_file, [])
        assert tst.sim.prep == []
        with pytest.raises(ValueError, match="zero-size array"):
            tst.run_test(side="sim")

    def test_reload_stashes_applied_prep_chain(self, pvsyst_file, other_pvsyst_file):
        """Prep applied by hand survives a reload, mirroring the filter chain."""
        tst = CapTest.from_params(
            test_setup="e2848_default", sim_path=pvsyst_file, run_setup=False
        )
        tst.sim.prep_scale(columns=["E_Grid"], factor=0.001)
        tst.reload("sim", path=other_pvsyst_file, verbose=False)
        assert [d["type"] for d in tst.sim_prep] == ["Scale"]
        assert len(tst.sim.prep) == 1
        assert tst.sim.data["E_Grid"].max() == pytest.approx(_E_GRID_RAW_MAX / 1000)

    def test_prebuilt_capdata_warns_and_does_not_apply(self, pvsyst):
        with pytest.warns(UserWarning, match="not applied"):
            tst = CapTest.from_params(
                test_setup="e2848_default",
                sim=pvsyst,
                sim_prep=self.scale_config,
                run_setup=False,
            )
        assert tst.sim.prep == []
        assert tst.sim_prep  # config kept

    def test_prebuilt_prep_config_still_round_trips(self, pvsyst):
        with pytest.warns(UserWarning):
            tst = CapTest.from_params(
                test_setup="e2848_default",
                sim=pvsyst,
                sim_prep=self.scale_config,
                run_setup=False,
            )
        assert tst.to_mapping()["sim_prep"][0]["type"] == "Scale"

    def test_to_yaml_from_yaml_round_trip(self, tmp_path, pvsyst_file):
        tst = CapTest.from_params(
            test_setup="e2848_default",
            sim_path=pvsyst_file,
            sim_prep=self.scale_config,
            run_setup=False,
        )
        path = tmp_path / "config.yaml"
        tst.to_yaml(path)
        reloaded = CapTest.from_yaml(path, run_setup=False)
        assert reloaded.sim_prep == tst.to_mapping()["sim_prep"]
        assert reloaded.sim.prep_to_config() == tst.sim.prep_to_config()
        assert len(reloaded.sim.prep) == 1
        assert reloaded.sim.data["E_Grid"].max() == pytest.approx(
            _E_GRID_RAW_MAX / 1000
        )

    def test_applied_chain_wins_over_stored_config(self, pvsyst_file):
        tst = CapTest.from_params(
            test_setup="e2848_default", sim_path=pvsyst_file, run_setup=False
        )
        tst.sim.prep_scale(columns=["E_Grid"], factor=0.001)
        assert tst.to_mapping()["sim_prep"][0]["factor"] == 0.001

    def test_prep_key_omitted_when_empty(self, pvsyst_file):
        tst = CapTest.from_params(
            test_setup="e2848_default", sim_path=pvsyst_file, run_setup=False
        )
        sub = tst.to_mapping()
        assert "sim_prep" not in sub
        assert "meas_prep" not in sub

    def test_prep_replays_on_both_sides_under_default_run_setup(
        self, meas_cd_default, sim_cd_default
    ):
        """Default ``run_setup=True`` load path preps both sides exactly once."""
        meas_raw_max = meas_cd_default.data["meter_power"].max()
        sim_raw_max = sim_cd_default.data["E_Grid"].max()
        tst = CapTest.from_params(
            test_setup="e2848_default",
            meas_path="meas.csv",
            sim_path="sim.CSV",
            meas_loader=lambda p, **k: meas_cd_default,
            sim_loader=lambda p, **k: sim_cd_default,
            meas_prep=[{"type": "Scale", "columns": ["meter_power"], "factor": 0.001}],
            sim_prep=self.scale_config,
            ac_nameplate=6_000_000,
        )
        assert tst.resolved_setup is not None  # setup() ran
        assert len(tst.meas.prep) == 1 and len(tst.sim.prep) == 1
        assert tst.meas.data["meter_power"].max() == pytest.approx(meas_raw_max * 0.001)
        assert tst.sim.data["E_Grid"].max() == pytest.approx(sim_raw_max * 0.001)

    def test_meas_prep_replays_on_meas_side(self, meas_cd_default):
        """``meas_prep`` drives the meas side, and leaves ``sim_prep`` empty."""
        raw_max = meas_cd_default.data["meter_power"].max()
        tst = CapTest.from_params(
            test_setup="e2848_default",
            meas_path="meas.csv",
            meas_loader=lambda p, **k: meas_cd_default,
            meas_prep=[{"type": "Scale", "columns": ["meter_power"], "factor": 0.001}],
            run_setup=False,
        )
        assert len(tst.meas.prep) == 1
        assert tst.meas.data["meter_power"].max() == pytest.approx(raw_max * 0.001)
        assert tst.sim_prep == []

    def test_prebuilt_meas_warns_naming_the_meas_side(self, meas_cd_default):
        """The pre-built warning names the side it was raised for."""
        with pytest.warns(UserWarning, match="'meas_prep' steps were not applied"):
            tst = CapTest.from_params(
                test_setup="e2848_default",
                meas=meas_cd_default,
                meas_prep=[
                    {"type": "Scale", "columns": ["meter_power"], "factor": 0.001}
                ],
                run_setup=False,
            )
        assert tst.meas.prep == []

    def test_run_test_does_not_rerun_prep(self, meas_cd_default, sim_cd_default):
        """A second ``run_test`` leaves prepped values untouched (no double-prep)."""
        sim_raw_max = sim_cd_default.data["E_Grid"].max()
        tst = CapTest.from_params(
            test_setup="e2848_default",
            meas_path="meas.csv",
            sim_path="sim.CSV",
            meas_loader=lambda p, **k: meas_cd_default,
            sim_loader=lambda p, **k: sim_cd_default,
            sim_prep=self.scale_config,
            ac_nameplate=6_000_000,
            test_tolerance="- 4",
        )
        tst.meas.filter_irr(tst.min_irr, tst.max_irr)
        tst.sim.filter_irr(tst.min_irr, tst.max_irr)
        tst.sim.filter_shade(fshdbm=tst.fshdbm)
        tst.sim.filter_time(start=_SIM_WINDOW[0], end=_SIM_WINDOW[1])
        tst.rep_cond()
        tst.meas.fit_regression(summary=False)
        tst.sim.fit_regression(summary=False)

        tst.run_test()
        after_first = tst.sim.data["E_Grid"].copy()
        tst.run_test()

        pd.testing.assert_series_equal(tst.sim.data["E_Grid"], after_first)
        assert tst.sim.data["E_Grid"].max() == pytest.approx(sim_raw_max * 0.001)
        assert len(tst.sim.prep) == 1


# --- RepCond(values=...) provenance -----------------------------------------

VALUES_STEP = {"type": "RepCond", "values": {"poa": 800.0, "t_amb": 25.0, "w_vel": 1.0}}
COMPUTED_STEP = {"type": "RepCond", "func": "mean"}
BAND = {"type": "Irradiance", "low": 0.8, "high": 1.2, "ref_val": "rep_irr"}
FRESH_LOADERS = {
    "meas_loader": lambda p, **k: build_meas_default(),
    "sim_loader": lambda p, **k: build_sim_default(),
}


def run_with(tst, meas=(), sim=()):
    tst.setup()
    tst.replay_filters(configs={"meas": list(meas), "sim": list(sim)})


def rc_mapping(**keys):
    """A captest sub-mapping ``from_mapping`` loads through ``FRESH_LOADERS``."""
    return {
        "test_setup": "e2848_default",
        "meas_path": "/data/meas.csv",
        "sim_path": "/data/sim.csv",
        "ac_nameplate": 6_000_000,
        "test_tolerance": "- 4",
        **keys,
    }


@pytest.fixture
def tst(ct_default):
    """The two-side ``CapTest`` these tests replay on; setup has run."""
    return ct_default


@pytest.mark.filterwarnings("ignore:The data_filtered attribute:UserWarning")
def test_provenance_table(tst):
    assert (CapTest().rc_source, CapTest().rc_kind) == ("meas", None)
    run_with(tst, meas=[VALUES_STEP, BAND])
    assert (tst.rc_source, tst.rc_kind) == ("meas", "manual")
    run_with(tst, meas=[COMPUTED_STEP, BAND])
    assert (tst.rc_source, tst.rc_kind) == ("meas", "computed")
    with pytest.warns(UserWarning, match="changed from 'meas' to 'manual'"):
        tst.rc = {"poa": 800, "t_amb": 25, "w_vel": 1}
    assert (tst.rc_source, tst.rc_kind) == ("manual", "manual")
    tst.clear_rc()
    assert (tst.rc_source, tst.rc_kind) == (None, None)


def test_values_on_sim_record_the_sim_side(tst):
    tst.rc_source = "sim"
    run_with(tst, sim=[VALUES_STEP, BAND])
    assert (tst.rc_source, tst.rc_kind) == ("sim", "manual")


def test_dependents_both_sides_resolve_against_values(tst):
    run_with(tst, meas=[VALUES_STEP, BAND], sim=[BAND])
    assert tst.meas.filters[1].ref_val_resolved == 800.0
    assert tst.sim.filters[0].ref_val_resolved == 800.0


def test_values_round_trip_to_mapping_and_run_test(tst):
    run_with(tst, meas=[VALUES_STEP, BAND])
    tst._meas_path, tst._sim_path = "/data/meas.csv", "/data/sim.csv"
    sub = tst.to_mapping()
    assert "rc_kind" not in sub
    assert sub["meas_filters"][0]["values"] == VALUES_STEP["values"]

    reloaded = CapTest.from_mapping(sub, **FRESH_LOADERS)
    assert reloaded.rc is None and reloaded.rc_kind is None
    reloaded.run_test()
    pd.testing.assert_frame_equal(reloaded.rc, tst.rc)
    assert (reloaded.rc_source, reloaded.rc_kind) == ("meas", "manual")


def test_mode_switch_by_param_edit_and_replay(tst):
    run_with(tst, meas=[VALUES_STEP, BAND])
    assert tst.rc.iloc[0]["poa"] == 800.0

    tst.meas.filters[0].param.update(values=None, func="mean")
    tst.replay_filters()
    assert tst.rc_kind == "computed"
    assert tst.rc.iloc[0]["poa"] != 800.0

    tst.meas.filters[0].param.update(values=VALUES_STEP["values"], func=None)
    tst.replay_filters()
    assert tst.rc_kind == "manual"
    assert tst.rc.iloc[0]["poa"] == 800.0


def test_results_carry_rc_kind(tst):
    run_with(tst, meas=[VALUES_STEP, BAND])
    assert tst.run_test().rc_kind == "manual"
    tst.meas.filters[0].param.update(values=None, func="mean")
    assert tst.run_test().rc_kind == "computed"


def test_legacy_manual_mapping_load_sets_rc_kind():
    sub = rc_mapping(
        rc_source="manual",
        reporting_conditions_values={"poa": 800.0, "t_amb": 25.0, "w_vel": 1.0},
    )
    loaded = CapTest.from_mapping(sub, **FRESH_LOADERS)
    assert (loaded.rc_source, loaded.rc_kind) == ("manual", "manual")


def test_deferred_manual_rc_consumed_by_setup_sets_rc_kind():
    sub = rc_mapping(
        rc_source="manual",
        reporting_conditions_values={"poa": 800.0, "t_amb": 25.0, "w_vel": 1.0},
    )
    loaded = CapTest.from_mapping(sub, run_setup=False, **FRESH_LOADERS)
    assert (loaded.rc_source, loaded.rc_kind) == ("manual", None)
    loaded.setup()
    assert (loaded.rc_source, loaded.rc_kind) == ("manual", "manual")


@pytest.mark.parametrize(
    "seed, seed_kind, step",
    [
        (COMPUTED_STEP, "computed", VALUES_STEP),
        (VALUES_STEP, "manual", COMPUTED_STEP),
    ],
    ids=["values", "computed"],
)
def test_direct_run_hook_failure_rolls_back_captest_provenance(
    tst, seed, seed_kind, step
):
    # Fail inside the real hook: moving the source from sim to meas warns in
    # _set_rc, which raises here. A step run on its own has no snapshot to
    # fall back on, so _set_rc must not have written anything by then.
    step_from_config(seed).run(tst.sim)
    before = tst.rc.copy()
    assert (tst.rc_source, tst.rc_kind) == ("sim", seed_kind)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with pytest.raises(UserWarning, match="rc_source changed"):
            step_from_config(step).run(tst.meas)
    pd.testing.assert_frame_equal(tst.rc, before)
    assert (tst.rc_source, tst.rc_kind) == ("sim", seed_kind)


@pytest.mark.filterwarnings("ignore:RepCond .*follows:UserWarning")
def test_pipeline_failure_restores_captest_provenance(tst):
    run_with(tst, meas=[VALUES_STEP])
    before = tst.rc.copy()
    with pytest.raises(ValueError):
        tst.meas.run_pipeline(
            [COMPUTED_STEP, {"type": "RepCond", "values": {"poa": 1}}]
        )
    pd.testing.assert_frame_equal(tst.rc, before)
    assert (tst.rc_source, tst.rc_kind) == ("meas", "manual")


def test_source_warning_ignores_a_kind_change_on_the_same_side(tst):
    tst.replay_filters(configs={"meas": [COMPUTED_STEP], "sim": []})
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        tst.replay_filters(configs={"meas": [VALUES_STEP], "sim": []})
    assert (tst.rc_source, tst.rc_kind) == ("meas", "manual")


def test_setter_outranks_values_step_and_warns(tst):
    tst.rc = {"poa": 700, "t_amb": 20, "w_vel": 2}
    with pytest.warns(UserWarning, match="ignored because rc_source is 'manual'"):
        tst.replay_filters(configs={"meas": [VALUES_STEP], "sim": []})
    assert tst.rc.iloc[0]["poa"] == 700.0


def test_setter_outranks_warning_names_the_step(tst):
    tst.rc = {"poa": 700, "t_amb": 20, "w_vel": 2}
    with pytest.warns(UserWarning, match="values on sim step 1 are ignored") as rec:
        tst.replay_filters(configs={"meas": [], "sim": [BAND, VALUES_STEP]})
    assert any("call clear_rc()" in str(w.message) for w in rec)


def test_setter_outranks_warning_at_load():
    sub = rc_mapping(
        rc_source="manual",
        reporting_conditions_values={"poa": 700.0, "t_amb": 20.0, "w_vel": 2.0},
        meas_filters=[VALUES_STEP],
    )
    with pytest.warns(UserWarning, match="values on meas step 0 are ignored"):
        CapTest.from_mapping(sub, **FRESH_LOADERS)


def test_setter_outranks_warning_covers_the_live_chain(tst):
    run_with(tst, meas=[VALUES_STEP])
    with pytest.warns(UserWarning, match="changed from 'meas' to 'manual'"):
        tst.rc = {"poa": 700, "t_amb": 20, "w_vel": 2}
    with pytest.warns(UserWarning, match="values on meas step 0 are ignored"):
        tst.replay_filters()


@pytest.mark.filterwarnings("ignore:Config defines a RepCond:UserWarning")
@pytest.mark.filterwarnings("ignore:Both pipelines contain:UserWarning")
@pytest.mark.filterwarnings("ignore:Test reporting conditions rc_source:UserWarning")
def test_values_step_beside_other_side_repcond_warns(tst):
    irr = {"type": "Irradiance", "low": 400, "high": 1400}
    pipelines = {"meas": [irr, VALUES_STEP], "sim": [COMPUTED_STEP]}
    match = "meas step 1 .*sim step 0"
    with pytest.warns(UserWarning, match=match):
        CapTest.from_mapping(
            rc_mapping(meas_filters=pipelines["meas"], sim_filters=pipelines["sim"]),
            **FRESH_LOADERS,
        )
    with pytest.warns(UserWarning, match=match):
        tst.replay_filters(configs=pipelines)


@pytest.mark.filterwarnings("ignore:RepCond .*follows:UserWarning")
def test_values_step_beside_same_side_repcond_warns(tst):
    pipeline = [COMPUTED_STEP, VALUES_STEP]
    match = "meas step 0 .*meas step 1"
    with pytest.warns(UserWarning, match=match):
        CapTest.from_mapping(rc_mapping(meas_filters=pipeline), **FRESH_LOADERS)
    with pytest.warns(UserWarning, match=match):
        tst.replay_filters(side="meas", configs={"meas": pipeline})


def test_lone_values_step_and_computed_steps_do_not_warn(tst):
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="RepCond")
        CapTest.from_mapping(rc_mapping(meas_filters=[VALUES_STEP]), **FRESH_LOADERS)
        tst.replay_filters(configs={"meas": [VALUES_STEP, BAND], "sim": [BAND]})
        tst.replay_filters(configs={"meas": [COMPUTED_STEP, COMPUTED_STEP], "sim": []})


def test_null_values_key_is_not_a_values_step(tst):
    hand_edited = {"type": "RepCond", "func": "mean", "values": None}
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="RepCond")
        tst.replay_filters(configs={"meas": [hand_edited, COMPUTED_STEP], "sim": []})


@pytest.mark.filterwarnings("ignore:RepCond step .*follows:UserWarning")
def test_manual_rc_source_warns_once_for_values_beside_repcond(tst):
    tst.rc = {"poa": 700, "t_amb": 20, "w_vel": 2}
    with pytest.warns(UserWarning) as rec:
        tst.replay_filters(configs={"meas": [COMPUTED_STEP, VALUES_STEP], "sim": []})
    messages = [str(w.message) for w in rec]
    assert any("ignored because rc_source is 'manual'" in m for m in messages)
    assert not any("Keep one RepCond step" in m for m in messages)


def test_explicit_empty_config_resets_side(tst):
    run_with(tst, meas=[{"type": "RepCond", "func": "mean"}], sim=[])
    tst.replay_filters(side="meas", configs={"meas": []})
    assert tst.meas.filters == [] and tst.meas_filters_pending == []


def test_unsupplied_empty_live_chain_still_uses_pending(tst):
    tst.meas.filters = []
    tst.meas_filters_pending = [{"type": "RepCond", "func": "mean"}]
    tst.replay_filters(side="meas")
    assert len(tst.meas.filters) == 1


def _boom(*args, **kwargs):
    raise RuntimeError("boom")


def test_setup_completed_false_on_fresh_test():
    assert CapTest().setup_completed() is False


def test_setup_completed_true_after_setup(tst):
    tst.setup()
    assert tst.setup_completed() and tst.setup_completed("sim")


def test_setup_completed_false_for_sim_after_sim_failure(tst, monkeypatch):
    # raises while configuring sim, after both formulas are assigned
    monkeypatch.setattr(tst.sim, "process_regression_columns", _boom)
    with pytest.raises(RuntimeError):
        tst.setup()
    assert tst.setup_completed("meas") is True
    assert tst.setup_completed("sim") is False
    assert tst.setup_completed() is False
    # a side the call did not process keeps its flag
    tst.setup(side="meas")
    assert tst.setup_completed("sim") is False
    with pytest.raises(ValueError, match="side must be"):
        tst.setup_completed("bad")


@pytest.mark.filterwarnings("ignore:The data_filtered attribute:UserWarning")
def test_setup_completed_run_test_internal_vs_later_failure(tst, monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(tst.sim, "process_regression_columns", _boom)
        with pytest.raises(RuntimeError):
            tst.run_test()
    # internal setup raises -> setup_completed() False
    assert tst.setup_completed() is False
    tst.setup()
    monkeypatch.setattr(tst.meas, "fit_regression", _boom)
    with pytest.raises(RuntimeError):
        tst.run_test()
    # regression raises after setup -> setup_completed() True
    assert tst.setup_completed() is True


def _pr_cd(name, *, power_mw=None, freq="5min"):
    """Synthetic PR CapData: ``p`` (MW), ``e`` (kWh) and an ``irr_poa`` group."""
    index = pd.date_range("2024-06-01", periods=288, freq=freq)
    rng = np.random.default_rng(3)
    if power_mw is None:
        power_mw = rng.uniform(1.0, 5.0, len(index))
    dt = pd.Timedelta(freq) / pd.Timedelta(hours=1)
    data = pd.DataFrame(
        {
            "p": power_mw,
            "e": power_mw * dt * 1000.0,
            "g1": rng.uniform(300, 900, len(index)),
            "g2": rng.uniform(300, 900, len(index)),
        },
        index=index,
    )
    cd = CapData(name)
    cd.data = data
    cd.column_groups = cg.ColumnGroups({"irr_poa": ["g1", "g2"]})
    return cd


def _pr_energy_doc(*, power_role=False):
    side = {"energy": {"column": "e"}, "poa": {"group": "irr_poa", "agg": "mean"}}
    if power_role:
        side["power"] = {"column": "p"}
    return {
        "kind": "pr",
        "name": "pr_params",
        "description": "PR energy test setup",
        "temp_corrected": False,
        "meas": {"reg_cols": dict(side)},
        "sim": {"reg_cols": dict(side)},
    }


def _energy_tst(monkeypatch, **params):
    kwargs = {
        "dc_nameplate": 5e6,
        "meas_numerator_kind": "energy",
        "meas_numerator_units": "kWh",
        "meas_power_units": "MW",
        "sim_numerator_kind": "energy",
        "sim_numerator_units": "kWh",
        "sim_power_units": "MW",
    }
    kwargs.update(params)
    _register_pr(monkeypatch, _pr_energy_doc())
    return CapTest(
        test_setup="pr_params",
        meas=_pr_cd("meas"),
        sim=_pr_cd("sim"),
        **kwargs,
    )


class TestPrSetup:
    def test_setup_wires_both_sides(self, monkeypatch):
        _register_pr(monkeypatch)
        tst = CapTest(
            test_setup="pr_params",
            meas=_pr_cd("meas"),
            sim=_pr_cd("sim"),
            dc_nameplate=5e6,
            meas_numerator_units="MW",
            meas_power_units="MW",
        )
        tst.setup(verbose=False)
        for cd in (tst.meas, tst.sim):
            assert cd.regression_cols == {"power": "p", "poa": "irr_poa_mean_agg"}
            assert cd.regression_formula == ct.PR_PLOT_FORMULA
            assert cd.regression_formula == "power ~ poa"
            assert cd.tolerance == tst.test_tolerance
            assert cd._captest is tst
        assert tst.setup_completed()

    def test_filters_run_without_naming_columns(self, monkeypatch):
        _register_pr(monkeypatch)
        tst = CapTest(
            test_setup="pr_params",
            meas=_pr_cd("meas"),
            sim=_pr_cd("sim"),
            dc_nameplate=5e6,
        )
        tst.setup(verbose=False)
        tst.meas.filter_irr(400, 800)
        tst.meas.filter_power(4.0)
        assert 0 < len(tst.meas.data_filtered) < len(tst.meas.data)

    def test_fixed_without_sim_wires_meas_only(self, monkeypatch):
        _register_pr(monkeypatch)
        tst = ct.CapTest.from_params(
            test_setup="pr_params",
            meas=_pr_cd("meas"),
            dc_nameplate=5e6,
            reference_source="fixed",
            expected_pr=0.8,
            verbose=False,
        )
        assert tst.meas.regression_cols["power"] == "p"
        assert tst.setup_completed("meas")
        assert tst.sim is None
        with pytest.raises(ValueError, match="sim"):
            tst.setup(side="sim")

    def test_energy_numerator_derives_power(self, monkeypatch):
        tst = _energy_tst(monkeypatch)
        before = tst.meas.data.copy()
        tst.setup(verbose=False)
        assert tst.meas.regression_cols["power"] == "energy_to_power"
        derived = tst.meas.data["energy_to_power"]
        np.testing.assert_allclose(derived, before["e"] * 12 / 1000.0)
        assert tst.resolved_setup is ct.TEST_SETUPS["pr_params"]
        assert "power" not in tst.resolved_setup.meas.reg_cols

    def test_one_kwh_is_0_012_mw(self, monkeypatch):
        tst = _energy_tst(monkeypatch)
        tst.meas.data["e"] = 1.0
        tst.setup(verbose=False)
        np.testing.assert_allclose(tst.meas.data["energy_to_power"], 0.012)

    def test_power_role_present_is_not_derived(self, monkeypatch):
        _register_pr(monkeypatch, _pr_energy_doc(power_role=True))
        tst = CapTest(
            test_setup="pr_params",
            meas=_pr_cd("meas"),
            sim=_pr_cd("sim"),
            dc_nameplate=5e6,
            meas_numerator_kind="energy",
            meas_numerator_units="kWh",
            meas_power_units="MW",
        )
        tst.setup(verbose=False)
        assert tst.meas.regression_cols["power"] == "p"
        assert "energy_to_power" not in tst.meas.data

    def test_clipping_filter_parity_energy_vs_power(self, monkeypatch):
        power = np.random.default_rng(9).uniform(1.0, 5.0, 288)
        peak = power.max()
        _register_pr(monkeypatch)
        by_power = CapTest(
            test_setup="pr_params",
            meas=_pr_cd("meas", power_mw=power),
            sim=_pr_cd("sim", power_mw=power),
            dc_nameplate=5e6,
            meas_numerator_units="MW",
            meas_power_units="MW",
        )
        by_power.setup(verbose=False)
        by_power.meas.filter_power(0.985 * peak)
        _register_pr(monkeypatch, _pr_energy_doc())
        by_energy = CapTest(
            test_setup="pr_params",
            meas=_pr_cd("meas", power_mw=power),
            sim=_pr_cd("sim", power_mw=power),
            dc_nameplate=5e6,
            meas_numerator_kind="energy",
            meas_numerator_units="kWh",
            meas_power_units="MW",
            sim_numerator_kind="energy",
            sim_numerator_units="kWh",
            sim_power_units="MW",
        )
        by_energy.setup(verbose=False)
        by_energy.meas.filter_power(0.985 * peak)
        kept = by_power.meas.data_filtered.index
        assert len(kept) < 288
        assert kept.equals(by_energy.meas.data_filtered.index)

    def test_node_error_raised_before_any_column_is_written(self, monkeypatch):
        doc = pr_setup_doc()
        doc["meas"]["reg_cols"]["poa"] = {"group": "missing_group", "agg": "mean"}
        _register_pr(monkeypatch, doc)
        tst = CapTest(
            test_setup="pr_params",
            meas=_pr_cd("meas"),
            sim=_pr_cd("sim"),
            dc_nameplate=5e6,
        )
        columns = list(tst.meas.data.columns)
        with pytest.raises(SetupFitError):
            tst.setup(verbose=False)
        assert list(tst.meas.data.columns) == columns
        assert not tst.setup_completed()

    def test_validation_error_precedes_evaluation(self, monkeypatch):
        tst = _energy_tst(monkeypatch, dc_nameplate=None)
        with pytest.raises(ValueError, match="dc_nameplate"):
            tst.setup(verbose=False)
        assert "energy_to_power" not in tst.meas.data
        assert tst.meas.regression_cols == {}

    def test_unit_change_recomputes(self, monkeypatch):
        tst = _energy_tst(monkeypatch)
        tst.meas.data["e"] = 1.0
        tst.setup(verbose=False)
        assert tst.meas.data["energy_to_power"].iloc[0] == pytest.approx(0.012)
        tst.meas_power_units = "kW"
        tst.setup(verbose=False)
        assert tst.meas.data["energy_to_power"].iloc[0] == pytest.approx(12.0)

    def test_energy_node_change_recomputes(self, monkeypatch):
        tst = _energy_tst(monkeypatch)
        tst.meas.data["e"] = 1.0
        tst.setup(verbose=False)
        tst.reg_cols_meas = {
            "energy": {"calc": "scale", "args": {"col": {"column": "e"}, "factor": 2}}
        }
        tst.setup(verbose=False)
        assert tst.meas.data["energy_to_power"].iloc[0] == pytest.approx(0.024)

    def test_copied_capdata_derives_its_own_values(self, monkeypatch):
        tst = _energy_tst(monkeypatch)
        tst.meas.data["e"] = 1.0
        tst.setup(verbose=False)
        other = CapTest(
            test_setup="pr_params",
            meas=tst.meas.copy(),
            sim=_pr_cd("sim"),
            dc_nameplate=5e6,
            meas_numerator_kind="energy",
            meas_numerator_units="kWh",
            meas_power_units="kW",
            sim_numerator_kind="energy",
            sim_numerator_units="kWh",
            sim_power_units="MW",
        )
        other.setup(verbose=False)
        assert other.meas.data["energy_to_power"].iloc[0] == pytest.approx(12.0)
        assert tst.meas.data["energy_to_power"].iloc[0] == pytest.approx(0.012)

    def test_group_named_energy_to_power_is_a_fit_error(self, monkeypatch):
        tst = _energy_tst(monkeypatch)
        tst.meas.column_groups["energy_to_power"] = ["g1"]
        columns = list(tst.meas.data.columns)
        with pytest.raises(SetupFitError, match="energy_to_power"):
            tst.setup(verbose=False)
        assert list(tst.meas.data.columns) == columns

    @pytest.mark.parametrize(
        "energy",
        [
            {"column": "energy_to_power"},
            {
                "calc": "scale",
                "args": {"col": {"column": "energy_to_power"}, "factor": 1},
            },
        ],
    )
    def test_energy_role_using_the_derived_name_is_rejected(self, monkeypatch, energy):
        doc = _pr_energy_doc()
        doc["meas"]["reg_cols"]["energy"] = energy
        _register_pr(monkeypatch, doc)
        tst = CapTest(
            test_setup="pr_params",
            meas=_pr_cd("meas"),
            sim=_pr_cd("sim"),
            dc_nameplate=5e6,
            meas_numerator_kind="energy",
            meas_numerator_units="kWh",
            meas_power_units="MW",
            sim_numerator_kind="energy",
            sim_numerator_units="kWh",
            sim_power_units="MW",
        )
        tst.meas.data["energy_to_power"] = 1.0
        columns = list(tst.meas.data.columns)
        with pytest.raises(ValueError, match="energy_to_power"):
            tst.setup(verbose=False)
        assert list(tst.meas.data.columns) == columns

    def test_raw_unreferenced_column_is_overwritten(self, monkeypatch):
        tst = _energy_tst(monkeypatch)
        tst.meas.data["energy_to_power"] = -1.0
        tst.setup(verbose=False)
        assert (tst.meas.data["energy_to_power"] != -1.0).all()

    def test_pending_checks_adopted_once(self, monkeypatch):
        _register_pr(monkeypatch)
        tst = CapTest(
            test_setup="pr_params",
            meas=_pr_cd("meas"),
            sim=_pr_cd("sim"),
            dc_nameplate=5e6,
        )
        config = [{"type": "Duration", "threshold": 400, "min_hours": 1}]
        tst.meas_checks_pending = list(config)
        assert tst.sim_checks_pending == []
        tst.setup(verbose=False)
        assert tst.meas.checks_to_config() == config
        assert tst.meas_checks_pending == []

    def test_pending_checks_do_not_replace_existing(self, monkeypatch):
        _register_pr(monkeypatch)
        tst = CapTest(
            test_setup="pr_params",
            meas=_pr_cd("meas"),
            sim=_pr_cd("sim"),
            dc_nameplate=5e6,
        )
        tst.meas.check_duration(400, 2)
        existing = tst.meas.checks_to_config()
        tst.meas_checks_pending = [{"type": "Duration", "threshold": 1, "min_hours": 1}]
        tst.setup(verbose=False)
        assert tst.meas.checks_to_config() == existing
        assert tst.meas_checks_pending == [
            {"type": "Duration", "threshold": 1, "min_hours": 1}
        ]

    def test_from_mapping_fills_pending_checks(self, monkeypatch):
        _register_pr(monkeypatch)
        config = [{"type": "Duration", "threshold": 400, "min_hours": 1}]
        tst = CapTest.from_mapping(
            {
                "test_setup": "pr_params",
                "dc_nameplate": 5e6,
                "meas_checks": config,
                "sim_checks": config,
            },
            run_setup=False,
        )
        assert tst.meas_checks_pending == config
        assert tst.sim_checks_pending == config

    def test_check_fit_checks_only_pr_sides(self, monkeypatch):
        _register_pr(monkeypatch)
        tst = CapTest(
            test_setup="pr_params",
            meas=_pr_cd("meas"),
            dc_nameplate=5e6,
            reference_source="fixed",
            expected_pr=0.8,
        )
        assert tst.check_fit() == []

    def test_reload_keeps_checks(self, monkeypatch, tmp_path):
        _register_pr(monkeypatch)
        path = tmp_path / "meas.csv"
        _pr_cd("meas").data.to_csv(path)

        def loader(file, **kwargs):
            cd = CapData("meas")
            cd.data = pd.read_csv(file, index_col=0, parse_dates=True)
            cd.column_groups = cg.ColumnGroups({"irr_poa": ["g1", "g2"]})
            return cd

        tst = CapTest(
            test_setup="pr_params",
            meas=_pr_cd("meas"),
            sim=_pr_cd("sim"),
            dc_nameplate=5e6,
            meas_loader=loader,
        )
        tst._meas_path = str(path)
        tst.setup(verbose=False)
        tst.meas.check_duration(400, 2)
        config = tst.meas.checks_to_config()
        expected = tst.meas.evaluate_checks()
        tst.reload("meas", verbose=False)
        assert tst.meas.checks_to_config() == config
        got = tst.meas.evaluate_checks()
        assert got.keys() == expected.keys()
        for label, result in got.items():
            assert result.passed == expected[label].passed
            pd.testing.assert_frame_equal(result.detail, expected[label].detail)

    def test_setup_completed_on_a_fixed_test(self, monkeypatch):
        _register_pr(monkeypatch)
        tst = ct.CapTest.from_params(
            test_setup="pr_params",
            meas=_pr_cd("meas"),
            dc_nameplate=5e6,
            reference_source="fixed",
            expected_pr=0.8,
            verbose=False,
        )
        assert tst.setup_completed()
        assert not tst.setup_completed("sim")

    def test_check_fit_sim_on_a_fixed_test_raises(self, monkeypatch):
        _register_pr(monkeypatch)
        tst = CapTest(
            test_setup="pr_params",
            meas=_pr_cd("meas"),
            dc_nameplate=5e6,
            reference_source="fixed",
            expected_pr=0.8,
        )
        with pytest.raises(ValueError, match="side='sim'"):
            tst.check_fit(side="sim")

    def test_reload_sim_on_a_fixed_test_changes_nothing(self, monkeypatch):
        _register_pr(monkeypatch)
        tst = CapTest(
            test_setup="pr_params",
            meas=_pr_cd("meas"),
            dc_nameplate=5e6,
            reference_source="fixed",
            expected_pr=0.8,
        )
        tst._sim_path = "sim.csv"
        tst.sim_loader = lambda path, **kwargs: pytest.fail("loader must not run")
        with pytest.raises(ValueError, match="side='sim'"):
            tst.reload("sim", verbose=False)
        assert tst.sim is None

    def test_energy_role_that_is_an_energy_to_power_calc_is_rejected(self, monkeypatch):
        doc = _pr_energy_doc()
        doc["meas"]["reg_cols"]["energy"] = {
            "calc": "energy_to_power",
            "args": {"energy": {"column": "e"}},
        }
        _register_pr(monkeypatch, doc)
        tst = CapTest(
            test_setup="pr_params",
            meas=_pr_cd("meas"),
            sim=_pr_cd("sim"),
            dc_nameplate=5e6,
            meas_numerator_kind="energy",
            meas_numerator_units="kWh",
            meas_power_units="MW",
            sim_numerator_kind="energy",
            sim_numerator_units="kWh",
            sim_power_units="MW",
        )
        columns = list(tst.meas.data.columns)
        with pytest.raises(ValueError, match="energy_to_power"):
            tst.setup(verbose=False)
        assert list(tst.meas.data.columns) == columns

    def test_energy_role_through_a_registered_calc_is_rejected(self, monkeypatch):
        from captest.calcparams import CALC_REGISTRY, CalcEntry

        def sum_cols(data, cols=None, verbose=True):
            return data[cols].sum(axis=1)

        monkeypatch.setitem(CALC_REGISTRY, "sum_cols", CalcEntry(sum_cols, (), ()))
        doc = _pr_energy_doc()
        doc["meas"]["reg_cols"]["energy"] = {
            "calc": "sum_cols",
            "args": {"cols": ["energy_to_power"]},
        }
        _register_pr(monkeypatch, doc)
        tst = CapTest(
            test_setup="pr_params",
            meas=_pr_cd("meas"),
            sim=_pr_cd("sim"),
            dc_nameplate=5e6,
            meas_numerator_kind="energy",
            meas_numerator_units="kWh",
            meas_power_units="MW",
            sim_numerator_kind="energy",
            sim_numerator_units="kWh",
            sim_power_units="MW",
        )
        tst.meas.data["energy_to_power"] = 1.0
        columns = list(tst.meas.data.columns)
        with pytest.raises(ValueError, match="energy_to_power"):
            tst.setup(verbose=False)
        assert list(tst.meas.data.columns) == columns

    def test_from_yaml_fills_pending_checks(self, monkeypatch, tmp_path):
        _register_pr(monkeypatch)
        config = [{"type": "Duration", "threshold": 400, "min_hours": 1}]
        path = tmp_path / "pr.yaml"
        path.write_text(
            yaml.safe_dump(
                {
                    "captest": {
                        "test_setup": "pr_params",
                        "dc_nameplate": 5e6,
                        "meas_checks": config,
                    }
                }
            )
        )
        tst = CapTest.from_yaml(path, run_setup=False)
        assert tst.meas_checks_pending == config
        assert tst.sim_checks_pending == []


class TestPrResults:
    def test_derived_single_corrected(self, monkeypatch):
        from captest import prtest

        tst = make_pr_pair(monkeypatch, temp_corrected=True)
        results = tst.pr_results()
        sim = tst.sim.data_filtered
        assert isinstance(results, prtest.PrTestResults)
        assert results.ratio == pytest.approx(MEAS_PR_FACTOR)
        assert results.t_ref == pytest.approx(prtest.weighted_cell_temp(sim.g, sim.tc))
        assert results.expected_ratio == pytest.approx(SIM_PR_FACTOR)
        assert results.reference_source == "derived"
        assert results.temp_corrected is True
        assert results.power_temp_coeff == -0.4
        assert results.points_used == {"meas": 96, "sim": 96}
        assert results.dt_hours == {"meas": 0.25, "sim": 0.25}
        assert results.numerator == {
            "meas": {"kind": "power", "units": "W"},
            "sim": {"kind": "power", "units": "W"},
        }
        assert results.monthly is None

    def test_judgement_agrees_with_judge(self, monkeypatch):
        from captest import prtest

        tst = make_pr_pair(monkeypatch, test_tolerance="- 3")
        results = tst.pr_results()
        expected = prtest.judge(results.ratio, results.expected_ratio, 0.03)
        assert results.tolerance == "- 3"
        assert results.threshold == expected.threshold
        assert results.margin == expected.margin
        assert results.ratio_to_threshold == expected.ratio_to_threshold
        assert results.ratio_to_expected == expected.ratio_to_expected
        assert results.ratio_to_expected == results.ratio / results.expected_ratio
        assert results.passed is expected.passed is True

    def test_failing_ratio(self, monkeypatch):
        tst = make_pr_pair(monkeypatch, test_tolerance="- 1")
        tst.meas.data["p"] *= 0.9
        assert tst.pr_results().passed is False

    def test_fixed_single_plain_without_sim(self, monkeypatch):
        tst = make_pr_pair(monkeypatch, reference_source="fixed", expected_pr=0.78)
        assert tst.sim is None
        results = tst.pr_results()
        assert results.expected_ratio == results.expected_ratio_undegraded == 0.78
        assert results.reference_source == "fixed"
        assert results.points_used == {"meas": 96}
        assert results.dropped_nan == {"meas": 0}
        assert results.ratio == pytest.approx(MEAS_PR_FACTOR)
        assert results.t_ref is None

    def test_fixed_single_corrected_uses_stated_t_ref(self, monkeypatch):
        tst = make_pr_pair(
            monkeypatch,
            temp_corrected=True,
            reference_source="fixed",
            expected_pr=0.78,
            t_ref=FIXED_T_REF,
        )
        results = tst.pr_results()
        assert results.t_ref == FIXED_T_REF
        assert results.ratio == pytest.approx(MEAS_PR_FACTOR)

    def test_fixed_monthly_corrected_missing_month(self, monkeypatch):
        tst = make_pr_pair(
            monkeypatch,
            temp_corrected=True,
            reference_source="fixed",
            granularity="monthly",
            expected_pr_monthly=[0.78] * 12,
            t_ref_monthly=[FIXED_T_REF if m != 5 else None for m in range(12)],
        )
        with pytest.raises(ValueError, match="month 6.*June"):
            tst.pr_results()

    def test_fixed_monthly_plain_needs_no_temperature(self, monkeypatch):
        tst = make_pr_pair(
            monkeypatch,
            reference_source="fixed",
            granularity="monthly",
            expected_pr_monthly=[0.7] * 5 + [0.78] + [0.7] * 6,
        )
        results = tst.pr_results()
        assert results.expected_ratio == pytest.approx(0.78)
        assert results.granularity == "monthly"
        assert results.t_ref is None
        assert list(results.monthly.index) == [6]
        assert results.monthly.loc[6, "expected_pr"] == pytest.approx(0.78)
        assert "t_ref" not in results.monthly.columns

    def test_derived_monthly_plain_has_no_temperature_role(self, monkeypatch):
        tst = make_pr_pair(
            monkeypatch,
            granularity="monthly",
            start="2024-06-28",
            periods=96 * 6,
        )
        results = tst.pr_results()
        assert list(results.monthly.index) == [6, 7]
        assert results.t_ref is None
        assert results.expected_ratio == pytest.approx(SIM_PR_FACTOR)
        assert results.monthly["expected_pr"].tolist() == pytest.approx(
            [SIM_PR_FACTOR] * 2
        )

    def test_derived_monthly_corrected_adds_t_ref_column(self, monkeypatch):
        tst = make_pr_pair(
            monkeypatch,
            temp_corrected=True,
            granularity="monthly",
            start="2024-06-29",
            periods=96 * 4,
        )
        results = tst.pr_results()
        assert results.t_ref is None
        assert results.monthly["t_ref"].notna().all()
        assert list(results.monthly.index) == [6, 7]

    def test_dropped_rows_counted_per_side(self, monkeypatch):
        tst = make_pr_pair(monkeypatch)
        tst.meas.data.iloc[:3, tst.meas.data.columns.get_loc("p")] = np.nan
        tst.sim.data.iloc[:2, tst.sim.data.columns.get_loc("g")] = np.inf
        with pytest.warns(UserWarning, match="dropped"):
            results = tst.pr_results()
        assert results.dropped_nan == {"meas": 3, "sim": 0}
        assert results.dropped_nonfinite == {"meas": 0, "sim": 2}
        assert results.points_used == {"meas": 93, "sim": 94}

    def test_all_nan_power_names_the_side(self, monkeypatch):
        tst = make_pr_pair(monkeypatch)
        tst.meas.data["p"] = np.nan
        with (
            pytest.warns(UserWarning, match="dropped"),
            pytest.raises(ValueError, match="meas"),
        ):
            tst.pr_results()

    def test_degradation(self, monkeypatch):
        tst = make_pr_pair(monkeypatch, degradation_rate=0.4, degradation_years=1.5)
        results = tst.pr_results()
        assert results.expected_ratio_undegraded == pytest.approx(SIM_PR_FACTOR)
        assert results.expected_ratio == pytest.approx(SIM_PR_FACTOR * 0.994)
        assert results.degradation == {"rate": 0.4, "years": 1.5, "factor": 0.994}

    def test_no_degradation(self, monkeypatch):
        results = make_pr_pair(monkeypatch).pr_results()
        assert results.degradation is None
        assert results.expected_ratio == results.expected_ratio_undegraded

    def test_availability_role(self, monkeypatch):
        tst = make_pr_pair(monkeypatch, availability_role=True)
        tst.meas.data["avail"] = 0.5
        results = tst.pr_results()
        assert results.ratio_without_availability == pytest.approx(MEAS_PR_FACTOR)
        assert results.ratio == pytest.approx(MEAS_PR_FACTOR / 0.5)

    def test_scalar_availability(self, monkeypatch):
        results = make_pr_pair(monkeypatch, availability=0.5).pr_results()
        assert results.ratio == pytest.approx(MEAS_PR_FACTOR / 0.5)

    def test_duration_check_counts_only_pr_rows(self, monkeypatch):
        tst = make_pr_pair(monkeypatch)
        data = tst.meas.data
        qualifying = data.index[data.g >= 400]
        data.loc[qualifying[:3], "p"] = np.nan
        needed = len(qualifying) * 0.25 - 0.25
        tst.meas.check_duration(400, needed)
        with pytest.warns(UserWarning, match="dropped"):
            results = tst.pr_results()
        (key,) = results.checks
        assert key.startswith("meas: ")
        assert results.checks[key].passed is False
        assert results.valid is False
        assert results.passed is True

    def test_checks_of_both_sides_are_prefixed(self, monkeypatch):
        tst = make_pr_pair(monkeypatch)
        tst.meas.check_duration(400, 1)
        tst.sim.check_duration(400, 1)
        results = tst.pr_results()
        assert sorted(k.split(":")[0] for k in results.checks) == ["meas", "sim"]
        assert results.valid is True

    def test_no_checks_is_valid(self, monkeypatch):
        results = make_pr_pair(monkeypatch).pr_results()
        assert results.checks == {}
        assert results.valid is True

    def test_period_is_the_kept_measured_day_span(self, monkeypatch):
        tst = make_pr_pair(monkeypatch, start="2024-06-01", periods=96 * 4)
        data = tst.meas.data
        days = data.index.normalize()
        data.loc[days == pd.Timestamp("2024-06-04"), "p"] = np.nan
        tst.meas.filter_time(start="2024-06-02", end="2024-06-04 23:45")
        tst.meas.check_daily_insolation(0, 1)
        with pytest.warns(UserWarning, match="dropped"):
            results = tst.pr_results()
        (result,) = results.checks.values()
        assert list(result.detail.index) == list(
            pd.date_range("2024-06-02", "2024-06-04", freq="D")
        )

    def test_filters_narrow_the_rows(self, monkeypatch):
        tst = make_pr_pair(monkeypatch)
        tst.meas.filter_irr(500, 900)
        results = tst.pr_results()
        assert results.points_used["meas"] == len(tst.meas.data_filtered)
        assert results.points_used["meas"] < 96

    def test_print_res(self, monkeypatch, capsys):
        tst = make_pr_pair(monkeypatch)
        tst.pr_results()
        assert capsys.readouterr().out == ""
        results = tst.pr_results(print_res=True)
        assert capsys.readouterr().out.strip() == str(results)

    def test_requires_setup(self, monkeypatch):
        tst = make_pr_pair(monkeypatch)
        tst._setup_completed["sim"] = False
        with pytest.raises(RuntimeError, match="setup"):
            tst.pr_results()

    def test_fixed_requires_setup_names_meas_only(self, monkeypatch):
        base = make_pr_pair(monkeypatch, reference_source="fixed", expected_pr=0.78)
        tst = CapTest(
            test_setup="pr_synth",
            meas=base.meas,
            dc_nameplate=DC_NAMEPLATE,
            reference_source="fixed",
            expected_pr=0.78,
            test_tolerance="- 5",
        )
        with pytest.raises(RuntimeError) as excinfo:
            tst.pr_results()
        message = str(excinfo.value)
        assert "requires tst.meas to be set up" in message
        assert "sim" not in message
        assert "both" not in message

    def test_derived_requires_setup_names_both_sides(self, monkeypatch):
        tst = make_pr_pair(monkeypatch)
        tst._setup_completed["sim"] = False
        with pytest.raises(
            RuntimeError, match=r"requires tst\.meas and tst\.sim to be set up"
        ):
            tst.pr_results()

    def test_empty_data_without_filters_says_the_data_is_empty(self, monkeypatch):
        tst = make_pr_pair(monkeypatch, reference_source="fixed", expected_pr=0.78)
        tst.meas.data = tst.meas.data.iloc[0:0]
        assert tst.meas.filters == []
        with pytest.raises(ValueError) as excinfo:
            tst.pr_results()
        message = str(excinfo.value)
        assert "tst.meas.data is empty" in message
        assert "filters" not in message

    def test_all_rows_filtered_names_data_filtered(self, monkeypatch):
        tst = make_pr_pair(monkeypatch, reference_source="fixed", expected_pr=0.78)
        with pytest.warns(UserWarning, match="removed all data"):
            tst.meas.filter_irr(2000, 3000)
        assert tst.meas.data_filtered.empty
        with pytest.raises(ValueError) as excinfo:
            tst.pr_results()
        message = str(excinfo.value)
        assert "tst.meas.data_filtered is empty" in message
        assert "dropped" not in message

    def test_fixed_needs_only_meas_setup(self, monkeypatch):
        tst = make_pr_pair(monkeypatch, reference_source="fixed", expected_pr=0.78)
        tst._setup_completed["sim"] = False
        assert tst.pr_results().reference_source == "fixed"

    def test_non_finite_expected_is_refused(self, monkeypatch):
        tst = make_pr_pair(monkeypatch, reference_source="fixed", expected_pr=0.78)
        tst.expected_pr = np.inf
        with pytest.raises(ValueError, match="expected"):
            tst.pr_results()

    def test_non_finite_reference_temperature_is_refused(self, monkeypatch):
        tst = make_pr_pair(
            monkeypatch,
            temp_corrected=True,
            reference_source="fixed",
            expected_pr=0.78,
            t_ref=FIXED_T_REF,
        )
        tst.t_ref = np.nan
        with pytest.raises(ValueError, match="t_ref"):
            tst.pr_results()

    def test_regression_test_is_refused(self, tst):
        with pytest.raises(ValueError, match="PR test"):
            tst.pr_results()

    def test_dc_nameplate_scales_expected_energy(self, monkeypatch):
        tst = make_pr_pair(monkeypatch)
        tst.dc_nameplate = 2 * DC_NAMEPLATE
        assert tst.pr_results().ratio == pytest.approx(MEAS_PR_FACTOR / 2)


class TestHeadlineAccessors:
    def test_cap_results_headline(self):
        results = CapTestResults(
            cap_ratio=0.97,
            passed=True,
            tolerance="- 4",
            bounds="x",
            expected_capacity=1.0,
            actual_capacity=0.97,
            tested_capacity=0.97,
            points_used={},
            regression_tables={},
            rc=pd.DataFrame(),
            rc_source="meas",
        )
        assert results.kind == "cap_ratio"
        assert results.ratio == 0.97
        assert results.expected_ratio == 1.0

    def test_cap_results_fields_unchanged(self):
        import dataclasses

        assert [f.name for f in dataclasses.fields(CapTestResults)] == [
            "cap_ratio",
            "passed",
            "tolerance",
            "bounds",
            "expected_capacity",
            "actual_capacity",
            "tested_capacity",
            "points_used",
            "regression_tables",
            "rc",
            "rc_source",
            "rc_kind",
            "regression_stats",
        ]

    def test_pr_results_kind(self, monkeypatch):
        results = make_pr_pair(monkeypatch).pr_results()
        assert results.kind == "pr"


def _pr_capdata(name, frame):
    cd = CapData(name)
    cd.data = frame.copy()
    cd.column_groups = cg.ColumnGroups({})
    return cd


def _pr_loaded(monkeypatch, reference_source="derived", **params):
    """A PR test whose sides come from ``loader_id``-labelled loaders.

    The measured frame gains a ``g2`` copy of ``g`` for override tests.

    Returns
    -------
    tuple
        ``(tst, loaders)``; ``loaders`` holds the ``meas_loader`` (and, for
        a derived reference, ``sim_loader``) keywords for ``from_yaml``.
    """
    base = make_pr_pair(monkeypatch, reference_source=reference_source, **params)
    frames = {"meas": base.meas.data.assign(g2=base.meas.data["g"])}
    if base.sim is not None:
        frames["sim"] = base.sim.data

    @loader_id("test.pr_meas")
    def meas_loader(path, **kwargs):
        return _pr_capdata("meas", frames["meas"])

    @loader_id("test.pr_sim")
    def sim_loader(path, **kwargs):
        return _pr_capdata("sim", frames["sim"])

    kwargs = {
        "test_setup": "pr_synth",
        "meas_path": "meas.csv",
        "meas_loader": meas_loader,
        "dc_nameplate": DC_NAMEPLATE,
        "reference_source": reference_source,
        "test_tolerance": "- 5",
    }
    loaders = {"meas_loader": meas_loader}
    if reference_source == "derived":
        kwargs.update(sim_path="sim.csv", sim_loader=sim_loader)
        loaders["sim_loader"] = sim_loader
    kwargs.update(params)
    return CapTest.from_params(verbose=False, **kwargs), loaders


_PR_COLS = {"power": {"column": "p"}, "poa": {"column": "g"}}


def _pr_data_regression(monkeypatch):
    """A ``custom`` regression test on the synthetic PR frames."""
    base = make_pr_pair(monkeypatch)
    return CapTest.from_params(
        test_setup="custom",
        meas=_pr_capdata("meas", base.meas.data),
        sim=_pr_capdata("sim", base.sim.data),
        reg_cols_meas=_PR_COLS,
        reg_cols_sim=_PR_COLS,
        reg_fml="power ~ poa",
        test_tolerance="- 5",
        verbose=False,
    )


def _switch_to_pr(tst):
    """Point a ``custom`` regression test at the ``pr_synth`` PR setup."""
    tst.reg_cols_meas = None
    tst.reg_cols_sim = None
    tst.reg_fml = None
    tst.test_setup = "pr_synth"
    tst.dc_nameplate = DC_NAMEPLATE


def _same_steps(chain, before):
    return len(chain) == len(before) and all(a is b for a, b in zip(chain, before))


class TestPrRunTest:
    def test_derived_run_returns_results_and_fingerprint(self, monkeypatch):
        tst, _ = _pr_loaded(monkeypatch)
        tst.meas.filter_irr(400, 900)
        results = tst.run_test()
        assert isinstance(results, prtest.PrTestResults)
        assert tst.last_results is results
        assert tst.run_fingerprint is not None
        assert tst.run_fingerprint == tst.mapping_fingerprint()
        tst.meas.filter_irr(500, 900)
        assert tst.run_fingerprint != tst.mapping_fingerprint()

    def test_fixed_without_sim_round_trips_fingerprint(self, monkeypatch, tmp_path):
        tst, loaders = _pr_loaded(
            monkeypatch, reference_source="fixed", expected_pr=0.78
        )
        tst.meas.filter_irr(400, 900)
        tst.run_test()
        fingerprint = tst.run_fingerprint
        assert fingerprint is not None
        path = tmp_path / "pr.yaml"
        with pytest.warns(UserWarning, match="programmatic-only"):
            tst.to_yaml(path)
        with pytest.warns(UserWarning, match="programmatic-only"):
            mapping = tst.to_mapping()
        for key in (
            "sim_path",
            "sim_load_kwargs",
            "sim_prep",
            "sim_filters",
            "sim_checks",
            "sim_numerator_kind",
            "sim_numerator_units",
            "sim_power_units",
        ):
            assert key not in mapping
        reloaded = CapTest.from_yaml(path, **loaders)
        assert reloaded.sim is None
        assert isinstance(reloaded.run_test(), prtest.PrTestResults)
        assert reloaded.run_fingerprint == fingerprint

    def test_meas_run_leaves_sim_untouched(self, monkeypatch):
        tst = make_pr_pair(monkeypatch)
        tst.sim.filter_irr(400, 900)
        chain = list(tst.sim.filters)
        pending = [{"type": "Irradiance", "low": 300, "high": 800}]
        tst.sim_filters_pending = list(pending)
        data = tst.sim.data
        tst.meas.filter_irr(400, 900)
        assert tst.run_test("meas") is tst
        assert _same_steps(tst.sim.filters, chain)
        assert tst.sim_filters_pending == pending
        assert tst.sim.data is data
        assert len(tst.meas.filters) == 1
        assert tst.last_results is None
        assert tst.run_fingerprint is None

    def test_fixed_meas_run_then_full_run(self, monkeypatch):
        tst = make_pr_pair(monkeypatch, reference_source="fixed", expected_pr=0.78)
        assert tst.run_test("meas") is tst
        assert tst.last_results is None
        results = tst.run_test()
        assert isinstance(results, prtest.PrTestResults)
        assert results.reference_source == "fixed"
        assert tst.last_results is results

    def test_fixed_sim_run_is_refused(self, monkeypatch):
        tst = make_pr_pair(monkeypatch, reference_source="fixed", expected_pr=0.78)
        with pytest.raises(ValueError, match="reference_source='fixed'"):
            tst.run_test("sim")

    def test_last_results_cleared(self, monkeypatch):
        tst = make_pr_pair(monkeypatch)
        tst.run_test()
        assert tst.last_results is not None
        tst.run_test("meas")
        assert tst.last_results is None
        tst.run_test()
        assert tst.last_results is not None
        tst.meas = _pr_capdata("meas", tst.meas.data)
        assert tst.last_results is None

    def test_print_res(self, monkeypatch, capsys):
        tst = make_pr_pair(monkeypatch)
        results = tst.run_test(print_res=True)
        assert capsys.readouterr().out.strip() == str(results)

    def test_results_stage_note(self, monkeypatch):
        tst = make_pr_pair(monkeypatch)

        def fail(self, print_res=False):
            raise ValueError("boom")

        monkeypatch.setattr(CapTest, "pr_results", fail)
        with pytest.raises(ValueError, match="boom") as excinfo:
            tst.run_test()
        assert "[CapTest.run_test stage: results]" in excinfo.value.__notes__

    def test_switch_to_pr_with_repcond_step(self, monkeypatch):
        tst = _pr_data_regression(monkeypatch)
        tst.meas.filter_irr(200, 1000)
        tst.sim.filter_irr(200, 1000)
        tst.rep_cond()
        assert isinstance(tst.meas.filters[1], RepCond)
        _switch_to_pr(tst)
        meas_chain = list(tst.meas.filters)
        sim_chain = list(tst.sim.filters)
        with pytest.raises(ValueError, match=r"meas step 1 \(RepCond\)"):
            tst.run_test()
        assert _same_steps(tst.meas.filters, meas_chain)
        assert _same_steps(tst.sim.filters, sim_chain)
        tst.meas.filters = tst.meas.filters[:1]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            results = tst.run_test()
        assert isinstance(results, prtest.PrTestResults)

    @pytest.mark.parametrize("ref_val", ["rep_irr", "self_val"])
    def test_switch_to_pr_with_rc_irradiance_step(self, monkeypatch, ref_val):
        tst = _pr_data_regression(monkeypatch)
        tst.rep_cond("sim")
        tst.meas.filter_irr(0.8, 1.2, ref_val=ref_val)
        _switch_to_pr(tst)
        sim_chain = list(tst.sim.filters)
        with pytest.raises(ValueError) as excinfo:
            tst.run_test()
        message = str(excinfo.value)
        assert f"meas step 0 (Irradiance with ref_val={ref_val!r})" in message
        assert "sim step 0 (RepCond)" in message
        assert _same_steps(tst.sim.filters, sim_chain)

    @pytest.mark.parametrize("ref_val", ["rep_irr", "self_val"])
    def test_rc_steps_rejected_after_yaml_round_trip(
        self, monkeypatch, tmp_path, ref_val
    ):
        tst = _pr_data_regression(monkeypatch)
        tst.meas.filter_irr(200, 1000)
        tst.rep_cond()
        tst.meas.filter_irr(0.8, 1.2, ref_val=ref_val)
        path = tmp_path / "regression.yaml"
        tst.to_yaml(path)
        sub = ct.load_config(path)
        for key in ("overrides", "rc_source"):
            sub.pop(key)
        sub.update(test_setup="pr_synth", dc_nameplate=DC_NAMEPLATE)
        pr = CapTest.from_mapping(sub)
        pr.meas = _pr_capdata("meas", tst.meas.data)
        pr.sim = _pr_capdata("sim", tst.sim.data)
        with pytest.raises(ValueError) as excinfo:
            pr.run_test()
        message = str(excinfo.value)
        assert "meas step 1 (RepCond)" in message
        assert f"meas step 2 (Irradiance with ref_val={ref_val!r})" in message
        assert pr.meas_filters_pending == sub["meas_filters"]
        assert pr.meas.filters == []
        assert pr.setup_completed() is False

    def test_reload_keeps_checks_through_run(self, monkeypatch):
        tst, _ = _pr_loaded(monkeypatch)
        tst.meas.check_duration(400, 1000)
        tst.reload("meas", verbose=False)
        results = tst.run_test()
        assert results.valid is False
        with pytest.warns(UserWarning, match="programmatic-only"):
            mapping = tst.to_mapping()
        assert mapping["meas_checks"] == [
            {"type": "Duration", "min_hours": 1000, "threshold": 400}
        ]

    def test_programmatic_data_has_no_fingerprint(self, monkeypatch):
        tst = make_pr_pair(monkeypatch)
        results = tst.run_test()
        assert tst.last_results is results
        assert tst.run_fingerprint is None
        assert "load provenance unknown" in tst.run_fingerprint_error

    def test_derived_without_sim_is_refused(self, monkeypatch):
        tst = make_pr_pair(monkeypatch)
        tst.sim = None
        with pytest.raises(RuntimeError, match="sim must be set") as excinfo:
            tst.run_test()
        assert "[CapTest.run_test stage: setup]" in excinfo.value.__notes__

    def test_replay_filters_rejects_rc_steps(self, monkeypatch):
        tst = make_pr_pair(monkeypatch)
        tst.meas.filter_irr(400, 900)
        meas_chain = list(tst.meas.filters)
        configs = {"meas": [{"type": "RepCond"}]}
        with pytest.raises(ValueError, match=r"meas step 0 \(RepCond\)"):
            tst.replay_filters(side="meas", configs=configs)
        assert _same_steps(tst.meas.filters, meas_chain)
        tst.meas_filters_pending = [
            {"type": "Irradiance", "low": 0.8, "high": 1.2, "ref_val": "rep_irr"}
        ]
        tst.meas.filters = []
        with pytest.raises(ValueError, match="meas step 0 \\(Irradiance"):
            tst.replay_filters(side="meas")
        assert tst.meas.filters == []

    def test_setup_discards_pending_manual_rc(self, monkeypatch, tmp_path):
        tst = _pr_data_regression(monkeypatch)
        tst.rc = pd.DataFrame({"poa": [600.0]})
        path = tmp_path / "regression.yaml"
        tst.to_yaml(path)
        sub = ct.load_config(path)
        assert "reporting_conditions_values" in sub
        sub.pop("overrides")
        sub.update(test_setup="pr_synth", dc_nameplate=DC_NAMEPLATE)
        pr = CapTest.from_mapping(sub, run_setup=False)
        assert pr._pending_manual_rc is not None
        pr.meas = _pr_capdata("meas", tst.meas.data)
        pr.sim = _pr_capdata("sim", tst.sim.data)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            pr.setup(verbose=False)
            results = pr.run_test()
        assert pr._pending_manual_rc is None
        assert pr._rc is None
        assert isinstance(results, prtest.PrTestResults)

    def test_rep_cond_is_refused(self, monkeypatch):
        tst = make_pr_pair(monkeypatch)
        with pytest.raises(
            ValueError,
            match=r"Reporting conditions do not apply to a PR test; "
            r"tst\.rep_cond\(\) is for regression tests\.",
        ):
            tst.rep_cond()

    @pytest.mark.parametrize("reference_source", ["derived", "fixed"])
    def test_scatter_plots_use_the_default_scatter(self, monkeypatch, reference_source):
        hv = pytest.importorskip("holoviews")
        fixed = {"expected_pr": 0.78} if reference_source == "fixed" else {}
        tst = make_pr_pair(monkeypatch, reference_source=reference_source, **fixed)
        seen = {}
        real = ct.SCATTER_REGISTRY["default"]

        def spy(cd, **kwargs):
            seen.update(cd=cd, kwargs=kwargs)
            return real(cd, **kwargs)

        monkeypatch.setitem(ct.SCATTER_REGISTRY, "default", spy)
        layout = tst.scatter_plots("meas", height=200)
        assert isinstance(layout, hv.Layout)
        assert seen == {"cd": tst.meas, "kwargs": {"height": 200}}

    def test_scatter_plots_unpatched_registry(self, monkeypatch):
        hv = pytest.importorskip("holoviews")
        tst = make_pr_pair(monkeypatch)
        assert isinstance(tst.scatter_plots("sim"), hv.Layout)

    def test_overlay_scatters_derived(self, monkeypatch):
        hv = pytest.importorskip("holoviews")
        tst = make_pr_pair(monkeypatch)
        overlay = tst.overlay_scatters(expected_label="Model")
        assert isinstance(overlay, hv.Overlay)
        assert [child.label for child in overlay] == ["Measured", "Model"]

    def test_overlay_scatters_derived_without_sim(self, monkeypatch):
        pytest.importorskip("holoviews")
        tst = make_pr_pair(monkeypatch)
        tst.sim = None
        tst.setup(side="meas", verbose=False)
        with pytest.raises(RuntimeError, match=r"^CapTest\.sim must be set\.$"):
            tst.overlay_scatters()

    def test_overlay_scatters_fixed_is_refused(self, monkeypatch):
        pytest.importorskip("holoviews")
        tst = make_pr_pair(monkeypatch, reference_source="fixed", expected_pr=0.78)
        with pytest.raises(ValueError, match="reference_source='fixed'"):
            tst.overlay_scatters()

    def test_replay_filters_on_a_fixed_test(self, monkeypatch):
        tst = make_pr_pair(monkeypatch, reference_source="fixed", expected_pr=0.78)
        tst.meas_filters_pending = [{"type": "Irradiance", "low": 400, "high": 900}]
        assert tst.replay_filters() is tst
        assert [type(step) for step in tst.meas.filters] == [Irradiance]
        assert tst.meas_filters_pending == []
        with pytest.raises(ValueError, match="reference_source='fixed'"):
            tst.replay_filters(side="sim")
        with pytest.raises(ValueError, match=r"replays only \['meas'\]"):
            tst.replay_filters(configs={"sim": []})

    def test_get_summary_on_a_fixed_test(self, monkeypatch):
        tst = make_pr_pair(monkeypatch, reference_source="fixed", expected_pr=0.78)
        tst.meas.filter_irr(400, 900)
        pd.testing.assert_frame_equal(tst.get_summary(), tst.meas.get_summary())

    def test_get_summary_on_a_derived_test(self, monkeypatch):
        tst = make_pr_pair(monkeypatch)
        tst.meas.filter_irr(400, 900)
        tst.sim.filter_irr(300, 900)
        pd.testing.assert_frame_equal(
            tst.get_summary(),
            pd.concat([tst.meas.get_summary(), tst.sim.get_summary()]),
        )

    def test_derived_meas_only_setup_without_sim(self, monkeypatch):
        tst = make_pr_pair(monkeypatch)
        tst.sim = None
        assert tst.setup(side="meas", verbose=False) is tst
        assert tst.setup_completed("meas") is True
        hint = (
            r"CapTest\.sim must be set before setup\(\); a derived reference "
            r"requires tst\.sim; use reference_source='fixed' to run without it\."
        )
        with pytest.raises(RuntimeError, match=hint):
            tst.setup(verbose=False)
        with pytest.raises(RuntimeError, match=hint):
            tst.run_test()

    def test_regression_setup_without_sim_message_unchanged(self, ct_default):
        ct_default.sim = None
        with pytest.raises(RuntimeError) as excinfo:
            ct_default.setup(verbose=False)
        assert str(excinfo.value) == "CapTest.sim must be set before setup()."

    def test_fixed_reload_meas_keeps_the_run_fingerprint(self, monkeypatch):
        tst, _ = _pr_loaded(monkeypatch, reference_source="fixed", expected_pr=0.78)
        tst.meas.filter_irr(400, 900)
        tst.run_test()
        fingerprint = tst.run_fingerprint
        assert fingerprint is not None
        tst.reload("meas", verbose=False)
        assert tst.run_fingerprint is None
        tst.run_test()
        assert tst.run_fingerprint == fingerprint

    def test_derived_reload_sim_keeps_the_run_fingerprint(self, monkeypatch):
        tst, _ = _pr_loaded(monkeypatch)
        tst.meas.filter_irr(400, 900)
        tst.sim.filter_irr(300, 900)
        tst.run_test()
        fingerprint = tst.run_fingerprint
        assert fingerprint is not None
        tst.reload("sim", verbose=False)
        assert tst.run_fingerprint is None
        tst.run_test()
        assert tst.run_fingerprint == fingerprint


# ``sorted(tst.to_mapping())`` of an ``e2848_default`` test with filters and a
# RepCond step, captured before PR tests were serialized.
_E2848_MAPPING_KEYS = [
    "ac_nameplate",
    "airmass_model",
    "altitude_override",
    "base_temp",
    "bifacial_frac",
    "bifaciality",
    "clipping_irr",
    "fshdbm",
    "hrs_req",
    "inv_ac_nameplate",
    "irrad_stability",
    "irrad_stability_threshold",
    "max_irr",
    "meas_filters",
    "min_irr",
    "module_type",
    "power_temp_coeff",
    "racking",
    "rc_source",
    "rear_shade",
    "rep_irr_filter",
    "shade_filter_end",
    "shade_filter_start",
    "sim_days",
    "sim_filters",
    "spectral_module_type",
    "test_setup",
    "test_tolerance",
]


class TestPrMapping:
    def test_regression_mapping_keys_unchanged(self, ct_default):
        ct_default.meas.filter_irr(400, 1000)
        ct_default.sim.filter_irr(400, 1000)
        ct_default.rep_cond()
        ct_default.meas.check_duration(1, 1)
        with pytest.warns(UserWarning, match="not saved"):
            keys = sorted(ct_default.to_mapping())
        assert keys == _E2848_MAPPING_KEYS

    def test_derived_mapping_schema(self, monkeypatch):
        tst = make_pr_pair(monkeypatch)
        tst.meas.data["g2"] = tst.meas.data["g"]
        tst.reg_cols_meas = {"poa": {"column": "g2"}}
        tst.setup(verbose=False)
        tst.meas.filter_irr(400, 900)
        tst.meas.check_duration(400, 1)
        tst.sim.check_duration(400, 2)
        mapping = tst.to_mapping()
        for key in ct._PR_SCALAR_KEYS:
            assert mapping[key] == getattr(tst, key)
        assert mapping["sim_days"] == tst.sim_days
        assert mapping["meas_filters"] == tst.meas.filters_to_config()
        assert "sim_filters" not in mapping
        assert mapping["meas_checks"] == tst.meas.checks_to_config()
        assert mapping["sim_checks"] == tst.sim.checks_to_config()
        assert mapping["overrides"] == {"reg_cols_meas": {"poa": {"column": "g2"}}}
        for key in ("rc_source", "reporting_conditions_values"):
            assert key not in mapping

    def test_pending_checks_are_written(self, monkeypatch):
        tst = make_pr_pair(monkeypatch)
        pending = [{"type": "Duration", "min_hours": 1, "threshold": 400}]
        tst.sim_checks_pending = list(pending)
        mapping = tst.to_mapping()
        assert "meas_checks" not in mapping
        assert mapping["sim_checks"] == pending

    def test_fixed_mapping_omits_the_modeled_side(self, monkeypatch):
        tst = make_pr_pair(monkeypatch, reference_source="fixed", expected_pr=0.78)
        tst.sim_checks_pending = [{"type": "Duration", "min_hours": 1}]
        tst.sim_filters_pending = [{"type": "Irradiance", "low": 300, "high": 800}]
        mapping = tst.to_mapping()
        assert mapping["expected_pr"] == 0.78
        assert mapping["t_ref"] is None
        assert mapping["expected_pr_monthly"] is None
        for key in (*ct._PR_SIM_SCALAR_KEYS, "sim_checks", "sim_filters"):
            assert key not in mapping

    def test_yaml_round_trip(self, monkeypatch, tmp_path):
        tst, loaders = _pr_loaded(
            monkeypatch, degradation_rate=0.5, degradation_years=2.0
        )
        tst.reg_cols_meas = {"poa": {"column": "g2"}}
        tst.setup(verbose=False)
        tst.meas.filter_irr(400, 900)
        tst.sim.filter_irr(300, 900)
        tst.meas.check_duration(400, 1)
        tst.sim.check_duration(400, 2)
        path = tmp_path / "pr.yaml"
        with pytest.warns(UserWarning, match="programmatic-only"):
            tst.to_yaml(path)
        reloaded = CapTest.from_yaml(path, **loaders)
        for key in (*ct._PR_SCALAR_KEYS, "test_tolerance", "reg_cols_meas"):
            assert getattr(reloaded, key) == getattr(tst, key)
        assert reloaded.meas_filters_pending == tst.meas.filters_to_config()
        assert reloaded.sim_filters_pending == tst.sim.filters_to_config()
        for side in ("meas", "sim"):
            want = getattr(tst, side).checks_to_config()
            assert getattr(reloaded, side).checks_to_config() == want
            assert getattr(reloaded, f"{side}_checks_pending") == []
        assert isinstance(reloaded.run_test(), prtest.PrTestResults)
        for side in ("meas", "sim"):
            got, want = getattr(reloaded, side), getattr(tst, side)
            assert got.filters_to_config() == want.filters_to_config()
            assert got.checks_to_config() == want.checks_to_config()
        assert (
            reloaded.resolved_setup.content_digest()
            == tst.resolved_setup.content_digest()
        )
        assert reloaded.mapping_fingerprint() == tst.mapping_fingerprint()

    def test_loaded_checks_are_evaluated_by_replay_and_results(
        self, monkeypatch, tmp_path
    ):
        tst, loaders = _pr_loaded(monkeypatch)
        tst.meas.check_duration(400, 1000)
        path = tmp_path / "pr.yaml"
        with pytest.warns(UserWarning, match="programmatic-only"):
            tst.to_yaml(path)
        reloaded = CapTest.from_yaml(path, **loaders)
        assert reloaded.setup_completed() is True
        assert reloaded.meas.checks_to_config() == tst.meas.checks_to_config()
        results = reloaded.replay_filters().pr_results()
        assert list(results.checks) == ["meas: Duration"]
        assert results.valid is False

    def test_loaded_checks_survive_an_added_check(self, monkeypatch, tmp_path):
        tst, loaders = _pr_loaded(monkeypatch)
        tst.meas.check_duration(400, 1000)
        saved = tst.meas.checks_to_config()
        path = tmp_path / "pr.yaml"
        with pytest.warns(UserWarning, match="programmatic-only"):
            tst.to_yaml(path)
        reloaded = CapTest.from_yaml(path, **loaders)
        reloaded.meas.check_interval_count(400, 1, custom_name="intervals")
        results = reloaded.run_test()
        assert sorted(results.checks) == ["meas: Duration", "meas: intervals"]
        assert results.valid is False
        with pytest.warns(UserWarning, match="programmatic-only"):
            mapping = reloaded.to_mapping()
        assert mapping["meas_checks"][0] == saved[0]
        assert len(mapping["meas_checks"]) == 2

    def test_fixed_load_adopts_meas_checks_only(self, monkeypatch, tmp_path):
        tst, loaders = _pr_loaded(
            monkeypatch, reference_source="fixed", expected_pr=0.78
        )
        tst.meas.check_duration(400, 1)
        path = tmp_path / "pr.yaml"
        with pytest.warns(UserWarning, match="programmatic-only"):
            tst.to_yaml(path)
        sub = ct.load_config(path)
        sub["sim_checks"] = [{"type": "Duration", "threshold": 400, "min_hours": 1}]
        reloaded = CapTest.from_mapping(sub, base_dir=tmp_path, **loaders)
        assert reloaded.meas.checks_to_config() == tst.meas.checks_to_config()
        assert reloaded.meas_checks_pending == []
        assert reloaded.sim_checks_pending == sub["sim_checks"]

    def test_regression_load_adopts_checks(self, monkeypatch, tmp_path):
        base = make_pr_pair(monkeypatch)
        frames = {"meas": base.meas.data, "sim": base.sim.data}

        @loader_id("test.reg_meas")
        def meas_loader(path, **kwargs):
            return _pr_capdata("meas", frames["meas"])

        @loader_id("test.reg_sim")
        def sim_loader(path, **kwargs):
            return _pr_capdata("sim", frames["sim"])

        sub = {
            "test_setup": "custom",
            "meas_path": "meas.csv",
            "sim_path": "sim.csv",
            "overrides": {
                "reg_cols_meas": _PR_COLS,
                "reg_cols_sim": _PR_COLS,
                "reg_fml": "power ~ poa",
            },
            "test_tolerance": "- 5",
        }
        loaders = {"meas_loader": meas_loader, "sim_loader": sim_loader}
        plain = CapTest.from_mapping(sub, base_dir=tmp_path, **loaders)
        with pytest.warns(UserWarning, match="programmatic-only"):
            plain_mapping = plain.to_mapping()
        config = [{"type": "Duration", "threshold": 400, "min_hours": 1}]
        tst = CapTest.from_mapping(
            {**sub, "meas_checks": config}, base_dir=tmp_path, **loaders
        )
        assert tst.meas.checks_to_config() == config
        assert tst.meas_checks_pending == []
        with (
            pytest.warns(UserWarning, match="programmatic-only"),
            pytest.warns(UserWarning, match=r"tst\.meas .*not saved"),
        ):
            mapping = tst.to_mapping()
        assert "meas_checks" not in mapping
        assert mapping == plain_mapping

    def test_regression_checks_are_not_saved(self, ct_default):
        ct_default.sim_checks_pending = [{"type": "Duration", "min_hours": 1}]
        with pytest.warns(UserWarning, match=r"tst\.sim .*not saved") as record:
            mapping = ct_default.to_mapping()
        assert len(record) == 1
        assert "sim_checks" not in mapping
        assert sorted(mapping) == sorted(
            set(_E2848_MAPPING_KEYS) - {"meas_filters", "sim_filters"}
        )

    def test_regression_without_checks_does_not_warn(self, ct_default):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ct_default.to_mapping()

    def test_invalid_settings_are_refused(self, monkeypatch, tmp_path):
        tst = make_pr_pair(monkeypatch, reference_source="fixed", expected_pr=0.78)
        tst.expected_pr = None
        with pytest.raises(ValueError, match="Invalid PR test settings"):
            tst.to_mapping()
        path = tmp_path / "pr.yaml"
        with pytest.raises(ValueError, match="Invalid PR test settings"):
            tst.to_yaml(path)
        assert not path.exists()

    def test_mapping_without_data(self, pr_tmp):
        tst = CapTest(test_setup="pr_tmp", dc_nameplate=DC_NAMEPLATE)
        tst.test_tolerance = "- 5"
        mapping = tst.to_mapping()
        assert mapping["test_setup"] == "pr_tmp"

    def test_params_override_round_trips(self, monkeypatch, tmp_path):
        tst, loaders = _pr_loaded(monkeypatch)
        tst.params = {"base_temp": 30}
        tst.setup(verbose=False)
        with pytest.warns(UserWarning, match="programmatic-only"):
            mapping = tst.to_mapping()
        assert mapping["overrides"] == {"params": {"base_temp": 30}}
        path = tmp_path / "pr.yaml"
        with pytest.warns(UserWarning, match="programmatic-only"):
            tst.to_yaml(path)
        reloaded = CapTest.from_yaml(path, **loaders)
        assert reloaded.params == {"base_temp": 30}
        assert (
            reloaded.resolved_setup.content_digest()
            == tst.resolved_setup.content_digest()
        )
