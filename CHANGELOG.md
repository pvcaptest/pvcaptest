# Changelog
All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]
### Added
- `captest.checks`: validity checks that report without removing rows
  (`IntervalCount`, `Duration`, `ContinuousHoursDays`, `DailyInsolationDays`,
  `NrelMinimumIrradiance`, the `AnyOf` combinator and `CustomCheck`), with
  `CheckContext`, `CheckResult`, `CHECK_REGISTRY` and `check_from_config`.
- `CapData.checks` and the `check_interval_count`, `check_duration`,
  `check_continuous_hours`, `check_daily_insolation`, `check_nrel_irradiance`,
  `check_any_of` and `check_custom` wrappers, which register a check without
  evaluating it; `CapData.evaluate_checks(dt_hours=, pr_rows=, period=)` returns
  results keyed by check label; `checks_to_config` / `set_checks` round-trip the
  list. `CapTest.to_yaml` / `from_yaml` carry the checks of a PR test
  (`meas_checks` / `sim_checks`) and not those of a regression test, which
  warns that they are not saved. `copy()` carries the checks and
  `reset_filter()` leaves them alone.
- `setup.PrSetup`: a performance-ratio setup document (`kind: pr`), with
  `setup.validate_setup` / `setup.loads_setup` / `setup.load_setup` dispatching on `kind` and
  `setup.derive_pr` for key-by-key overrides. A document without `kind` is still
  a regression setup with unchanged digests.
- `captest.regression_setups()` and `captest.pr_setups()` list the registered
  setups by kind; `TEST_SETUPS` and `resolve_test_setup` understand PR setups.
- The performance ratio (PR) test as a `CapTest` kind. A PR preset as
  `test_setup` makes `CapTest.test_kind` `"pr"`; `setup()`, the filter
  pipelines on `tst.meas` / `tst.sim`, `run_test()` and the new
  `CapTest.pr_results()` run it and return a `prtest.PrTestResults` (`kind ==
  "pr"`, sharing the `ratio` / `expected_ratio` / `passed` accessors with
  `CapTestResults`, whose `kind` is now `"cap_ratio"`). New parameters:
  `dc_nameplate`, `reference_source` (`"derived"` or `"fixed"`),
  `reference_granularity` (`"single"` or `"monthly"`), `expected_pr`,
  `expected_pr_monthly`, `t_ref`, `t_ref_monthly`, `meas_` / `sim_`
  `numerator_kind`, `numerator_units` and `power_units`, `degradation_rate`,
  `degradation_years` and `availability`. The pass criterion is
  `PRm >= (1 - N / 100) * PRexp` for `test_tolerance="- N"`. A `sim` is needed
  only for a derived reference. `to_yaml` / `to_mapping` write the PR keys and
  the validity checks for PR tests only, so a regression mapping and its
  fingerprint are unchanged. Reporting conditions do not apply: `rep_cond()`
  raises on a PR test and a `RepCond` step, or an `Irradiance` step with
  `ref_val` `"rep_irr"` / `"self_val"`, in a PR pipeline is rejected before
  replay. With an energy numerator and no `power` role, `power` is derived
  through the new `energy_to_power` calculation.
- Six PR presets: `pr_plain`, `pr_plain_bifi`, `pr_tc_meas_bom`,
  `pr_tc_meas_bom_bifi`, `pr_tc_calc_bom` and `pr_tc_calc_bom_bifi`.
- A user guide page for PR tests, covering references, numerators, registers,
  availability, degradation, validity checks and a migration table from
  `perf_ratio`.
- `file_reader(..., header_fmt=None)` and `flatten_multi_index(columns,
  header_fmt=None)`: a `str.format` template for joining multi-row column
  headings, e.g. `"{0} ({1})"` for a heading row followed by a units row
  (`"Inverter 1: Power (kW)"`). The default still joins rows with "_".
  `DataLoader.load(header_fmt=...)` passes it through.
- `CapTestResults.regression_stats` (per side, from `regression_statistics`
  at the test RC), and `std_err`, `t`, `ci_low`, `ci_high` columns on
  `regression_tables`. `CapData.regression_curve(rc, values, x="poa")` predicts
  the fit along one predictor with the others held at the RC, in the fit's own
  units.
- `CapTest.replay_filters(side="both", configs=None)`: the filter-replay stage
  of `run_test` as a public method. It keeps `run_test`'s side order,
  live-chain-else-pending selection, manual-RC protection and pending-list
  handling (consumed on success, retained on failure), but never runs
  `setup()` or fits a regression. `configs` supplies the pipelines to replay,
  keyed by side. `run_test` now calls it.
- `RepCond(values=...)`: a manual-values mode for the reporting-conditions
  step. The step sets `capdata.rc` from a mapping of regression right-hand
  variable to value instead of computing it, and removes no intervals. Its
  config is minimal: `{type: RepCond, values: {poa: 800.0, t_amb: 25.0,
  w_vel: 1.0}}`. `values` cannot be combined with the computed parameters
  (`func`, `w_vel`, `irr_bal`, `percent_filter`, `front_poa`, `rc_kwargs`);
  values must be finite real numbers, and `to_config()` refuses unvalidated
  ones. A values step reports "Reporting conditions were set from the step's
  values". Loading a config warns when a values step sits beside another
  `RepCond`, or is overridden by `rc_source='manual'`.
- `rc_kind` on `CapTest`, `CapData` and `CapTestResults`: whether the
  reporting conditions were `'computed'` by a `RepCond` step or are
  `'manual'` (set by `RepCond(values=...)` or the `rc` setter); `None` when
  there are none.
- `CapTest.setup_completed(side="both")`: whether the last `setup()` ran to
  completion on a side, so a `setup()` that raised part-way reads `False` even
  though `regression_formula` was already assigned.
- `CapTest.clear_rc()`: set `rc` and `rc_source` to `None` (and drop manual
  values stashed by a load-only `from_mapping`). `rc_source` accepts `None`,
  which round-trips through `to_yaml` / `from_yaml`; a hand-written
  `rc_source: null` now loads as `None` instead of the `'meas'` default. With
  `rc_source=None`, `replay_filters` / `run_test` replay the side whose
  pipeline contains a `RepCond` step first, so the other side's
  `ref_val='rep_irr'` steps resolve against the new RC.
- `CapTest.run_fingerprint`, `run_fingerprint_error`, `mapping_fingerprint()`
  and `last_results`: bind a completed `run_test()`'s results to the
  configuration that produced them, including load settings as they were at
  load time. Unset after a single-side or failed run, a reload, or a run with
  `auto_wrap_sim=False`; while
  `meas` or `sim` is a different `CapData` from the one the run used (e.g.
  `tst.meas = tst.meas.copy()`), `run_fingerprint` and `last_results` read
  `None` and `run_fingerprint_error` says the side was replaced. A copied
  `CapTest` does not carry the run over. Computing it never makes `run_test`
  raise.
- `captest.io.loader_id(identifier)`: label a data loader; `load_data` and
  `load_pvsyst` carry `"captest.csv_meas"` and `"captest.pvsyst"`.
  `CapTest.load_provenance` reports the `loader_id` behind each side's
  current data (`None` for pre-built, unlabelled or replaced sides), and
  `CapTest.loader_implementations` the loader callable captured at load time.
  A label counts only on the object `loader_id` decorated: a wrapper that
  copies it (`functools.wraps`, `functools.lru_cache`) is an unlabelled
  loader unless it is decorated itself. A bound method keeps its function's
  label only when that function is the method its instance's class defines
  (decorated in the class body).
- `captest.resolve_setup_from_mapping(sub)`: resolve the `TestSetup` a captest
  sub-mapping describes without loading data, with exactly the key checks and
  override handling of `CapTest.from_mapping` + `setup()`.
- New `TimeOfDay` filter step (and `CapData.filter_time_of_day()` wrapper) —
keep or drop a daily clock-time window via `DataFrame.between_time`. The
first-class, serializable replacement for
`filter_custom(pd.DataFrame.between_time, start, end)`: built from `param`
parameters, with an `explanation` and full config round-trip through
`FILTER_REGISTRY`.
- Prep steps gain a fourth mutually exclusive column selector, `column_regex`,
matching column *names* with a case-insensitive regex search (the same
semantics as the Overlay plot's columns filter), where `group_regex` matches
`column_groups` ids. Accepted by `prep_convert_units`, `prep_scale`, and
`prep_astype`; `RenameColumns` continues to reject all selectors in favor of
`column_map`.
- `captest.setup`: `TestSetup` documents with tier-1 validation, `derive`,
`content_digest`, `TestSetup.load` / `to_yaml` / `to_json` / `json_schema`,
and tier-2 `check_project_fit`; `CapTest.check_fit()`; `CapTest.params` and
`CapTest.scatter_plots_name` overrides; `calcparams.register_calc` /
`CALC_REGISTRY`; `captest.captest.SCATTER_REGISTRY`.
- `TestSetup.semantic_digest()` and `captest.setup.SEMANTIC_FIELDS`: a digest of
  a setup's meaning (`reg_fml`, sides, `params`, `rep_conditions`,
  `scatter_plots`) that ignores `name`, `description` and `derived_from`.
- `calcparams.register_calc` accepts a redefinition of a registered
function (same `__module__` and `__qualname__`, e.g. a re-run notebook cell)
and replaces the entry; registering a different function under a taken name
raises `ValueError`.
- `TestSetup.derive(base, **changes)` is a static alias of `setup.derive`;
`TestSetup.load` accepts a path (`str` or `Path`) or a mapping and
`TestSetup.loads` accepts yaml or json document text.
- `CapTest.resolved_setup` holds the complete `TestSetup` that `setup()`
resolved (`None` before `setup()`); read `resolved_setup.to_dict()` /
`content_digest()` for the normalised setup and its identity.
- `captest.captest.load_presets` and `SETUPS_DIR` (the shipped preset
directory); `util.canonical_json` and `util.reg_col_label`.
- `CapData.performance_ratio` and `prtest.performance_ratio`: the PR test as a
  composition of pure functions in `captest.prtest` (units and `dt_hours`,
  `expected_energy_wh`, `complete_rows`, `pr_ratio`, `fixed_reference` /
  `derive_reference` including monthly references, `measured_pr`,
  `weighted_expected_pr`, `degradation_factor`, `parse_pr_tolerance`, `judge`),
  returning a `PrTestResults`. The composed functions (`pr_ratio`,
  `weighted_cell_temp`, `measured_pr`, `derive_reference`) raise on a NaN or
  infinite input instead of letting a sum skip it; pass them the
  `complete_rows` set. Monthly reference tables are a dict keyed by month
  number 1-12 or a 12-entry list, January first.
- `calcparams.register_to_interval_energy` and `util.common_timestep_delta`
  (the dominant timestep without rounding to whole minutes).
- `calcparams.cell_temp(..., temp_delta=)`.

### Changed
- `TEST_SETUPS` now holds two kinds of document, `TestSetup` and `PrSetup`.
  Code that iterates it and reads `reg_fml`, `rep_conditions` or
  `scatter_plots` must branch on `kind` (or use `regression_setups()` /
  `pr_setups()`). `test_setups()` lists both.
- `CapTest.replay_filters`: a side given an empty config (`configs={"meas":
  []}`) now resets its chain, where it previously kept the existing one. A side
  with no entry in `configs` still replays its live chain, else its pending
  list.
- Validity checks on regression tests: `CapTest.reload()` now keeps a side's
  registered checks (stashed and re-adopted by the per-side `setup()`) on
  regression tests too, not only on PR tests. A regression yaml's
  `meas_checks` / `sim_checks` keys are accepted and adopted onto the loaded
  sides by `from_yaml` / `from_mapping`, but are not written back: `to_mapping`
  / `to_yaml` omit them and warn that the checks are not saved.
- statsmodels 0.15 is supported. statsmodels 0.15 fits formulas with
  formulaic by default instead of patsy, so `model.data.design_info` no longer
  exists. The new `capdata.design_matrix(results, frame)` builds the
  prediction design matrix from whichever engine fitted the model (a formulaic
  `ModelSpec`, or a patsy `DesignInfo` under statsmodels < 0.15 or
  `SM_FORMULA_ENGINE=patsy`); `predict_at_rc` and `CapData.regression_curve`
  use it. Both engines give the same parameters and predictions for the
  shipped presets.
- `patsy>=0.5.6` is now a declared dependency. captest imports it directly
  (`capdata`, and `setup`, which still parses `reg_fml` with patsy); it was
  previously only pulled in by statsmodels.
- **Breaking:** test setups are now pure-data documents. `regression_cols`
trees use tagged nodes — `{group: irr_poa, agg: mean}`, `{column: E_Grid}`,
`{calc: e_total, args: {...}}` — instead of `(group, agg)` / `(callable,
kwargs)` tuples, and every calculation is referenced by its registry name.
The tuple grammar is not accepted anywhere. Presets ship as
`src/captest/setups/<name>.yaml` and `TEST_SETUPS` holds
`captest.setup.TestSetup` models. `reg_cols_meas` / `reg_cols_sim` overrides
merge key by key onto the preset (`null` removes a term) and `to_yaml` writes
only the changed terms. `rep_conditions.func` values are the strings `mean`,
`median` or `perc_N`; `perc_wrap(...)` callables are no longer accepted in a
setup or override. `CapData.custom_param` gains `output=` and injects
`CapData` attributes only for absent keyword arguments (an explicit `None`
now reaches the function); it no longer takes `*args`, so every argument after
`func` must be passed by keyword. New dependency: `pydantic>=2.5,<3`.
- **Breaking:** a bare string is no longer a column or column-group reference
in `regression_cols`; it is a literal, and a literal as a formula variable's
value fails validation. Rewrite `cd.regression_cols = {'power':
'real_pwr_mtr', ...}` assignments and `reg_cols_meas` / `reg_cols_sim`
overrides in existing yaml configs (`power: real_pwr_mtr`, `poa: irr_poa`) as
`{column: <name>}` or `{group: <id>, agg: <fn>}` nodes.
`CapData.set_regression_cols` still accepts plain column names and group ids
and builds the nodes.
- **Breaking:** `TEST_SETUPS` values and the return value of
`resolve_test_setup` are `captest.setup.TestSetup` objects, not dicts, so
subscripting them (`TEST_SETUPS[name]["reg_fml"]`) fails; use attributes
(`TEST_SETUPS[name].reg_fml`) or `.to_dict()`. A `scatter_plots` override is
now a name in `captest.captest.SCATTER_REGISTRY` (`default`, `etotal`,
`bifi_power_tc`), not a callable.
- When `TestSetup.derive` (and so a named preset's overrides) drops a
formula term, the term's `rep_conditions.func` entry is pruned; only entries
for variables on the base formula's right-hand side and absent from the new
one are pruned, so a misspelled `func` key is rejected by validation rather
than silently dropped.
- `pyyaml>=6` is now a declared core dependency alongside `pydantic` (setup
documents are read with `yaml.safe_load`).
- `CapTest.setup()` runs the tier-2 project-fit check before writing any
column and raises `setup.SetupFitError` listing every finding. The
`*_rear_shade_sim` presets declare `params: {rear_shade: 0}`, so they now
refuse a non-zero `CapTest.rear_shade` instead of double-counting the rear
shading loss.
- `CapTest.to_yaml` / `to_mapping` now resolve the setup and raise for an
incomplete or invalid config (e.g. a `custom` test missing a side or the
formula) rather than writing a file that cannot be loaded. An override that
leaves the preset unchanged resolves to the preset itself, so it keeps the
preset's `content_digest()` across a round trip.
- `CapTest.to_yaml` / `to_mapping` write each side's `<side>_load_kwargs` and
`<side>_prep` right after its `<side>_path`, so re-saving an existing yaml
config may reorder those keys; the content is unchanged.
- `CapTest.reload` resolves a relative data path against the directory the
test was built in instead of the current working directory at reload time:
the `base_dir` of `from_mapping` (the yaml file's directory for `from_yaml`;
a relative `base_dir` is made absolute at construction), else the working
directory when `from_params` read the path. A later `chdir` no longer
changes which file a reload reads; the stored and serialized path keeps its
relative spelling. A reload rejected by its argument checks no longer clears
`last_results`.
- `CapTest.to_yaml` / `to_mapping` now write `overrides.rep_conditions` also
when a `RepCond` step is in a filter pipeline or `rc_source` is `manual`
(it was dropped before), so the reloaded `resolved_setup` keeps its
`content_digest()`. Loading does not apply it: a replayed `RepCond` step
uses its own arguments and a manual rc is restored from
`reporting_conditions_values`.
- `CapData.set_regression_cols` builds nodes: a column group id becomes a
`Group` node, a single-column group becomes a `Column` node for its one
column (used as is, not aggregated), and any other name a `Column` node.
- `CapData.agg_sensors` honours an explicitly given `Group.agg` in
`regression_cols` and falls back to its per-variable default (sum for
power, mean otherwise) only when `agg` is unset.
- `CapData.process_regression_columns` can be re-run on already flattened
`regression_cols`: each string equal to the column its stored node produced
is evaluated again from that node; any other plain string raises
`ValueError`.
- `CapData.agg_sensors` records the node behind each flattened value (with
the aggregation it applied) in `regression_cols_preprocess`, so
`agg_sensors()` followed by `process_regression_columns()` keeps working.
- `perc_wrap(N)` computes the percentile with
`Series.quantile(N / 100, interpolation="nearest")` instead of
`np.percentile(..., method="nearest")`. Results are unchanged for data
without missing values; missing values are now skipped, where previously a
single NaN made the percentile reporting condition NaN. Called directly on
a DataFrame, it returns per-column percentiles rather than one percentile of
all values pooled (`rep_cond` and `DataFrame.agg` pass it one column at a
time, so they are unaffected).

### Removed
- Support for Python 3.10, which reached end of life in October 2026. `captest`
  now requires Python 3.11 or newer.
- `util.update_by_path` and `captest.captest.validate_test_setup`.
- The p-value-checked capacity ratio, with no deprecation cycle: the
  `check_pvalues` and `pval` arguments of `CapTest.run_test` and
  `CapTest.captest_results`, `CapTestResults.cap_ratio_pval_check` and
  `.pvalues_checked`, `CapTest.captest_results_check_pvalues`, and
  `capdata.predict_with_pvalue_check`. The check set every coefficient above
  the cutoff to zero without refitting, which is not statistically valid: the
  zeroed prediction equals the refit one only when the dropped terms contribute
  nothing at the reporting conditions, which all-positive PV data cannot meet.
  It moved the ratio by several percent, usually upward, enough to change a
  pass/fail result. The ratio now always comes from the full regression.
  `CapTestResults.styled_pvalues` and `highlight_pvals` stay, so p-values are
  still reported. Use `capdata.predict_at_rc(cd, rc=None)` for a plain
  prediction at the reporting conditions. Run fingerprints are unchanged for
  a plain run.
- The `captest.prtest` performance-ratio API is replaced outright, with no
  deprecation shims: `perf_ratio`, `perf_ratio_temp_corr_nrel`,
  `perf_ratio_inputs_ok` and `PrResults` (with `print_pr_result`) are removed.
  Replacements:
  - `perf_ratio(...)` becomes
    `cd.performance_ratio(numerator=..., poa=..., dc_nameplate=..., kind=...,
    units=...)` on a `CapData`, or
    `prtest.performance_ratio(df, numerator=..., poa=..., ...)` on a
    DataFrame. `unit_adj` is replaced by `kind` (`"power"` or `"energy"`) plus
    `units` (`W`/`kW`/`MW` or `Wh`/`kWh`/`MWh`).
  - `perf_ratio_temp_corr_nrel(...)` becomes the same call with a temperature
    source (`cell_temp=`, `bom=`, or `temp_amb=` with `wind_speed=`) and
    `power_temp_coeff=` (%/degC, negative).
  - `PrResults` becomes `PrTestResults`.
  - The old `availability=` argument maps to
    `prtest.measured_pr(..., availability=...)`. The standalone
    `performance_ratio` takes no availability; build the complete-row set with
    `prtest.complete_rows` over every input, availability included, then call
    `measured_pr` on those rows.
  - The old `degradation=` / `year=` arguments map to
    `prtest.degradation_factor(rate, years)` applied to the expected PR passed
    to `prtest.judge(...)`. Degradation is now linear, `1 - years * rate / 100`,
    where the old code compounded `(1 - d) ** year`.
  - The CapTest PR test kind handles availability and degradation for you; see
    the PR test user guide.

### Fixed
- `filter_days` / `Days` accept Timestamps, as documented, and other
  datetime-like days. With `drop=True` a Timestamp removed nothing while the
  summary reported the day as removed; with `drop=False` the next read of
  `data_filtered` raised a `KeyError`. Date strings are unaffected.
- `calcparams.avg_typ_cell_temp` ignores rows with a missing temperature
  (or POA) in both the numerator and the denominator.
- `file_reader` no longer fails with `UnboundLocalError` on a file with
  multi-row headings whose data rows are all blank (e.g. a report for a device
  that sent nothing). It finds the end of the headings among all rows when the
  non-blank rows hold no date, and raises a `ValueError` naming the file when
  the index column holds no date at all.
- Loading a naive local-time index whose repeated fall-back hour appears only
  once no longer raises an ambiguous-time `ValueError`. New
  `clearsky.localize_index` infers both copies when present and otherwise
  assumes DST; `get_tz_index`, `calcparams.apparent_zenith` and the
  `Backtracking` filter all use it.
- `util.reindex_datetime` sorts stably, so the first occurrence of a duplicate
  timestamp is the one kept. Quicksort kept an arbitrary mix of the two copies
  of the fall-back hour.
- `Time` moves a date outside auto-wrapped sim data one year to land inside it.
  A stored `test_date` in the typical year selected nothing, and emptied the
  sim side, once the measured window ended within 60 days of year end.
- `CapTest.setup()` now wraps the sim year when the measured test crosses New
  Year. The auto-wrap fired only when the measured start was within 60 days of
  Jan 1 of its own year or the end within 60 days of Dec 31 of its own year,
  which a window such as Dec 10 to Jan 20 never is. A sim `filter_time` over
  that window then kept only the December rows and silently dropped January,
  skewing the sim regression and reporting conditions. The sim is now wrapped
  when the midpoint of the measured data is within 90 days of New Year, or when
  the measured data spans two calendar years. A window centred mid-year is
  never wrapped, so a sim window crossing July 1 (the wrapped year's seam)
  stays whole. A zone-aware measured index, which made the check raise a
  `TypeError`, is now compared in its own local time. A test whose midpoint
  is 61 to 90 days from New Year (e.g. early October) is now wrapped too; the
  wrap re-dates sim rows from the earlier half of the typical year one year
  back, so sim calculations from solar position (e.g. spectral correction)
  can differ slightly for such a test.
- `get_summary()` / `describe_filters()` show a percentile reporting
  condition as `func={'poa': perc_wrap(60), ...}` instead of the function's
  object repr (`<function perc_wrap.<locals>.numpy_percentile at 0x...>`).
  Any other callable in a `rep_cond` `func` is shown by its `__name__`.
- `CapData.copy()` now carries over the `site` and `tolerance` attributes,
which it previously dropped. Copies are the basis of the load-once,
copy-per-run pattern, and a dropped `site` made `filter_backtracking` (and the
solar-position `calcparams` helpers) silently degrade to a no-op on the copy,
while a dropped `tolerance` broke `predict_capacities`. A copy now always
exposes `site`, set to `None` when the source has none.
- `Time.to_config()` writes `start` / `end` / `test_date` as ISO-8601 strings,
  so a test that used `filter_time(test_date=pd.Timestamp(...))` serializes to
  plain JSON and can be stored and reloaded. A zone-aware value is written as
  its full instant; a named zone is also kept in the new `Time.tz` param, so
  day-window arithmetic across DST, and the occurrence of a repeated hour, are
  unchanged on reload. A zone that cannot be named (e.g. `dateutil.tz.gettz`)
  is kept as the raw value: replay is exact, and storage refuses it rather
  than degrading it to a fixed offset.

[0.17.0]: https://github.com/pvcaptest/pvcaptest/compare/v0.16.0...v0.17.0
## [0.17.0] - 2026-07-30
### Added
- New data prep stage: adjustments applied between load and `setup()` are now
declared, serialized, and replayed. `CapData` gains `prep`, `prep_convert_units`,
`prep_scale`, `prep_astype`, `prep_custom`, `prep_to_config`, `run_prep`, and
`describe_prep`; `CapTest` gains `meas_prep`/`sim_prep`, replayed after every
load (including `reload`) and written to the yaml config. See the new
"Preparing Data" user guide page.
- `CapData.drop_cols` and `CapData.rename_cols` now record a prep step by
default and accept `record=False` for internal callers.
- New `CapData.rerun_filters_from(index)` — partial pipeline re-run: truncates
the chain to the retained prefix and re-runs the tail as live step objects with
their current param values.
- Added `CapData.filter_backtracking()` (and the underlying `Backtracking`
filter step) to remove single-axis-tracker backtracking intervals from the
data. Backtracking activity is determined per interval from solar position and
tracker geometry using the same geometric test as pvlib's
`tracking.singleaxis`. Tracker geometry (`axis_tilt`, `axis_azimuth`, `gcr`,
`cross_axis_tilt`) defaults to the `site` record set by `load_data` and can be
overridden per call; `keep_backtracking=True` inverts the filter to keep only
backtracking intervals. When site/geometry are unavailable or invalid, the
filter warns and makes no change.
- New `captest.filters` module holding the entire filter-step surface: the
`BaseSummaryStep` / `BaseFilter` base classes and the concrete step classes
`Irradiance`, `Sensors`, `Time`, `Custom`, `Outliers`, `Clearsky`, `Pvsyst`,
`Shade`, `PowerFactor`, `Power`, `Days`, `Missing`, `Regression`, and `RepCond`.
Each filter is now a first-class object with typed `param` parameters, so steps
can be constructed and run directly (e.g. `Irradiance(low=200, high=800).run(cd)`),
inspected, reordered, and replayed. The row-filter helper functions (`filter_irr`,
`sensor_filter`, `check_all_perc_diff_comb`, ...) moved here from `capdata.py`.
- New `captest.clearsky` module — the clear-sky *modeling* functions (`csky`,
`pvlib_location`, `pvlib_system`, `get_tz_index`) were extracted from `capdata.py`.
(Clear-sky *filtering* is the separate `Clearsky` step, which calls
`pvlib.clearsky.detect_clearsky` directly.)
- Added `CapData.describe_filters()` — a written, human-readable summary of a
filtering run, built from each step's `explanation` (complementary to the
tabular `get_summary()`).
- Added `CapData.filters_to_config()` and `CapData.run_pipeline(config)` to
serialize the filter chain to a list of plain dicts and replay it. The CapTest
single-file YAML (`to_yaml` / `from_yaml`) now round-trips both the `meas` and
`sim` filter pipelines via `meas_filters` / `sim_filters` keys.
- Added a `custom_name` keyword to every `CapData.filter_*` wrapper method (and to
`rep_cond` / `fit_regression`) so steps can be labeled in the summary and plots
without constructing the step class directly.
- Added a `function_name` column to `get_summary()` that retains the actual step
class name even when a `custom_name` is set.
- Added the `CapTest.auto_wrap_sim` parameter (default `True`). When the measured
test falls within 60 days of a calendar-year boundary, `CapTest.setup()` now
automatically wraps the simulated data into a contiguous year so it aligns with
the year-end-spanning measured data — no manual step required. The auto-wrap is
idempotent and reversible (set `auto_wrap_sim=False` and re-run `setup()` to
restore the un-wrapped sim data).
- Added `CapTest.rc` as the single owner of a test's reporting conditions. It is
settable for manual override (`ct.rc = df`, a one-row DataFrame / Series / dict),
which validates that every right-hand-side regression variable of the shared
meas/sim formula is covered and records the source as `"manual"`. Reporting
conditions computed via `rep_cond` (on `ct.meas` / `ct.sim`, or
`ct.rep_cond(which=...)`) now populate `CapTest.rc` automatically —
last-writer-wins, with a warning only when the source changes — and the single
test RC round-trips through `to_yaml` / `from_yaml`.
- New filter classes and `CapData.filter_*` wrappers promoting filters that were
previously passed to `filter_custom` into first-class steps: `RollingStd` /
`filter_rolling_std` (removes intervals whose rolling-window standard deviation is
at or above a threshold — unstable/variable irradiance), `AbsDiffPrev` /
`filter_abs_diff_prev` (removes intervals whose absolute fractional change from the
previous interval exceeds a threshold), and `BooleanFlag` / `filter_flag` (removes
intervals where a boolean/flag column is truthy, with an `invert` toggle to keep
only the truthy rows). Added `CapData.filter_threshold(column, low, high)` — a
one-sided or two-sided inclusive threshold on any column, backed by the
`Irradiance` step. Added `CapData.filter_sensors_abs_diff(thresholds)` for the
absolute-difference sensor comparison.
- New `CapTest.inv_ac_nameplate` param — per-inverter AC nameplate rating (kW);
plant metadata and a convenient starting point for per-inverter clipping
thresholds, round-trips through to_yaml/from_yaml.
- New `CapTest.to_mapping()` — public dict export of the config mapping to_yaml
writes; symmetric with from_mapping.
- RC-staleness warning: an RC-changing write now warns once, naming applied
`ref_val='rep_irr'`/`'self_val'` filter steps that resolved against the previous
reporting conditions (merged with the rc_source-change warning when both apply);
loading a config with RepCond steps in both pipelines under a computed rc_source
warns that the configuration is ambiguous.
- `CapTest.setup(side=...)` — per-side setup that re-wires only the target
CapData (sim-side setup may read meas but mutates only sim); `CapTest.reload(side)`
— re-load one side from its stored path/loader and re-run per-side setup.
`reload` accepts `path=` to point the side at a new data file (the new path
replaces the stored one for later reloads and serialization) and preserves
the outgoing side's applied filter chain as its pending config so
`run_test(side=...)` re-applies it against the fresh data.
- New `CapTest.run_test(side='both'|'meas'|'sim')` — one-call orchestrator
(setup → pipeline replay, rc_source side first → fit → RC verification →
`CapTestResults`); per-side runs re-run one chain and leave the other untouched.
- New `run_setup` flag (default `True`) on `CapTest.from_params` / `from_yaml` /
`from_mapping` — pass `False` for load-only construction: data is loaded but
`setup()` is skipped (no scalar propagation, no regression-column processing,
nothing seeded); a later `setup()` or `run_test()` proceeds normally. New public
`CapTest.meas_filters_pending` / `sim_filters_pending` attributes hold the
config's serialized filter pipelines until `run_test` replays and consumes them
(retained, with recovery guidance attached to the error, when a replay fails).

### Changed
- Value-rewriting prep steps raise if run after filters are applied; call
`reset_filter()` first. Column drops and renames are unaffected.
- `ReportingIrradiance.plot` now detects a missing reporting irradiance with
`pd.isna` rather than an identity test against `np.nan`. The identity form only
held for that exact object, so a NaN `irr_rc` arriving as a `numpy.float64`
took the branch that indexes the filtered data with NaN and raised a
`KeyError`. The reporting-irradiance markers are now omitted for any NaN.
- Development tooling: `uv.lock` is no longer committed, so CI resolves
dependencies fresh and surfaces upstream breakage early. The ruff lint rule set
is now pinned explicitly in `pyproject.toml` (`E4`, `E7`, `E9`, `F`, `I`, `UP`,
`SIM`, `C4`) rather than inheriting ruff's default selection, which changes
between releases. Design specs and implementation plans under `docs/specs/` and
`docs/superpowers/` are excluded from ruff, which now formats python code blocks
in markdown. The pre-commit ruff revision and the `ruff` floor both track 0.16.0
so local hooks and CI run the same version. Source was updated for the newly
enabled rules (f-strings, import sorting, comprehensions); no behavior changed.
- Modernized the docs toolchain for current Python: `sphinx>=8.1`,
`sphinx_rtd_theme>=3.0`, `nbsphinx>=0.9.7`, and `myst-parser` replacing the
archived `recommonmark` (dropped the stale `docutils` pin). The example
notebooks (`captest_class`, `captest_class_bifi`, `concise_capacity_test`)
now apply filter methods directly instead of the removed module-level
`run_test` step lists, so they execute cleanly during the docs build.
- **Breaking:** `CapTest.from_yaml` / `from_mapping` no longer apply the config's
filter pipelines at load. Pipelines are stored on the instance as
`meas_filters_pending` / `sim_filters_pending` and run by `run_test()` (or
manually via `CapData.run_pipeline`), so a freshly loaded test holds unfiltered
data for review and `from_yaml(path).run_test()` executes each pipeline exactly
once. Consequently, after loading a config with a computed `rc_source`, `ct.rc`
is `None` until the filters run; manual-RC configs are unchanged (values are
validated and seeded during the construction-time `setup()`).
- `CapData.run_pipeline` now resets the applied chain before rebuilding (replay
is restore-then-re-run); appending a pipeline onto an existing chain is no
longer supported.
- Replay rollback is now a full state transaction for both
`CapData.run_pipeline` and `CapData.rerun_filters_from`: a failing step
restores the filter chain, each re-run step's runtime state, `rc`/`rc_tool`,
and — when the CapData belongs to a CapTest — the test-level reporting
conditions and their provenance (`rc`/`rc_source`) to their pre-call values,
and attaches a note naming the failing step (Python 3.11+).
- `CapTest.captest_results()` now returns a structured `CapTestResults` object
(cap_ratio, pval-checked ratio, pass/fail + bounds, expected/actual/tested
capacity, per-side points used, per-side regression tables, RC + provenance)
instead of a bare float; the legacy printed report is `str(results)` and the
p-value Styler is `results.styled_pvalues()`. On mismatched regression
formulas the method still warns and now explicitly returns `None`. The
module-level `print_results` helper is removed — its output lives on as
`CapTestResults.summary()` — and `captest_results_check_pvalues` is now a thin
display wrapper over a single `captest_results` call (same Styler return and
printed cap-ratio lines).
- `CapTest.captest_results(check_pvalues=True)` now reports the
p-value-checked predictions consistently throughout the results:
`cap_ratio`, `actual_capacity`, `expected_capacity`, `tested_capacity`, and
the pass/fail decision all use the headline (checked) values, and the new
`CapTestResults.pvalues_checked` flag records which variant is the headline
(`cap_ratio_pval_check` still always carries the checked ratio). Also,
`CapTest.run_test()` no longer overwrites a manual reporting-conditions value
(`rc_source='manual'`) when a replayed pipeline contains a RepCond step — the
manual RC stays authoritative and the step computes a side-local RC only,
matching the `from_yaml`/`from_mapping` replay semantics.
- `BaseSummaryStep.run` now rolls back steps appended by nested filter calls
when `_execute` raises, and `CapData._calc_rep_cond` assigns `rc`/`rc_tool`
only after computation succeeds (restoring the prior `rc` if CapTest
propagation fails) — a failed step leaves the pipeline and RC state unchanged.
- **Breaking:** Filter steps now reject assignment to names that are neither a
declared `param` parameter nor known runtime state, raising `AttributeError` with
a close-match suggestion.
- **Breaking:** `CapData.data_filtered` is now a derived, read-only property — the
`data` rows kept by the last filter (a defensive copy), or `data` when no filters
have run. It has no setter; clear filtering with `CapData.reset_filter()`. Code
that assigned to `data_filtered` directly must drop the assignment.
- **Breaking:** Removed the `inplace` keyword from all `CapData.filter_*` methods
and from `fit_regression` — filters always act in place and record a step. The
`inplace=False` preview path (returning a DataFrame without recording a step) is
gone. (`rep_cond_freq` keeps its `inplace` toggle, which is compute-and-return,
not filtering.)
- **Breaking:** Dropped the `Filter` prefix from the filter step class names and
expanded the terse ones (`FilterIrr` → `Irradiance`, `FilterPf` → `PowerFactor`,
`FilterPvsyst` → `Pvsyst`, etc.). `FILTER_REGISTRY` holds only the new names, so
any YAML pipeline configs written with the old `type` strings must be regenerated
(`step_from_config` raises a close-match suggestion for unknown types).
- Converted `CapData.rep_cond` to a `RepCond` zero-removal step so the
reporting-conditions calculation appears in the summary at its position in the
filter chain.
- Reporting conditions are now owned at the test level by `CapTest.rc` rather than
read per-`CapData`. `captest_results` predicts both regressions at `CapTest.rc` and
raises `ValueError` when it is unset; `CapTest.rep_cond(which=None)` defaults to the
current `rc_source`; and `filter_irr(ref_val="rep_irr")` within a `CapTest` resolves
against the single test RC, so a `sim` filter can anchor on the test's reporting
irradiance without passing the value manually.
- **Breaking:** Renamed the `CapTest.rep_cond_source` parameter to `CapTest.rc_source`,
matching the new `CapTest.rc` attribute it describes. The name changed everywhere it
appears: the constructor keyword of `from_params` / `from_mapping`, the attribute, and
the `captest` key written by `to_yaml`. Configs written by v0.16.0 will not load —
`from_yaml` / `from_mapping` raise `ValueError: Unknown key 'rep_cond_source' under the
'captest' sub-mapping. Did you mean 'rc_source'?` — so rename the key in any saved
config (and any script passing it) before loading.
- Removed the internal `summary` / `summary_ix` / `removed` / `kept` mirror lists,
the `filter_counts` dict, and the `update_summary` decorator. `get_summary()`,
`describe_filters()`, and the visualization methods (`scatter_filters`,
`timeseries_filters`, `get_filtering_table`) now derive everything from the
`CapData.filters` chain.
- `scatter_filters()` and `timeseries_filters()` now draw the retained-points
layer last so surviving points render on top of the removed-point layers.
- **Breaking:** Removed the `wrap_year` parameter from `CapData.filter_time` (and
the `Time` filter). Year-end wrapping of the simulated data is no longer a manual
filter step — it now happens automatically at `CapTest.setup()` time via the new
`CapTest.auto_wrap_sim` parameter (see Added). Code that called
`filter_time(..., wrap_year=True)` to align a year-end-spanning test should drop
that argument and let `CapTest` wrap the sim data on setup.
- **Breaking:** Unified the `Sensors` filter's sensor-comparison selection. The
`Sensors` step now takes `method` (`'percent_diff'` or `'abs_diff'`, or a custom
`func(series, threshold) -> bool` callable) and `thresholds` (renamed from
`perc_diff`); the separate `row_filter` parameter is removed.
`CapData.filter_sensors(perc_diff=..., row_filter=...)` becomes
`filter_sensors(thresholds=..., method=...)`. Callers that passed
`row_filter=abs_diff_from_average` should use the new
`filter_sensors_abs_diff(...)` wrapper or `method='abs_diff'`. The
`check_all_perc_diff_comb` helper is no longer re-exported from `captest.capdata`;
import it from `captest.filters`.

### Removed
- **Breaking:** removed the `single_irr_weighted_temp` parameter of
`prtest.perf_ratio_temp_corr_nrel`. Passing it now raises `TypeError`; remove the
argument from calling code, which will produce the same PR it always should have. The
option collapsed the per-interval cell temperatures to a single irradiance weighted
mean before temperature correcting, but it cannot change the reported `pr`: the
correction factor is linear in cell temperature and each interval's contribution to the
expected DC is weighted by its POA irradiance — the same weight used to average the
temperature — so `sum_i G_i * (1 + g * (T_i - b))` and `(1 + g * (T_w - b)) * sum_i G_i`
are identical. The option appeared to change the result only while the correction was
applied as a division (see the fix below), which is not linear in temperature.
Contract language calling for a single irradiance weighted cell temperature is already
satisfied by the per-interval calculation.
- Removed the legacy module-level `capdata.run_test(cd, steps)` (imperative
method+args tuples); the name is reused by the new `CapTest.run_test()`
orchestrator. Config-driven pipelines (`run_pipeline`, `from_yaml`) supersede
it.

### Fixed
- `import captest` no longer raises `AttributeError: module 'importlib' has no
attribute 'util'` in a minimal install. `calcparams`, `plotting`, and `capdata`
call `importlib.util.find_spec` to detect optional dependencies but only did
`import importlib`, which does not bind the `util` submodule; the import
happened to work only when another installed package had already imported
`importlib.util`. All three now `import importlib.util` explicitly.
- `prtest.perf_ratio_temp_corr_nrel` now *multiplies* the DC nameplate by the
temperature correction factor `1 + (power_temp_coeff / 100) * (temp_cell - base_temp)`
instead of dividing by it, matching the weather-corrected performance ratio defined in
NREL/TP-5200-57991. The division inverted the correction: cell temperatures above
`base_temp` raised the expected DC in the denominator rather than lowering it, so
reported PR values were biased low for hot conditions and high for cold ones. **PR
values computed with this function will change.**
- Remote URIs (e.g. `s3://bucket/...`) and path objects now work consistently for
every path argument to the loaders, not just the `path` argument of `load_data` /
`DataLoader`. `util.read_json` and `util.read_yaml` read through `UPath` instead of
the built-in `open`, so they resolve fsspec-backed URIs; `load_data` no longer wraps
`group_columns` and `site` in `pathlib.Path`, which corrupted the scheme of a URI
(`s3://bucket` → `s3:/bucket`) and caused a remote `site` file to be silently
skipped. `load_data`, `load_pvsyst`, and `load_excel_column_groups` now also accept
`pathlib.Path` and `UPath` instances in addition to strings, and `DataLoader.load`
passes the path to `file_reader` as a string so fsspec-aware readers such as
`pandas.read_csv` accept it.
- `CapTest._maybe_wrap_sim_year_end` now uses a fixed July 1 → June 30 wrap window
(derived from `sim_year`) instead of one centered on the measured test dates, so a
measured test within 60 days of the year boundary produces a contiguous 8760-row
wrapped sim year.

[0.16.0]: https://github.com/pvcaptest/pvcaptest/compare/v0.15.1...v0.16.0
## [0.16.0] - 2026-06-24
### Added
- Added `bifi_power_tc_meas_tbom` preset test setup using field-measured back-of-module temperature.
- Added `bifi_e2848_etotal_rear_shade_meas` preset test setup that applies rear-shading losses on the measured side via the `e_total` `rear_shade` factor (the modeled rear maps directly to PVsyst `GlobBak`).
- Added `bifi_power_tc_etotal_rear_shade_sim` and `bifi_power_tc_etotal_rear_shade_meas` preset test setups: temperature-corrected power regressed against total effective irradiance, with rear shading handled in the modeled data or on the measured side, respectively.
- Added `bifi_e2848_etotal_rear_shade_sim_spec_corrected` and `bifi_e2848_etotal_rear_shade_meas_spec_corrected` preset test setups combining the total-irradiance regression with the First Solar spectral correction applied to front-side POA.
- Added a required `description` key to `TEST_SETUPS` registry entries and updated validation.
- Added a "Predefined Test Setups" section to the API reference and updated user guides for new presets.
- Added Sphinx documentation stubs for `validate_test_setup`, `resolve_test_setup`, and `perc_wrap`.
- Exposed `test_setups` as a top-level export (`captest.test_setups`) so the available preset names and descriptions can be printed directly.

### Changed
- Renamed the `bifi_power_tc` preset test setup to `bifi_power_tc_calc_tbom`.
- **Breaking:** Renamed the `bifi_e2848_etotal` preset test setup to `bifi_e2848_etotal_rear_shade_sim` so the name states that rear shading is handled in the modeled (PVsyst) data (`rpoa_pvsyst = GlobBak + BackShd`). The new `bifi_e2848_etotal_rear_shade_meas` variant handles rear shading on the measured side.
- Modified `CapData.rep_cond` parameter order! If you were relying on the ability to pass kwargs as positional args
you will now be passing the WRONG arguments.
- Updated `CapData.rep_cond` doc string to more clearly describe default calculations defined in `captest.TEST_SETUPS`
- Removed the redundant `front_poa` parameter from `TEST_SETUPS` presets where `irr_bal` is `False`.
- `CapData.process_regression_columns` (and `CapTest.setup`) now print a "Reusing existing column '<group>_<func>_agg'; skipping aggregation of the <group> group." message when a pre-aggregated column already exists in the data and aggregation is skipped. Previously the reuse was silent, so verbose output only showed "Aggregating ..." blocks for groups whose agg column was missing.
- Allowed fully suppressing printed output from load_data function by passing verbose=False, summary=False, and report=False.

### Fixed
- `CapData.agg_group` now passes `min_count=1` for `sum` aggregations so a row where every column in the group is `NaN` aggregates to `NaN` instead of `0.0`. This was most visible for single-column power groups (e.g. mapping `power` to `('real_pwr_mtr', 'sum')` in `regression_cols`), where summing is a no-op but previously converted missing values into a real zero that then flowed into filtering and regression.

[0.15.1]: https://github.com/pvcaptest/pvcaptest/compare/v0.15.0...v0.15.1
## [0.15.1] - 2026-05-12
### Fixed
- 404 Error for examples launch binder badge

[0.15.0]: https://github.com/pvcaptest/pvcaptest/compare/v0.14.0...v0.15.0
## [0.15.0] - 2026-05-12
### Added
- New `captest.captest` module. Exports `CapTest`, `TEST_SETUPS`, the three
scatter callables `scatter_default`, `scatter_etotal`, `scatter_bifi_power_tc`,
and the helpers `perc_wrap`, `print_results`, `highlight_pvals`,
`load_config`, `resolve_test_setup`, `validate_test_setup`.
- New `CapTest` class (`captest.captest.CapTest`) — Binds a measured and a modeled
`CapData` together, holds every test-level setting (regression formula,
reporting-conditions recipe, filter bounds, nameplate, tolerance, calc-params scalars),
and drives the full capacity-test workflow from a single object.
- New `TEST_SETUPS` registry of named regression presets shipped with
pvcaptest. Four presets ship: `e2848_default` (default ASTM E2848),
`bifi_e2848_etotal` (bifacial ASTM with `e_total`),
`bifi_power_tc` (temperature-corrected bifacial `power ~ poa + rpoa`), and
`e2848_spec_corrected_poa` (ASTM with a spectral-correction factor
applied to POA irradiance).
- New ``process_regression_columns`` method on ``CapData``, which recursively walks
the ``regression_cols`` dictionary. 
- New calcparams module with simple functions that return calculated regressors.
E.g., the `e_total` function calculates total POA irradiance from front and rear
POA.
- New `captest.calcparams` functions for spectrally corrected irradiance tests:
`apparent_zenith`, `apparent_zenith_pvsyst` (handles the PVsyst half-hour
timestamp shift internally), `absolute_airmass`,
`precipitable_water_gueymard`, `scale`, `spectral_factor_firstsolar`,
`multiply`, and the named alias `poa_spec_corrected`.
- New `captest.calcparams` functions to support the default `TEST_SETUPS`: `e_total`,
`rpoa_pvsyst`, `avg_typ_cell_temp`, `cell_temp`, `bom_temp`, `power_temp_correct`.
- `CapTest.from_yaml` / `CapTest.to_yaml` for a curated round-trip through a
yaml config file. 
- New `ScatterPlot` and `ScatterBifiPowerTc` classes in `captest.plotting`
that are used with the shipped scatter callables (`scatter_default`, `scatter_etotal`,
`scatter_bifi_power_tc`). 
- POA vs power scatter plots can be split so morning and afternoon points are a 
different color or different marker (glyph).
- POA vs power scatter plot function includes kwargs to switch between plotting
raw power or temperature corrected power.
- Documentation: new user-guide page `user_guide/captest` describing use of CapTest class.

### Changed
- **Breaking:** The ``agg_sensors`` method no longer updates the ``regression_cols``
dictionary. This functionality has been moved to ``process_regression_columns``.
- `CapData.filter_time` now defaults ``end`` to the last timestamp of
``data_filtered`` when only ``start`` is provided without ``days``, and
defaults ``start`` to the first timestamp of ``data_filtered`` when only
``end`` is provided without ``days``. 
- **Breaking:** the module-level cross-`CapData` functions
`capdata.captest_results`, `capdata.captest_results_check_pvalues`,
`capdata.pick_attr`, `capdata.get_summary(*args)`,
`capdata.overlay_scatters`, `capdata.determine_pass_or_fail`, and
`plotting.residual_plot` have been removed. Equivalent methods now live on
`CapTest` (`ct.captest_results()`, `ct.captest_results_check_pvalues()`,
`ct.get_summary()`, `ct.overlay_scatters()`, `ct.determine_pass_or_fail()`,
`ct.residual_plot()`). `pick_attr` is superseded by the `rep_cond_source`
parameter on `CapTest`. Single-CapData `cd.get_summary()` is unchanged.
- **Breaking:** The `CapData.rep_cond` method has had the calculation of reporting
conditions for multiple time periods moved to a separate method - ``rep_cond_freq``.
- **Breaking:** `CapData.rep_cond` and `CapData.rep_cond_freq` are now
formula-agnostic: they derive rhs variables from `regression_formula` via
`util.parse_regression_formula`. 
- `CapData.scatter` and `CapData.scatter_hv` are now formula-agnostic thin
wrappers: they resolve the y (lhs) and x (first rhs) columns from
`regression_formula` rather than hardcoding `"power"` and `"poa"`. For
non-default regression presets prefer `CapTest.scatter_plots`, which picks
the correct scatter callable (single or multi-panel) from the resolved
preset.
- In ``filter_irr`` the string to use the reporting irradiance as the reference
irradiance to filter around has been changed from ``rep_irr``.

### Convention
- The left-hand-side key of the regression formula is always `"power"`
across shipped `TEST_SETUPS` presets, even when the formula regresses a
derived quantity like temperature-corrected power. Code that hardcodes
`"power"` as the lhs key continues to work with all shipped presets.

[0.14.0]: https://github.com/pvcaptest/pvcaptest/compare/v0.13.4...v0.14.0
## [0.14.0] - 2026-04-07
### Added
- `perf_ratio_temp_corr_nrel` accepts measured back-of-module temperature via
`temp_bom` parameter, skipping the BOM calculation from ambient temp and wind.
- `perf_ratio_temp_corr_nrel` accepts `single_irr_weighted_temp` parameter to
use a single irradiance-weighted cell temperature for the correction.
- Plotting function `residual_plot` to create plots of residuals vs regression
parameters.
- `load_data` can be used with the default `file_reader` to load csv files from an S3 bucket.
Requires the new optional dependency `s3fs`.
- `agg_sensors` method verbose option, which prints summary of aggregations.
- Column groups are now accessible as attributes of `CapData` instances (e.g.,
`cd.poa` returns the data for the `poa` group). Attributes are created
automatically when `load_data` is called or when
`CapData.create_column_group_attributes()` is called manually.
- `CapData.rename_cols()` method to rename columns consistently across `data`,
`data_filtered`, and `column_groups`.
- `agg_sensors` supports nested subgroup aggregation: pass a dictionary as the
value for a group in `agg_map` to first aggregate subgroups and then aggregate
the subgroup results. Aggregated columns are added to a new `"agg"` key in
`column_groups` and are accessible as `CapData` attributes prefixed with `aggs_`.
- `CapData.plot()` and `plotting.plot()` accept a `plot_defaults_path` parameter
to explicitly specify the path to the plot defaults JSON file.

### Changed
- `DataLoader.load` now has a `summary` parameter (default `True`) that controls
file loading status output. `verbose` default changed from `True` to `False` and
now enables both summary output and detailed reindexing information.
- `DataLoader._reindex_loaded_files` and `DataLoader._join_files` renamed to
`reindex_loaded_files` and `join_files` (public API).
- `load_data` now skips sort, drop_duplicates, and reindex when no data is loaded
and issues a warning instead of raising an error.
- Failed-to-load troubleshooting message now includes kwargs passed to `file_reader`.
- `filter_clearsky` no longer accepts `window_length` as a direct parameter. It
now defaults to `infer_limits=True` (pvlib recommended, Reno 2016). Pass
`window_length` and other pvlib `detect_clearsky` parameters via `**kwargs`.
- `filter_missing` refactored to use the `floc` indexer; the `columns` parameter
now accepts column group keys in addition to column names.

### Fixed
- Removed stale references to the removed ``irr_rc_balanced`` function from
  docstrings of ``perc_bounds``, ``rep_cond``, and ``predict_capacities``.
  These now reference ``ReportingIrradiance``, the class that replaced it.
- ``rep_cond`` docstring now documents that when ``irr_bal=True``, the
  reporting temperature and wind speed are the means of the data within the
  balanced irradiance band.
- `CapData.plot()` now reads and writes a per-instance defaults file named
`plot_defaults_{name}.json` instead of the shared `plot_defaults.json`, preventing
conflicts when multiple `CapData` objects are used in the same session (issue #117).
- Columns listed in the plot defaults file that are no longer present in the data
are ignored with a `UserWarning` rather than causing an error. If all stored columns
are missing, the dashboard falls back to auto-detected default groups (issue #115).
- Fixed inaccurate docstring note: the plot defaults file is resolved relative to
the current working directory, not the calling file's directory.
- `filter_clearsky` positional arg bug where `window_length` was passed as
`infer_limits` to pvlib's `detect_clearsky`.
- `filter_outliers` now detects NaN values in the poa and power columns before
fitting the EllipticEnvelope. A `UserWarning` is issued and `filter_missing` is
automatically called on those columns; both are recorded in the filter summary.
- `filter_power` no longer incorrectly removes rows with NaN values when
filtering on a multi-column power group.
- `DataLoader.load` no longer raises `UnboundLocalError` when all files fail to
load; sets `data` to `None` and issues a warning.
- `reindex_datetime` now handles duplicate indices by dropping duplicates and
warning instead of raising a `ValueError`.
- `filter_irr` no longer uses pandas `query()`, fixing a compatibility error
with pandas v2.2.3.

[0.13.4]: https://github.com/pvcaptest/pvcaptest/compare/v0.13.3...v0.13.4
## [0.13.4] - 2026-02-17
### Changed
- Removed upper version limits for numpy, pandas, and param dependencies
- Replaced use of deprecated `copy` kwarg removed in numpy 2.4
- Removed use of pytz package and refactored timezone handling

### Fixed
- p-value checking for pandas 2 and 3 compatibility
- param 2.0 deprecation for passing positional arg to ClassSelector
- Various deprecation warnings in tests
- Errors due to pandas 3.0 API changes, compatability for copy-on-write changes

[0.13.3]: https://github.com/pvcaptest/pvcaptest/compare/v0.13.2...v0.13.3
## [0.13.3] - 2026-02-06
### Changed
- Migrated from versioneer to setuptools-scm for git-based version management
- Migrated from setup.py to modern pyproject.toml with [project] section
- Added uv for dependency management and development workflows
- Updated version access to use `importlib.metadata.version()`
- Updated `numpy` version constraint to `<2.4.0` for compatibility, temporarily
- Updated `param` version constraint to `<2.0` for compatibility
- Updated `pandas` version constraint to `<3.0` for compatibility, temporarily
- Updated development status classifier to "4 - Beta"
- Simplified license metadata format in pyproject.toml
- Moved testing and documentation dependencies to dependency-groups
- Updated read the docs configuration to use uv

### Removed
- setup.py (all configuration moved to pyproject.toml)
- Versioneer dependency and configuration
- scipy dependency (replaced scipy.stats.mode with pandas.Series.mode in July 2023, unused imports removed January 2026)

### Added
- setuptools-scm for automatic version generation from git tags
- Modern pyproject.toml with complete project metadata
- Just command runner (justfile) with development recipes
- Just recipes for testing package builds and version checking
- Just recipe for building docs
- MAINTAINER.md documentation for project maintainers

[0.13.2]: https://github.com/pvcaptest/pvcaptest/compare/v0.13.1...v0.13.2
## [0.13.2] - 2025-07-17
### Fixed
- Change to nan for compatability with numpy 2.0
- Update file_reader to warn but load empty csv files

[0.13.1]: https://github.com/pvcaptest/pvcaptest/compare/v0.13.0...v0.13.1
## [0.13.1] - 2024-06-05
### Fixed
- Issue 112 - plotting tool would plot only last curve for plots with more than 25 curves.

[0.13.0]: https://github.com/pvcaptest/pvcaptest/compare/v0.12.1...v0.13.0
## [0.13.0] - 2024-05-05
### Added
- `load_data` can read site location and system information for generating clear sky irradiance from a json or yaml file.
- New plotting module with a plot function which replaces the CapData.plot method. The new plot function creates a panel dashboard with expanded functionality. Internally, removes
the plotting dependency on the CapData.trans_keys attribute.
- `loc` and `floc` can be used to retrieve the regression columns, similar to previous rview functionality by using `regcols`.

### Changed
- Removed the CapData `trans_keys ` attribute, which was a copy of the `column_groups` keys and would be modified by the old `CapData.plot` method. `trans_keys` made it difficult to create a `CapData` object without using the `load_data` function.
- Replaces all uses of `view` and `rview` with `loc` and `floc`.
- Updated `loc` and `floc` to always return a DataFrame. Previously these would sometimes return a Series.
- `load_data` now checks if any individual files were loaded when loading multiple files from a directory.
- Adds underlay curve of unfiltered power to the linked timeseries created when calling `scatter_hv` with `timeseries=True`.
- Changes selected points on scatter plot and linked timeseries produced by `scatter_hv` to red.
- Tolerances may now be fractions eg '- 3.5'
- The plotting methods `scatter_hv`, `scatter_filters`, and `timeseries_filters` do not require a column labeled 'index' with string datetimes in the `data` DataFrame anymore. Also, the index of the `data` DataFrame does not need to be named 'Timeseries'.
- Removes the `add_index_col` kwarg option from `util.reindex`.

[0.12.0]: https://github.com/pvcaptest/pvcaptest/compare/v0.11.2...v0.12.0
## [0.12.0] - 2023-08-27
### Added
- Added a user guide section to the documentation with an overview and bifacial tests section.
- Added verbose kwarg to the DataLoader load method, which prints which files have been loaded
- DataLoader load method has new kwarg print_errors
- DataLoader load method stores list of paths of files that fail to load in failed_to_load attribute
- CapData method to save column_groups dictionary to excel
- Github action to build and publish to PyPI on tags like v* pushed from master

### Changed
- Updates to make pvcaptest compatible with pvlib 0.10 and scipy 1.11
- Update to make pvcaptest compatible with bokeh v3.0.0, change `plot_width` and `plot_height` to `width` and `height`
- Make bokeh v3 minimum version
- Drop support for python 3.7
- Drop to_numeric from io.file_reader
- CapData.column_groups is instance of ColumnGroups now when group_columns is a callable
- Changed defaults for the CapData plot method to single column

[0.11.2]: https://github.com/pvcaptest/pvcaptest/compare/v0.11.1...v0.11.2
## [0.11.2] - 2023-04-20
### Added
- Adds CI testing across python 3.7 to 3.11 on OSX, Linux, and Windows using Github actions.

### Changed
- Re-organized project root directory to place captest package under a src directory, see PR #83.
- Re-organized the extras for pip installation into optional, test, docs, and all. Updated the installation section of the docs to reflect change.
- Updated installation instructions with links to pandas and conda docs for more information on environments.
- Re-organized installation instructions.
- Changed instructions on creating a conda env for pvcaptest to directly download the env yaml file from the repository rather than the whole repository.
- Clean up RTD configuration, particularly added project directory to PYTHONPATH in the docs build environment, so the docs build against checked out version instead of installed version from conda.
- Updates to documentation to add new modules, remove history section of releases, and remove references to Travis CI.

### Fixed
- Cleaned up issues in tests found after re-implementing CI on other platforms.

[0.11.1]: https://github.com/pvcaptest/pvcaptest/compare/v0.11.0...v0.11.1
## [0.11.1] - 2023-04-09
### Added
- Added new dependencies - colorcet, param
- Added openpyxl as an optional dependency
- Loads bokeh as holoviews extension in captest imports so user doesn't need to

### Changed
- Removed use of hvplot, replaced with holoviews to avoid adding unnecessary dependency. PR #73.

### Fixed
- Typo in the import check of panel

[0.11.0]: https://github.com/pvcaptest/pvcaptest/compare/v0.10.0...v0.11.0
## [0.11.0] - 2023-04-07 [YANKED]
### Added
- Added columngroups module with a ColumnGroups class that extends python
dictionaries to include each column group as an attribute and __repr__ is
formatted for easy reading.
- Created the `loc` and `floc` callables for CapData, which allow easier access to columns of the `data` and `data_filtered` attributes, repsectively. Will replace `view` and `rview` method.
- Added `read_json` function to util module.
- Added `read_yaml` function to util module.
- Added the io module with functions to load data and return instances of CapData containing the loaded data.
- Added the ReportingIrradiance class for calculations of a reporting irradiance that is between the 40th and 60th percentile. `ReportingIrradiance.plot` includes a dashboard type view of the selected and possible reporting irradiance values and method to save possible reporting conditions table to csv.
- Added the `spatial_uncert` and `expanded_uncert` methods. Improvements and testing needed.


### Changed
- Moved group_columns method, series_type, and type definitions from the capdata module to the columngroups module and changed group_columns from a CapData method to a function that returns a ColumnGroups instance.
- Completely refactored the algorithim to determine the reporting irradiance when `irr_bal` is set to True. Now an instance of the new ReportingIrradiance class is created and used to determine the reporting irradiance.
- Updated the examples to reflect the changes to the API for data loading, column grouping, selection (loc and floc vs view and rview), and balanced reporting irradiance.
- Changed the `scatter_hv` method to be more flexible and not require temperature or wind regression columns.

### Removed
- Removed the value checking functionality of the group_columns function. Data quality is outside the scope of the pvcaptest project.
- Removed the `load_data`, `load_das`, and `load_pvsyst` methods from the CapData class. Replaced with io module.



[0.10.0]: https://github.com/pvcaptest/pvcaptest/compare/v0.9.0...v0.10.0
## [0.10.0] - 2021-07-25
### Added
- Added the filter_missing CapData method to remove missing data from specified columns.
By default removes only intervals that contain missing data in the regression variable
columns.
- Added option to filter_irr method to specify using the reporting irradiance in the CapData object as the reference irradiance.
- Added option to the filter_time method to drop the specified time period instead of dropping all other times.
- Added option to filter_clearsky method to keep time periods with unstable irradiance.
- Added new attributes to CapData: removed, kept, filter_counts. The update_summary decorator now stores the
index of points removed, the index of points remaining after each filter, and the number of times any filter has been run for each filter applied.
- Adds new plotting method, scatter_filters, which shows which filtering step removed which time intervals of data in a plot of irradiance vs. power.
- New plotting method, timeseries_filters, which shows which fitlering step removed which time intervals of data in a plot of power vs. time.
- New plotting function, overlay_scatters, that overlays irradiance vs. power scatter plots of the data remaining after the last filtering step of the two CapData objects passed to the function.
- New get_filtering_table method that returns a DataFrame documenting the which time intervals are removed by which filter and which time intervals remain after all filtering.
- Adds the run_test function, which applies the passed list of CapData filtering methods to the CapData object passed.
- Adds the points_summary method, which prints the number of points remaining after all filtering, the length of the test period, the average points remaining after filtering per day, if enough points have been collected, if
more points are needed how many, and how many days left if the rate of points holds.

### Changed
- Updated filter_pvsyst method to handle inverter output variables that have underscores
or spaces like 'IL Pmin' and 'IL_Pmin'.
- load_das method no longer drops columns and rows that contain no data
- Format of hover tooltip in plots produced by plot method now includes comma separator for thousands.
- Changes captest to pvcaptest in documentation.
- get_reg_cols method default changed to get and rename the columns defined in the `regression_cols` attribute
rather than expecting regression variables/columns to be identified by the keys 'power', 'poa', 't_amb', and 'w_vel' in the `regression_cols` attribute.


[0.9.0]: https://github.com/pvcaptest/pvcaptest/compare/v0.8.0...v0.9.0
## [0.9.0] - 2020-08-16
### Changed
- Updated clear sky functions which rely on pandas `index.tz_localize` to use nonexistent argument rather than errors argument, which was deprecated in pandas v1.0.
- Made Pandas v1.0 or greater a requirement for pvcaptest.
- Change to test against python v3.7* and v3.8*
- Updated installation instructions.


[0.8.0]: https://github.com/pvcaptest/pvcaptest/compare/v0.7.0...v0.8.0
## [0.8.0] - 2020-04-13
### Added
- Added a filter_power method to the CapData class.
- Added a filter_days method to the CapData class.

### Changed
- Allow get_reg_cols to accept a single regression variable as a string. Previously required passing list with at least two entries.
- Fixed bug in filter_clearksy that applied filter to data rather than data_filtered attribute.
- Added option to plot method to use column names for hover labels instead of abbreviated column names.
- Improved formatting of the filtering summary output. See issue #12 for details.
- Cleaned up source code by correcting linter errors.

[0.7.0]: https://github.com/pvcaptest/pvcaptest/compare/v0.6.0...v0.7.0
## [0.7.0] - 2020-03-08
### Added
- New filter_shade method separate from the filter_pvsyst method.
- captest_results method warns when it automatically attempts to correct for W vs kW.

### Changed
- Filter_pvsyst method filters on IL Pmin, IL Pmax, IL Vmin, and IL Vmax and warns if any of the four are missing. Previously failed if any of the four were missing.
- cp_results returns a warning if the regression formulas of the passed CapData objects do not match instead of warning and continuing.
- Updates to make captest compatible with pvlib 0.7.0
- Editing of the complete capacity test example to use new names and improve explanations of features.

Names were changed to remove ambiguous abbreviations:
- flt - filter; API changes in many places
- cntg_eoy - wrap_year_end; API change
- cp_results - captest_results; API change
- res_summary - captest_results_check_pvalues; API change
- reg_fml - regression_formula; API change
- irrRC_balanced - irr_rc_balanced; API change
- df_beg - df_start
- ix_ser - ix_series
- mnth - month
- months_boy - months_year_start
- months_eoy - months_year_end
- loop_cnt - loop_count
- cprat - cap_ratio
- cprat_cpval - cap_ratio_check_pvalues
- trans - column_groups; API change
- set_translation - group_columns
- trans_report - column_type_report
- set_trans argument of load_data - group_columns
- review_trans - review_column_groups
- set_reg_trans - set_regression_cols
- reg_trans - regression_cols
- update_reg_trans argument of agg_sensors - update_regression_cols
- reg_cpt - fit_regression
- ols_model - regression_results

### Removed
- Removed the inv_trans_dict function. This was intended for use within the module and was unused.

[0.6.0]: https://github.com/pvcaptest/pvcaptest/compare/v0.5.3...v0.6.0
## [0.6.0] - 2019-09-15
### Added
- Setup Travis CI to test pull requests and test and deploy to pypi for tags on master.
- Setup project documentation hosted by Read the Docs using sphinx, nbshpinx, napolean, recommonmark, AutoStructify

### Changed
- Versioning changed from manual update in __version.py file to using versioneer to update version number from git tag.
- Updated this file to follow the Keep a Changelog formatting conventions.
- Moved repository to an organization github account from my personal github account.
- Examples moved from root/examples directory to docs/examples. Executed versions of the examples display on read the docs.
- All examples can be launched through binder in live notebooks.
- The environment file has been updated to work for binder and Read the Docs.

[0.5.3]: https://github.com/pvcaptest/pvcaptest/compare/v0.5.1...v0.5.3
## [0.5.3] - 2019-05-12
### Changed
- Update name and location of conda environment yml file, so there is a single file and it works with binder.
- Removed binder directory.
- Update readme to reflect changes to conda environment.yml
- Minor updates to example.
- Minor documentation string updates.

[0.5.1]: https://github.com/pvcaptest/pvcaptest/compare/v0.4.0...v0.5.1
## [0.5.1] - 2019-05-01
### Added
- Addition of clear sky modeling using pvlib library.  See new example notebook 'Clear Sky Examples'.
- Added a new method, `predict_capacities` for calculating reporting conditions and predicted outputs by month.
- New example notebook demonstrating use of `rep_cond` and `predict_capacities`.
- Add warning when filter removes all data.

### Changed
- Changed Holoviews dependency to >= v1.11.  DatLink added in v1.11 is required for scatter_hv method.
- Expanded docstring for the load_data method to more clearly explain how the method joins multiple files (by row).
- Update installation directions in README.
- Updated conda environment file (conda_env.yml) to match updated dependencies.
- **Moved all filtering and regression functionality from CapTest class into the CapData class and replace CapTest class with functions for results comparing CapData objects.**
- **Significant refactor of the rep\_cond function.  Removed any time filtering and prediction from rep\_cond.  Rep\_cond acts on filtered data in the df\_flt attribute.**
- `agg_sensors` method updated to be more explicit and flexible.
- Changed `filter_sensors` to filter based on percent difference between all combinations of pairs of sensors measuring the same environmental factor.  Corrected bug where standard deviation filter could not detect outliers with more than two, but still a small number of sensors.
- Adjusted bounds check of columns of data when importing so that translation dictionary names would not have 'valuesError' added to them.
- Made printout of bounds check results optional when loading data.
- Adjusted the type\_defs and sub\_type_defs, so that translation dictionary keys are more accurate for PVsyst data.
