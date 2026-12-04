"""The E5 extension (D-106, docs/e5_extension_plan.md): worlds, plans, learners, the definition of
"found", the controls and the reading rule, and a rehearsal from data to report."""

import json
import sys

import numpy as np
import pytest

from lpstgp.config import REPO_ROOT, load_settings

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import e5x
import gp_dev

SETTINGS = load_settings()


# --- worlds, sizes and plans ------------------------------------------------------------------


def test_worlds_are_500_of_30_instruments_with_the_sizes_nested_in_them():
    worlds = e5x.worlds()
    assert len(worlds) == 500
    conditions = {}
    for w in worlds:
        conditions[(w["rule"], w["sharpe"])] = conditions.get((w["rule"], w["sharpe"]), 0) + 1
    assert conditions == {("null", 0.0): 100} | {
        (r, lv): 40 for r in ("trend", "revert") for lv in (0.25, 0.5, 0.75, 1.0, 1.5)
    }
    assert [w["index"] for w in worlds] == list(range(500))
    names = [n for w in worlds for n in w["names"]]
    assert len(names) == len(set(names)) == 15_000
    assert len({w["world"] for w in worlds}) == 500  # world seeds are distinct names
    assert not {w["world"] for w in worlds} & {w["world"] for w in gp_dev.e5_worlds()}
    assert not set(names) & {n for w in gp_dev.e5_worlds() for n in w["names"]}  # E5's files kept
    days = e5x.dates(SETTINGS)
    assert len(days) == 5609
    assert (str(days[0]), str(days[-1])) == ("1985-01-01", "2006-06-30")
    # the four sizes are nested: the first 6 instruments or all 30, G1 or L1
    assert e5x.SIZES == {"6i6y": (6, "G1"), "6i15y": (6, "L1"), "30i6y": (30, "G1"),
                         "30i15y": (30, "L1")}  # fmt: skip
    for size, (n, period) in e5x.SIZES.items():
        cells = e5x.design(size, SETTINGS)[1]
        assert all(
            c[0] == w["names"][:n] and c[1] == period for c, w in zip(cells, worlds, strict=True)
        )


def test_array_elements_partition_the_worlds_with_a_mix_of_conditions():
    for elements, size in ((e5x.DATA_ELEMENTS, 10), (e5x.EVAL_ELEMENTS, 5)):
        seen = []
        for k in range(1, elements + 1):
            mine = e5x.element_worlds(k, elements)
            assert len(mine) == size
            assert "null" in {w["rule"] for w in mine}
            assert "trend" in {w["rule"] for w in mine}
            seen += [w["index"] for w in mine]
        assert sorted(seen) == list(range(500))
    with pytest.raises(ValueError, match="outside"):
        e5x.element_worlds(51, e5x.DATA_ELEMENTS)


def test_task_counts_and_seeded_tasks_follow_the_plan():
    counts = {s: len(e5x.tasks(s, SETTINGS)) for s in e5x.SIZES}
    assert counts == {"6i6y": 660, "6i15y": 500, "30i6y": 500, "30i15y": 660}
    assert sum(counts.values()) == 2320
    worlds = {w["names"][0]: w for w in e5x.worlds()}
    for size in e5x.SIZES:
        tasks = e5x.tasks(size, SETTINGS)
        plain = {tuple(t["instruments"]): t for t in tasks if t["config"] == "e5x-TA"}
        assert len(plain) == 500
        assert {t["run"] for t in tasks} == {1}  # one run per world and size
        seeded = [t for t in tasks if t["config"] != "e5x-TA"]
        assert len(seeded) == (160 if size in ("6i6y", "30i15y") else 0)
        for t in seeded:
            w = worlds[t["instruments"][0]]
            assert t["config"] == f"e5x-TA-seed-{w['rule']}"  # only its own rule's worlds
            assert w["sharpe"] in (0.5, 1.0)
            assert t["seed"] == plain[tuple(t["instruments"])]["seed"]  # the unseeded seed
        if seeded:
            per = {(worlds[t["instruments"][0]]["rule"], worlds[t["instruments"][0]]["sharpe"])
                   for t in seeded}  # fmt: skip
            assert per == {(r, lv) for r in ("trend", "revert") for lv in (0.5, 1.0)}
    long = max(len(t["id"].replace("/", "__") + ".json.gz") for s in e5x.SIZES
               for t in e5x.tasks(s, SETTINGS))  # fmt: skip
    assert long <= 255  # a record's file name


def test_configurations_are_e5s_unchanged_and_seeded_with_the_planted_rule():
    plain, *seeded = e5x.configs(SETTINGS)
    assert plain.digest(SETTINGS) == gp_dev.e5_config(SETTINGS).digest(SETTINGS)
    assert [c.name for c in seeded] == ["e5x-TA-seed-trend", "e5x-TA-seed-revert"]
    for c, rule in zip(seeded, ("trend", "revert"), strict=True):
        assert c.seed_rules == (gp_dev.e5_oracle(rule),)
        assert (dict(c.gp), dict(c.fitness)) == (dict(plain.gp), dict(plain.fitness))
        assert c.digest(SETTINGS) != plain.digest(SETTINGS)


def test_qsub_commands_and_dry_counts_match_the_plan():
    jobs = e5x.job_counts(SETTINGS)
    assert jobs["plans"] == jobs["runs"] == {"gpdev-e5x-6i6y": 660, "gpdev-e5x-6i15y": 500,
                                             "gpdev-e5x-30i6y": 500, "gpdev-e5x-30i15y": 660}  # fmt: skip
    assert jobs["elements"] == {"gpdev-e5x-6i6y": 33, "gpdev-e5x-6i15y": 50,
                                "gpdev-e5x-30i6y": 125, "gpdev-e5x-30i15y": 330}  # fmt: skip
    assert jobs["total_runs"] == 2320
    assert (jobs["data_elements"], jobs["eval_elements"], jobs["total_elements"]) == (51, 100, 689)
    assert jobs["run_array_slots"] == 190
    assert jobs["dictionary"] == "460 conditions, 920 rules (long and short)"
    plan_text = (REPO_ROOT / "docs" / "e5_extension_plan.md").read_text()
    for line in jobs["qsub"]:
        assert line in plan_text  # the plan's commands, verbatim
    assert len(jobs["qsub"]) == plan_text.count("\nqsub ")
    for script in ("e5x_data.sge", "e5x_plan.sge", "e5x_eval.sge"):
        text = (REPO_ROOT / "scripts" / "ceres" / script).read_text()
        assert "scripts/e5x.py" in text
        assert "#$ -q all.q" in text


# --- learners ---------------------------------------------------------------------------------


def test_the_dictionary_holds_both_planted_rules_once_each_and_no_duplicates():
    from lpstgp.gp.variation import valid
    from lpstgp.runner import configs_from_settings, parse_tree

    lib = e5x._lib()
    reals, bools = e5x.terminals(lib)
    assert (len(reals), len(bools)) == (19, 4)  # the 23 terminals of ridge
    conditions = e5x.dictionary_conditions(lib)
    assert len(conditions) == 171 + 285 + 4 == 460
    rules = e5x.dictionary(lib)
    assert len(rules) == 920 == len(set(rules))
    for rule in ("trend", "revert"):
        assert rules.count(gp_dev.e5_oracle(rule)) == 1
    limits = configs_from_settings(SETTINGS)[0].limits
    for entry, exit_ in rules:
        assert valid(parse_tree(entry, lib), lib, limits)
        assert valid(parse_tree(exit_, lib), lib, limits)


def _box(tmp_path, rule, level, n_inst, period="G1", poison_from=None):
    """A small tier S world on the extension's dates, opened as the FIT sandbox; with
    ``poison_from``, every close from that date on is replaced by garbage."""
    from lpstgp.data import synthetic
    from lpstgp.data.store import modelling_store
    from lpstgp.sandbox import Sandbox
    from lpstgp.splits import Stage, all_periods

    days = e5x.dates(SETTINGS)
    days = days[days >= np.datetime64("1996-01-01")] if period == "G1" else days
    signal, lookback = e5x._signal(rule)
    close, _ = synthetic.simulate(len(days), n_inst, synthetic.world_seed("unit"), level, signal,
                                  lookback)  # fmt: skip
    if poison_from is not None:
        late = days >= np.datetime64(poison_from)
        close[late] = np.random.default_rng(9).uniform(1e-3, 1e6, close[late].shape)
    names = tuple(f"u{i:02d}" for i in range(n_inst))
    synthetic.write_world(tmp_path, names, days, close, {"rule": rule}, 2.0)
    store = modelling_store(tmp_path, SETTINGS)
    p = all_periods(SETTINGS)[period]
    return Sandbox.open(store, p, Stage.FIT, names, 504), p, names


@pytest.mark.slow
def test_the_best_single_rule_is_chosen_by_the_gps_fitness_and_finds_a_strong_plant(tmp_path):
    from lpstgp.backtest.costs import from_meta
    from lpstgp.gp.run import Problem
    from lpstgp.gp.variation import Rule
    from lpstgp.splits import Stage

    box, period, names = _box(tmp_path, "revert", 3.0, 2)
    _gp_cfg, cfg = gp_dev.e5_config(SETTINGS).resolved(SETTINGS)
    lib = e5x._lib()
    problem = Problem(lib, box.bars, period.scored_window(Stage.FIT),
                      {n: from_meta(box[n].meta) for n in names}, cfg, 2**26)  # fmt: skip
    entries = [(e5x._tree(e, lib), e5x._tree(x, lib)) for e, x in e5x.dictionary(lib)]
    best = e5x.best_rule(problem, entries)
    scores = [problem.score(Rule(e, x)).fitness for e, x in entries]
    assert best == scores.index(max(scores))  # the first of the highest
    planted = e5x.dictionary(lib).index(gp_dev.e5_oracle("revert"))
    assert scores[best] >= scores[planted]
    b = box[names[0]]
    ev = problem.evaluators[names[0]]
    lo = int(np.searchsorted(b.dates, np.datetime64(period.fit_start)))
    held = [gp_dev._positions(ev(entries[k][0]), ev(entries[k][1]), b, lo, len(b.dates), cfg)[0]
            for k in (best, planted)]  # fmt: skip
    assert gp_dev.match(held[0][lo:], held[1][lo:]) > 0.8  # a planted Sharpe of 3 is found


def _ridge_world(n=1500, seed=0, poison_from=None):
    rng = np.random.default_rng(seed)
    lr = rng.normal(0, 0.01, n)
    lr[0] = np.nan
    X = rng.normal(0, 1, (n, 3))
    X[:70] = np.nan  # warm-up
    lr[2:] += 0.004 * np.nan_to_num(X[:-2, 0])  # feature 0 predicts the return two bars later
    if poison_from is not None:
        lr[poison_from:] = rng.uniform(-5, 5, n - poison_from)
        X[poison_from:] = rng.uniform(-1e6, 1e6, (n - poison_from, 3))
    return X, lr


def test_ridge_learns_from_the_fit_window_only_and_its_positions_are_causal():
    _gp, cfg = gp_dev.e5_config(SETTINGS).resolved(SETTINGS)
    lo, hi = 100, 1200
    X, lr = _ridge_world()
    model = e5x.ridge_fit([e5x.ridge_rows(X, lr, lo, hi, cfg, 252)])
    assert model["coef"][0] > 0
    assert abs(model["coef"][0]) > 5 * max(map(abs, model["coef"][1:]))
    assert model["alpha"] in e5x.RIDGE_ALPHAS
    assert model["rows"] == hi - 2 - lo  # every bar t whose return two bars later is in the window
    # poisoned-future canary: bars from the window's end on never reach the model
    Xp, lrp = _ridge_world(poison_from=hi)
    assert e5x.ridge_fit([e5x.ridge_rows(Xp, lrp, lo, hi, cfg, 252)]) == model
    # prefix invariance: a position at bar t depends on bars up to t only
    entry, exit_ = e5x.ridge_signals(model, X)
    entry_p, exit_p = e5x.ridge_signals(model, Xp)
    np.testing.assert_array_equal(entry[:hi], entry_p[:hi])
    np.testing.assert_array_equal(exit_[:hi], exit_p[:hi])
    assert np.isnan(entry[:70]).all()
    assert np.isnan(exit_[:70]).all()
    assert ((entry[70:] + exit_[70:]) <= 1).all()


def test_ridge_features_are_the_terminals_and_prefix_invariant():
    lib = e5x._lib()
    reals, bools = e5x.terminals(lib)
    rng = np.random.default_rng(1)
    lr = rng.normal(0, 0.01, 800)
    lr[0] = np.nan
    lp = np.cumsum(np.nan_to_num(lr))
    full = e5x.ridge_features(lib, reals + bools, lp, lr)
    short = e5x.ridge_features(lib, reals + bools, lp[:600], lr[:600])
    assert full.shape == (800, 23)
    np.testing.assert_array_equal(full[:600], short)


def test_the_ridge_reads_only_its_fit_sandbox(tmp_path):
    """Through the real sandbox: garbage from the validation start on changes no FIT row and
    no coefficient of the ridge."""
    lib = e5x._lib()
    reals, bools = e5x.terminals(lib)
    _gp, cfg = gp_dev.e5_config(SETTINGS).resolved(SETTINGS)
    models = []
    for sub, poison in (("clean", None), ("dirty", "2005-07-01")):
        box, period, names = _box(tmp_path / sub, "null", 0.0, 2, poison_from=poison)
        blocks = []
        for name in names:
            b = box[name]
            assert b.dates[-1] < np.datetime64(period.val_start)
            X = e5x.ridge_features(lib, reals + bools, b.log_price, b.log_return)
            lo = int(np.searchsorted(b.dates, np.datetime64(period.fit_start)))
            blocks.append(e5x.ridge_rows(X, b.log_return, lo, len(b.dates), cfg, 252))
        models.append(e5x.ridge_fit(blocks))
    assert models[0] == models[1]


# --- found, null bars and controls ------------------------------------------------------------


def test_found_needs_both_the_null_bar_and_a_match_of_one_half():
    assert e5x.is_found({"fit_sharpe": 0.61, "match": 0.5}, 0.6)
    assert not e5x.is_found({"fit_sharpe": 0.6, "match": 0.9}, 0.6)  # above, not at, the bar
    assert not e5x.is_found({"fit_sharpe": 2.0, "match": 0.49}, 0.6)
    assert e5x.null_bar(np.arange(101)) == pytest.approx(95.0)


def _null_rows(learner, fit, fresh, match_trend, match_revert, size="6i6y", target=None,
               fresh_log=None):  # fmt: skip
    rows = []
    fresh_log = fresh if fresh_log is None else fresh_log
    for i, (f, s, sl, mt, mr) in enumerate(zip(fit, fresh, fresh_log, match_trend, match_revert,
                                               strict=True)):  # fmt: skip
        rows.append({"index": i, "world": f"n{i}", "rule": "null", "sharpe": 0.0, "size": size,
                     "learner": learner, "target": target, "fit_sharpe": f,
                     "fresh_sharpe": list(s), "fresh_log_sharpe": list(sl), "match_trend": mt,
                     "match_revert": mr})  # fmt: skip
    return rows


def test_null_bar_halves_out_of_sample_and_chance_level():
    rng = np.random.default_rng(0)
    fit = rng.normal(0.5, 0.2, 100)
    fresh = rng.normal(0.0, 0.05, (100, 8))
    mt = np.where(np.arange(100) % 10 == 0, 0.6, 0.1)  # 10% match trend by chance
    rows = _null_rows("dictionary", fit, fresh, mt, np.zeros(100))
    c = e5x.controls(rows)[("dictionary", "6i6y")]
    assert c["bar"] == pytest.approx(np.percentile(fit, 95))
    a, b = fit[:50], fit[50:]
    expected = int((a > np.percentile(b, 95)).sum() + (b > np.percentile(a, 95)).sum())
    assert c["halves_passes"] == expected
    assert c["pass_gate"] == (expected <= 13)
    per_sample = fresh.mean(axis=0)
    assert c["oos_mean"] == pytest.approx(per_sample.mean())
    assert c["oos_se"] == pytest.approx(per_sample.std(ddof=1) / np.sqrt(8))
    assert c["oos_log_mean"] == pytest.approx(per_sample.mean())  # the same figures given here
    assert c["oos_log_se"] == pytest.approx(per_sample.std(ddof=1) / np.sqrt(8))
    assert c["chance"]["trend"]["match"] == pytest.approx(0.1)
    assert c["chance"]["revert"]["match"] == 0.0
    gated = fit > c["bar"]
    assert c["chance"]["trend"]["found"] == pytest.approx(np.mean(mt[gated] >= 0.5))
    # a learner whose null-world rules all earn out of sample (before costs) fails that control
    biased = e5x.controls(_null_rows("ridge", fit, fresh + 0.3, mt, mt))[("ridge", "6i6y")]
    assert not biased["pass_oos"]
    # it is one-sided and reads the before-cost log figure: a loss after costs (turnover) passes,
    # a mean far below zero before costs passes and is flagged as unexpected
    costly = e5x.controls(_null_rows("ridge", fit, fresh - 0.3, mt, mt, fresh_log=fresh))
    assert costly[("ridge", "6i6y")]["pass_oos"]
    assert not costly[("ridge", "6i6y")]["oos_unexpected"]
    low = e5x.controls(_null_rows("ridge", fit, fresh, mt, mt, fresh_log=fresh - 0.3))
    assert low[("ridge", "6i6y")]["pass_oos"]
    assert low[("ridge", "6i6y")]["oos_unexpected"]
    # a learner whose second half all beat the first half's bar fails the gate
    leaky = e5x.controls(_null_rows("gp", np.r_[np.zeros(50), np.ones(50)], fresh, mt, mt))
    assert leaky[("gp", "6i6y")]["halves_passes"] == 50
    assert not leaky[("gp", "6i6y")]["pass_gate"]
    # the oracle has a null bar per planted rule
    both = _null_rows("oracle", fit, fresh, mt, mt, target="trend") + _null_rows(
        "oracle", fit + 1, fresh, mt, mt, target="revert")  # fmt: skip
    ctl = e5x.controls(both)
    assert ctl[("oracle:revert", "6i6y")]["bar"] == pytest.approx(
        ctl[("oracle:trend", "6i6y")]["bar"] + 1
    )


def test_the_halves_gate_passes_at_13_of_100_and_fails_at_14():
    """D-107: at most 13 of 100 null worlds through the halves, the bar's own split and
    percentile."""
    assert e5x.gate_holds(13, 100)
    assert not e5x.gate_holds(14, 100)
    rng = np.random.default_rng(7)
    seen = {}
    for _ in range(5000):  # null figures whose second half is shifted a little
        fit = np.r_[rng.normal(0, 1, 50), rng.normal(rng.uniform(0, 1.5), 1, 50)]
        seen.setdefault(e5x.halves_passes(fit), fit)
        if 13 in seen and 14 in seen:
            break
    zero = np.zeros(100)
    for passes, holds in ((13, True), (14, False)):
        fit = seen[passes]
        a, b = fit[:50], fit[50:]
        assert passes == int((a > e5x.null_bar(b)).sum() + (b > e5x.null_bar(a)).sum())
        c = e5x.controls(_null_rows("gp", fit, np.zeros((100, 8)), zero, zero))[("gp", "6i6y")]
        assert c["halves_passes"] == passes
        assert c["pass_gate"] is holds


@pytest.fixture(scope="module")
def null_fresh(tmp_path_factory):
    """Eight fresh null samples (30 instruments, the experiment's length) from seeds of their own,
    not the experiment's, read by ``Fresh`` as on CERES."""
    out = tmp_path_factory.mktemp("fresh")
    mp = pytest.MonkeyPatch()
    mp.setattr(e5x, "fresh_name", lambda rule, level, k: f"test-oos-{rule}{k}")
    mp.setattr(e5x, "fresh_dir", lambda _paths: out)
    for k in range(1, e5x.FRESH_SAMPLES + 1):
        e5x.write_fresh("null", 0.0, k, out)
    _gp, cfg = gp_dev.e5_config(SETTINGS).resolved(SETTINGS)
    try:
        fresh = e5x.Fresh(None, "null", 0.0, e5x._lib(), cfg)  # reads the samples now
    finally:
        mp.undo()  # so that no other test in the module sees the test-only names
    return fresh


def _oos_control(fresh, signals, worlds=4):
    """The out-of-sample control of a learner whose null-world rules are all ``signals``."""
    scored = fresh.score(signals, ())
    n = worlds
    rows = _null_rows("dictionary", np.zeros(n), [scored["fresh_sharpe"]] * n, np.zeros(n),
                      np.zeros(n), fresh_log=[scored["fresh_log_sharpe"]] * n)  # fmt: skip
    return e5x.controls(rows)[("dictionary", "6i6y")]


def _constant(value):
    return lambda inst: (np.full(len(inst.bars.log_return), value[0], dtype=float),
                         np.full(len(inst.bars.log_return), value[1], dtype=float))  # fmt: skip


def test_rules_that_cannot_see_ahead_pass_the_out_of_sample_control_on_null_data(null_fresh):
    """D-107: before costs on log returns, one-sided: turnover, a long bias and no trading at all
    pass on null data; the after-cost figure (still printed) is what the first rule failed on."""
    always_long = _oos_control(null_fresh, _constant((1.0, 0.0)))
    never = _oos_control(null_fresh, _constant((0.0, 0.0)))

    def flip(inst):  # long and short in turn every bar: the costliest rule there is
        n = len(inst.bars.log_return)
        odd = (np.arange(n) % 2).astype(float)
        return odd, 1.0 - odd

    costly = _oos_control(null_fresh, flip)
    for c in (always_long, never, costly):
        assert c["pass_oos"]
        assert not c["oos_unexpected"]
    assert never["oos_log_mean"] == never["oos_mean"] == 0.0  # flat throughout
    assert costly["oos_mean"] < -e5x.OOS_SE * costly["oos_se"]  # fails as first written


def test_a_rule_with_a_planted_edge_fails_the_out_of_sample_control(null_fresh):
    """A rule that sees the return it is paid (the bar ``LAG`` ahead) on one bar in ten."""
    lag = null_fresh.cfg.execution_lag

    def peek(inst):
        lr = np.nan_to_num(inst.bars.log_return)
        ahead = np.r_[lr[lag:], np.zeros(lag)]
        seen = np.arange(len(lr)) % 10 == 0
        return (seen & (ahead > 0)).astype(float), (seen & (ahead < 0)).astype(float)

    c = _oos_control(null_fresh, peek)
    assert not c["pass_oos"]
    assert c["oos_log_mean"] > e5x.OOS_SE * c["oos_log_se"]


def _element(paths, k, rows, digest="d", version="v1", evaluation="e", dirty=False):
    out = paths.results_dir / "campaigns" / e5x.EVAL / "rows" / f"element{k:03d}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"element": k, "code_version": version, "dirty": dirty, "source_digest": digest,
               "eval_digest": evaluation, "rows": rows}  # fmt: skip
    if dirty == "missing":
        del payload["dirty"]
    out.write_text(json.dumps(payload))


def _row(world, size="6i6y", learner="gp", target=None):
    return {"world": world, "size": size, "learner": learner, "target": target}


def test_read_rows_reads_one_digest_one_version_and_no_duplicates(tmp_path):
    from types import SimpleNamespace

    paths = SimpleNamespace(results_dir=tmp_path)
    with pytest.raises(e5x.RowsError, match="no evaluation rows"):
        e5x.read_rows(paths, digest="d", evaluation="e")
    _element(paths, 1, [_row("n0"), _row("n0", learner="oracle", target="trend"),
                        _row("n0", learner="oracle", target="revert")])  # fmt: skip
    _element(paths, 2, [_row("n1"), _row("n1", size="30i6y")])
    rows, version = e5x.read_rows(paths, digest="d", evaluation="e")
    assert (len(rows), version) == (5, "v1")


def test_read_rows_refuses_another_source_digest(tmp_path):
    from types import SimpleNamespace

    paths = SimpleNamespace(results_dir=tmp_path)
    _element(paths, 1, [_row("n0")])
    _element(paths, 2, [_row("n1")], digest="other")
    with pytest.raises(e5x.RowsError, match=r"element002\.json: source digest other"):
        e5x.read_rows(paths, digest="d", evaluation="e")
    with pytest.raises(e5x.RowsError, match=r"element001\.json: source digest d"):
        e5x.read_rows(paths, digest="other", evaluation="e")  # the reporting code's, in every file


def test_read_rows_refuses_mixed_code_versions(tmp_path):
    from types import SimpleNamespace

    paths = SimpleNamespace(results_dir=tmp_path)
    _element(paths, 1, [_row("n0")])
    _element(paths, 2, [_row("n1")], version="v2")
    with pytest.raises(e5x.RowsError, match="mixed code versions"):
        e5x.read_rows(paths, digest="d", evaluation="e")


def test_read_rows_refuses_a_duplicate_row(tmp_path):
    from types import SimpleNamespace

    paths = SimpleNamespace(results_dir=tmp_path)
    _element(paths, 1, [_row("n0", learner="oracle", target="trend")])
    _element(paths, 2, [_row("n0", learner="oracle", target="trend")])
    with pytest.raises(e5x.RowsError, match="duplicate row"):
        e5x.read_rows(paths, digest="d", evaluation="e")


def test_read_rows_refuses_another_evaluation_script_digest(tmp_path):
    from types import SimpleNamespace

    paths = SimpleNamespace(results_dir=tmp_path)
    _element(paths, 1, [_row("n0")])
    _element(paths, 2, [_row("n1")], evaluation="other")
    with pytest.raises(e5x.RowsError, match=r"element002\.json: evaluation-script digest other"):
        e5x.read_rows(paths, digest="d", evaluation="e")
    with pytest.raises(e5x.RowsError, match=r"element001\.json: evaluation-script digest e"):
        e5x.read_rows(paths, digest="d", evaluation="other")  # the reporting code's, in every file


def test_the_evaluation_digest_covers_both_scripts(tmp_path):
    for name in e5x.EVAL_CODE:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("x = 1\n")
    before = e5x.eval_digest(tmp_path)
    assert e5x.eval_digest() == e5x.eval_digest(REPO_ROOT)
    for name in e5x.EVAL_CODE:
        (tmp_path / name).write_text("x = 2\n")
        assert e5x.eval_digest(tmp_path) != before
        before = e5x.eval_digest(tmp_path)


@pytest.mark.parametrize("version", ["unknown", "", None])
def test_read_rows_refuses_an_unknown_code_version(tmp_path, version):
    from types import SimpleNamespace

    paths = SimpleNamespace(results_dir=tmp_path)
    _element(paths, 1, [_row("n0")], version=version)
    with pytest.raises(e5x.RowsError, match="unknown code version"):
        e5x.read_rows(paths, digest="d", evaluation="e")


@pytest.mark.parametrize("dirty", [True, None, "missing"])
def test_read_rows_refuses_rows_from_a_dirty_or_unknown_tree(tmp_path, dirty):
    from types import SimpleNamespace

    paths = SimpleNamespace(results_dir=tmp_path)
    _element(paths, 1, [_row("n0")])
    _element(paths, 2, [_row("n1")], dirty=dirty)
    with pytest.raises(e5x.RowsError, match=r"element002\.json: written from a dirty"):
        e5x.read_rows(paths, digest="d", evaluation="e")


def test_the_dirty_flag_ignores_logs_and_results_only(tmp_path):
    import subprocess

    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=tmp_path,
                       check=True, capture_output=True)  # fmt: skip

    git("init", "-q")
    (tmp_path / ".gitignore").write_text("ignored/\n")
    (tmp_path / "a.py").write_text("a = 1\n")
    git("add", ".")
    git("commit", "-q", "-m", "c")
    assert e5x.code_state(tmp_path)[1] is False
    for folder in ("logs", "results", "ignored"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "x.txt").write_text("x\n")
    assert e5x.code_state(tmp_path)[1] is False
    (tmp_path / "new.py").write_text("b = 1\n")  # an untracked file elsewhere
    assert e5x.code_state(tmp_path)[1] is True
    (tmp_path / "new.py").unlink()
    (tmp_path / "a.py").write_text("a = 2\n")  # a change to a tracked file
    assert e5x.code_state(tmp_path)[1] is True


def test_the_report_needs_its_code_version_in_collection_md(tmp_path):
    path = tmp_path / "collection.md"
    with pytest.raises(e5x.RowsError, match="does not exist"):
        e5x.check_collection("abc1234", path)
    full = "abc1234def5678abc1234def5678abc1234def56"
    path.write_text(f"# Collection\n\nCommit {full} on CERES; 2320 runs.\n")
    e5x.check_collection("abc1234", path)  # short against full
    e5x.check_collection(full, path)
    path.write_text("Commit abc1234 on CERES.\n")
    e5x.check_collection(full, path)  # full against short
    e5x.check_collection("ABC1234", path)
    with pytest.raises(e5x.RowsError, match="does not record the code version 1234abc"):
        e5x.check_collection("1234abc", path)
    path.write_text("Commit abc12 (too short to be a hash).\n")
    with pytest.raises(e5x.RowsError, match="does not record"):
        e5x.check_collection("abc1234", path)


@pytest.mark.parametrize(("k", "holds", "unexpected"), [
    (3.4, True, False), (3.6, False, False), (-3.4, True, False), (-3.6, True, True),
])  # fmt: skip
def test_the_out_of_sample_control_turns_at_three_and_a_half_standard_errors(k, holds, unexpected):
    """Hand-made figures at +-3.4 and +-3.6 standard errors: fails above +3.5, flagged below
    -3.5 (D-107). It would fail with OOS_SE at 2 or at 5."""
    assert e5x.OOS_SE == 3.5
    noise = np.array([1.0, -1.0] * 4)  # mean 0; standard error over 8 samples sqrt(1 / 7)
    se = noise.std(ddof=1) / np.sqrt(8)
    per_sample = noise + k * se
    log = np.tile(per_sample, (10, 1))  # the same figures for every null-world rule
    c = e5x.controls(_null_rows("gp", np.zeros(10), np.zeros((10, 8)), np.zeros(10),
                                np.zeros(10), fresh_log=log))[("gp", "6i6y")]  # fmt: skip
    assert c["oos_log_mean"] / c["oos_log_se"] == pytest.approx(k)
    assert c["pass_oos"] is holds
    assert c["oos_unexpected"] is unexpected


def test_the_report_prints_the_code_version_and_flags_an_unexpected_loss():
    fit = np.linspace(0, 1, 100)
    fresh = np.tile(np.linspace(-1, 1, 8), (100, 1)) * 0.01
    rows = _null_rows("ridge", fit, fresh, np.zeros(100), np.zeros(100), fresh_log=fresh - 0.3)
    summary = e5x.summarise(rows, "abc1234")
    text = e5x.report(summary)
    assert "Code version: abc1234" in text
    assert "holds (unexpected)" in text
    assert "**Unexpected (for Michael):**" in text
    assert "ridge/6i6y" in text


# --- the reading rule -------------------------------------------------------------------------


def _found(rate, n=80, offset=0):
    k = round(rate * n)
    out = [False] * n
    for i in range(k):
        out[(i + offset) % n] = True
    return out


OK = {k: True for k in e5x.LEARNERS}


def test_every_verdict_of_the_reading_rule_on_hand_made_rows():
    v = e5x.verdict
    # the GP is the bottleneck: a reference at >= 50%, the GP 20 points fewer, sign test p < 0.05
    got = v({"oracle": _found(0.9), "dictionary": _found(0.6), "ridge": _found(0.3),
             "gp": _found(0.3)}, OK)  # fmt: skip
    assert got["verdict"] == "the GP is the bottleneck"
    assert got["reference"] == "dictionary"
    assert got["sign_p_dictionary"] < 0.05
    # ... and ridge is the better reference
    got = v({"oracle": _found(0.9), "dictionary": _found(0.2), "ridge": _found(0.55),
             "gp": _found(0.3)}, OK)  # fmt: skip
    assert got["verdict"] == "the GP is the bottleneck"
    assert got["reference"] == "ridge"
    # only 15 points fewer: not the bottleneck; the reference finds it: inconclusive
    got = v({"oracle": _found(0.9), "dictionary": _found(0.6), "ridge": _found(0.3),
             "gp": _found(0.45)}, OK)  # fmt: skip
    assert got["verdict"] == "inconclusive"
    assert got["finders"] == ["dictionary"]
    # 20 points fewer but the sign test fails (20 worlds; the GP finds it in other worlds)
    got = v({"oracle": _found(0.9, 20), "dictionary": _found(0.5, 20), "ridge": _found(0.1, 20),
             "gp": _found(0.3, 20, offset=10)}, OK)  # fmt: skip
    assert got["sign_p_dictionary"] >= 0.05
    assert got["verdict"] == "inconclusive"
    # underpowered for any learner: the oracle below 80%, everyone else below 50%
    got = v({"oracle": _found(0.5), "dictionary": _found(0.2), "ridge": _found(0.1),
             "gp": _found(0.1)}, OK)  # fmt: skip
    assert got["verdict"] == "underpowered for any learner"
    # underpowered for a learner that must search: the oracle at 80% or more
    got = v({"oracle": _found(0.8), "dictionary": _found(0.49), "ridge": _found(0.1),
             "gp": _found(0.4)}, OK)  # fmt: skip
    assert got["verdict"] == "underpowered for a learner that must search"
    # both find it: inconclusive, reported as found
    got = v({"oracle": _found(1.0), "dictionary": _found(0.7), "ridge": _found(0.2),
             "gp": _found(0.6)}, OK)  # fmt: skip
    assert got["verdict"] == "inconclusive"
    assert got["finders"] == ["dictionary", "gp"]
    # a failed control comes first, whatever the rates
    bad = OK | {"ridge": False}
    got = v({"oracle": _found(0.9), "dictionary": _found(0.6), "ridge": _found(0.3),
             "gp": _found(0.3)}, bad)  # fmt: skip
    assert got["verdict"] == "inconclusive (control)"
    assert got["failed_controls"] == ["ridge"]


def test_no_verdict_on_an_incomplete_set():
    full = {k: _found(0.3) for k in e5x.LEARNERS}
    assert e5x.verdict(full, OK) is not None
    assert e5x.verdict({k: full[k] for k in ("oracle", "dictionary", "ridge")}, OK) is None
    assert e5x.verdict(full | {"gp": _found(0.3, n=79)}, OK) is None
    assert e5x.verdict(full, OK | {"gp": None}) is None
    assert e5x.verdict({k: [] for k in e5x.LEARNERS}, OK) is None


def test_the_detection_threshold_needs_every_level_upwards():
    assert e5x.threshold({0.25: 0.6, 0.5: 0.4, 0.75: 0.5, 1.0: 0.7, 1.5: 0.9}) == 0.75
    assert e5x.threshold({0.25: 0.6, 0.5: 0.6, 0.75: 0.6, 1.0: 0.7, 1.5: 0.9}) == 0.25
    assert e5x.threshold({0.25: 0.9, 1.0: 0.9, 1.5: 0.4}) is None


NULL_FRESH = [0.01, -0.01, 0.02, -0.02, 0.03, -0.03, 0.01, -0.01]  # mean 0 in every sample


def _rows_for(world, size, learner, fit, match, fresh, **extra):
    rule = world["rule"]
    fresh = list(fresh) if isinstance(fresh, list) else [fresh] * 8
    row = {"index": world["index"], "world": world["world"], "rule": rule,
           "sharpe": world["sharpe"], "size": size, "learner": learner, "fit_sharpe": fit,
           "fresh_sharpe": fresh, "fresh_log_sharpe": fresh, "fit_fitness": fit,
           **extra}  # fmt: skip
    if rule == "null":
        row |= {"match_trend": match, "match_revert": match}
    else:
        row[f"match_{rule}"] = match
    return row


def _synthetic_rows(rate_of, drop=0):
    """Rows of every world, size and learner: on planted worlds a learner finds the edge in the
    first ``rate_of(learner, level)`` share of each condition's worlds."""
    rows = []
    by_condition = {}
    for w in e5x.worlds():
        by_condition.setdefault((w["rule"], w["sharpe"]), []).append(w)
    for (rule, level), ws in by_condition.items():
        for j, w in enumerate(ws):
            for size in e5x.SIZES:
                if rule == "null":
                    spread = 0.001 * ((37 * j) % 100)  # a permutation: both halves alike
                    for t in e5x.RULES:
                        rows.append(_rows_for(w, size, "oracle", 0.3 + spread, 1.0, NULL_FRESH,
                                              target=t))  # fmt: skip
                    for k in ("dictionary", "ridge", "gp"):
                        rows.append(_rows_for(w, size, k, 0.5 + spread, 0.0, NULL_FRESH,
                                              d098_gated=False))  # fmt: skip
                    continue
                for k in ("oracle", "dictionary", "ridge", "gp"):
                    hit = j < round(rate_of(k, level) * len(ws))
                    extra = {"target": rule} if k == "oracle" else {}
                    if k == "gp":
                        extra["d098_gated"] = hit
                    rows.append(_rows_for(w, size, k, 2.0 if hit else 0.0,
                                          1.0 if hit else 0.0, level * 0.8, **extra))  # fmt: skip
                if size in e5x.SEEDED_SIZES and level in e5x.SEEDED_LEVELS:
                    rows.append(_rows_for(w, size, "gp_seeded", 1.0, 0.95, level * 0.8))
    return rows[: len(rows) - drop]


def test_the_summary_reads_the_deciding_cell_and_prints_a_verdict_only_when_complete():
    def rate_of(learner, level):
        return {"oracle": 0.5, "dictionary": 0.2, "ridge": 0.1, "gp": 0.1}[learner] if level <= 0.5 \
            else 0.9  # fmt: skip

    rows = _synthetic_rows(rate_of)
    summary = e5x.summarise(rows)
    assert summary["complete"]
    assert summary["missing_rows"] == 0
    assert summary["rows"] == len(e5x.expected_rows())
    d = summary["deciding"]
    assert d["worlds"] == 80  # the two planted rules pooled
    assert d["rates"] == pytest.approx({"oracle": 0.5, "dictionary": 0.2, "ridge": 0.1, "gp": 0.1})
    assert d["verdict"] == "underpowered for any learner"
    assert set(summary["verdicts"]) == set(e5x.SIZES)
    assert summary["thresholds"]["6i6y/gp"]["pooled"] == 0.75
    cell = summary["cells"]["6i6y/trend/0.5/gp"]
    assert cell["found"] == pytest.approx(0.1)
    assert cell["d098_gated"] == pytest.approx(0.1)
    assert cell["fresh_share"] == pytest.approx(1.0)
    assert summary["planted_fresh"]["trend/0.5"]["mean"] == pytest.approx(0.4)
    seeded = summary["cells"]["6i6y/trend/0.5/gp_seeded"]
    assert seeded["kept"] == 1.0
    assert seeded["kept_where_missed"] == seeded["missed_by_gp"] == 36
    text = e5x.report(summary)
    assert (
        "**Verdict (6i6y, planted Sharpe 0.5, 80 worlds):** underpowered for any learner." in text
    )
    # one row missing: the tables are printed, the thresholds and verdicts are not
    partial = e5x.summarise(_synthetic_rows(rate_of, drop=1))
    assert not partial["complete"]
    assert partial["deciding"] is None
    assert not partial["thresholds"]
    text = e5x.report(partial)
    assert "incomplete: 1 missing" in text
    assert "**Verdict" not in text


def _low_rates(learner, level):
    return {"oracle": 0.5, "dictionary": 0.2, "ridge": 0.1, "gp": 0.1}[learner] if level <= 0.5 \
        else 0.9  # fmt: skip


def _assert_nothing_read(summary, breaches):
    assert summary["ceiling_breaches"] == breaches
    assert summary["withheld_by_ceiling"]
    assert summary["verdicts"]  # e5x.json keeps the figures, flagged
    assert summary["thresholds"]
    text = e5x.report(summary)
    assert f"**Not read: oracle's ceiling exceeded in {', '.join(breaches)}; the harness is " \
        "examined.**" in text  # fmt: skip
    assert "## Detection thresholds" not in text
    assert "## Verdicts" not in text
    assert "**Verdict" not in text
    assert "| 6i6y | trend | 0.5 | gp | 10% |" in text  # the cells are still printed


def test_the_oracles_ceiling_stops_the_reading():
    """D-108: a breach is a harness fault, not a failed control: no verdict and no threshold
    anywhere, the cells named."""

    def rate_of(learner, level):
        return {"oracle": 0.5, "dictionary": 0.7, "ridge": 0.1, "gp": 0.1}[learner]

    summary = e5x.summarise(_synthetic_rows(rate_of))
    assert all(set(v) == {"gate", "oos"} for v in summary["controls_ok"].values())
    assert summary["deciding"]["verdict"] != "inconclusive (control)"  # the controls hold
    breaches = [f"{size}/{rule}/{lv:g}/dictionary" for size in e5x.SIZES for rule in e5x.RULES
                for lv in e5x.LEVELS]  # fmt: skip
    _assert_nothing_read(summary, breaches)


def test_a_ceiling_breach_at_one_size_withholds_every_size():
    rows = _synthetic_rows(_low_rates)
    planted = [r for r in rows if r["size"] == "30i15y" and r["rule"] == "trend"
               and r["sharpe"] == 0.25 and r["learner"] == "dictionary"]  # fmt: skip
    for r in planted[:30]:  # 75% against the oracle's 50%
        r |= {"fit_sharpe": 2.0, "match_trend": 1.0}
    summary = e5x.summarise(rows)
    assert summary["complete"]
    assert summary["deciding"]["verdict"] == "underpowered for any learner"  # kept in the JSON
    _assert_nothing_read(summary, ["30i15y/trend/0.25/dictionary"])
    assert "| 6i6y | ridge |" not in e5x.report(summary)  # no threshold at the other sizes


def _fail_gate(rows, learner, size, target=None):
    """The null worlds' second half all above the first half's bar: 50 of 100 pass."""
    for r in rows:
        if (
            r["rule"] == "null"
            and r["learner"] == learner
            and r["size"] == size
            and (target is None or r.get("target") == target)
        ):
            r["fit_sharpe"] = 0.0 if r["index"] < 50 else 1.0


def test_a_failed_halves_gate_withholds_that_learners_cells_and_thresholds_at_that_size():
    """D-108: ridge at 30i6y, the oracle's trend bar at 6i15y and the GP at 6i6y fail their
    gates; their figures there read "not read (gate)", the JSON keeps them flagged, and the
    other learners and sizes are printed."""
    rows = _synthetic_rows(_low_rates)
    _fail_gate(rows, "ridge", "30i6y")
    _fail_gate(rows, "oracle", "6i15y", target="trend")
    _fail_gate(rows, "gp", "6i6y")
    summary = e5x.summarise(rows)
    assert summary["complete"]
    assert not summary["ceiling_breaches"]
    cells, nr = summary["cells"], e5x.NOT_READ
    assert not summary["controls"]["ridge/30i6y"]["pass_gate"]
    assert not summary["controls"]["oracle:trend/6i15y"]["pass_gate"]
    assert summary["controls"]["oracle:revert/6i15y"]["pass_gate"]
    # the JSON keeps every figure, flagged
    assert cells["30i6y/trend/0.5/ridge"]["withheld"] == "gate"
    assert cells["30i6y/trend/0.5/ridge"]["found"] == pytest.approx(0.1)
    assert cells["6i6y/trend/0.5/ridge"]["withheld"] is None
    assert cells["30i6y/trend/0.5/dictionary"]["withheld"] is None
    assert cells["6i15y/trend/0.5/oracle"]["withheld"] == "gate"
    assert cells["6i15y/revert/0.5/oracle"]["withheld"] is None
    assert cells["6i6y/trend/0.5/gp_seeded"]["withheld"] == "gate"  # the seeded rows with the GP
    assert cells["30i15y/trend/0.5/gp_seeded"]["withheld"] is None
    t = summary["thresholds"]
    assert t["30i6y/ridge"]["withheld"] == ["pooled", "trend", "revert"]
    assert t["30i6y/ridge"]["pooled"] == 0.75
    assert t["6i15y/oracle"]["withheld"] == ["pooled", "trend"]
    assert t["6i6y/oracle"]["withheld"] == []
    assert t["6i6y/gp"]["withheld"] == ["pooled", "trend", "revert"]
    # a failed gate is a failed control at that size; the other sizes read on
    assert summary["verdicts"]["30i6y"]["verdict"] == "inconclusive (control)"
    assert summary["verdicts"]["30i6y"]["failed_controls"] == ["ridge"]
    assert summary["verdicts"]["6i15y"]["failed_controls"] == ["oracle"]
    assert summary["verdicts"]["30i15y"]["verdict"] == "underpowered for any learner"
    text = e5x.report(summary)
    row = " | ".join([nr] * 6)
    assert f"| 30i6y | trend | 0.5 | ridge | {row} |" in text
    assert "| 30i6y | trend | 0.5 | dictionary | 20% |" in text
    assert "| 6i6y | trend | 0.5 | ridge | 10% |" in text
    assert f"| 6i15y | trend | 0.5 | oracle | {row} |" in text
    assert "| 6i15y | revert | 0.5 | oracle | 50% |" in text
    assert f"| 6i6y | trend | 0.5 | {row} |" in text  # the seeded row at 6i6y
    assert "| 30i15y | trend | 0.5 | 40 | 100% |" in text
    assert f"| 30i6y | ridge | {nr} | {nr} | {nr} |" in text
    assert "| 30i6y | dictionary | 0.75 | 0.75 | 0.75 |" in text
    assert f"| 6i15y | oracle | {nr} | {nr} | 0.25 |" in text
    assert "| 6i6y | oracle | 0.25 | 0.25 | 0.25 |" in text
    assert f"| 30i6y | 50% | 20% | {nr} | 10% | inconclusive (control) |" in text
    assert f"| 6i15y | {nr} | 20% | 10% | 10% | inconclusive (control) |" in text
    assert "| 30i15y | 50% | 20% | 10% | 10% | underpowered for any learner |" in text


# --- rehearsal --------------------------------------------------------------------------------


@pytest.mark.slow
def test_e5x_rehearsal_from_data_to_report(tmp_path, monkeypatch):
    """Two small worlds (one null, one planted) end to end on temporary paths: the data and
    fresh elements, the plans, cluster slices of the GP runs (seeded included), an evaluation
    element, and the report."""
    from lpstgp.campaign.execute import execute_slice, load_plan
    from lpstgp.campaign.plan import Config
    from lpstgp.config import load_paths

    paths_file = tmp_path / "paths.toml"
    paths_file.write_text(
        f'data_dir = "{tmp_path / "data"}"\nresults_dir = "{tmp_path / "results"}"\n'
        f'reports_dir = "{tmp_path / "reports"}"\ncache_dir = "{tmp_path / "cache"}"\n'
    )
    monkeypatch.setenv("LPSTGP_PATHS", str(paths_file))
    paths = load_paths()
    tiny = {"population": 8, "generations": 1, "elitism": 1, "hof_size": 2,
            "cache_bytes": 32 * 2**20}  # fmt: skip
    monkeypatch.setattr(gp_dev.wp4, "gp_arm", lambda name, lib, _s: Config(name, lib, gp=tiny))
    for name, value in {
        "POOL": 2, "SIZES": {"1i6y": (1, "G1"), "2i15y": (2, "L1")}, "RULES": ("trend",),
        "LEVELS": (1.5,), "WORLDS": 1, "NULL_WORLDS": 1, "SEEDED_SIZES": ("1i6y",),
        "SEEDED_LEVELS": (1.5,), "FRESH_SAMPLES": 2, "FRESH_BARS": 300, "DATA_ELEMENTS": 1,
        "EVAL_ELEMENTS": 1, "DECIDING_SIZE": "1i6y", "DECIDING_LEVEL": 1.5,
    }.items():  # fmt: skip
        monkeypatch.setattr(e5x, name, value)
    lib = e5x._lib()
    short = [*e5x.dictionary(lib)[:40], gp_dev.e5_oracle("trend")]  # a shorter dictionary
    monkeypatch.setattr(e5x, "dictionary", lambda lib=None: short)

    with pytest.raises(SystemExit):
        e5x.write_plans(paths, SETTINGS)  # no data yet
    assert e5x.data_element(1, paths, SETTINGS) == {"worlds": 2, "written": 2, "bars": 5609}
    assert e5x.data_element(1, paths, SETTINGS)["written"] == 0  # complete worlds are kept
    assert e5x.data_element(2, paths, SETTINGS) == {"fresh_samples": 4, "written": 4}
    files = sorted(p.name for p in (paths.tier_dir("S") / "processed").glob("*.parquet"))
    assert files == ["x00000.parquet", "x00001.parquet", "x00100.parquet", "x00101.parquet"]
    assert e5x.write_plans(paths, SETTINGS) == {"1i6y": 3, "2i15y": 2}
    for size in e5x.SIZES:
        plan_path = paths.results_dir / "campaigns" / e5x.campaign(size) / "tasks.json"
        plan = load_plan(plan_path)
        assert plan["tier"] == "S"
        n = len(plan["tasks"])
        assert execute_slice(plan_path, paths, SETTINGS, 0, n)["evolved"] == n
    seeded_record = sorted((paths.results_dir / "campaigns" / "gpdev-e5x-1i6y" / "tierS"
                            / "records").glob("e5x-TA-seed-trend*.json.gz"))  # fmt: skip
    assert len(seeded_record) == 1

    monkeypatch.setattr(e5x, "code_state", lambda: ("abc1234", False))  # as from a clean commit
    out = e5x.eval_element(1, paths, SETTINGS)
    rows = json.loads(out.read_text())["rows"]
    keys = {(r["index"], r["size"], e5x.learner_key(r)) for r in rows}
    assert keys == e5x.expected_rows()
    assert len(rows) == 2 * 2 * 4 + 1  # 2 worlds x 2 sizes x 4 learners, 1 seeded
    assert sum(r["rule"] == "trend" for r in rows) == 2 * 4 + 1
    oracle = [r for r in rows if r["learner"] == "oracle"]
    assert all(r["match_trend"] == 1.0 for r in oracle)  # the planted rule itself: 1 by definition
    assert all(-1.0 <= r["computed_match_trend"] <= 1.0 for r in oracle)
    assert all(len(r["fresh_sharpe"]) == len(r["fresh_log_sharpe"]) == 2 for r in rows)
    assert all(-1.0 <= r["match_trend"] <= 1.0 for r in rows)
    null = [r for r in rows if r["rule"] == "null"]
    assert all("match_trend" in r for r in null)
    ridge = [r for r in rows if r["learner"] == "ridge"]
    assert all(len(r["model"]["coef"]) == 23 for r in ridge)
    gp = [r for r in rows if r["learner"] in ("gp", "gp_seeded")]
    assert all(r["record_fitness"] == pytest.approx(r["fit_fitness"]) for r in gp)
    assert {r["fit_bars"] for r in rows if r["size"] == "1i6y"} != {
        r["fit_bars"] for r in rows if r["size"] == "2i15y"
    }  # 6 and 15 years of fit
    monkeypatch.setattr(e5x, "REPORTS", tmp_path / "reports" / "gpdev-e5x")
    read, version = e5x.read_rows(paths)
    assert len(read) == len(rows)
    assert version == "abc1234"
    with pytest.raises(e5x.RowsError, match="does not exist"):
        e5x.check_collection(version)
    e5x.REPORTS.mkdir(parents=True)
    (e5x.REPORTS / "collection.md").write_text("Code version on CERES: abc1234.\n")
    e5x.check_collection(version)
    summary = e5x.summarise(read, version)
    assert summary["complete"]
    assert f"Code version: {version}" in e5x.report(summary)
    assert summary["deciding"]["worlds"] == 1
    assert "**Verdict (1i6y" in e5x.report(summary)
