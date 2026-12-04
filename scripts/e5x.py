"""The E5 extension (D-106, docs/e5_extension_plan.md): reference learners, more data, a seeded run.

It decides a claim of the combined methods paper in regime-fusion-gp (D-105): with 6 instruments
and 6 years, could *any* learner show a planted edge of Sharpe 0.5, or does a simple learner find
it where the GP does not? Synthetic data only (tier S, ``lpstgp.data.synthetic``); E5's noise
model, cost, planted rules and GP configuration, unchanged (``gp_dev.py``'s E5 code is imported,
not changed).

Worlds   500: 100 null worlds and 40 per planted condition (trend, revert) x (0.25, 0.5, 0.75, 1,
         1.5). Each is generated once with 30 instruments on weekdays from 1985-01-01 to
         2006-06-30 (5,609 bars); the four sizes are nested in it: the first 6 instruments or all
         30, x G1 (6-year fit) or L1 (15-year fit), with the same validation year.
Learners on the FIT sandbox of the same worlds, sized and costed by the same engine:
         oracle      the planted rule itself, tested alone;
         dictionary  the best single rule of a fixed dictionary of one-comparison rules of the TA
                     grammar, each long and short, chosen by the GP's own fitness code;
         ridge       RidgeCV (leave-one-out, a fixed list of penalties) of the return two bars
                     later over trailing volatility on the 23 real-valued and Boolean terminals,
                     standardised on the fit window, pooled over the instruments; sign position;
         gp          E5's configuration, one run per world and size (the training-best rule);
         gp_seeded   the same with the planted rule in its first population (6x6 and 30x15,
                     Sharpe 0.5 and 1, each rule on its own worlds; same seeds), reported only.
Found    a learner finds the edge in a world when its chosen rule's training Sharpe is above its
         own null bar (the 95th percentile of that figure over the null worlds of the same size)
         and the rule's match with the planted rule on fresh data is at least 0.5.
Fresh    8 samples per condition (null included), 30 instruments x 20 years after a burn-in,
         seeded by name; every chosen rule is scored on all 8, after costs and (for the
         out-of-sample control, D-107) before costs on log returns.

Usage (CERES: scripts/ceres/e5x_*.sge; rag-server: report):
  python scripts/e5x.py data --element K     # K = 1..50: 10 worlds each; K = 51: fresh samples
  python scripts/e5x.py plan                 # the four plans; ends "2320 tasks"
  python scripts/e5x.py eval --element K     # K = 1..100: 5 worlds each, every learner and size
  python scripts/e5x.py jobs                 # the qsub lines, the dry counts, the dictionary size
  uv run python scripts/e5x.py report        # reports/gpdev-e5x/e5x.md and e5x.json; needs the
                                             # code version recorded in collection.md there
  uv run python scripts/e5x.py register      # the trial register, on rag-server
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gp_dev
from lpstgp.backtest.metrics import PERIODS_PER_YEAR
from lpstgp.campaign.plan import REGISTER, Config, plan_tasks, write_plan
from lpstgp.config import REPO_ROOT, load_paths, load_settings

CAMPAIGN = "gpdev-e5x"
EVAL = f"{CAMPAIGN}-eval"  # results_dir/campaigns/gpdev-e5x-eval/rows/element<K>.json
REPORTS = REPO_ROOT / "reports" / CAMPAIGN
START = "1985-01-01"  # first simulated bar: L1's fit starts 1990-07-01, after 504 warm-up bars
END_PERIOD = "G1"  # the data end with G1's (and L1's) validation year
POOL, SMALL = 30, 6
SIZES = {"6i6y": (6, "G1"), "6i15y": (6, "L1"), "30i6y": (30, "G1"), "30i15y": (30, "L1")}
RULES = ("trend", "revert")  # E5's one-condition rules; the combined rule is left out
LEVELS = (0.25, 0.5, 0.75, 1.0, 1.5)  # planted Sharpe per instrument, before costs
WORLDS, NULL_WORLDS = 40, 100
SEEDED_SIZES, SEEDED_LEVELS = ("6i6y", "30i15y"), (0.5, 1.0)
FRESH_SAMPLES, FRESH_BURN_IN, FRESH_BARS = 8, 600, 5040
DATA_ELEMENTS, EVAL_ELEMENTS = 50, 100  # data: element DATA_ELEMENTS + 1 writes the fresh samples
COUNTS = {"6i6y": 20, "6i15y": 10, "30i6y": 4, "30i15y": 2}  # tasks per array element
UNSEEDED = "e5x-TA"
LEARNERS = ("oracle", "dictionary", "ridge", "gp")  # judged by "found"; gp_seeded is reported
# The reading rule (section 1 of the plan), fixed before any run.
FOUND_MATCH, KEEP_MATCH, NULL_PERCENTILE = 0.5, 0.9, 95.0
FIND_RATE, GP_GAP, SIGN_ALPHA, ORACLE_MARK = 0.5, 0.20, 0.05, 0.80
# Null halves: at most 13 of 100 pass (D-107; 6.6 expected); oracle ceiling: 15 points.
GATE_MAX_PASSES, GATE_OF, CEILING = 13, 100, 0.15
# Out of sample (D-107): the null-world rules' mean before-cost log-return Sharpe over the fresh
# samples fails above OOS_SE standard errors; below -OOS_SE it is flagged as unexpected.
OOS_SE = 3.5
DECIDING_SIZE, DECIDING_LEVEL = "6i6y", 0.5
RIDGE_ALPHAS = tuple(float(a) for a in np.logspace(-2, 6, 9))  # one per decade
LAG = 2  # the execution lag: decide at bar t, earn bar t + 2's return
# The qsub commands of the plan, section 4: (script, campaign, count, first, last, tc).
JOBS = (
    ("e5x_data.sge", None, None, 1, 2, 2),
    ("e5x_data.sge", None, None, 3, 51, 49),
    ("e5x_plan.sge", None, None, None, None, None),
    ("tasks.sge", "gpdev-e5x-6i6y", 20, 1, 2, 2),
    ("tasks.sge", "gpdev-e5x-30i15y", 2, 1, 2, 2),
    ("tasks.sge", "gpdev-e5x-6i6y", 20, 3, 33, 30),
    ("tasks.sge", "gpdev-e5x-6i15y", 10, 1, 50, 40),
    ("tasks.sge", "gpdev-e5x-30i6y", 4, 1, 125, 60),
    ("tasks.sge", "gpdev-e5x-30i15y", 2, 3, 330, 60),
    ("e5x_eval.sge", None, None, 1, 2, 2),
    ("e5x_eval.sge", None, None, 3, 100, 60),
)


# --- worlds and data --------------------------------------------------------------------------


def worlds() -> list[dict]:
    """Every world, in index order: null worlds, then trend and revert by level. Instrument names
    are short (``x<world><instrument>``): a 30-instrument task id must fit in a file name."""
    conditions = [("null", 0.0, NULL_WORLDS)] + [(r, lv, WORLDS) for r in RULES for lv in LEVELS]
    out, index = [], 0
    for rule, level, count in conditions:
        for w in range(1, count + 1):
            out.append({
                "index": index, "world": f"e5x-{rule}{round(100 * level):03d}w{w:03d}",
                "rule": rule, "sharpe": level,
                "names": tuple(f"x{index:03d}{j:02d}" for j in range(POOL)),
            })  # fmt: skip
            index += 1
    return out


def element_worlds(element: int, elements: int) -> list[dict]:
    """The worlds of one array element (1-based): every ``elements``-th world, so each element
    holds a mix of conditions (and the test elements time the planted worlds too)."""
    if not 1 <= element <= elements:
        raise ValueError(f"element {element} is outside 1..{elements}")
    return [w for w in worlds() if w["index"] % elements == element - 1]


def dates(settings) -> np.ndarray:
    """Weekdays from START to the end of G1's (and L1's) validation year."""
    from lpstgp.splits import all_periods

    end = all_periods(settings)[END_PERIOD].test_start
    days = np.arange(np.datetime64(START), np.datetime64(end), dtype="datetime64[D]")
    return days[np.is_busday(days)]


def fresh_conditions() -> list[tuple[str, float]]:
    return [("null", 0.0)] + [(r, lv) for r in RULES for lv in LEVELS]


def fresh_name(rule: str, level: float, k: int) -> str:
    return f"e5x-{rule}{round(100 * level):03d}fresh{k}"


def fresh_dir(paths) -> Path:
    from lpstgp.data import synthetic

    return paths.tier_dir(synthetic.TIER) / "e5x_fresh"  # beside, not in, the store's files


def _signal(rule: str):
    return (None, 0) if rule == "null" else gp_dev.e5_signal(rule)


def write_world(world: dict, tier_dir: Path, days: np.ndarray) -> None:
    from lpstgp.data import synthetic

    signal, lookback = _signal(world["rule"])
    close, _planted = synthetic.simulate(
        len(days), POOL, synthetic.world_seed(world["world"]), world["sharpe"], signal, lookback,
        lag=LAG,
    )  # fmt: skip
    planted = {"world": world["world"], "rule": world["rule"], "sharpe": world["sharpe"]}
    if world["rule"] != "null":
        planted["entry"], planted["exit"] = gp_dev.e5_oracle(world["rule"])
    synthetic.write_world(tier_dir, world["names"], days, close, planted, gp_dev.E5_COST_BPS)


def write_fresh(rule: str, level: float, k: int, out_dir: Path) -> Path:
    """One fresh sample: POOL instruments x (burn-in + FRESH_BARS) closes, seeded by its name."""
    from lpstgp.data import synthetic
    from lpstgp.runner import write_atomic_bytes

    name = fresh_name(rule, level, k)
    signal, lookback = _signal(rule)
    close, _planted = synthetic.simulate(
        FRESH_BURN_IN + FRESH_BARS, POOL, synthetic.world_seed(name), level, signal, lookback,
        lag=LAG,
    )  # fmt: skip
    import io

    buffer = io.BytesIO()
    np.savez(buffer, close=close)
    path = out_dir / f"{name}.npz"
    write_atomic_bytes(path, buffer.getvalue())
    return path


def data_element(element: int, paths, settings) -> dict:
    """Elements 1..DATA_ELEMENTS write their worlds; element DATA_ELEMENTS + 1 the fresh samples.
    Complete worlds and samples are kept, so an element is safe to repeat."""
    from lpstgp.data import synthetic

    tier_dir = paths.tier_dir(synthetic.TIER)
    if element == DATA_ELEMENTS + 1:
        out_dir, written = fresh_dir(paths), 0
        for rule, level in fresh_conditions():
            for k in range(1, FRESH_SAMPLES + 1):
                if not (out_dir / f"{fresh_name(rule, level, k)}.npz").is_file():
                    write_fresh(rule, level, k, out_dir)
                    written += 1
        return {"fresh_samples": len(fresh_conditions()) * FRESH_SAMPLES, "written": written}
    days = dates(settings)
    mine = element_worlds(element, DATA_ELEMENTS)
    todo = [w for w in mine if not _world_complete(w, tier_dir)]
    for w in todo:
        write_world(w, tier_dir, days)
    return {"worlds": len(mine), "written": len(todo), "bars": len(days)}


def _world_complete(world: dict, tier_dir: Path) -> bool:
    return all((tier_dir / "processed" / f"{n}.parquet").is_file() for n in world["names"])


# --- plans ------------------------------------------------------------------------------------


def configs(settings) -> list[Config]:
    """E5's configuration unchanged, and the same seeded with each planted rule (arm 5's
    ``seed_rules``): the planted rule takes the first place of the initial population."""
    base = gp_dev.e5_config(settings)
    out = [Config(UNSEEDED, base.library, gp=base.gp, fitness=base.fitness)]
    for rule in RULES:
        out.append(Config(f"{UNSEEDED}-seed-{rule}", base.library, gp=base.gp,
                          fitness=base.fitness, seed_rules=(gp_dev.e5_oracle(rule),)))  # fmt: skip
    return out


def campaign(size: str) -> str:
    return f"{CAMPAIGN}-{size}"


def design(size: str, settings) -> tuple[list[Config], list, dict]:
    """(configurations, cells, seeded cells) of one size: one run per world; a seeded
    configuration gets only its own rule's worlds at SEEDED_LEVELS, and only at SEEDED_SIZES."""
    n, period = SIZES[size]
    cells = [(w["names"][:n], period) for w in worlds()]
    all_configs = configs(settings)
    if size not in SEEDED_SIZES:
        return all_configs[:1], cells, {}
    seeded = {
        f"{UNSEEDED}-seed-{rule}": [(w["names"][:n], period) for w in worlds()
                                    if w["rule"] == rule and w["sharpe"] in SEEDED_LEVELS]
        for rule in RULES
    }  # fmt: skip
    return all_configs, cells, seeded


def tasks(size: str, settings) -> list[dict]:
    """The tasks of one size's plan, as ``write_plan`` will write them (no data needed)."""
    chosen, cells, seeded = design(size, settings)
    return plan_tasks(chosen, cells, 1, seeded)


def write_plans(paths, settings) -> dict[str, int]:
    """The four plans, written where the data are (CERES). Every world and fresh sample must be
    on disk first. They do not touch the configuration register (``register`` does)."""
    from lpstgp.data import synthetic

    tier_dir = paths.tier_dir(synthetic.TIER)
    missing = [w["world"] for w in worlds() if not _world_complete(w, tier_dir)]
    missing += [fresh_name(r, lv, k) for r, lv in fresh_conditions()
                for k in range(1, FRESH_SAMPLES + 1)
                if not (fresh_dir(paths) / f"{fresh_name(r, lv, k)}.npz").is_file()]  # fmt: skip
    if missing:
        raise SystemExit(f"{len(missing)} worlds or fresh samples are missing (first: "
                         f"{missing[0]}): run every data element first")  # fmt: skip
    counts = {}
    for size in SIZES:
        chosen, cells, seeded = design(size, settings)
        path = write_plan(campaign(size), chosen, cells, 1, paths, settings, register=None,
                          record_format="json.gz", tier=synthetic.TIER, config_cells=seeded)  # fmt: skip
        counts[size] = len(json.loads(path.read_text())["tasks"])
        print(f"{path}: {counts[size]} tasks", flush=True)
    return counts


def register(settings, register_path: Path = REGISTER) -> dict[str, str]:
    """Enter the extension's configurations in the trial register (once); their digests."""
    from dataclasses import asdict

    from lpstgp.campaign.plan import register_configs

    entries = {c.name: {**asdict(c), "digest": c.digest(settings)} for c in configs(settings)}
    register_configs(register_path, CAMPAIGN, entries)
    return {k: v["digest"] for k, v in entries.items()}


def job_counts(settings) -> dict:
    """Dry counts of the plan's qsub commands: runs and array elements per step."""
    plans = {campaign(s): len(tasks(s, settings)) for s in SIZES}
    elements = {c: math.ceil(n / COUNTS[s]) for s, c in ((s, campaign(s)) for s in SIZES)
                for n in (plans[c],)}  # fmt: skip
    lines, covered = [], collections.defaultdict(set)
    data_elements = eval_elements = 0
    for script, name, count, first, last, tc in JOBS:
        if first is None:
            lines.append(f"qsub scripts/ceres/{script}")
            continue
        env = f"-v CAMPAIGN={name},COUNT={count} " if name else ""
        lines.append(f"qsub -t {first}-{last} -tc {tc} {env}scripts/ceres/{script}")
        span = set(range(first, last + 1))
        if name:
            covered[name] |= span
        elif script == "e5x_data.sge":
            data_elements += len(span)
        else:
            eval_elements += len(span)
    runs = {}
    for c, n in plans.items():
        count = COUNTS[c.removeprefix(f"{CAMPAIGN}-")]
        if covered[c] != set(range(1, elements[c] + 1)):
            raise ValueError(f"{c}: the qsub ranges do not cover elements 1..{elements[c]}")
        runs[c] = sum(len(range((e - 1) * count, min(e * count, n))) for e in covered[c])
    # the four run arrays, without their test elements (1-2)
    run_tc = sum(tc for _s, name, _c, first, last, tc in JOBS if name and (first, last) != (1, 2))
    return {
        "plans": plans, "elements": elements, "runs": runs, "total_runs": sum(runs.values()),
        "data_elements": data_elements, "eval_elements": eval_elements,
        "total_elements": data_elements + sum(elements.values()) + eval_elements,
        "worlds": len(worlds()), "worlds_per_data_element": math.ceil(len(worlds()) / DATA_ELEMENTS),
        "worlds_per_eval_element": math.ceil(len(worlds()) / EVAL_ELEMENTS),
        "run_array_slots": run_tc, "dictionary_conditions": len(dictionary_conditions()),
        "dictionary_rules": len(dictionary()),
        "dictionary": f"{len(dictionary_conditions())} conditions, {len(dictionary())} rules "
                      "(long and short)",
        "qsub": lines,
    }  # fmt: skip


# --- learners ---------------------------------------------------------------------------------


def _lib():
    from lpstgp.gp.pset import build
    from lpstgp.libraries import resolve

    return build(resolve("technical"))


def terminals(lib=None) -> tuple[list[str], list[str]]:
    """The TA grammar's real-valued and Boolean data terminals (19 and 4), in the library's order."""
    from lpstgp.types import Bool, Real

    lib = lib or _lib()
    names = {
        t: [x.name for x in lib.pset.terminals[t] if x.name not in lib.params] for t in (Real, Bool)
    }
    return names[Real], names[Bool]


def dictionary_conditions(lib=None) -> list[str]:
    """One-comparison conditions of the TA grammar: ``Gt_v1(a, b)`` for every pair of real-valued
    terminals; each real-valued terminal below its own rolling percentile (5 windows x quantiles
    0.2, 0.5, 0.8); each Boolean terminal."""
    from lpstgp.types import LongWindow

    lib = lib or _lib()
    reals, bools = terminals(lib)
    windows = [x.name for x in lib.pset.terminals[LongWindow]]
    quantiles = ("Quantile_0p2", "Quantile_0p5", "Quantile_0p8")
    out = [f"Gt_v1({a}, {b})" for a, b in combinations(reals, 2)]
    out += [f"Lt_v1({x}, RollingPercentile_v1({x}, {w}, {q}))"
            for x in reals for w in windows for q in quantiles]  # fmt: skip
    return out + list(bools)


def dictionary(lib=None) -> list[tuple[str, str]]:
    """Every condition long (long while it holds, else short) and short (the reverse), as
    (entry, exit) trees of the stop-and-reverse engine, like the planted rules."""
    out = []
    for c in dictionary_conditions(lib):
        out += [(c, f"Not_v1({c})"), (f"Not_v1({c})", c)]
    return out


def best_rule(problem, entries) -> int:
    """The dictionary's rule of highest training fitness, by the GP's own fitness code (the
    ``Problem`` of the FIT sandbox); ties go to the first in the dictionary's order."""
    from lpstgp.gp.variation import Rule

    return int(np.argmax([problem.score(Rule(e, x)).fitness for e, x in entries]))


def ridge_features(lib, names, log_price, log_return) -> np.ndarray:
    """Bars x terminals: each terminal's value at each bar's close (causal; NaN while unknown)."""
    cols = [np.asarray(lib.terminals[n](log_price, log_return), dtype=np.float64) for n in names]
    return np.column_stack(cols)


def _daily_vol(log_return, cfg, ppy) -> np.ndarray:
    from lpstgp.gp import fitness as fit

    return fit.trailing_vol(log_return, cfg.vol_window, ppy) / np.sqrt(ppy)


def ridge_rows(X, log_return, lo, hi, cfg, ppy):
    """Training rows of one instrument: bars t in [lo, hi - LAG) whose features, trailing
    volatility and return two bars later are known; target = that return over the volatility."""
    lr = np.asarray(log_return, dtype=np.float64)
    vol = _daily_vol(lr, cfg, ppy)
    t = np.arange(lo, max(lo, hi - LAG))
    y = np.expm1(lr[t + LAG]) / vol[t]
    keep = (
        np.isfinite(X[t]).all(axis=1)
        & np.isfinite(lr[t + LAG])
        & np.isfinite(vol[t])
        & (vol[t] > 0)
    )
    return X[t][keep], y[keep]


def ridge_fit(blocks) -> dict:
    """RidgeCV, pooled over instruments: ``blocks`` is a list of (X, y) per instrument. Inputs
    standardised on these (fit-window) rows; the penalty chosen by leave-one-out."""
    from sklearn.linear_model import RidgeCV

    X = np.vstack([b[0] for b in blocks])
    y = np.concatenate([b[1] for b in blocks])
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)  # a terminal constant on the fit window carries no weight
    model = RidgeCV(alphas=RIDGE_ALPHAS).fit((X - mu) / sd, y)
    return {"mu": mu.tolist(), "sd": sd.tolist(), "coef": model.coef_.tolist(),
            "intercept": float(model.intercept_), "alpha": float(model.alpha_), "rows": len(y)}  # fmt: skip


def ridge_signals(model: dict, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(entry, exit) of the sign position: long when the prediction is positive, short when
    negative; unknown (no action) while a feature is unknown."""
    z = (X - np.asarray(model["mu"])) / np.asarray(model["sd"])
    pred = z @ np.asarray(model["coef"]) + model["intercept"]
    known = np.isfinite(X).all(axis=1)
    entry = np.where(known, (pred > 0).astype(float), np.nan)
    exit_ = np.where(known, (pred < 0).astype(float), np.nan)
    return entry, exit_


# --- evaluation (CERES, one array element) ----------------------------------------------------


class Fresh:
    """The fresh samples of one condition, read once: per sample, per instrument, the bars for
    ``gp_dev._positions``, a tree evaluator, and (lazily) the ridge features and the planted
    rules' held positions."""

    def __init__(self, paths, rule: str, level: float, lib, cfg) -> None:
        from types import SimpleNamespace

        from lpstgp.gp.evaluate import TreeEvaluator

        self.lib, self.cfg, self.samples = lib, cfg, []
        for k in range(1, FRESH_SAMPLES + 1):
            path = fresh_dir(paths) / f"{fresh_name(rule, level, k)}.npz"
            with np.load(path) as f:
                close = f["close"]
            sample = []
            for i in range(close.shape[1]):
                lp = np.log(close[:, i])
                lr = np.diff(lp, prepend=np.nan)
                bars = SimpleNamespace(log_price=lp, log_return=lr, calendar="business",
                                       meta={"cost_bps": gp_dev.E5_COST_BPS})  # fmt: skip
                sample.append(SimpleNamespace(bars=bars, ev=TreeEvaluator(lib, lp, lr), X=None,
                                              planted={}))  # fmt: skip
            self.samples.append(sample)
        self.lo, self.hi = FRESH_BURN_IN, FRESH_BURN_IN + FRESH_BARS

    def planted_held(self, inst, rule: str) -> np.ndarray:
        if rule not in inst.planted:
            entry, exit_ = (_tree(t, self.lib) for t in gp_dev.e5_oracle(rule))
            held, _net = gp_dev._positions(inst.ev(entry), inst.ev(exit_), inst.bars, self.lo,
                                           self.hi, self.cfg)  # fmt: skip
            inst.planted[rule] = held[self.lo : self.hi]
        return inst.planted[rule]

    def features(self, inst, names) -> np.ndarray:
        if inst.X is None:
            inst.X = ridge_features(self.lib, names, inst.bars.log_price, inst.bars.log_return)
        return inst.X

    def score(self, signals, targets) -> dict:
        """``signals(inst)`` -> (entry, exit). Per sample the mean Sharpe over instruments, after
        costs (``fresh_sharpe``) and before costs on log returns (``fresh_log_sharpe``: the held
        position, same sizing and lag, times the log return; D-107); the match with each target
        rule, the mean over every sample's instruments."""
        ppy = PERIODS_PER_YEAR["business"]
        sharpes, log_sharpes, matches = [], [], {r: [] for r in targets}
        for sample in self.samples:
            per, per_log = [], []
            for inst in sample:
                entry, exit_ = signals(inst)
                held, net = gp_dev._positions(entry, exit_, inst.bars, self.lo, self.hi, self.cfg)
                per.append(gp_dev._sharpe(net, ppy))
                per_log.append(gp_dev._sharpe(log_gross(held, inst.bars.log_return, self.lo,
                                                        self.hi), ppy))  # fmt: skip
                for r in targets:
                    matches[r].append(gp_dev.match(held[self.lo : self.hi],
                                                   self.planted_held(inst, r)))  # fmt: skip
            sharpes.append(float(np.mean(per)))
            log_sharpes.append(float(np.mean(per_log)))
        return {"fresh_sharpe": sharpes, "fresh_log_sharpe": log_sharpes,
                **{f"match_{r}": float(np.mean(v)) for r, v in matches.items()}}  # fmt: skip


def log_gross(held, log_return, lo: int, hi: int) -> np.ndarray:
    """Before-cost log returns of a held-position path over [lo, hi): position x log return. On
    the null, whose log return has mean zero, its mean is zero for any rule that cannot see ahead,
    whatever its turnover or bias (the simple return pays an always-long rule from compounding)."""
    return (np.asarray(held) * np.nan_to_num(np.asarray(log_return, dtype=float)))[lo:hi]


def _tree(text: str, lib):
    from lpstgp.runner import parse_tree

    return parse_tree(text, lib)


def _gp_record(plans: dict, size: str, config: str, names, settings):
    """The record of one size's task for (config, instruments); it must be complete."""
    from lpstgp.campaign.execute import IncompleteCampaignError, is_complete, run_task
    from lpstgp.runner import read_record, record_path

    plan_path, plan = plans[size]
    for task in plan["tasks"]:
        if task["config"] == config and tuple(task["instruments"]) == tuple(names):
            run = run_task(plan, task, settings)
            path = record_path(plan_path.parent, run)
            if not is_complete(path, run):
                raise IncompleteCampaignError(f"{task['id']}: no complete record")
            return read_record(path)
    raise KeyError(f"{campaign(size)} has no task {config} on {names[0]}..")


def evaluate_world(world: dict, paths, settings, plans: dict, fresh: Fresh) -> list[dict]:
    """One row per (size, learner) of one world: the chosen rule (or model), its training
    Sharpe on the size's FIT sandbox (the mean over instruments, as in E5), its fitness, and its
    Sharpe and match on every fresh sample of the world's condition. Every learner reads the same
    FIT sandbox and nothing else of the world; the fresh samples only score."""
    from lpstgp.backtest.costs import from_meta
    from lpstgp.data import synthetic
    from lpstgp.data.store import modelling_store
    from lpstgp.gp import fitness as fit
    from lpstgp.gp.run import Problem
    from lpstgp.gp.variation import Rule
    from lpstgp.sandbox import Sandbox
    from lpstgp.splits import Stage, all_periods

    gp_cfg, cfg = gp_dev.e5_config(settings).resolved(settings)
    lib = fresh.lib
    store = modelling_store(paths.tier_dir(synthetic.TIER), settings)
    lmax = settings["splits"]["lookback_max_bars"]
    ppy = fit.PERIODS_PER_YEAR["business"]
    reals, bools = terminals(lib)
    feature_names = reals + bools
    targets = RULES if world["rule"] == "null" else (world["rule"],)
    entries = [(_tree(e, lib), _tree(x, lib)) for e, x in dictionary(lib)]
    rows = []
    for size, (n, pid) in SIZES.items():
        names = world["names"][:n]
        period = all_periods(settings)[pid]
        box = Sandbox.open(store, period, Stage.FIT, names, lmax)
        costs = {name: from_meta(box[name].meta) for name in names}
        problem = Problem(lib, box.bars, period.scored_window(Stage.FIT), costs, cfg,
                          gp_cfg.cache_bytes)  # fmt: skip
        bounds = {}
        for name in names:
            b = box[name]
            lo_d, hi_d = period.scored_window(Stage.FIT)
            bounds[name] = (int(np.searchsorted(b.dates, np.datetime64(lo_d))),
                            int(np.searchsorted(b.dates, np.datetime64(hi_d))))  # fmt: skip

        first = names[0]
        base = {"world": world["world"], "index": world["index"], "rule": world["rule"],
                "sharpe": world["sharpe"], "size": size,
                "fit_bars": bounds[first][1] - bounds[first][0]}  # fmt: skip

        def fit_sharpe(signals, box=box, bounds=bounds, names=names):
            values = []
            for name in names:
                entry, exit_ = signals(name)
                lo, hi = bounds[name]
                values.append(gp_dev._sharpe(gp_dev._positions(entry, exit_, box[name], lo, hi,
                                                               cfg)[1], ppy))  # fmt: skip
            return float(np.mean(values))

        def tree_row(learner, entry, exit_, problem=problem, base=base, **extra):
            ev = problem.evaluators
            row = {
                **base, "learner": learner, "entry": str(entry), "exit": str(exit_),
                "fit_sharpe": fit_sharpe(lambda nm, en=entry, ex=exit_: (ev[nm](en), ev[nm](ex))),
                "fit_fitness": problem.score(Rule(entry, exit_)).fitness, **extra,
            }  # fmt: skip
            return row | fresh.score(lambda inst: (inst.ev(entry), inst.ev(exit_)), targets)

        for r in targets:  # the oracle: the planted rule itself (on null worlds, both rules)
            entry, exit_ = (_tree(t, lib) for t in gp_dev.e5_oracle(r))
            row = tree_row("oracle", entry, exit_, target=r)
            # its match is 1 by definition (D-101, the plan's section 1); the computed value
            # (below 1 where the planted position never changes on an instrument) is kept apart
            row[f"computed_match_{r}"] = row[f"match_{r}"]
            row[f"match_{r}"] = 1.0
            rows.append(row)
        best = best_rule(problem, entries)
        rows.append(tree_row("dictionary", *entries[best], choice=best))
        blocks, feats = [], {}
        for name in names:
            b = box[name]
            feats[name] = ridge_features(lib, feature_names, b.log_price, b.log_return)
            blocks.append(ridge_rows(feats[name], b.log_return, *bounds[name], cfg, ppy))
        model = ridge_fit(blocks)
        ridge = {
            **base, "learner": "ridge", "model": model,
            "fit_sharpe": fit_sharpe(lambda nm, md=model, f=feats: ridge_signals(md, f[nm])),
            "fit_fitness": fit.score({k: ridge_signals(model, feats[k]) for k in names},
                                     problem.data, 0, cfg).fitness,
        }  # fmt: skip
        ridge |= fresh.score(
            lambda inst, md=model: ridge_signals(md, fresh.features(inst, feature_names)), targets
        )
        rows.append(ridge)
        gp_configs = [UNSEEDED]
        if world["rule"] in RULES and size in SEEDED_SIZES and world["sharpe"] in SEEDED_LEVELS:
            gp_configs.append(f"{UNSEEDED}-seed-{world['rule']}")
        for config in gp_configs:
            record = _gp_record(plans, size, config, names, settings)
            top = record["hall_of_fame"][0]  # the training-best rule, as in E1-E5
            entry, exit_ = lib.from_names(top["entry"]), lib.from_names(top["exit"])
            unique = int(record["budget"]["unique_evaluations"])
            bar = gp_dev.expected_max_sharpe(unique, base["fit_bars"], ppy)
            row = tree_row("gp" if config == UNSEEDED else "gp_seeded", entry, exit_,
                           record_fitness=top["fit"]["fitness"], unique_evaluations=unique,
                           d098_bar=bar, task=record["campaign"]["task_id"])  # fmt: skip
            row["d098_gated"] = bool(row["fit_sharpe"] > bar)
            rows.append(row)
    return rows


def eval_element(element: int, paths, settings) -> Path:
    """Rows of this element's worlds, written whole (results_dir/campaigns/gpdev-e5x-eval)."""
    from lpstgp.campaign.execute import PlanMismatchError, load_plan, verify
    from lpstgp.campaign.plan import source_digest
    from lpstgp.runner import write_atomic

    _gp_cfg, cfg = gp_dev.e5_config(settings).resolved(settings)
    lib = _lib()
    mine = element_worlds(element, EVAL_ELEMENTS)
    plans = {}
    for size in SIZES:
        path = paths.results_dir / "campaigns" / campaign(size) / "tasks.json"
        plans[size] = (path, load_plan(path))
        own = [n for w in mine for n in w["names"][: SIZES[size][0]]]
        if problems := verify(plans[size][1], paths, settings, instruments=own):
            raise PlanMismatchError(f"{campaign(size)}: " + "; ".join(problems))
    rows = []
    for world in mine:
        fresh = Fresh(paths, world["rule"], world["sharpe"], lib, cfg)
        rows += evaluate_world(world, paths, settings, plans, fresh)
        print(f"{world['world']}: {len(rows)} rows", flush=True)
    out = paths.results_dir / "campaigns" / EVAL / "rows" / f"element{element:03d}.json"
    version, dirty = code_state()
    payload = {"element": element, "code_version": version, "dirty": dirty,
               "source_digest": source_digest(), "eval_digest": eval_digest(),
               "rows": rows}  # fmt: skip
    write_atomic(out, json.dumps(payload, default=float) + "\n")
    return out


EVAL_CODE = ("scripts/e5x.py", "scripts/gp_dev.py")  # the evaluation's code outside the package


def eval_digest(root: Path = REPO_ROOT) -> str:
    """Digest of the evaluation scripts (paths and contents): ``source_digest`` covers the
    package only."""
    import hashlib

    h = hashlib.sha256()
    for name in EVAL_CODE:
        h.update(name.encode() + b"\0" + (root / name).read_bytes() + b"\0")
    return h.hexdigest()


# Untracked files that do not make a tree dirty (ignored paths are never listed anyway).
CLEAN_UNTRACKED = ("logs/", "results/")


def code_state(root: Path = REPO_ROOT) -> tuple[str, bool | None]:
    """The commit (short hash; "unknown" without git) and whether the tree is dirty: any change
    ``git status --porcelain`` lists, except untracked files under CLEAN_UNTRACKED (None without
    git)."""
    import subprocess

    from lpstgp.data.tier_a import git_revision

    try:
        out = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True,
                             text=True, check=True).stdout  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        return git_revision(), None
    lines = [ln for ln in out.splitlines() if ln.strip()]
    dirty = any(not (ln.startswith("?? ") and ln[3:].startswith(CLEAN_UNTRACKED)) for ln in lines)
    return git_revision(), dirty


class RowsError(RuntimeError):
    """The evaluation rows cannot be read together (D-107): the report stops."""


def read_rows(
    paths, digest: str | None = None, evaluation: str | None = None
) -> tuple[list[dict], str]:
    """Every evaluation row and the code version that made them. Refuses unless every element
    file carries the reporting code's source digest (``digest``, by default the current one) and
    evaluation-script digest (``evaluation``, likewise), one known code version from a clean
    tree, and no (world, size, learner) occurs twice (D-107)."""
    if digest is None:
        from lpstgp.campaign.plan import source_digest

        digest = source_digest()
    evaluation = eval_digest() if evaluation is None else evaluation
    files = sorted((paths.results_dir / "campaigns" / EVAL / "rows").glob("element*.json"))
    if not files:
        raise RowsError(f"no evaluation rows in {EVAL}")
    rows, versions, seen = [], set(), set()
    for path in files:
        payload = json.loads(path.read_text())
        if payload.get("source_digest") != digest:
            raise RowsError(f"{path.name}: source digest {payload.get('source_digest')} is not "
                            f"the reporting code's {digest}")  # fmt: skip
        if payload.get("eval_digest") != evaluation:
            raise RowsError(f"{path.name}: evaluation-script digest {payload.get('eval_digest')} "
                            f"is not the reporting code's {evaluation}")  # fmt: skip
        if payload.get("code_version") in (None, "", "unknown"):
            raise RowsError(f"{path.name}: unknown code version")
        if payload.get("dirty") is not False:
            raise RowsError(f"{path.name}: written from a dirty or unknown tree "
                            f"(dirty={payload.get('dirty')})")  # fmt: skip
        versions.add(payload.get("code_version"))
        if len(versions) > 1:
            raise RowsError(f"{path.name}: mixed code versions {sorted(map(str, versions))}")
        for row in payload["rows"]:
            key = (row["world"], row["size"], learner_key(row))
            if key in seen:
                raise RowsError(f"{path.name}: duplicate row {key}")
            seen.add(key)
            rows.append(row)
    return rows, versions.pop()


def check_collection(version: str, path: Path | None = None) -> None:
    """The report's code version must be recorded in the campaign's collection.md (D-107): a
    hash there equal to it, or one a prefix of the other (short and full hashes)."""
    import re

    path = REPORTS / "collection.md" if path is None else path
    if not path.is_file():
        raise RowsError(f"{path} does not exist: record the submissions and the commit first")
    v = version.lower()
    hashes = re.findall(r"\b[0-9a-f]{7,40}\b", path.read_text().lower())
    if not any(h.startswith(v) or v.startswith(h) for h in hashes):
        raise RowsError(f"{path.name} does not record the code version {version}")


# --- reading (pure functions of the rows) -----------------------------------------------------


def learner_key(row: dict) -> str:
    """The oracle is a different learner for each planted rule (its own null bar)."""
    return f"oracle:{row['target']}" if row["learner"] == "oracle" else row["learner"]


def expected_rows() -> set[tuple]:
    """(world index, size, learner key) of every row a complete evaluation holds."""
    out = set()
    for w in worlds():
        targets = RULES if w["rule"] == "null" else (w["rule"],)
        for size in SIZES:
            out |= {(w["index"], size, f"oracle:{r}") for r in targets}
            out |= {(w["index"], size, k) for k in ("dictionary", "ridge", "gp")}
            if w["rule"] in RULES and size in SEEDED_SIZES and w["sharpe"] in SEEDED_LEVELS:
                out.add((w["index"], size, "gp_seeded"))
    return out


def null_bar(values) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), NULL_PERCENTILE))


def halves_passes(values) -> int:
    """The null worlds (in world order) split in two halves, each judged against the bar set by
    the other: how many pass."""
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return 0
    a, b = v[: len(v) // 2], v[len(v) // 2 :]
    return int((a > null_bar(b)).sum() + (b > null_bar(a)).sum())


def gate_holds(passes: int, null_worlds: int) -> bool:
    """At most GATE_MAX_PASSES of every GATE_OF null worlds pass the halves (13 of 100)."""
    return passes * GATE_OF <= GATE_MAX_PASSES * null_worlds


def _sample_mean_se(per_rule) -> tuple[float, float]:
    """Per fresh sample the mean over the rules; their mean over the samples and its standard
    error."""
    per_sample = np.mean(np.asarray(per_rule, dtype=float), axis=0)
    n = len(per_sample)
    se = float(per_sample.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return float(per_sample.mean()), se


def is_found(row: dict, bar: float) -> bool:
    return bool(row["fit_sharpe"] > bar and row["match"] >= FOUND_MATCH)


def _match(row: dict) -> float:
    target = row["target"] if row["learner"] == "oracle" else row["rule"]
    return row[f"match_{target}"]


def controls(rows: list[dict]) -> dict:
    """Per (learner key, size), from the null worlds: the null bar, the gate of the two halves,
    the out-of-sample check, and the chance level of a match (and of "found")."""
    null = collections.defaultdict(list)
    for r in sorted((r for r in rows if r["rule"] == "null"), key=lambda r: r["index"]):
        null[(learner_key(r), r["size"])].append(r)
    out = {}
    for (key, size), rs in null.items():
        fit_sharpes = [r["fit_sharpe"] for r in rs]
        bar = null_bar(fit_sharpes)
        passes = halves_passes(fit_sharpes)
        mean, se = _sample_mean_se([r["fresh_sharpe"] for r in rs])  # after costs, printed
        log_mean, log_se = _sample_mean_se([r["fresh_log_sharpe"] for r in rs])  # the control
        gated = [r for r in rs if r["fit_sharpe"] > bar]
        chance = {}
        for target in RULES:
            if f"match_{target}" not in rs[0]:
                continue
            chance[target] = {
                "match": float(np.mean([r[f"match_{target}"] >= FOUND_MATCH for r in rs])),
                "found": float(np.mean([r[f"match_{target}"] >= FOUND_MATCH for r in gated]))
                if gated else 0.0,
            }  # fmt: skip
        out[(key, size)] = {
            "null_worlds": len(rs), "bar": bar, "halves_passes": passes,
            "pass_gate": gate_holds(passes, len(rs)), "oos_mean": mean, "oos_se": se,
            "oos_log_mean": log_mean, "oos_log_se": log_se,
            "pass_oos": log_mean <= OOS_SE * log_se, "oos_unexpected": log_mean < -OOS_SE * log_se,
            "chance": chance,
            "median_fit_sharpe": float(np.median(fit_sharpes)),
        }  # fmt: skip
    return out


def cell_stats(rs: list[dict], bar: float, planted_fresh: float) -> dict:
    found = [is_found(r | {"match": _match(r)}, bar) for r in rs]
    fresh = float(np.mean([np.mean(r["fresh_sharpe"]) for r in rs]))
    out = {
        "worlds": len(rs), "found": float(np.mean(found)), "found_by_world": found,
        "gate": float(np.mean([r["fit_sharpe"] > bar for r in rs])),
        "median_match": float(np.median([_match(r) for r in rs])),
        "fresh_sharpe": fresh, "fresh_share": fresh / planted_fresh if planted_fresh else None,
        "median_fit_sharpe": float(np.median([r["fit_sharpe"] for r in rs])),
    }  # fmt: skip
    if "d098_gated" in rs[0]:
        out["d098_gated"] = float(np.mean([r["d098_gated"] for r in rs]))
    return out


def sign_test(better: list[bool], worse: list[bool]) -> float:
    """One-sided paired sign test over worlds: does ``better`` find it in more worlds?"""
    from scipy.stats import binomtest

    plus = sum(a and not b for a, b in zip(better, worse, strict=True))
    minus = sum(b and not a for a, b in zip(better, worse, strict=True))
    if plus + minus == 0:
        return 1.0
    return float(binomtest(plus, plus + minus, 0.5, alternative="greater").pvalue)


def verdict(found: dict, controls_ok: dict) -> dict | None:
    """Section 1's reading rule, in its order, at one cell. ``found``: per learner of LEARNERS,
    one bool per world (the same worlds, in the same order); ``controls_ok``: per learner, whether
    every control of section 3 holds at that size. None on an incomplete set."""
    if any(found.get(k) is None for k in LEARNERS) or any(
        controls_ok.get(k) is None for k in LEARNERS
    ):
        return None
    n = {len(found[k]) for k in LEARNERS}
    if len(n) != 1 or 0 in n:
        return None
    rate = {k: float(np.mean(found[k])) for k in LEARNERS}
    detail = {"rates": rate, "worlds": n.pop()}
    if not all(controls_ok[k] for k in LEARNERS):
        failed = [k for k in LEARNERS if not controls_ok[k]]
        return detail | {"verdict": "inconclusive (control)", "failed_controls": failed}
    best = max(rate["dictionary"], rate["ridge"])
    for ref in ("dictionary", "ridge"):  # on a tie, either reference is "the better"
        if rate[ref] != best:
            continue
        p = sign_test(found[ref], found["gp"])
        detail[f"sign_p_{ref}"] = p
        if best >= FIND_RATE and rate["gp"] <= best - GP_GAP + 1e-12 and p < SIGN_ALPHA:
            return detail | {"verdict": "the GP is the bottleneck", "reference": ref}
    searchers_miss = all(rate[k] < FIND_RATE for k in ("gp", "dictionary", "ridge"))
    if searchers_miss and rate["oracle"] < ORACLE_MARK:
        return detail | {"verdict": "underpowered for any learner"}
    if searchers_miss and rate["oracle"] >= ORACLE_MARK:
        return detail | {"verdict": "underpowered for a learner that must search"}
    finders = [k for k in ("dictionary", "ridge", "gp") if rate[k] >= FIND_RATE]
    return detail | {"verdict": "inconclusive", "finders": finders}


def threshold(rates: dict[float, float]) -> float | None:
    """The lowest planted Sharpe from which the found rate is at least FIND_RATE at every level
    upwards (None if not even at the top level)."""
    out = None
    for level in sorted(rates, reverse=True):
        if rates[level] < FIND_RATE:
            break
        out = level
    return out


def summarise(rows: list[dict], code_version: str | None = None) -> dict:
    """Everything the report prints: planted fresh Sharpe, the cells, controls, seeded rows,
    thresholds and verdicts (the last two only with every row present)."""
    have = {(r["index"], r["size"], learner_key(r)) for r in rows}
    expected = expected_rows()
    complete = have == expected
    ctl = controls(rows)
    planted = {}
    for rule in RULES:
        for level in LEVELS:
            rs = [r for r in rows if r["learner"] == "oracle" and r["rule"] == rule
                  and r["sharpe"] == level]  # fmt: skip
            if rs:  # the same planted rule on the same samples: identical in every world
                s = np.asarray(rs[0]["fresh_sharpe"])
                se = float(s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 1 else 0.0
                planted[f"{rule}/{level:g}"] = {"mean": float(s.mean()), "se": se}
    by = collections.defaultdict(list)
    for r in sorted(rows, key=lambda r: r["index"]):
        if r["rule"] != "null":
            by[(r["size"], r["rule"], r["sharpe"], r["learner"])].append(r)
    cells = {}
    for (size, rule, level, learner), rs in by.items():
        key = f"oracle:{rule}" if learner == "oracle" else learner
        bar_key = "gp" if learner == "gp_seeded" else key
        if (bar_key, size) not in ctl:
            continue
        pf = planted.get(f"{rule}/{level:g}", {}).get("mean")
        stats = cell_stats(rs, ctl[(bar_key, size)]["bar"], pf)
        stats["chance"] = ctl[(bar_key, size)]["chance"].get(rule)
        stats["world_ids"] = [r["index"] for r in rs]
        # D-108: a failed halves gate withholds the cell in e5x.md (kept here, flagged); the
        # oracle's per planted rule, the seeded GP's with the GP's
        stats["withheld"] = None if ctl[(bar_key, size)]["pass_gate"] else "gate"
        if learner == "gp_seeded":
            gp_rows = {r["index"]: r for r in by.get((size, rule, level, "gp"), [])}
            oracle = {r["index"]: r for r in by.get((size, rule, level, "oracle"), [])}
            kept = [_match(r) >= KEEP_MATCH for r in rs]
            missed = [gp_rows.get(r["index"]) is not None and not is_found(
                gp_rows[r["index"]] | {"match": _match(gp_rows[r["index"]])},
                ctl[("gp", size)]["bar"]) for r in rs]  # fmt: skip
            higher = [r["fit_fitness"] > oracle[r["index"]]["fit_fitness"]
                      if r["index"] in oracle else False for r in rs]  # fmt: skip
            stats |= {
                "kept": float(np.mean(kept)),
                "missed_by_gp": int(sum(missed)),
                "kept_where_missed": int(sum(k and m for k, m in zip(kept, missed, strict=True))),
                "dropped_where_missed": int(sum(m and not k for k, m in zip(kept, missed,
                                                                                strict=True))),
                "dropped_for_higher_fitness": int(sum((not k) and h for k, h in zip(kept, higher,
                                                                                    strict=True))),
            }  # fmt: skip
        cells[f"{size}/{rule}/{level:g}/{learner}"] = stats
    controls_ok = {}  # the gate and the out-of-sample control (D-108: not the ceiling)
    for size in SIZES:
        for learner in LEARNERS:
            keys = [f"oracle:{r}" for r in RULES] if learner == "oracle" else [learner]
            parts = [ctl.get((k, size)) for k in keys]
            if any(p is None for p in parts):
                controls_ok[(learner, size)] = None
                continue
            controls_ok[(learner, size)] = {
                "gate": all(p["pass_gate"] for p in parts), "oos": all(p["pass_oos"] for p in parts),
            }  # fmt: skip
    # The oracle's ceiling, from every cell (withheld ones included): a breach anywhere is a
    # harness fault, and no verdict or threshold is printed at any size (D-108).
    ceiling_breaches = [
        f"{size}/{rule}/{level:g}/{learner}"
        for size in SIZES for learner in ("dictionary", "ridge", "gp")
        for rule in RULES for level in LEVELS
        if f"{size}/{rule}/{level:g}/{learner}" in cells
        and f"{size}/{rule}/{level:g}/oracle" in cells
        and cells[f"{size}/{rule}/{level:g}/{learner}"]["found"]
        - cells[f"{size}/{rule}/{level:g}/oracle"]["found"] > CEILING
    ]  # fmt: skip
    verdicts, thresholds = {}, {}
    if complete:
        for size in SIZES:
            ok = {k: controls_ok[(k, size)]["gate"] and controls_ok[(k, size)]["oos"]
                  for k in LEARNERS}  # fmt: skip
            found = {k: [] for k in LEARNERS}
            for rule in RULES:  # the two planted rules pooled
                for k in LEARNERS:
                    found[k] += cells[f"{size}/{rule}/{DECIDING_LEVEL:g}/{k}"]["found_by_world"]
            verdicts[size] = verdict(found, ok)
            for k in LEARNERS:
                pooled = {lv: float(np.mean([f for rule in RULES for f in
                                             cells[f"{size}/{rule}/{lv:g}/{k}"]["found_by_world"]]))
                          for lv in LEVELS}  # fmt: skip
                per_rule = {rule: threshold({lv: cells[f"{size}/{rule}/{lv:g}/{k}"]["found"]
                                             for lv in LEVELS}) for rule in RULES}  # fmt: skip
                if k == "oracle":  # one bar per planted rule; the pooled threshold needs both
                    failed = [r for r in RULES if not ctl[(f"oracle:{r}", size)]["pass_gate"]]
                    withheld = (["pooled"] if failed else []) + failed
                else:
                    withheld = [] if ctl[(k, size)]["pass_gate"] else ["pooled", *RULES]
                thresholds[f"{size}/{k}"] = {"pooled": threshold(pooled), **per_rule,
                                             "withheld": withheld}  # fmt: skip
    return {
        "code_version": code_version, "complete": complete, "rows": len(rows),
        "expected_rows": len(expected), "missing_rows": len(expected - have), "planted_fresh": planted,
        "controls": {f"{k}/{s}": v for (k, s), v in ctl.items()},
        "controls_ok": {f"{k}/{s}": v for (k, s), v in controls_ok.items()},
        "cells": cells, "thresholds": thresholds, "verdicts": verdicts,
        "deciding": verdicts.get(DECIDING_SIZE), "ceiling_breaches": ceiling_breaches,
        "withheld_by_ceiling": bool(ceiling_breaches),
    }  # fmt: skip


def _pct(x) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def _num(x, fmt=".2f") -> str:
    return "n/a" if x is None else format(x, fmt)


NOT_READ = "not read (gate)"  # D-108: a figure of a learner whose halves gate failed


def report(summary: dict) -> str:
    lines = [
        "# GP development E5 extension: reference learners, more data, a seeded run",
        "",
        "Synthetic worlds only (tier S): E5's noise, cost, planted rules and GP configuration. "
        "500 worlds (100 null, 40 per planted rule and level), each with 30 instruments from "
        "1985; sizes nested: the first 6 or all 30 instruments, G1 (6-year fit) or L1 (15-year "
        "fit), the same validation year. One GP run per world and size. A learner *finds* the "
        "edge when its rule's training Sharpe is above its own null bar (95th percentile over "
        f"the null worlds of that size) and its match on fresh data is at least {FOUND_MATCH}. "
        "*Fresh*: 8 samples per condition, 30 instruments x 20 years. Reading rule fixed before "
        "the runs (D-106, docs/e5_extension_plan.md; amended by D-107).",
        "",
        f"Code version: {summary.get('code_version') or 'n/a'}",
        "",
        f"Rows: {summary['rows']} of {summary['expected_rows']}"
        + ("" if summary["complete"] else f" (**incomplete: {summary['missing_rows']} missing; "
           "no thresholds or verdict**)"),
        "",
        "## The planted rule on fresh data",
        "",
        "| rule | planted Sharpe | fresh Sharpe (mean over 8 samples) | standard error |",
        "|---|---:|---:|---:|",
    ]  # fmt: skip
    for key, v in summary["planted_fresh"].items():
        rule, level = key.split("/")
        lines.append(f"| {rule} | {level} | {v['mean']:.2f} | {v['se']:.3f} |")
    lines += ["", "## Cells", "",
              "Per size, rule and level: the found rate (with its chance level from the null "
              "worlds), the rate through the gate alone, the median match, and the learner's "
              "fresh Sharpe as a share of the planted rule's. The GP's D-098 gate is reported "
              "beside.", "",
              "| size | rule | level | learner | found | chance | gate alone | median match "
              "| fresh share | D-098 gate |",
              "|---|---|---:|---|---:|---:|---:|---:|---:|---:|"]  # fmt: skip
    for key, c in summary["cells"].items():
        size, rule, level, learner = key.split("/")
        if learner == "gp_seeded":
            continue
        chance = c["chance"]["found"] if c.get("chance") else None
        figures = [_pct(c["found"]), _pct(chance), _pct(c["gate"]), f"{c['median_match']:.2f}",
                   _num(c["fresh_share"]), _pct(c.get("d098_gated"))]  # fmt: skip
        if c.get("withheld"):
            figures = [NOT_READ] * len(figures)
        lines.append(f"| {size} | {rule} | {level} | {learner} | " + " | ".join(figures) + " |")
    lines += ["", "## The seeded run", "",
              f"The GP with the planted rule in its first population. *Kept*: match at least "
              f"{KEEP_MATCH}. Where the unseeded GP did not find it: kept (the search failed to "
              "reach it) or dropped; dropped for a rule of higher training fitness (selection).",
              "", "| size | rule | level | worlds | kept | unseeded GP missed | kept where missed "
              "| dropped where missed | dropped for higher fitness |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]  # fmt: skip
    for key, c in summary["cells"].items():
        size, rule, level, learner = key.split("/")
        if learner != "gp_seeded":
            continue
        figures = [str(c["worlds"]), _pct(c["kept"]), str(c["missed_by_gp"]),
                   str(c["kept_where_missed"]), str(c["dropped_where_missed"]),
                   str(c["dropped_for_higher_fitness"])]  # fmt: skip
        if c.get("withheld"):
            figures = [NOT_READ] * len(figures)
        lines.append(f"| {size} | {rule} | {level} | " + " | ".join(figures) + " |")
    lines += ["", "## Controls (null worlds)", "",
              f"Gate: the two halves, each against the other's bar; at most {GATE_MAX_PASSES} "
              f"of {GATE_OF} may pass. Out of sample: the null-world rules' mean fresh Sharpe "
              "before costs on log returns (over the 8 samples) fails if more than "
              f"{OOS_SE:g} standard errors above zero; more than {OOS_SE:g} below is flagged as "
              "unexpected. The fresh Sharpe after costs is printed beside. Chance: the share "
              f"of null-world rules with a match of at least {FOUND_MATCH} (all; through the "
              "gate).", "",
              "| learner | size | null bar | halves pass | gate | fresh mean before costs, log "
              "(se) | out of sample | fresh mean after costs (se) | chance trend (all / gate) "
              "| chance revert (all / gate) |",
              "|---|---|---:|---:|---|---|---|---|---|---|"]  # fmt: skip
    for key, c in summary["controls"].items():
        learner, size = key.rsplit("/", 1)
        ch = {r: (f"{_pct(c['chance'][r]['match'])} / {_pct(c['chance'][r]['found'])}"
                  if r in c["chance"] else "n/a") for r in ("trend", "revert")}  # fmt: skip
        oos = "fails" if not c["pass_oos"] else "holds (unexpected)" if c["oos_unexpected"] \
            else "holds"  # fmt: skip
        lines.append(
            f"| {learner} | {size} | {c['bar']:.2f} | {c['halves_passes']}/{c['null_worlds']} "
            f"| {'holds' if c['pass_gate'] else 'fails'} | {c['oos_log_mean']:+.3f} "
            f"({c['oos_log_se']:.3f}) | {oos} | {c['oos_mean']:+.3f} ({c['oos_se']:.3f}) "
            f"| {ch['trend']} | {ch['revert']} |"
        )
    unexpected = [k for k, c in summary["controls"].items() if c["oos_unexpected"]]
    if unexpected:
        lines += [
            "",
            f"**Unexpected (for Michael):** the before-cost fresh mean is more than "
            f"{OOS_SE:g} standard errors below zero for " + ", ".join(unexpected) + ".",
        ]
    breaches = summary["ceiling_breaches"]
    if breaches:  # a harness fault: nothing is read at any size (D-108)
        lines += ["", f"**Not read: oracle's ceiling exceeded in {', '.join(breaches)}; the "
                  "harness is examined.**"]  # fmt: skip
        return "\n".join(lines) + "\n"
    lines += ["", f"**Oracle's ceiling:** no learner's found rate exceeds the oracle's by more "
              f"than {CEILING:.0%} in any cell."]  # fmt: skip
    if not summary["complete"]:
        return "\n".join(lines) + "\n"
    lines += ["", "## Detection thresholds", "",
              f"The lowest planted Sharpe from which the found rate is at least {FIND_RATE:.0%} "
              "at every level upwards (rules pooled; each rule alone).", "",
              "| size | learner | pooled | trend | revert |", "|---|---|---:|---:|---:|"]  # fmt: skip
    for key, t in summary["thresholds"].items():
        size, learner = key.split("/")
        cols = [NOT_READ if k in t["withheld"] else _num(t.get(k), "g")
                for k in ("pooled", "trend", "revert")]  # fmt: skip
        lines.append(f"| {size} | {learner} | " + " | ".join(cols) + " |")
    lines += ["", f"## Verdicts at planted Sharpe {DECIDING_LEVEL:g} (the two rules pooled)", "",
              "| size | oracle | best single rule | ridge | GP | verdict |",
              "|---|---:|---:|---:|---:|---|"]  # fmt: skip
    for size, v in summary["verdicts"].items():
        rates = [NOT_READ if not summary["controls_ok"][f"{k}/{size}"]["gate"]
                 else _pct(v["rates"][k]) for k in LEARNERS]  # fmt: skip
        lines.append(f"| {size} | " + " | ".join(rates) + f" | {v['verdict']} |")
    d = summary["deciding"]
    lines += ["", f"**Verdict ({DECIDING_SIZE}, planted Sharpe {DECIDING_LEVEL:g}, "
              f"{d['worlds']} worlds):** {d['verdict']}."]  # fmt: skip
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    parser.add_argument("action", choices=["data", "plan", "eval", "jobs", "report", "register"])
    parser.add_argument("--element", type=int)
    args = parser.parse_args()
    settings = load_settings()
    if args.action == "jobs":
        counts = job_counts(settings)
        print(json.dumps(counts, indent=1))
        print(f"dry counts: {counts['total_runs']} runs, {counts['total_elements']} elements; "
              f"dictionary: {counts['dictionary']}")  # fmt: skip
        return
    if args.action == "register":
        print(json.dumps(register(settings), indent=1))
        return
    paths = load_paths()
    if args.action == "data":
        if args.element is None:
            parser.error("data needs --element")
        print(data_element(args.element, paths, settings), flush=True)
    elif args.action == "plan":
        counts = write_plans(paths, settings)
        print(f"{CAMPAIGN}: {sum(counts.values())} tasks", flush=True)
    elif args.action == "eval":
        if args.element is None:
            parser.error("eval needs --element")
        print(eval_element(args.element, paths, settings), flush=True)
    else:
        try:
            rows, code_version = read_rows(paths)
            check_collection(code_version)
        except RowsError as e:
            sys.exit(f"e5x report: {e}")
        summary = summarise(rows, code_version)
        text = report(summary)
        REPORTS.mkdir(parents=True, exist_ok=True)
        (REPORTS / "e5x.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
        (REPORTS / "e5x.md").write_text(text)
        print(text)


if __name__ == "__main__":
    main()
