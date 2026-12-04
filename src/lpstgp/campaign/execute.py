"""Execute a campaign plan: verify its digests, skip finished tasks, run the rest."""

from __future__ import annotations

import json
import time
import warnings
from collections.abc import Iterator, Mapping
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from lpstgp.backtest.costs import from_meta
from lpstgp.campaign.plan import PLAN_SCHEMA, Config, data_digest, settings_digest, source_digest
from lpstgp.config import Paths
from lpstgp.data.store import modelling_store
from lpstgp.data.tier_a import git_revision
from lpstgp.freeze import digest
from lpstgp.runner import RunTask, execute, read_record, record_path, run_many, write_record
from lpstgp.sandbox import Sandbox
from lpstgp.splits import Stage, all_periods
from lpstgp.strategies import selection
from lpstgp.strategies.registry import load_frozen, lock_digest


class PlanMismatchError(RuntimeError):
    """The settings, data or libraries changed since the plan was written."""


def load_plan(path: Path) -> dict:
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    if plan.get("schema") != PLAN_SCHEMA:
        raise ValueError(f"{path} is not a campaign plan")
    return plan


def _config(plan: Mapping, name: str) -> Config:
    c = plan["configs"][name]
    rules = tuple(tuple(r) for r in c.get("seed_rules", ()))
    return Config(c["name"], c["library"], c["kind"], c["gp"], c["fitness"], rules)


def verify(plan: Mapping, paths: Paths, settings: Mapping[str, Any], instruments=None) -> list[str]:
    """What changed since the plan was written. ``instruments`` (an array element, D-106)
    limits the data check to those instruments' files; by default every file of the plan."""
    problems = []
    if settings_digest(settings) != plan["settings_digest"]:
        problems.append("settings changed since the plan was written")
    expected = plan["data_digest"]
    if instruments is not None:
        names = sorted(set(instruments))
        expected = {n: expected.get(n, "not in the plan") for n in names}
    if data_digest(paths, expected, plan.get("tier", "A")) != expected:
        problems.append("data files changed since the plan was written")
    if source_digest() != plan.get("source_digest"):
        problems.append("source code (src/lpstgp) changed since the plan was written")
    for name, config in plan["configs"].items():
        if _config(plan, name).digest(settings) != config["digest"]:
            problems.append(f"configuration {name} (or its library lock) changed")
    return problems


def _meta(plan: Mapping, task: Mapping) -> tuple[tuple[str, str], ...]:
    return (
        ("campaign", plan["campaign"]),
        ("task_id", task["id"]),
        ("config", task["config"]),
        ("run", str(task["run"])),
        ("config_digest", plan["configs"][task["config"]]["digest"]),
        ("settings_digest", plan["settings_digest"]),
        ("data_digest", digest(plan["data_digest"])),  # records from other data never count
        ("source_digest", plan.get("source_digest", "")),  # nor from other code
    )


def run_task(plan: Mapping, task: Mapping, settings: Mapping[str, Any]) -> RunTask:
    gp_cfg, fit_cfg = _config(plan, task["config"]).resolved(settings)
    return RunTask(
        experiment="records",
        library=plan["configs"][task["config"]]["library"],
        instruments=tuple(task["instruments"]),
        period=task["period"],
        seed=task["seed"],
        gp=gp_cfg,
        fitness=fit_cfg,
        tier=plan.get("tier", "A"),
        campaign=_meta(plan, task),
        seed_rules=_config(plan, task["config"]).seed_rules,
        compressed=plan.get("record_format") == "json.gz",
    )


def is_complete(path: Path, run: RunTask) -> bool:
    try:
        record = read_record(path)
    except (OSError, ValueError, EOFError):  # missing, truncated or not JSON
        return False
    if record.get("campaign") != dict(run.campaign):
        return False
    if "selection" in record:  # arm 1: one selected strategy per instrument
        return set(record["selection"]) == set(run.instruments)
    hof = record.get("hall_of_fame")
    return (
        bool(hof) and isinstance(record.get("selected"), int) and 0 <= record["selected"] < len(hof)
    )


def execute_select(run: RunTask, paths: Paths, settings: Mapping[str, Any], out_root: Path) -> dict:
    """Arm 1 for one (instrument set, period): deterministic, runs in-process."""
    started = time.perf_counter()
    period = all_periods(settings)[run.period]
    lmax = settings["splits"]["lookback_max_bars"]
    store = modelling_store(paths.tier_dir(run.tier), settings)
    fit_box = Sandbox.open(store, period, Stage.FIT, run.instruments, lmax)
    val_box = Sandbox.open(store, period, Stage.VALIDATE, run.instruments, lmax)
    del store
    costs = {name: from_meta(fit_box[name].meta) for name in run.instruments}
    frozen = load_frozen()
    record = {
        "schema": 1,
        "kind": "select",
        "run_id": run.name,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "code_version": git_revision(),
        "campaign": dict(run.campaign),
        "library": {"name": run.library, "strategies_lock": lock_digest()},
        "instruments": list(run.instruments),
        "period": {k: str(v) for k, v in asdict(period).items()},
        "fitness_config": asdict(run.fitness),
        "sandbox_access": [
            {k: str(v) for k, v in asdict(r).items()}
            for r in fit_box.access_log + val_box.access_log
        ],
        "selection": selection.select(frozen, fit_box, val_box, costs, run.fitness),
        "wall_clock_s": time.perf_counter() - started,
    }
    write_record(record_path(out_root, run), record)
    return record


def execute_plan(
    plan_path: Path, paths: Paths, settings: Mapping[str, Any], workers: int = 4
) -> dict[str, int]:
    plan = load_plan(plan_path)
    problems = verify(plan, paths, settings)
    if problems:
        raise PlanMismatchError("; ".join(problems))
    out_root = Path(plan_path).parent
    pending_gp, done, selected = [], 0, 0
    for task in plan["tasks"]:
        run = run_task(plan, task, settings)
        if is_complete(record_path(out_root, run), run):
            done += 1
        elif plan["configs"][task["config"]]["kind"] == "select":
            execute_select(run, paths, settings, out_root)
            selected += 1
        else:
            pending_gp.append(run)
    run_many(pending_gp, workers, out_root)
    return {"skipped": done, "selected": selected, "evolved": len(pending_gp)}


def execute_slice(
    plan_path: Path, paths: Paths, settings: Mapping[str, Any], index: int, count: int = 1
) -> dict[str, int]:
    """Run tasks ``index .. index + count - 1`` of a plan in this process (one cluster job).

    Same checks and skipping as ``execute_plan``, so a slice is safe to repeat; the caller sets
    one BLAS/numba thread (the SGE job script does). The data digests checked are those of the
    slice's own tasks (D-106: a plan may hold 15,000 files); settings, code and configurations
    are checked whole.
    """
    plan = load_plan(plan_path)
    own = [i for t in plan["tasks"][max(0, index) : index + count] for i in t["instruments"]]
    problems = verify(plan, paths, settings, instruments=own)
    if problems:
        raise PlanMismatchError("; ".join(problems))
    if not 0 <= index < len(plan["tasks"]):
        raise IndexError(f"task {index} is outside the plan's {len(plan['tasks'])} tasks")
    out_root = Path(plan_path).parent
    counts = {"skipped": 0, "selected": 0, "evolved": 0}
    for task in plan["tasks"][index : index + count]:
        run = run_task(plan, task, settings)
        if is_complete(record_path(out_root, run), run):
            counts["skipped"] += 1
        elif plan["configs"][task["config"]]["kind"] == "select":
            execute_select(run, paths, settings, out_root)
            counts["selected"] += 1
        else:
            execute(run, out_root)
            counts["evolved"] += 1
    return counts


def progress(plan_path: Path, settings: Mapping[str, Any]) -> dict[str, int]:
    """How many of a plan's tasks have a complete record (no digest checks: a quick status)."""
    plan = load_plan(plan_path)
    out_root = Path(plan_path).parent
    done = sum(
        is_complete(record_path(out_root, run), run)
        for run in (run_task(plan, t, settings) for t in plan["tasks"])
    )
    return {"tasks": len(plan["tasks"]), "complete": done}


class IncompleteCampaignError(RuntimeError):
    """Some of a plan's tasks have no complete, current record."""


def plan_records(plan_path: Path, paths: Paths, settings: Mapping[str, Any]) -> list[dict]:
    """The record of every task of a plan, in plan order, after checking the plan's digests.

    Only the plan's own tasks are read (a stray file in the folder is ignored), and each must be
    complete for this plan's settings, configuration and data digests.
    """
    return list(iter_plan_records(plan_path, paths, settings))


def iter_plan_records(
    plan_path: Path, paths: Paths, settings: Mapping[str, Any], keep=None
) -> Iterator[dict]:
    """``plan_records`` one record at a time (WP4: about 14,000 full records per period would
    not fit in memory; D-088). ``keep(record)`` maps each record to what the caller holds on to.
    The completeness check runs after the last task, so a caller must consume every record."""
    plan = load_plan(plan_path)
    problems = verify(plan, paths, settings)
    if problems:
        raise PlanMismatchError("; ".join(problems))
    out_root = Path(plan_path).parent
    missing, versions_seen = [], set()
    for task in plan["tasks"]:
        run = run_task(plan, task, settings)
        path = record_path(out_root, run)
        if is_complete(path, run):
            record = read_record(path)
            versions_seen.add(record.get("code_version", ""))
            yield keep(record) if keep else record
        else:
            missing.append(task["id"])
    versions = sorted(versions_seen)
    if len(versions) > 1:  # allowed (e.g. a docs-only commit mid-campaign) but never silent
        warnings.warn(
            f"{plan['campaign']}: records come from {len(versions)} code revisions "
            f"({', '.join(v[:12] for v in versions)}); check that no result-relevant code changed",
            stacklevel=2,
        )
    if missing:
        raise IncompleteCampaignError(
            f"{plan['campaign']}: {len(missing)} of {len(plan['tasks'])} tasks have no complete "
            f"record (first: {missing[0]})"
        )
