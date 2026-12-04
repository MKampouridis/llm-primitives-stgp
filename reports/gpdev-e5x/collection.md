# E5 extension (gpdev-e5x): collection

Plan: `docs/e5_extension_plan.md` (D-106), amended by `docs/e5_extension_plan_amendment.md` (D-107) and D-108. Procedure: `docs/CERES.md` section 8. Facts only.

## Before the first submission

- Commit CERES runs: `cc388f3d1639459d8525d33c6bcd68b8d1dd69ec` (cc388f3), from `git pull --ff-only` in ~/llm-primitives-stgp (22a8348..cc388f3, a fast-forward); `git status --short` afterwards: empty. CERES is not pulled again during this campaign: the report refuses rows from more than one code version.
- `python scripts/e5x.py jobs` on CERES: "dry counts: 2320 runs, 689 elements; dictionary: 460 conditions, 920 rules (long and short)".
- No `e5x` folder under `~/lpstgp-data/results/campaigns`.
- `qstat -u mkampo`: 46 layered-modular-gp elements running (2871814).

## Submissions

All from ~/llm-primitives-stgp on CERES, with the environment of `docs/CERES.md` section 8.

| job id | command (exact) | submitted (UTC) | commit on CERES | by |
|---|---|---|---|---|
| 2871873 | `qsub -t 1-2 -tc 2 scripts/ceres/e5x_data.sge` (data, test elements: 20 worlds) | 2026-12-04 20:16:53 | cc388f3 | Claude (Opus) |
| 2871874 | `qsub -t 3-51 -tc 49 scripts/ceres/e5x_data.sge` (data: the other 480 worlds; element 51 the 88 fresh samples) | 2026-12-04 20:23:34 | cc388f3 | Claude (Opus) |

Test elements (2871873): element 1 on compute-1-26 (278 s), element 2 on compute-0-36 (339 s); both `failed` 0 and `exit_status` 0, peak memory 227 MB; each log ends `{'worlds': 10, 'written': 10, 'bars': 5609}` and "done", with no `Traceback`, `Error` or `Killed`; 600 new files under `~/lpstgp-data/data/tierS/processed` (`x?????.parquet`: 20 worlds of 30 instruments), and E5's 624 files of 11 November unchanged. Before 2871874: `qstat -u mkampo` showed 42 layered-modular-gp elements running.

Data array (2871874): all 49 elements `failed` 0 and `exit_status` 0; 49 logs, none with `Traceback`, `Error` or `Killed`; 15,000 world files (`x?????.parquet`, 500 worlds of 30 instruments) under `tierS/processed`, E5's 624 files unchanged; element 51's log ends `{'fresh_samples': 88, 'written': 88}`, and `tierS/e5x_fresh` holds 88 samples. Before 2871875: no `e5x` folder under `results/campaigns`; 24 layered-modular-gp elements running.

| job id | command (exact) | submitted (UTC) | commit on CERES | by |
|---|---|---|---|---|
| 2871875 | `qsub scripts/ceres/e5x_plan.sge` (the four plans, one core) | 2026-12-04 20:59:58 | cc388f3 | Claude (Opus) |

Plan job (2871875): compute-0-35, 3,090 s, `failed` 0, `exit_status` 0, peak memory 171 MB; log clean; it ends "gpdev-e5x: 2320 tasks" (6i6y 660, 6i15y 500, 30i6y 500, 30i15y 660) and "done". Before the GP test elements: no run records in `gpdev-e5x-6i6y` or `gpdev-e5x-30i15y`; 12 layered-modular-gp elements running.

| job id | command (exact) | submitted (UTC) | commit on CERES | by |
|---|---|---|---|---|
| 2871878 | `qsub -t 1-2 -tc 2 -v CAMPAIGN=gpdev-e5x-6i6y,COUNT=20 scripts/ceres/tasks.sge` (GP test elements, smallest size) | 2026-12-04 21:52:20 | cc388f3 | Claude (Opus) |
| 2871879 | `qsub -t 1-2 -tc 2 -v CAMPAIGN=gpdev-e5x-30i15y,COUNT=2 scripts/ceres/tasks.sge` (GP test elements, largest size; times it) | 2026-12-04 21:52:20 | cc388f3 | Claude (Opus) |
