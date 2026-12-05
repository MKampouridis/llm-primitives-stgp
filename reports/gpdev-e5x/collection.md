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

GP test elements: 2871878 (6i6y, 20 runs an element) on compute-1-39, 1,528 s and 1,504 s, peak memory 777 and 813 MB; 2871879 (30i15y, 2 runs an element) on compute-1-39 and 1-29, 2,187 s and 1,823 s, peak memory 990 and 988 MB; all `failed` 0 and `exit_status` 0; logs of three lines, ending "done", no `Traceback`, `Error` or `Killed`. `campaign_tasks.py status`: 6i6y 40 of 660 complete, 30i15y 4 of 660. `git status` on CERES: clean. Their results were not read. Before the arrays: 7 layered-modular-gp elements running; the arrays' -tc add to 190 (197 at most in all).

| job id | command (exact) | submitted (UTC) | commit on CERES | by |
|---|---|---|---|---|
| 2871881 | `qsub -t 3-33 -tc 30 -v CAMPAIGN=gpdev-e5x-6i6y,COUNT=20 scripts/ceres/tasks.sge` | 2026-12-04 22:33:08 | cc388f3 | Claude (Opus) |
| 2871882 | `qsub -t 1-50 -tc 40 -v CAMPAIGN=gpdev-e5x-6i15y,COUNT=10 scripts/ceres/tasks.sge` | 2026-12-04 22:33:08 | cc388f3 | Claude (Opus) |
| 2871883 | `qsub -t 1-125 -tc 60 -v CAMPAIGN=gpdev-e5x-30i6y,COUNT=4 scripts/ceres/tasks.sge` | 2026-12-04 22:33:08 | cc388f3 | Claude (Opus) |
| 2871884 | `qsub -t 3-330 -tc 60 -v CAMPAIGN=gpdev-e5x-30i15y,COUNT=2 scripts/ceres/tasks.sge` | 2026-12-04 22:33:09 | cc388f3 | Claude (Opus) |

GP arrays (checked 5 Dec, about 02:00 UTC). 2871881 (31 elements), 2871882 (50) and 2871883 (125): all `failed` 0 and `exit_status` 0. 2871884: 328 elements `failed` 0, but elements 251–330 (80 of them, tasks 500–659: the TA-seed trend and revert runs) have `exit_status` 1. Each of their logs ends `OSError: [Errno 36] File name too long` in `runner.write_atomic_bytes`: the record name lists the run's 30 worlds (246 characters), and the temporary name adds `.<pid>.<hex>.tmp`, which takes it past 255. Elements 3–250 are clean. `campaign_tasks.py status`: 6i6y 660 of 660, 6i15y 500 of 500, 30i6y 500 of 500, 30i15y 500 of 660 (the 160 TA-seed runs missing). The longest record names written are 234 characters, so no other size or config is affected. The 30i15y test elements (tasks 0–3) were null runs and did not reach this path. Nothing resubmitted; the evaluation not submitted; stopped for Michael (a fix changes `src/lpstgp/runner.py`, and the report refuses mixed code versions).

## Rerun of the 160 seeded runs at 30 × 15 (D-109, 5 December 2026)

The note above that CERES is not pulled again during this campaign is superseded by D-109. Fix committed ce83eede091a055c5345e8f2d6403b2f8a98c08c (ce83eed): `scripts/campaign_tasks.py` writes records under a short temporary name; `git diff --stat cc388f3 ce83eed -- src/lpstgp scripts/e5x.py scripts/gp_dev.py scripts/ceres/tasks.sge` empty; full suite 1,510 passed, 2 skipped. Before the pull: no mkampo jobs in `qstat`; no temporary files and no seeded records in `gpdev-e5x-30i15y/tierS/records`. CERES pulled cc388f3..ce83eed (fast-forward), `git status --short` empty; `campaign_tasks.py status`: 30i15y 500 of 660. The GP records will carry two commits: cc388f3 (2,160) and ce83eed (160), one source digest. The evaluation and the report run at ce83eed.

| job id | command (exact) | submitted (UTC) | commit on CERES | by |
|---|---|---|---|---|
| 2871902 | `qsub -t 251-252 -tc 2 -v CAMPAIGN=gpdev-e5x-30i15y,COUNT=2 scripts/ceres/tasks.sge` (rerun test elements: tasks 500–503, seeded) | 2026-12-05 11:40:05 | ce83eed | Claude (Opus) |

Rerun test elements (2871902): element 251 on compute-3-13 (1,460 s), element 252 on compute-1-34 (1,576 s); both `failed` 0 and `exit_status` 0, peak memory 948 and 950 MB; logs of three lines, ending "done", no `Traceback`, `Error` or `Killed`; four seeded records (names of 245 characters), each with `code_version` ce83eed and the plan's source digest (cde31d3f9632…); no temporary files left; `campaign_tasks.py status`: 30i15y 504 of 660. Their results were not read. Before the rest: 2 regime-fusion-gp elements running (2871903).

| job id | command (exact) | submitted (UTC) | commit on CERES | by |
|---|---|---|---|---|
| 2871904 | `qsub -t 253-330 -tc 60 -v CAMPAIGN=gpdev-e5x-30i15y,COUNT=2 scripts/ceres/tasks.sge` (the other 156 seeded runs) | 2026-12-05 12:11:15 | ce83eed | Claude (Opus) |

Rerun array (2871904): ended 13:09:18 UTC 5 Dec; 78 elements, all `failed` 0 and `exit_status` 0; 78 logs, none with `Traceback`, `Error` or `Killed`; no temporary files. `campaign_tasks.py status`: 6i6y 660 of 660, 6i15y 500 of 500, 30i6y 500 of 500, 30i15y 660 of 660 — all 2,320 runs complete. `git status --short` on CERES: empty, at ce83eed. Before the evaluation: no mkampo jobs in `qstat`; no `gpdev-e5x-eval` folder.

| job id | command (exact) | submitted (UTC) | commit on CERES | by |
|---|---|---|---|---|
| 2871919 | `qsub -t 1-2 -tc 2 scripts/ceres/e5x_eval.sge` (evaluation test elements: 10 worlds) | 2026-12-05 13:12:23 | ce83eed | Claude (Opus) |

Evaluation test elements (2871919): element 1 on compute-0-23 (2,404 s), element 2 on compute-0-34 (2,672 s); both `failed` 0 and `exit_status` 0, peak memory 1.63 and 1.70 GB; logs end with the element file and "done", no `Traceback`, `Error` or `Killed`; `rows/element001.json` and `element002.json`, 84 rows each, `code_version` ce83eed, `dirty` false, source digest cde31d3f9632…, evaluation digest aa714aed25a8…. Their rows were not read. Before the rest: no mkampo jobs in `qstat`.

| job id | command (exact) | submitted (UTC) | commit on CERES | by |
|---|---|---|---|---|
| 2871931 | `qsub -t 3-100 -tc 60 scripts/ceres/e5x_eval.sge` | 2026-12-05 13:57:51 | ce83eed | Claude (Opus) |

Evaluation array (2871931): finished by 15:28 UTC 5 Dec; 98 elements, all `failed` 0 and `exit_status` 0; 98 logs, none with `Traceback`, `Error` or `Killed`; 100 element files in `gpdev-e5x-eval/rows/`. `git rev-parse HEAD` on CERES: ce83eede091a055c5345e8f2d6403b2f8a98c08c, clean tree. The five campaigns rsynced to rag-server (6i6y 661 files, 6i15y 501, 30i6y 501, 30i15y 661, eval 100). `e5x.py report`: 8,720 of 8,720 rows, code version ce83eed; written to `e5x.md` and `e5x.json`. `e5x.py register`: the three configurations added to `reports/configuration_register.csv`.
