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
