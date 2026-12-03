# E5 (campaign gpdev-e5): collection

Collected 3 December 2026. Facts only; the results are in `e5.md` and `e5.json`.

## Runs

- Planned: 1,040 tasks (260 array elements of 4 tasks), from `tasks.json`.
- Finished: 1,040 (`campaign_tasks.py status --campaign gpdev-e5 --count 4` reports `complete: 1040`).
- Missing: 0.
- Still going: none. `qstat -u mkampo` on CERES shows no jobs.
- Records on this server: 1,040 files under `results/campaigns/gpdev-e5/tierS/records/` (trend 320, revert 320, combo 320, null 80).

## Code

- Every one of the 1,040 records has `code_version` = `22a8348`, which is also the commit checked out on CERES.
- Records were created between 2026-11-11T14:52:39Z and 2026-11-11T15:21:22Z.

## Logs

- `grep -l Traceback logs/lpstgp*.o*` on CERES: 0 files.
- Log files in `logs/`: 4,036 `lpstgp` (task elements), 1 `lpstgp-e5-data` (it ends with "1040 tasks" and "done"), 16 `lpstgp-node`.

## Copy and report

- `rsync ceres:lpstgp-data/data/tierS data/`: 624 files, 155,455,632 bytes.
- `rsync ceres:lpstgp-data/results/campaigns/gpdev-e5 results/campaigns/`: 1,041 files, 23,996,373 bytes.
- `nice -n 19 uv run python scripts/gp_dev.py e5 --mode report` exited 0 after 10 min 9 s (the doc's estimate is about 5 minutes), and wrote `reports/gpdev/e5.md` and `reports/gpdev/e5.json`.
- The configuration was not entered into the register by this session; the brief says it already is.

## Unexpected

- Nothing in the results. The report took about twice the documented time on the shared server at `nice -n 19`.
