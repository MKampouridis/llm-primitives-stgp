# Running campaigns on CERES

CERES is the University of Essex cluster: Rocks 7 (CentOS 7, glibc 2.17), with jobs managed by Sun Grid Engine (Open Grid Scheduler). Jobs are submitted with `qsub`, and job arrays number their elements with `SGE_TASK_ID`, from 1. It is reached with `ssh <user>@ceres.essex.ac.uk` from campus or the university VPN, with multi-factor authentication. The home folder is shared by every node. The cluster's guide is [hpc.essex.ac.uk](https://hpc.essex.ac.uk).

This set-up follows regime-fusion-gp's, which has run on CERES since 29 October 2026 (D-046).

**How it works:**
- A campaign is a plan, `results/campaigns/<name>/tasks.json`, listing numbered tasks: one GP run each.
- The plan is written on the Mac. Each element of a job array runs one slice of its tasks.
- Tasks can be repeated safely: a finished run is skipped, so a failed or stopped element is just submitted again.
- Records come back to the Mac, where the reports are written and committed.

## 1. The cluster's rules

Checked on 29 October 2026 for regime-fusion-gp:
- **Queues.** `all.q` is for batch work and job arrays, with one slot per core. `interactive.q` is for interactive sessions (`qrsh`).
- **Limits.** A user may have 260 jobs, and a job array counts as one. An array must limit how many of its elements run at once with `-tc`: at most 60 per array, and about 250 across all of a user's arrays. regime-fusion-gp's campaign already uses some of these.
- **No run-time or memory limit** on `all.q`. Its jobs may be suspended while the higher-priority queue is busy, and resume by themselves.
- **Scripts** must say they use bash (`-S /bin/bash`). Our tasks use one core each.
- **Python.** The system's Pythons are too old. CERES recommends conda environments, built on a compute node in an interactive session, not on the login node.
- **Speed.** Measured for regime-fusion-gp, CERES's cores matched or beat the busy Mac. On 1 November 2026 one calibration-size run took 64 s (arm 2c) or 36 s (arm 6) alone on the Mac (`scripts/time_wp2.py`).

## 2. The code

The repository is public (D-045), so CERES clones it directly. On the login node:

```bash
git clone https://github.com/MKampouridis/llm-primitives-stgp.git ~/llm-primitives-stgp
cd ~/llm-primitives-stgp && git pull        # later, to bring in changes
```

## 3. The environment

```bash
screen                                       # optional: keeps the session alive if the connection drops
qrsh -q interactive.q                        # an interactive session on a compute node
cd ~/llm-primitives-stgp && bash scripts/ceres/setup.sh
exit                                         # back to the login node
```

What the script does:
- Uses the Miniforge already in `~/miniforge3`.
- Creates the conda environment `lpstgp` from conda-forge.
- Installs the package and runs the tests (`-m "not realdata"`).

**Versions.** conda-forge still builds for glibc 2.17, but its versions may differ from `uv.lock` by patch releases. Two packages are fixed up by the script:
- **git:** CentOS 7's git (1.8.3) lacks `git -C`, which the freeze-manifest code uses, so a recent git from conda-forge is installed into the environment.
- **exchange-calendars:** conda-forge has only 4.8, so 4.13 is installed with pip. Only the data steps use it, and they run on the Mac.

**roughpy.** It is only a test reference. If it does not install, `tests/operators/test_rough_paths.py` is skipped on CERES; those tests pass on the Mac and in CI.

If the set-up is cut short, run it again: it redoes only what is missing.

## 4. The data

Runs read Tier A, 74 MB. Copy it from the Mac once the data are final; each `rsync` asks for the password and the second factor:

```bash
ssh <user>@ceres.essex.ac.uk mkdir -p lpstgp-data/data lpstgp-data/results/campaigns
rsync -av ~/code/llm-primitives-stgp/data/tierA <user>@ceres.essex.ac.uk:lpstgp-data/data/
```

The job script points `LPSTGP_PATHS` at `config/paths.ceres.toml`, so data and results live in `~/lpstgp-data`.

**Check the data on CERES.** Every task checks the plan's data digest, so a plan written on the Mac refuses to run on different data.

## 5. Portability check, before the first campaign

The same task must give the same rules on CERES as on the Mac. Before the first campaign:
1. Plan the calibration on the Mac and copy the plan up (§6).
2. Run elements 1–2 on CERES.
3. Run the same two tasks on the Mac: `uv run python scripts/campaign_tasks.py run --campaign wp2-calibration --index 0 --count 2`.
4. Compare them with `uv run python scripts/compare_records.py results/campaigns/wp2-portability results/campaigns/wp2-portability-ceres`. Rules, counts and selections must be identical, and floats equal up to rounding. Passed on 1 November 2026 (D-048).

Use the `portability` step of `scripts/wp2_pilot.py` for this check: it is not entered in the trial register. Run every campaign wholly on one machine (D-048). CERES's nodes are not all the same CPU: `scripts/ceres/tasks.sge` switches off numpy's CPU-specific code paths so that every node gives identical results, and `scripts/campaign_tasks.py run` refuses to run without that (D-054). `bash scripts/ceres/node_check.sh` re-checks the nodes, for example after the environment is rebuilt.

If they differ, the environment's versions differ in a way that matters. Record it in `docs/decisions.md` and run the pilot on one machine only.

## 6. A campaign

**On the Mac:**

```bash
uv run python scripts/wp2_pilot.py calibrate --mode plan       # writes results/campaigns/wp2-calibration/tasks.json
rsync -av results/campaigns/wp2-calibration <user>@ceres.essex.ac.uk:lpstgp-data/results/campaigns/
```

**On the CERES login node.** `qsub` does not work inside a `qrsh` session, so leave it with `exit` first:

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate lpstgp
unset PYTHONPATH && export LPSTGP_PATHS=~/llm-primitives-stgp/config/paths.ceres.toml
cd ~/llm-primitives-stgp && git pull && mkdir -p logs
python scripts/campaign_tasks.py status --campaign wp2-calibration     # task count and the qsub line
qsub -t 1-2 -tc 2 -v CAMPAIGN=wp2-calibration scripts/ceres/tasks.sge  # test elements
qstat -u $USER                                                         # queued (qw) or running (r)
cat logs/lpstgp.o*                                                     # no Traceback? how long?
qsub -t 3-720 -tc 60 -v CAMPAIGN=wp2-calibration scripts/ceres/tasks.sge
```

**Back on the Mac:**

```bash
rsync -av <user>@ceres.essex.ac.uk:lpstgp-data/results/campaigns/wp2-calibration results/campaigns/
uv run python scripts/wp2_pilot.py calibrate --mode report     # the choice and reports/wp2/calibration.md
```

The budget check (`budget-check`) and the go/no-go (`gonogo`, two plans: `wp2-gonogo-PL1` and `wp2-gonogo-PL2`) work the same way.

**The steps that stay on the Mac:**
- `freeze` writes the manifest, which is committed.
- `pilot-test` is the one-time read of the test years. It needs no cluster, and the committed manifest guards it.

**When something goes wrong:**
- **State `Eqw`:** the element failed to start. `qstat -j <job>` says why, and `qmod -c <job>` clears it once fixed.
- **Stopping elements:** `qdel <job>` stops a whole array; `qdel <job> -t 5-9` stops some of its elements.
- **Short tasks:** `COUNT=K` in `-v` makes each element do K tasks. `campaign_tasks.py status --count K` prints the matching `-t` range.
- **`PlanMismatchError`:** the data, settings or a library lock on CERES differ from the Mac's. Pull the code, or copy the data again.

## 7. E5: the planted-signal test (D-101)

The project now lives on rag-server (D-100), and all compute goes to CERES. E5 reads synthetic data (tier S), so nothing is copied up: the data and the plan are written on CERES by a small job, and the runs follow.

**On the CERES login node:**

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate lpstgp
unset PYTHONPATH && export LPSTGP_PATHS=~/llm-primitives-stgp/config/paths.ceres.toml
cd ~/llm-primitives-stgp && git pull && mkdir -p logs
qsub scripts/ceres/e5_data.sge                                         # tier S (624 files) and the plan: one core, about 10 minutes
qstat -u $USER                                                         # wait until it has gone
tail -3 logs/lpstgp-e5-data.o*                                         # ends with "1040 tasks" and "done"
python scripts/campaign_tasks.py status --campaign gpdev-e5 --count 4  # 260 elements of 4 tasks
qsub -t 1-2 -tc 2 -v CAMPAIGN=gpdev-e5,COUNT=4 scripts/ceres/tasks.sge   # test elements; check logs/
qsub -t 3-260 -tc 60 -v CAMPAIGN=gpdev-e5,COUNT=4 scripts/ceres/tasks.sge
```

**On rag-server, when the runs have finished.** The report reads the data as well as the records:

```bash
rsync -av ceres:lpstgp-data/data/tierS data/
rsync -av ceres:lpstgp-data/results/campaigns/gpdev-e5 results/campaigns/
nice -n 19 uv run python scripts/gp_dev.py e5 --mode report            # reports/gpdev/e5.md, about 5 minutes on one core
```

The configuration is entered in the trial register on rag-server (`gp_dev.py e5 --mode register`), not by the plan, so the CERES checkout stays clean.

## 8. The E5 extension (D-106)

The plan is `docs/e5_extension_plan.md`; its section 4 lists the commands and the limits. Everything is written on CERES (tier S, about 6.4 GB, stays there); only the run records and the evaluation rows come back. Before each submission check `qstat` (with the other projects' jobs, at most 200 elements running) and record the submission in `reports/gpdev-e5x/collection.md`. Test elements are checked for exit status, a clean log and output in the right folder; their results are not read.

**On the CERES login node:**

```bash
source ~/miniforge3/etc/profile.d/conda.sh && conda activate lpstgp
unset PYTHONPATH && export LPSTGP_PATHS=~/llm-primitives-stgp/config/paths.ceres.toml
cd ~/llm-primitives-stgp && git pull && mkdir -p logs
python scripts/e5x.py jobs                                     # dry counts: 2320 runs, 689 elements; dictionary: 460 conditions, 920 rules (long and short)
qsub -t 1-2 -tc 2 scripts/ceres/e5x_data.sge                   # test: 20 worlds (10 an element)
qsub -t 3-51 -tc 49 scripts/ceres/e5x_data.sge                 # the other 480 worlds; element 51 writes the 88 fresh samples
qsub scripts/ceres/e5x_plan.sge                                # one core: the four plans; log ends "gpdev-e5x: 2320 tasks"
qsub -t 1-2 -tc 2 -v CAMPAIGN=gpdev-e5x-6i6y,COUNT=20 scripts/ceres/tasks.sge
qsub -t 1-2 -tc 2 -v CAMPAIGN=gpdev-e5x-30i15y,COUNT=2 scripts/ceres/tasks.sge     # times the largest size
qsub -t 3-33 -tc 30 -v CAMPAIGN=gpdev-e5x-6i6y,COUNT=20 scripts/ceres/tasks.sge
qsub -t 1-50 -tc 40 -v CAMPAIGN=gpdev-e5x-6i15y,COUNT=10 scripts/ceres/tasks.sge
qsub -t 1-125 -tc 60 -v CAMPAIGN=gpdev-e5x-30i6y,COUNT=4 scripts/ceres/tasks.sge
qsub -t 3-330 -tc 60 -v CAMPAIGN=gpdev-e5x-30i15y,COUNT=2 scripts/ceres/tasks.sge
python scripts/campaign_tasks.py status --campaign gpdev-e5x-6i6y --count 20      # and the other three
qsub -t 1-2 -tc 2 scripts/ceres/e5x_eval.sge                   # when every run is complete: 5 worlds an element
qsub -t 3-100 -tc 60 scripts/ceres/e5x_eval.sge
```

Each array element of `tasks.sge` checks the data digests of its own tasks only (a 30-instrument plan holds 15,000 files); settings, code and configurations are checked whole. An evaluation element refuses while a record of its worlds is missing; its rows go to `results_dir/campaigns/gpdev-e5x-eval/rows/`.

**On rag-server, when every evaluation element has finished:**

```bash
for c in gpdev-e5x-6i6y gpdev-e5x-6i15y gpdev-e5x-30i6y gpdev-e5x-30i15y gpdev-e5x-eval; do
  rsync -av ceres:lpstgp-data/results/campaigns/$c results/campaigns/; done
git rev-parse HEAD                                             # on CERES: the commit that ran; it must be in collection.md
nice -n 19 uv run python scripts/e5x.py report                # reports/gpdev-e5x/e5x.md and e5x.json
uv run python scripts/e5x.py register                          # the three configurations, once
```

The report reads the evaluation rows only. It prints the thresholds and the verdict only when every row is present. It refuses unless every element file carries the reporting code's source digest and evaluation-script digest (`scripts/e5x.py`, `scripts/gp_dev.py`), one known code version from a clean tree, no duplicate row, and unless `reports/gpdev-e5x/collection.md` exists and records that code version (short or full hash). Record in `collection.md`, before the first submission, the commit CERES runs (`git rev-parse HEAD` there) and the dry counts that `e5x.py jobs` prints, the dictionary's size included.

The E5 extension adds the period L1, which changes the settings digest: to rerun or resume an earlier campaign, check out the commit that planned it (D-107).
