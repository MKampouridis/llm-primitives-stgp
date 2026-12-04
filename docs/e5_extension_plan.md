# Plan for approval: the E5 extension (reference learners, more data, a seeded run)

**Status: APPROVED by Michael on 4 December 2026, as written, with the first option on every point below (all four sizes). Proposed the same day.**

Written by Claude (Fable) under D-105. The project stays parked. This experiment decides a claim of the combined methods paper in regime-fusion-gp (its `docs/DECISIONS.md`, top row): the part on detection power in the timing design, beside control 1B and Propositions 3, 7 and 8 of `docs/methods-paper/theory.tex`. Synthetic data only, nothing downloaded. In all: 2,320 GP runs, about 330 CPU-hours on CERES.

## 1. The claim and the reading rule

- **Claim to decide.** E1–E4 looked for an edge of about Sharpe 0.5 per instrument with 6 instruments and 6 years, and found none. The paper will say either "that design could not show such an edge to any learner" or "a simple learner finds it and the GP does not". E5 cannot say which (D-103, review of 4 December): it had no reference learner.
- **Learners, all given the same worlds.** The GP (E5's configuration, unchanged); two references (section 2); and the *oracle*, the planted rule itself tested alone, which no learner can beat.
- **Found (one definition for all).** A learner finds the edge in a world when (a) its chosen rule's training Sharpe is above that learner's own null bar, the 95th percentile of the same figure over the null worlds of that size, and (b) the rule's match with the planted rule on fresh data is at least 0.5 (D-101's mark; the oracle's is 1).
- **Why not E5's gate.** D-098's bar needs a count of rules tried, which ridge does not have. It was also about 1.4 in E5, where the null runs' 95th percentile was 0.96 (my figures from E5's 80 null records; Opus to check). It is still reported for the GP.
- **Deciding cell.** 6 instruments, 6 years, planted Sharpe 0.5, the two planted rules pooled: 80 worlds, so a rate near 50% has a standard error of 6 points. The rule, fixed now and applied in this order:

| Verdict | Result at the deciding cell |
| --- | --- |
| Inconclusive (control) | A control of section 3 fails for a learner the verdict needs |
| The GP is the bottleneck | The better reference finds it in at least 50% of worlds, and the GP in at least 20 points fewer (paired sign test over worlds, p < 0.05) |
| Underpowered for any learner | The oracle is below 80%, and the GP and both references are below 50% |
| Underpowered for a learner that must search | The oracle is at 80% or more, and the GP and both references are below 50% |
| Inconclusive | Anything else. It is reported as found (for example "both find it", which would correct E5's reading) and Michael decides the wording |

- **Also read, by the same table.** Each of the other three sizes at Sharpe 0.5. Per learner and size, the *detection threshold*: the lowest planted Sharpe from which the found rate is at least 50% at every level upwards. These give the paper's table; they do not change the verdict.

## 2. The design

- **Data: tier S, generated on CERES, as in E5 (D-101).** No market data are read: nothing to download, no licence question. The 33 tier A instruments held here are not used, since a real series has unknown edges of its own. "Instruments" and "windows" are sizes of the synthetic pool. Noise model and cost are E5's.
- **Sizes (D-102): 6 or 30 instruments, 6 or 15 years of fit.** Each world is generated once with 30 instruments from 1985-01-01 to 2006-06-30 (5,609 bars). The four sizes are nested in it: the first 6 instruments or all 30; G1 (fit 1999–2005) or a new period L1 (fit 1990–2005, the same validation year). Comparisons across sizes are therefore paired.
- **Planted rules: trend and revert**, as in E5. The combined rule is left out: it was not recovered even at Sharpe 2, and it asks a different question (assembling two parts).
- **Planted Sharpe: 0.25, 0.5, 0.75, 1 and 1.5**, and 0 (null). This fills both gaps (0.5 to 1, and 1 to 2). It stops at 1.5 because E5's gate already passed 95–100% of runs at 2 with the smallest sample.
- **Worlds and runs.** 40 worlds per planted condition and 100 null worlds: 500 worlds, one GP run per world and size, 2,000 runs. Worlds, not runs, carry the variation: in E5 at trend Sharpe 1, six worlds had 10 of 10 runs above the null's 95th percentile and two had 1 and 3. With E5's 8 worlds a rate has a standard error of up to 18 points; here 8.
- **Reference 1, the best single rule.** A fixed dictionary of one-comparison rules of the TA grammar, each tried long and short: `Gt_v1(a, b)` for every pair of the 19 real-valued terminals (171); each such terminal against its own rolling percentile, 5 windows by quantiles 0.2, 0.5 and 0.8 (285); and the 4 Boolean terminals. About 460 rules, the exact count recorded before any run; both planted rules are among them. The rule with the highest training fitness is chosen, by the GP's own fitness code. It is a search of the GP's language without evolution.
- **Reference 2, ridge.** Inputs: the 23 real-valued and Boolean terminals, standardised on the fit window. Target: the return two bars later (the execution lag) over trailing volatility, pooled over the instruments. Penalty by leave-one-out on the fit window (`RidgeCV`, a fixed list). Position: the sign of the prediction. scikit-learn is in both environments; LightGBM is not, and is not added.
- **Same inputs, same gate.** Both references read the FIT sandbox of the same worlds, are sized and costed by the same engine, and are judged by "found", each against its own null bar.
- **The seeded run.** The GP again with the planted rule placed in its first population (`seed_rules`, built for arm 5), same seed as the unseeded run. Only at 6 × 6 and 30 × 15, Sharpe 0.5 and 1, both rules: 320 runs. It separates search from selection. If the seeded GP keeps the rule (match at least 0.9) where the unseeded GP did not find it, the search failed to reach it. If it drops the rule for one that scores higher in training, noise beats the true rule in sample and no better search would help. It qualifies the verdict; it is not part of it.
- **Fresh data: 8 samples per condition, not one.** Each is 30 instruments by 20 years, seeded by name; every chosen rule is scored on all 8. The planted rule's fresh Sharpe is a mean with its standard error over the samples (target 0.05 or less; E5's single sample gave 0.21–0.26 at a nominal 0.5). Each learner's fresh Sharpe is also given as a share of the planted rule's.

## 3. Null control and chance level

Printed beside every rate, per learner and size, from the 100 null worlds:
- **Gate.** The null worlds are split in two halves; each half is judged against the bar set by the other. At most 10 of 100 may pass (5 expected). If more, that learner's cells at that size are not read.
- **Out of sample.** Each learner's null-world rules, scored on 8 fresh null samples, must have a mean Sharpe within two standard errors of zero.
- **Chance level of a match.** The share of null-world rules whose match with trend, and with revert, is at least 0.5. Chance for "found" is that share among the rules that pass the gate.
- **The oracle's ceiling.** If a learner's found rate exceeds the oracle's by more than 15 points in any cell, the harness is examined before anything is read.

## 4. The build (Opus, one commit, with tests)

- **Files.** `scripts/e5x.py` (new: worlds, data, plans, references, evaluation, report; it imports `gp_dev.py`, whose E5 code is not changed). `config/settings.toml` and `src/lpstgp/splits.py` (period L1). `src/lpstgp/campaign/plan.py` (a seeded configuration gets only its own rule's worlds). `src/lpstgp/campaign/execute.py` (an array element checks the data digests of its own tasks only: the plans hold up to 15,000 files). `scripts/ceres/e5x_data.sge`, `e5x_plan.sge`, `e5x_eval.sge` (new; `tasks.sge` untouched). `tests/test_e5x.py`, and additions to `tests/test_gp_development_periods.py` and `tests/test_campaign.py`. `docs/CERES.md` gets a section 8.
- **Tests.** Existing tests pass unedited. New: G1 is the last six years of L1; task counts 660, 500, 500 and 660; seeded tasks only on their own rule at 0.5 and 1, with the unseeded seeds; the dictionary holds both planted rules, without duplicates; ridge passes prefix invariance and a poisoned-future canary; the bar, the two halves and every verdict of section 1 on hand-made rows, with no verdict on an incomplete set; a rehearsal from data to report on two small worlds.
- **Local check (rag-server, `nice -n 19`).** The tests the change touches; then `gp_dev.py e5 --mode report` must reprint the committed `e5.md` and `e5.json` unchanged. The full suite is left to CI.
- **Note.** L1 changes the settings digest, so earlier plans can no longer be run again. All are complete, and I expect their reports to be unaffected, as after E4 added H1–H7; the local check confirms it for E5.

**CERES.** The builder's commit is checked out with `git pull`; its hash, `qstat` and the empty folders go into `collection.md` first. Sonnet submits. Test elements are checked for exit status, a clean log and records in the right folder; their results are not read.

```bash
qsub -t 1-2 -tc 2 scripts/ceres/e5x_data.sge             # test: 20 worlds
qsub -t 3-51 -tc 49 scripts/ceres/e5x_data.sge           # 500 worlds; element 51 writes the fresh samples
qsub scripts/ceres/e5x_plan.sge                          # one core: the four plans; log ends "2320 tasks"
qsub -t 1-2 -tc 2 -v CAMPAIGN=gpdev-e5x-6i6y,COUNT=20 scripts/ceres/tasks.sge
qsub -t 1-2 -tc 2 -v CAMPAIGN=gpdev-e5x-30i15y,COUNT=2 scripts/ceres/tasks.sge    # times the largest size
qsub -t 3-33 -tc 30 -v CAMPAIGN=gpdev-e5x-6i6y,COUNT=20 scripts/ceres/tasks.sge
qsub -t 1-50 -tc 40 -v CAMPAIGN=gpdev-e5x-6i15y,COUNT=10 scripts/ceres/tasks.sge
qsub -t 1-125 -tc 60 -v CAMPAIGN=gpdev-e5x-30i6y,COUNT=4 scripts/ceres/tasks.sge
qsub -t 3-330 -tc 60 -v CAMPAIGN=gpdev-e5x-30i15y,COUNT=2 scripts/ceres/tasks.sge
qsub -t 1-2 -tc 2 scripts/ceres/e5x_eval.sge             # when the runs are complete: 5 worlds an element
qsub -t 3-100 -tc 60 scripts/ceres/e5x_eval.sge
```

The four run arrays together use 190 slots. Before each submission `qstat` is checked: with the other projects' jobs the total stays at or below 200, otherwise the array waits.

| Step | Runs | Elements | CPU-hours |
| --- | --- | --- | --- |
| Data and fresh samples | | 51 | 8 |
| 6 × 6 (with 160 seeded) | 660 | 33 | 14 |
| 6 × 15 | 500 | 50 | 23 |
| 30 × 6 | 500 | 125 | 55 |
| 30 × 15 (with 160 seeded) | 660 | 330 | 154 |
| References and scoring | | 100 | 75 |
| **Total** | **2,320** | **689** | **about 330** |

**Where the figures come from.** E5's 1,040 records sum to 22.7 CPU-hours: 78.7 seconds a run on average (median 77, longest 124), 1,297 to 4,521 distinct rules scored (median 1,844), peak memory 0.63 GB (0.85 at most). Run time is scaled by instruments times fit bars with warm-up (2,070 for 6 years, 4,418 for 15): 79, 168, 394 and 840 seconds. Not timed, so tested first: the 30 × 15 runs, where the 512 MB cache holds ten times fewer rules; the data job (E5's script says about 10 minutes for 2.0 million bars, which gives 7 hours for 84 million); the dictionary, taken as 0.3 of a GP run. I would allow up to 500 CPU-hours. Disk on CERES: about 6.4 GB of tier S, which stays there.

## 5. What is reported

`reports/gpdev-e5x/`: `collection.md` (every submission with job id, command, time and commit; record counts; `qacct`), `e5x.md` and `e5x.json`. Only the records and the evaluation rows come back to rag-server. `e5x.md` gives, per size, rule and level: the planted rule's fresh Sharpe with its standard error; for the oracle, both references and the GP, the found rate with its chance level, the rate through the gate alone, the median match and the share of the fresh Sharpe; then the seeded rows, the controls, the thresholds and the verdict line, printed only with every record present. Opus applies the rule as written: no reruns, no extra runs, no second reading. Anything unexpected comes back to Michael. The verdict is recorded here (D-106) and in regime-fusion-gp's `DECISIONS.md`.

## 6. Prediction

- **Deciding cell: "underpowered for any learner", about 7 chances in 10.** The planted rule earns about 0.4 in training there (E5) and one rule's pooled Sharpe has a standard error of about 0.25 (my rough figure), so I expect the oracle near 50%, and the GP and both references under 20%. "The GP is the bottleneck": about 1 in 10.
- **Thresholds.** At 6 × 6: oracle 0.75, best single rule 1, GP 1 to 1.5. At 30 × 15: oracle 0.25, both learners 0.5 to 0.75. Years help more than instruments, because the pool's noise is correlated at 0.5: 30 × 6 stays near 6 × 6.
- **Seeded run.** At 0.5 with 6 × 6 the GP drops the planted rule in most worlds (selection, not search); at 1 it keeps it.
- **Limit.** One noise model and a stationary plant, so these are upper bounds on what any learner detects in markets, as D-101 said.

## For Michael to approve or change

1. The claim, the definition of "found" and the table of verdicts (marks: 50%, 20 points, 80% for the oracle).
2. The null bar per learner as the common gate, in place of D-098's bar (still reported for the GP).
3. All four sizes, or only 6 × 6 and 30 × 15 (saves about 100 CPU-hours and loses the comparison of years with instruments).
4. The grid 0.25 to 1.5, 40 worlds per condition with one run each, 100 null worlds, and no combined rule.
5. The two references and the dictionary's contents; no LightGBM.
6. The seeded run at two sizes and two levels.
7. About 6.4 GB on CERES, and the new period L1 in the settings.
8. The go-ahead to build (Opus) and, after review and the local check, to submit (Sonnet).
