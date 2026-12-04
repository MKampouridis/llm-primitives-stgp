# Amendment to the E5 extension plan (D-106): two null controls and three build points

**Status: APPROVED by Michael on 4 December 2026, as written. Proposed the same day.**

Written by Claude (Fable) after the independent review of the build. **Every change here is made before any result is seen:** nothing has run on CERES, no world exists and no learner has been scored. The verdict table and its marks (50%, 20 points, 80% for the oracle) are unchanged, as are "found", the design, the jobs and the cost. The figures come from theory and from 240 null samples generated here from other seeds than the experiment's. One figure used the experiment's 8 null fresh seeds: the reviewer's score of the two planted rules after costs, which I repeated (trend −0.025, SE 0.043; revert −0.089, SE 0.034). It shows the defect; no number below was set from it.

## 1. Out-of-sample control (replaces line 42)

- **Defect.** Line 42 asks for an after-cost mean within two standard errors of zero. On null data every rule that trades loses its costs, so this tests turnover, not edge. Revert (turnover 42 a year; trend 4) fails on the real seeds. Every verdict needs the oracle, whose control is the same at every size: all four would read "inconclusive (control)".
- **Before costs is not enough.** The engine pays simple returns, on which an always-long rule earns +0.064 on null data from compounding alone (SE 0.011).
- **New rule.** Each learner's null-world rules are scored on the 8 fresh null samples **before costs and on log returns** (position × log return, same sizing and lag; per sample, the mean over the 30 instruments and over that learner's null-world rules). **The control fails if the mean over the 8 samples is more than 3.5 standard errors above zero.** The null's log return has mean exactly zero, so this figure has mean zero for any rule that cannot see ahead, whatever its turnover or bias. It is one-sided because an edge is a gain. The after-cost mean is still printed. A mean more than 3.5 SE below zero is flagged and comes back to Michael as unexpected (section 5); it is not a failure.
- **False alarm.** 0.5% per bar (Student's t, 7 degrees of freedom); 0.2% to 0.9% in the calibration. An edge of 5 SE (Sharpe about 0.18 for one rule) is caught 88% of the time.

## 2. Gate of the two halves (replaces line 41)

- **Defect.** The 95th percentile of 50 values lies between the 47th and the 48th, so 6.6 of 100 pass on average, not 5. "At most 10" fails 3.6% of the time per bar, and there are five bars at each size (the oracle's two, the dictionary, ridge, the GP): up to 17%.
- **New rule.** The same split (world order) and the same percentile function as the bar itself. **At most 13 of 100 may pass (6.6 expected).** If more, that learner's cells at that size are not read, as before.
- **False alarm.** 0.45% per bar (1,000,000 simulated splits; the same for normal, heavy-tailed and skewed values). The purpose is kept: a shift of 1.5 standard deviations between the halves is caught 95% of the time (99% at 10), a shift of 1 in 59% (80%).
- **Both controls together.** Ten tests at each size: a sound run reads "inconclusive (control)" about 5% of the time (4.8% in theory; 7% at the calibration's highest rate), against a certain failure as written. Lines 43 and 44 are unchanged.

## 3. Build points

- **Settings digest: no change.** L1 changes it, as line 51 says. Checked in the code: earlier plans refuse to run or resume (`verify`), the safe way to fail, and their reports still read their records, since a record is matched to its own plan's digest. All are complete and the project is parked. Required: the local check of line 50, and one sentence in `docs/CERES.md` section 8 (to rerun or resume an earlier campaign, check out the commit that planned it).
- **`read_rows` (new requirement).** The report stops with an error unless every element file carries the same `source_digest` (that of the reporting code) and the same `code_version`, and no (world, size, learner) occurs twice. The `code_version` is printed in `e5x.md` and must be the commit in `collection.md`.
- **Tests (corrects line 49).** "Existing tests pass unedited" cannot hold: two assertions in `tests/leakage/test_wp2_horizon.py` list every period. They are edited (count 32 to 33; the allowed set gains "L1"), as for E4's periods. No other existing test changes.
- **For the builder (Opus, the same single commit, then reviewed again).** `e5x.py` stores the before-cost log-return Sharpe of each fresh sample (`gp_dev.py` untouched, no extra run time). New tests: a costly rule, an always-long rule and a rule that never trades pass on null data; a rule with a planted edge fails; 13 passes and 14 fails; one test for each `read_rows` refusal.

## For Michael to approve or change

1. The out-of-sample control: before costs, on log returns, one-sided, 3.5 standard errors.
2. The halves gate: at most 13 of 100.
3. The settings digest: nothing beyond the sentence in `docs/CERES.md`.
4. The `read_rows` checks and the two edited assertions.

If approved, this is recorded as D-107 and lines 41, 42 and 49 of the plan are read as amended here.
