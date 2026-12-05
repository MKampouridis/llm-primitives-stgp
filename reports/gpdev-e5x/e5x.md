# GP development E5 extension: reference learners, more data, a seeded run

Synthetic worlds only (tier S): E5's noise, cost, planted rules and GP configuration. 500 worlds (100 null, 40 per planted rule and level), each with 30 instruments from 1985; sizes nested: the first 6 or all 30 instruments, G1 (6-year fit) or L1 (15-year fit), the same validation year. One GP run per world and size. A learner *finds* the edge when its rule's training Sharpe is above its own null bar (95th percentile over the null worlds of that size) and its match on fresh data is at least 0.5. *Fresh*: 8 samples per condition, 30 instruments x 20 years. Reading rule fixed before the runs (D-106, docs/e5_extension_plan.md; amended by D-107).

Code version: ce83eed

Rows: 8720 of 8720

## The planted rule on fresh data

| rule | planted Sharpe | fresh Sharpe (mean over 8 samples) | standard error |
|---|---:|---:|---:|
| trend | 0.25 | 0.25 | 0.040 |
| trend | 0.5 | 0.43 | 0.050 |
| trend | 0.75 | 0.74 | 0.044 |
| trend | 1 | 1.00 | 0.028 |
| trend | 1.5 | 1.49 | 0.024 |
| revert | 0.25 | 0.14 | 0.027 |
| revert | 0.5 | 0.39 | 0.041 |
| revert | 0.75 | 0.59 | 0.021 |
| revert | 1 | 0.90 | 0.021 |
| revert | 1.5 | 1.37 | 0.032 |

## Cells

Per size, rule and level: the found rate (with its chance level from the null worlds), the rate through the gate alone, the median match, and the learner's fresh Sharpe as a share of the planted rule's. The GP's D-098 gate is reported beside.

| size | rule | level | learner | found | chance | gate alone | median match | fresh share | D-098 gate |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| 6i6y | trend | 0.25 | oracle | 32% | 100% | 32% | 1.00 | 1.00 | n/a |
| 6i6y | trend | 0.25 | dictionary | 0% | 0% | 5% | 0.01 | -0.03 | n/a |
| 6i6y | trend | 0.25 | ridge | 0% | 0% | 8% | 0.00 | -0.19 | n/a |
| 6i6y | trend | 0.25 | gp | 0% | 0% | 5% | 0.06 | -0.01 | 0% |
| 6i15y | trend | 0.25 | oracle | 62% | 100% | 62% | 1.00 | 1.00 | n/a |
| 6i15y | trend | 0.25 | dictionary | 2% | 0% | 5% | 0.25 | 0.29 | n/a |
| 6i15y | trend | 0.25 | ridge | 0% | 0% | 10% | 0.12 | -0.15 | n/a |
| 6i15y | trend | 0.25 | gp | 0% | 0% | 10% | 0.14 | 0.17 | 0% |
| 30i6y | trend | 0.25 | oracle | 25% | 100% | 25% | 1.00 | 1.00 | n/a |
| 30i6y | trend | 0.25 | dictionary | 5% | 0% | 22% | 0.08 | 0.11 | n/a |
| 30i6y | trend | 0.25 | ridge | 0% | 0% | 5% | 0.06 | -0.31 | n/a |
| 30i6y | trend | 0.25 | gp | 0% | 0% | 8% | 0.08 | 0.16 | 0% |
| 30i15y | trend | 0.25 | oracle | 78% | 100% | 78% | 1.00 | 1.00 | n/a |
| 30i15y | trend | 0.25 | dictionary | 10% | 0% | 25% | 0.36 | 0.41 | n/a |
| 30i15y | trend | 0.25 | ridge | 0% | 0% | 15% | 0.20 | -0.23 | n/a |
| 30i15y | trend | 0.25 | gp | 0% | 0% | 8% | 0.23 | 0.27 | 0% |
| 6i6y | trend | 0.5 | oracle | 80% | 100% | 80% | 1.00 | 1.00 | n/a |
| 6i6y | trend | 0.5 | dictionary | 10% | 0% | 22% | 0.25 | 0.36 | n/a |
| 6i6y | trend | 0.5 | ridge | 0% | 0% | 15% | 0.14 | 0.04 | n/a |
| 6i6y | trend | 0.5 | gp | 8% | 0% | 22% | 0.16 | 0.23 | 0% |
| 6i15y | trend | 0.5 | oracle | 98% | 100% | 98% | 1.00 | 1.00 | n/a |
| 6i15y | trend | 0.5 | dictionary | 52% | 0% | 57% | 0.97 | 0.86 | n/a |
| 6i15y | trend | 0.5 | ridge | 2% | 0% | 32% | 0.33 | 0.20 | n/a |
| 6i15y | trend | 0.5 | gp | 25% | 0% | 45% | 0.44 | 0.48 | 2% |
| 30i6y | trend | 0.5 | oracle | 82% | 100% | 82% | 1.00 | 1.00 | n/a |
| 30i6y | trend | 0.5 | dictionary | 28% | 0% | 40% | 0.84 | 0.61 | n/a |
| 30i6y | trend | 0.5 | ridge | 0% | 0% | 15% | 0.24 | 0.01 | n/a |
| 30i6y | trend | 0.5 | gp | 8% | 0% | 28% | 0.30 | 0.40 | 0% |
| 30i15y | trend | 0.5 | oracle | 100% | 100% | 100% | 1.00 | 1.00 | n/a |
| 30i15y | trend | 0.5 | dictionary | 88% | 0% | 90% | 1.00 | 0.95 | n/a |
| 30i15y | trend | 0.5 | ridge | 15% | 0% | 38% | 0.39 | 0.23 | n/a |
| 30i15y | trend | 0.5 | gp | 45% | 0% | 62% | 0.85 | 0.72 | 0% |
| 6i6y | trend | 0.75 | oracle | 98% | 100% | 98% | 1.00 | 1.00 | n/a |
| 6i6y | trend | 0.75 | dictionary | 38% | 0% | 50% | 0.89 | 0.71 | n/a |
| 6i6y | trend | 0.75 | ridge | 5% | 0% | 30% | 0.35 | 0.24 | n/a |
| 6i6y | trend | 0.75 | gp | 15% | 0% | 40% | 0.40 | 0.46 | 2% |
| 6i15y | trend | 0.75 | oracle | 100% | 100% | 100% | 1.00 | 1.00 | n/a |
| 6i15y | trend | 0.75 | dictionary | 98% | 0% | 98% | 1.00 | 0.97 | n/a |
| 6i15y | trend | 0.75 | ridge | 50% | 0% | 72% | 0.54 | 0.44 | n/a |
| 6i15y | trend | 0.75 | gp | 82% | 0% | 90% | 0.84 | 0.78 | 25% |
| 30i6y | trend | 0.75 | oracle | 98% | 100% | 98% | 1.00 | 1.00 | n/a |
| 30i6y | trend | 0.75 | dictionary | 72% | 0% | 75% | 1.00 | 0.89 | n/a |
| 30i6y | trend | 0.75 | ridge | 12% | 0% | 38% | 0.39 | 0.28 | n/a |
| 30i6y | trend | 0.75 | gp | 48% | 0% | 52% | 0.87 | 0.71 | 0% |
| 30i15y | trend | 0.75 | oracle | 100% | 100% | 100% | 1.00 | 1.00 | n/a |
| 30i15y | trend | 0.75 | dictionary | 100% | 0% | 100% | 1.00 | 1.00 | n/a |
| 30i15y | trend | 0.75 | ridge | 70% | 0% | 95% | 0.56 | 0.47 | n/a |
| 30i15y | trend | 0.75 | gp | 100% | 0% | 100% | 0.96 | 0.94 | 10% |
| 6i6y | trend | 1 | oracle | 100% | 100% | 100% | 1.00 | 1.00 | n/a |
| 6i6y | trend | 1 | dictionary | 85% | 0% | 88% | 0.98 | 0.83 | n/a |
| 6i6y | trend | 1 | ridge | 28% | 0% | 62% | 0.48 | 0.36 | n/a |
| 6i6y | trend | 1 | gp | 42% | 0% | 68% | 0.69 | 0.59 | 12% |
| 6i15y | trend | 1 | oracle | 100% | 100% | 100% | 1.00 | 1.00 | n/a |
| 6i15y | trend | 1 | dictionary | 100% | 0% | 100% | 1.00 | 0.98 | n/a |
| 6i15y | trend | 1 | ridge | 85% | 0% | 100% | 0.63 | 0.57 | n/a |
| 6i15y | trend | 1 | gp | 100% | 0% | 100% | 0.95 | 0.92 | 78% |
| 30i6y | trend | 1 | oracle | 100% | 100% | 100% | 1.00 | 1.00 | n/a |
| 30i6y | trend | 1 | dictionary | 100% | 0% | 100% | 1.00 | 0.98 | n/a |
| 30i6y | trend | 1 | ridge | 40% | 0% | 78% | 0.49 | 0.43 | n/a |
| 30i6y | trend | 1 | gp | 88% | 0% | 95% | 0.94 | 0.87 | 2% |
| 30i15y | trend | 1 | oracle | 100% | 100% | 100% | 1.00 | 1.00 | n/a |
| 30i15y | trend | 1 | dictionary | 100% | 0% | 100% | 1.00 | 1.00 | n/a |
| 30i15y | trend | 1 | ridge | 95% | 0% | 100% | 0.65 | 0.61 | n/a |
| 30i15y | trend | 1 | gp | 100% | 0% | 100% | 0.97 | 0.96 | 88% |
| 6i6y | trend | 1.5 | oracle | 100% | 100% | 100% | 1.00 | 1.00 | n/a |
| 6i6y | trend | 1.5 | dictionary | 100% | 0% | 100% | 1.00 | 0.99 | n/a |
| 6i6y | trend | 1.5 | ridge | 85% | 0% | 98% | 0.70 | 0.65 | n/a |
| 6i6y | trend | 1.5 | gp | 100% | 0% | 100% | 0.91 | 0.87 | 80% |
| 6i15y | trend | 1.5 | oracle | 100% | 100% | 100% | 1.00 | 1.00 | n/a |
| 6i15y | trend | 1.5 | dictionary | 100% | 0% | 100% | 1.00 | 0.99 | n/a |
| 6i15y | trend | 1.5 | ridge | 100% | 0% | 100% | 0.74 | 0.74 | n/a |
| 6i15y | trend | 1.5 | gp | 100% | 0% | 100% | 0.97 | 0.95 | 100% |
| 30i6y | trend | 1.5 | oracle | 100% | 100% | 100% | 1.00 | 1.00 | n/a |
| 30i6y | trend | 1.5 | dictionary | 100% | 0% | 100% | 1.00 | 1.00 | n/a |
| 30i6y | trend | 1.5 | ridge | 98% | 0% | 100% | 0.71 | 0.68 | n/a |
| 30i6y | trend | 1.5 | gp | 100% | 0% | 100% | 0.97 | 0.96 | 65% |
| 30i15y | trend | 1.5 | oracle | 100% | 100% | 100% | 1.00 | 1.00 | n/a |
| 30i15y | trend | 1.5 | dictionary | 100% | 0% | 100% | 1.00 | 1.00 | n/a |
| 30i15y | trend | 1.5 | ridge | 100% | 0% | 100% | 0.78 | 0.76 | n/a |
| 30i15y | trend | 1.5 | gp | 100% | 0% | 100% | 0.99 | 0.98 | 100% |
| 6i6y | revert | 0.25 | oracle | 28% | 100% | 28% | 1.00 | 1.00 | n/a |
| 6i6y | revert | 0.25 | dictionary | 0% | 20% | 5% | 0.37 | 0.12 | n/a |
| 6i6y | revert | 0.25 | ridge | 0% | 0% | 0% | 0.26 | -0.01 | n/a |
| 6i6y | revert | 0.25 | gp | 0% | 0% | 2% | 0.00 | 0.18 | 0% |
| 6i15y | revert | 0.25 | oracle | 52% | 100% | 52% | 1.00 | 1.00 | n/a |
| 6i15y | revert | 0.25 | dictionary | 5% | 20% | 12% | 0.37 | 0.23 | n/a |
| 6i15y | revert | 0.25 | ridge | 5% | 0% | 15% | 0.34 | 0.09 | n/a |
| 6i15y | revert | 0.25 | gp | 8% | 0% | 15% | 0.12 | 0.23 | 0% |
| 30i6y | revert | 0.25 | oracle | 38% | 100% | 38% | 1.00 | 1.00 | n/a |
| 30i6y | revert | 0.25 | dictionary | 0% | 0% | 10% | 0.13 | 0.20 | n/a |
| 30i6y | revert | 0.25 | ridge | 2% | 0% | 12% | 0.17 | -0.41 | n/a |
| 30i6y | revert | 0.25 | gp | 2% | 0% | 5% | 0.05 | 0.24 | 0% |
| 30i15y | revert | 0.25 | oracle | 62% | 100% | 62% | 1.00 | 1.00 | n/a |
| 30i15y | revert | 0.25 | dictionary | 2% | 0% | 8% | 0.35 | 0.35 | n/a |
| 30i15y | revert | 0.25 | ridge | 2% | 0% | 8% | 0.32 | -0.23 | n/a |
| 30i15y | revert | 0.25 | gp | 2% | 0% | 5% | 0.17 | 0.35 | 0% |
| 6i6y | revert | 0.5 | oracle | 70% | 100% | 70% | 1.00 | 1.00 | n/a |
| 6i6y | revert | 0.5 | dictionary | 8% | 20% | 15% | 0.44 | 0.36 | n/a |
| 6i6y | revert | 0.5 | ridge | 0% | 0% | 8% | 0.39 | 0.30 | n/a |
| 6i6y | revert | 0.5 | gp | 2% | 0% | 5% | 0.27 | 0.29 | 0% |
| 6i15y | revert | 0.5 | oracle | 92% | 100% | 92% | 1.00 | 1.00 | n/a |
| 6i15y | revert | 0.5 | dictionary | 48% | 20% | 55% | 0.76 | 0.69 | n/a |
| 6i15y | revert | 0.5 | ridge | 25% | 0% | 30% | 0.61 | 0.51 | n/a |
| 6i15y | revert | 0.5 | gp | 25% | 0% | 35% | 0.55 | 0.50 | 0% |
| 30i6y | revert | 0.5 | oracle | 80% | 100% | 80% | 1.00 | 1.00 | n/a |
| 30i6y | revert | 0.5 | dictionary | 20% | 0% | 28% | 0.45 | 0.42 | n/a |
| 30i6y | revert | 0.5 | ridge | 2% | 0% | 12% | 0.36 | 0.23 | n/a |
| 30i6y | revert | 0.5 | gp | 2% | 0% | 10% | 0.26 | 0.35 | 0% |
| 30i15y | revert | 0.5 | oracle | 100% | 100% | 100% | 1.00 | 1.00 | n/a |
| 30i15y | revert | 0.5 | dictionary | 62% | 0% | 70% | 1.00 | 0.87 | n/a |
| 30i15y | revert | 0.5 | ridge | 38% | 0% | 42% | 0.56 | 0.44 | n/a |
| 30i15y | revert | 0.5 | gp | 38% | 0% | 40% | 0.68 | 0.68 | 0% |
| 6i6y | revert | 0.75 | oracle | 98% | 100% | 98% | 1.00 | 1.00 | n/a |
| 6i6y | revert | 0.75 | dictionary | 35% | 20% | 50% | 0.62 | 0.62 | n/a |
| 6i6y | revert | 0.75 | ridge | 15% | 0% | 30% | 0.49 | 0.39 | n/a |
| 6i6y | revert | 0.75 | gp | 12% | 0% | 32% | 0.41 | 0.40 | 0% |
| 6i15y | revert | 0.75 | oracle | 100% | 100% | 100% | 1.00 | 1.00 | n/a |
| 6i15y | revert | 0.75 | dictionary | 85% | 20% | 92% | 1.00 | 0.85 | n/a |
| 6i15y | revert | 0.75 | ridge | 82% | 0% | 90% | 0.65 | 0.58 | n/a |
| 6i15y | revert | 0.75 | gp | 65% | 0% | 78% | 0.62 | 0.61 | 12% |
| 30i6y | revert | 0.75 | oracle | 100% | 100% | 100% | 1.00 | 1.00 | n/a |
| 30i6y | revert | 0.75 | dictionary | 68% | 0% | 78% | 1.00 | 0.77 | n/a |
| 30i6y | revert | 0.75 | ridge | 35% | 0% | 57% | 0.51 | 0.40 | n/a |
| 30i6y | revert | 0.75 | gp | 35% | 0% | 52% | 0.57 | 0.54 | 0% |
| 30i15y | revert | 0.75 | oracle | 100% | 100% | 100% | 1.00 | 1.00 | n/a |
| 30i15y | revert | 0.75 | dictionary | 100% | 0% | 100% | 1.00 | 1.00 | n/a |
| 30i15y | revert | 0.75 | ridge | 92% | 0% | 95% | 0.65 | 0.58 | n/a |
| 30i15y | revert | 0.75 | gp | 95% | 0% | 98% | 0.70 | 0.73 | 2% |
| 6i6y | revert | 1 | oracle | 100% | 100% | 100% | 1.00 | 1.00 | n/a |
| 6i6y | revert | 1 | dictionary | 75% | 20% | 80% | 0.79 | 0.75 | n/a |
| 6i6y | revert | 1 | ridge | 30% | 0% | 40% | 0.61 | 0.50 | n/a |
| 6i6y | revert | 1 | gp | 35% | 0% | 48% | 0.54 | 0.52 | 0% |
| 6i15y | revert | 1 | oracle | 100% | 100% | 100% | 1.00 | 1.00 | n/a |
| 6i15y | revert | 1 | dictionary | 100% | 20% | 100% | 1.00 | 0.99 | n/a |
| 6i15y | revert | 1 | ridge | 98% | 0% | 98% | 0.70 | 0.63 | n/a |
| 6i15y | revert | 1 | gp | 95% | 0% | 100% | 0.72 | 0.71 | 45% |
| 30i6y | revert | 1 | oracle | 100% | 100% | 100% | 1.00 | 1.00 | n/a |
| 30i6y | revert | 1 | dictionary | 90% | 0% | 95% | 1.00 | 0.92 | n/a |
| 30i6y | revert | 1 | ridge | 62% | 0% | 72% | 0.60 | 0.52 | n/a |
| 30i6y | revert | 1 | gp | 70% | 0% | 82% | 0.70 | 0.62 | 0% |
| 30i15y | revert | 1 | oracle | 100% | 100% | 100% | 1.00 | 1.00 | n/a |
| 30i15y | revert | 1 | dictionary | 100% | 0% | 100% | 1.00 | 1.00 | n/a |
| 30i15y | revert | 1 | ridge | 100% | 0% | 100% | 0.70 | 0.66 | n/a |
| 30i15y | revert | 1 | gp | 98% | 0% | 100% | 0.74 | 0.75 | 15% |
| 6i6y | revert | 1.5 | oracle | 100% | 100% | 100% | 1.00 | 1.00 | n/a |
| 6i6y | revert | 1.5 | dictionary | 92% | 20% | 95% | 1.00 | 0.92 | n/a |
| 6i6y | revert | 1.5 | ridge | 82% | 0% | 90% | 0.69 | 0.63 | n/a |
| 6i6y | revert | 1.5 | gp | 82% | 0% | 90% | 0.65 | 0.64 | 38% |
| 6i15y | revert | 1.5 | oracle | 100% | 100% | 100% | 1.00 | 1.00 | n/a |
| 6i15y | revert | 1.5 | dictionary | 100% | 20% | 100% | 1.00 | 1.00 | n/a |
| 6i15y | revert | 1.5 | ridge | 100% | 0% | 100% | 0.76 | 0.72 | n/a |
| 6i15y | revert | 1.5 | gp | 100% | 0% | 100% | 0.74 | 0.78 | 98% |
| 30i6y | revert | 1.5 | oracle | 100% | 100% | 100% | 1.00 | 1.00 | n/a |
| 30i6y | revert | 1.5 | dictionary | 100% | 0% | 100% | 1.00 | 1.00 | n/a |
| 30i6y | revert | 1.5 | ridge | 100% | 0% | 100% | 0.69 | 0.64 | n/a |
| 30i6y | revert | 1.5 | gp | 100% | 0% | 100% | 0.74 | 0.79 | 25% |
| 30i15y | revert | 1.5 | oracle | 100% | 100% | 100% | 1.00 | 1.00 | n/a |
| 30i15y | revert | 1.5 | dictionary | 100% | 0% | 100% | 1.00 | 1.00 | n/a |
| 30i15y | revert | 1.5 | ridge | 100% | 0% | 100% | 0.76 | 0.74 | n/a |
| 30i15y | revert | 1.5 | gp | 100% | 0% | 100% | 0.77 | 0.82 | 98% |

## The seeded run

The GP with the planted rule in its first population. *Kept*: match at least 0.9. Where the unseeded GP did not find it: kept (the search failed to reach it) or dropped; dropped for a rule of higher training fitness (selection).

| size | rule | level | worlds | kept | unseeded GP missed | kept where missed | dropped where missed | dropped for higher fitness |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 6i6y | trend | 0.5 | 40 | 5% | 37 | 1 | 36 | 38 |
| 30i15y | trend | 0.5 | 40 | 55% | 22 | 11 | 11 | 18 |
| 6i6y | trend | 1 | 40 | 30% | 23 | 6 | 17 | 28 |
| 30i15y | trend | 1 | 40 | 98% | 0 | 0 | 0 | 1 |
| 6i6y | revert | 0.5 | 40 | 2% | 39 | 1 | 38 | 39 |
| 30i15y | revert | 0.5 | 40 | 15% | 25 | 2 | 23 | 34 |
| 6i6y | revert | 1 | 40 | 12% | 26 | 2 | 24 | 35 |
| 30i15y | revert | 1 | 40 | 90% | 1 | 1 | 0 | 4 |

## Controls (null worlds)

Gate: the two halves, each against the other's bar; at most 13 of 100 may pass. Out of sample: the null-world rules' mean fresh Sharpe before costs on log returns (over the 8 samples) fails if more than 3.5 standard errors above zero; more than 3.5 below is flagged as unexpected. The fresh Sharpe after costs is printed beside. Chance: the share of null-world rules with a match of at least 0.5 (all; through the gate).

| learner | size | null bar | halves pass | gate | fresh mean before costs, log (se) | out of sample | fresh mean after costs (se) | chance trend (all / gate) | chance revert (all / gate) |
|---|---|---:|---:|---|---|---|---|---|---|
| oracle:trend | 6i6y | 0.33 | 5/100 | holds | -0.010 (0.043) | holds | -0.025 (0.043) | 100% / 100% | 0% / 0% |
| oracle:revert | 6i6y | 0.30 | 4/100 | holds | -0.011 (0.034) | holds | -0.089 (0.034) | 0% / 0% | 100% / 100% |
| dictionary | 6i6y | 0.76 | 8/100 | holds | -0.013 (0.011) | holds | -0.038 (0.011) | 4% / 0% | 10% / 20% |
| ridge | 6i6y | 0.85 | 9/100 | holds | -0.021 (0.017) | holds | -0.066 (0.016) | 0% / 0% | 5% / 0% |
| gp | 6i6y | 1.00 | 6/100 | holds | -0.013 (0.012) | holds | -0.011 (0.012) | 0% / 0% | 3% / 0% |
| oracle:trend | 6i15y | 0.20 | 6/100 | holds | -0.010 (0.043) | holds | -0.025 (0.043) | 100% / 100% | 0% / 0% |
| oracle:revert | 6i15y | 0.18 | 5/100 | holds | -0.011 (0.034) | holds | -0.089 (0.034) | 0% / 0% | 100% / 100% |
| dictionary | 6i15y | 0.47 | 6/100 | holds | -0.016 (0.012) | holds | -0.040 (0.012) | 3% / 0% | 12% / 20% |
| ridge | 6i15y | 0.50 | 3/100 | holds | -0.031 (0.022) | holds | -0.069 (0.022) | 0% / 0% | 8% / 0% |
| gp | 6i15y | 0.61 | 7/100 | holds | -0.018 (0.014) | holds | -0.015 (0.014) | 1% / 0% | 1% / 0% |
| oracle:trend | 30i6y | 0.31 | 5/100 | holds | -0.010 (0.043) | holds | -0.025 (0.043) | 100% / 100% | 0% / 0% |
| oracle:revert | 30i6y | 0.22 | 8/100 | holds | -0.011 (0.034) | holds | -0.089 (0.034) | 0% / 0% | 100% / 100% |
| dictionary | 30i6y | 0.57 | 5/100 | holds | -0.016 (0.012) | holds | -0.037 (0.011) | 1% / 0% | 7% / 0% |
| ridge | 30i6y | 0.72 | 6/100 | holds | -0.012 (0.012) | holds | -0.117 (0.012) | 0% / 0% | 0% / 0% |
| gp | 30i6y | 0.72 | 5/100 | holds | -0.012 (0.013) | holds | -0.013 (0.013) | 1% / 0% | 3% / 0% |
| oracle:trend | 30i15y | 0.15 | 12/100 | holds | -0.010 (0.043) | holds | -0.025 (0.043) | 100% / 100% | 0% / 0% |
| oracle:revert | 30i15y | 0.12 | 6/100 | holds | -0.011 (0.034) | holds | -0.089 (0.034) | 0% / 0% | 100% / 100% |
| dictionary | 30i15y | 0.36 | 5/100 | holds | -0.021 (0.015) | holds | -0.038 (0.015) | 5% / 0% | 2% / 0% |
| ridge | 30i15y | 0.43 | 5/100 | holds | -0.021 (0.014) | holds | -0.123 (0.014) | 0% / 0% | 0% / 0% |
| gp | 30i15y | 0.46 | 5/100 | holds | -0.021 (0.015) | holds | -0.016 (0.015) | 1% / 0% | 1% / 0% |

**Oracle's ceiling:** no learner's found rate exceeds the oracle's by more than 15% in any cell.

## Detection thresholds

The lowest planted Sharpe from which the found rate is at least 50% at every level upwards (rules pooled; each rule alone).

| size | learner | pooled | trend | revert |
|---|---|---:|---:|---:|
| 6i6y | oracle | 0.5 | 0.5 | 0.5 |
| 6i6y | dictionary | 1 | 1 | 1 |
| 6i6y | ridge | 1.5 | 1.5 | 1.5 |
| 6i6y | gp | 1.5 | 1.5 | 1.5 |
| 6i15y | oracle | 0.25 | 0.25 | 0.25 |
| 6i15y | dictionary | 0.5 | 0.5 | 0.75 |
| 6i15y | ridge | 0.75 | 0.75 | 0.75 |
| 6i15y | gp | 0.75 | 0.75 | 0.75 |
| 30i6y | oracle | 0.5 | 0.5 | 0.5 |
| 30i6y | dictionary | 0.75 | 0.75 | 0.75 |
| 30i6y | ridge | 1 | 1.5 | 1 |
| 30i6y | gp | 1 | 1 | 1 |
| 30i15y | oracle | 0.25 | 0.25 | 0.25 |
| 30i15y | dictionary | 0.5 | 0.5 | 0.5 |
| 30i15y | ridge | 0.75 | 0.75 | 0.75 |
| 30i15y | gp | 0.75 | 0.75 | 0.75 |

## Verdicts at planted Sharpe 0.5 (the two rules pooled)

| size | oracle | best single rule | ridge | GP | verdict |
|---|---:|---:|---:|---:|---|
| 6i6y | 75% | 9% | 0% | 5% | underpowered for any learner |
| 6i15y | 95% | 50% | 14% | 25% | the GP is the bottleneck |
| 30i6y | 81% | 24% | 1% | 5% | underpowered for a learner that must search |
| 30i15y | 100% | 75% | 26% | 41% | the GP is the bottleneck |

**Verdict (6i6y, planted Sharpe 0.5, 80 worlds):** underpowered for any learner.
