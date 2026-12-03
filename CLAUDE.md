# Project rules for coding sessions

Research code for a journal paper: can an LLM author and maintain the typed primitive set of a strongly typed GP (STGP) that evolves per-asset entry/exit trading rules? *Operators* means GP function-set functions, never genetic operators. The PI is Michael Kampouridis.

## Sources of truth

- `docs/research_plan.md` is authoritative (exported from the live plan document). If anything conflicts with it, ask the PI.
- `docs/decisions.md` records every assumption and choice: number, status (**Decided** = agreed with the PI, **Provisional** = engineer's default, **Open**), the reason, and any departure from the plan. Add an entry for every new choice.
- Work packages: WP1 (library and harness) is done; WP2 is in progress under `docs/protocol.md` (decisions D-034 onwards). Read the latest `reports/<wp>/` summary and the open entries in `docs/decisions.md` before starting work.
- Data cap (D-080, WP4): modelling may open the FIT and VALIDATE stages of every period (P01–P18, PC, the pilots, DEV); every TEST stage stays sealed, and no read reaches `[leakage] max_horizon` (2026-07-01, PC's test start). The pilot test years are spent; WP4's test years are read once, after a committed freeze and a recorded PI go-ahead.

## Hard rules

- **CERES jobs (3 December 2026).** Claude submits and monitors CERES jobs for this project, within the limits and model rules at the top of ~/code/GP_STATUS.md. This replaces "Michael submits all jobs" (and "ask the PI before connecting to CERES") wherever this file or the docs say otherwise.
1. **Never look at, load or tune on test-period data.** Modelling code (operators, GP, backtest, strategies, LLM prompts and evidence) gets data only through `Sandbox` in the FIT or VALIDATE stage; the TEST stage is sealed. Data reports give counts only, never prices, returns or performance. Test data are unsealed only by an explicit PI decision, recorded in `docs/decisions.md`.
2. **No secrets in code, config or commits.** Read API keys and credentials from the environment only.
3. **Never commit data, results or caches.** `.gitignore`, the pre-commit hook and CI (`scripts/check_hygiene.py`) enforce this.
4. **Storage:** store per-run summaries and best individuals only, never whole populations per generation. Caches are disposable, size-capped and git-ignored.
5. **Frozen strategies** (`src/lpstgp/strategies/generated/`) are LLM output kept verbatim: never edit, format or lint them.
6. **Locked operator contracts are immutable** (`src/lpstgp/operators/registry.lock.toml`). A change means a new version file, then `scripts/update_lock.py` and `scripts/generate_operator_docs.py`.
7. **Decide scientific questions independently** (the PI's delegation, D-042): record the reasoning in `docs/decisions.md`. **Ask the PI before non-scientific, outward-facing or costly actions:** connecting to CERES or other infrastructure, any paid Anthropic API use (budget: $60 per month in total), GitHub settings, deleting data or results.
8. Paths come from `config/paths.toml` (relative to this folder); never hard-code them. Working paths stay out of cloud-synced folders; Box is only a backup mirror written by `scripts/backup.py`.

## Working practice

- Every commit: `uv run ruff check . && uv run ruff format --check . && uv run pytest -m "not realdata" -n auto`. Also run `uv run pytest` (real-data gates) after data-layer or operator changes. CI must stay green.
- Commit at each milestone and push; run `scripts/backup.py` at milestones.
- Leakage tests come with every new feature module: prefix invariance, poisoned-future canaries, sealed-stage checks.
- Randomness is seeded and reproducible across processes. Seeds depend only on (instruments, period, run index), never on the arm, so that arms are paired.
- Numba: no `fastmath`, no `parallel`. One BLAS/numba thread per worker process.
- Write in British English. Summarise each milestone in plain language.
- Two Macs, one active at a time (D-055): start a session with `uv run python scripts/handover.py pull` and end it with `... push` (after committing and pushing). If `status` shows the other Mac holds the project, pull before doing anything that writes data or results.

## Commands

```sh
uv sync --all-extras                          # environment (uv-managed Python 3.12, uv.lock)
uv run pytest -m "not realdata" -n auto       # what CI runs
uv run pytest -n auto                         # everything, incl. real-data gates
uv run python scripts/backup.py --dry-run     # check the Box mirror before writing it
uv run python scripts/handover.py status        # which Mac holds the project (pull / push: D-055)
```
