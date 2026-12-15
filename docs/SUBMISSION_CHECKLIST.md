# SUBMISSION_CHECKLIST.md

Deliverables are taken from `docs/reference/PROBLEM_1_BRIEF.md`. A status is "in repo" only if the file exists today. Numbers are not repeated here: see `docs/RESULTS_TABLE.md`, which names the source of each one.

## 1. Problem-statement deliverables

| # | Deliverable (brief) | Where | Status |
|---|---|---|---|
| 1 | Code repository with a README: setup, demo, and how to reproduce every number | `README.md` (Quickstart, Live demo, "Reproduce every reported number", Minimum Viable map); `docs/DATA.md`; `docs/DEVIATIONS_FROM_ABSTRACT.md`; `docs/DEMO_RUNBOOK.md` | In repo (A6). **Needs human review.** |
| 2 | Technical report, at most 6 pages | Not in the repo | [HUMAN: fill] |
| 3 | Results summary table: metric, value, test set, baseline; "not attempted" marked | `docs/RESULTS_TABLE.md`, top table | In repo (A6). All success metrics are filled from `results/reports/`, `docs/DEMO.md` or the team lead's D4 report and live-configuration check. The PTP metric (stretch) and the region or language gap are marked "not attempted". **Needs human review.** |
| 4 | Demo video, at most 3 minutes | Not in the repo | Human task H3 |
| 5 | Presentation + live demo, 20 minutes (+ 5 minutes Q&A) | Not in the repo | [HUMAN: fill] |

### Supporting evidence (in repo)

| Item | Where | Status |
|---|---|---|
| Held-out evaluation, TEST scored once | `results/reports/eval_test.txt`, `results/reports/eval_val.txt` | In repo |
| Content-invariance test | `results/reports/content_invariance.md`, `docs/CONTENT_INVARIANCE.md` | In repo (A5-lite) |
| Fairness breakdown | `results/reports/fairness_test.md`, `docs/FAIRNESS.md` | In repo (A3) |
| Call-level check, live thresholds | `results/reports/test_heldout.json`, `results/reports/joined_calibration_proposal.txt` | In repo |
| State mapping, design choices, assumptions | `docs/DEVIATIONS_FROM_ABSTRACT.md`, `docs/ASSUMPTIONS.md` | In repo (A6) |

`results/reports/` is tracked. `outputs/` stays git-ignored (`.gitignore`). `outputs/test_used.json` is a local lock file and is not in a clone.

## 2. Human-only tasks (an agent must not do these)

| # | Task | Where | Status |
|---|---|---|---|
| H1 | Reviewer initials and dates | `configs/safety.yaml` `threshold_provenance.reviewed_by` (currently `null`); the decision rows and freeze initials in `docs/DATA.md`; the sign-offs below | [HUMAN: fill] |
| H2 | Fill the demo evidence file | `demo/evidence.json` (template: `demo/evidence.example.json`); shown on demo page 8 | [HUMAN: fill] |
| H3 | Record the 3-minute demo video | Follow `docs/DEMO_RUNBOOK.md` | [HUMAN: fill] |
| H4 | Final git audit. Nothing tracked may hold audio, data, checkpoints, tokens or personal data. The only un-ignored data files may be `models/release/best.pt` and `data/processed/population_stats_train.json`; `results/reports/` is tracked | `.gitignore` | [HUMAN: fill] |
| H5 | Clean-clone test: fresh clone, install from `README.md`, run the tests, start the demo with no flags | `README.md` Quickstart | [HUMAN: fill] |
| H6 | Fill the remaining `[HUMAN: fill]` markers: pinned versions, team and licence in `README.md`, plus those in `docs/DATA.md` | Those files | [HUMAN: fill] |
| H7 | Send the open questions to the organisers ("Doubt" questions) | No list in the repo | [HUMAN: fill] |

### Sign-offs (H1)

| Item | Reviewed by (initials) | Date |
|---|---|---|
| Safety layer reviewed line-by-line | | |
| Splits frozen | | |
| Results table matches the files in `results/reports/` | | |
