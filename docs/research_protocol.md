# Research protocol (GT10, 11 Oct 2026)

**What this is.** The rules every new return stream, signal or engine change
follows before it can touch a book. Their purpose is that a result can be
trusted, and that the golden target's PBO ≤ 30% leg survives continuous
research (GT12).

**Where it comes from:**
- the rounds run so far (O2–O9, GT13);
- plan section 5v (options);
- LN-T26 (one environment per trial set);
- `docs/golden_target_review.md` section 7;
- Bailey & López de Prado (the deflated Sharpe, PBO);
- Harvey, Liu & Zhu (t > 3);
- Arnott, Harvey & Markowitz (a backtesting protocol).

The stage gates for a book (plan sections 1–6) still apply; this protocol
governs research.

## 1. Families and budgets

Every trial belongs to one family. Each family has its own registry, so its
trials never enter another family's PBO or deflated-Sharpe matrix.

| Family | Registry | Budget and status |
|---|---|---|
| Core (the live engine and its variants) | `data/nse_engine/runs` | **Closed until January**: GT2B used the last configuration on 31 Oct 2026; V3's forward gate is not a new configuration. January, after RA1 and V3 (your decision 2, 5 Nov 2026): J1 refill exits and J3 MV1, **one configuration each** (J2 GT11 withdrawn 5 Nov: 0.71% of buys); J4, the half-step, runs in the overlay family. GT9 and GT7 withdrawn; the quality veto waits. The cap is the family's PBO ≤ 30%, at 29.2% (at the bar), N = 61. |
| Options (U32) | `data/nse_engine/runs_options` | **At most 3 configurations per source**, one round each (O5, O6, …). N = 22 after GAM1B (24 Nov 2026: FAIL); PBO 14.1% was measured at 17 configurations and has not been recomputed. Rounds needing bid/ask, calendars or weeklies wait for the OX bridge. |
| Equity sleeves | `data/nse_engine/runs_<sleeve>` (O9: `runs_sepa`; TA2: `runs_supertrend`) | At most 3 configurations per sleeve. A new sleeve gets its own registry. |
| Commodity (GT5, MCX futures) | `data/nse_engine/runs_mcx` | At most 3 configurations. N = 2 after GT5 (12 Oct, plan 5y: both FAIL, closed); the third stays unused unless a new source justifies it. |
| Value (GT4) | `data/nse_engine/runs_value` | At most 3 configurations. N = 2 after GT4 (12 Oct, plan 5z: both FAIL, closed); the third is kept for a beta-hedged variant once capital covers a NIFTY lot. |
| US core (US5, the India rules on US stocks) | `data/nse_engine/runs_us` | At most 3 configurations. N = 3 after round 1 (17 Oct, plan 5ad: all FAIL against SPY, closed). The next US idea starts its own family. |
| Bonds (BD1, gilts) | `data/nse_engine/runs_bonds` | At most 3 configurations. N = 3 after BD1 (17 Oct, plan 5ag: all FAIL, closed). The cost of trading debt ETFs was modelled, not measured; a low-churn round would need your call. |
| Leverage (L7, real stock futures) | `data/nse_engine/runs_leverage` | At most 3 configurations. N = 3 after L7-C (17 Oct, plans 5ae and 5af: all FAIL against L6's synthetic, closed). Its 2026 holdout is used (own lock, `runs_leverage/holdout.lock`). |
| Intraday (INT1, your amendment 31 Oct 2026) | `data/nse_engine/runs_intraday` | At most 3 configurations per source. N = 4 after PEAD1 (27 Nov 2026, plan 5ch: FAIL; registered on its own source, Chan via ALG1, outside INT1C's slots; GAM2 made it 3, 25 Nov, plan 5ce: FAIL); no registry yet. INT1C has 2 of its 3 idea slots left. |
| Regime (RGM1, your decisions 28 Nov 2026) | none; arithmetic on the recorded walk-forward, on the Mac | **At most 3 configurations**: S1 the two-speed switch, S2 the put-call ratio, D the same-open liquid sweep (pre-registered only after SCT1). Pass: excess Sharpe and alpha against NIFTY 50 TRI up with `bootstrap_p` ≤ 0.025, and excess return on the base's neutral days and on its risk-off days each up (the same days, candidate against base). N = 0 (S1 and S2 pre-registered 28 Nov 2026; trials from January). |
| Event studies (e.g. GT13) | none; the verdict goes in the plan | The study's hypotheses count as its N (GT13: N = 2). A study that becomes a sleeve then starts a family. |

The counts in this table are checked (tracker PL0, PL-03): `config/research_families.json`
holds each family's N, read from the registries by
`python -m nse_engine.validation.families --write`, and a test fails when a row here states
another N.

**Budget rules:**
- A family's PBO must stay ≤ 30%; aim for 10–20%.
- A source strong enough to test should get 1–2 configurations, not 3. Every
  extra configuration raises the bar for all of them.
- A failed configuration is never re-tuned. A variant is a new
  configuration within the budget, pre-registered like the first.

## 2. Before any number is read: pre-registration

Write a timestamped section in `docs/nse_engine_validation_plan.md`
containing:

0. **Phase 0, the feasibility check, before anything else is written or
   downloaded** (tracker PL0, PL-05; from 15 Nov 2026). Studies had begun
   before their data was known to exist (NS1-4, NS1-8, NS1-10, BLK1) or
   repeated an earlier test (H7 of BT7). So first:
   - prior art: `python -m tools.prereg prior-art <words>` lists every
     earlier tracker entry and journal verdict holding those words;
   - the data: reachable by script and allowed by the source's terms; its
     coverage of 2008–25 and its gaps; point-in-time or restated; delisted
     names kept or not;
   - a cost model for the instrument: exists, or to be built with the study;
   - for a new stock signal of the core book (a value per stock at each month-end), the spanning screen
     (tracker HSR2, your decision 23 Nov 2026; after Chernov, Kelly, Malamud and Schwab 2026, section 5.4):
     does it widen the frontier that beta, size, value and the engine's forecast already span?
     `python -m runners.run_spanning --candidate <file> --name <signal>` reads 2012-25 month-ends, never
     2026. GO needs p <= 0.10 over 99 shuffles of the candidate within each month, and a rise in each of
     3 random-feature seeds; otherwise STOP, recorded like any Phase 0 STOP. The screen is gross and
     long-short: it asks whether the signal carries information the base does not, not whether the book
     can trade it. It reads the research window, so a study that passes is pre-registered and tested as
     usual, with the screen's result in its Phase 0. Its power is low for moderate signals: a STOP is
     not proof of no edge, and your override, with its reason, goes in the Phase 0 block. Not for
     sleeves, overlays or other instruments, which the diversifier gate (5.1) judges. `prereg check`
     will require the line for sections pre-registered after the process-freeze review (19 Dec 2026);
     until then the template carries it;
   - a verdict, **GO** or **STOP** with the reason. A STOP is a result: it
     goes to the tracker and the journal with phase "0 feasibility".

   `python -m tools.prereg check` (and a test) refuses a section
   pre-registered from 15 Nov 2026 whose Phase 0 block is missing or
   unfilled, and any section stamped later than now.

   The time is never typed (PL-08; three were in the future).
   `python -m tools.prereg new --id <ID> --title "<title>" --family <family>
   --words <words>` prints this document's template with the family's trial
   count and the prior art filled in. Fill it in a file, then add
   `--body <file> --write`: the tool gives the section its number, stamps the
   clock's time in the heading and adds it to the plan. That time is the
   moment the complete section entered the plan.
1. **The hypothesis.** Why the return should exist: a risk premium, a
   behavioural bias, or a structural flow. A pattern alone is not a
   hypothesis.
2. **The source** and, for a book or paper, an intake note: its claims and
   the evidence for them, what can and cannot be made mechanical, and the
   data it needs.
3. **The exact rules and every parameter.** Use the source's own values.
   Any translation (an expiry horizon, a strike step, a missing threshold)
   is fixed here and marked (A).
4. **Data and window.** The 2013–25 test window; the 2007–25 window,
   reported only; 2026 is the sealed holdout, opened once per family.
   Anything headed for live money is also tested on 2008–25 (section 6,
   your rule). Where no 2008 data exists (filings before 2012), the
   pre-registration states the gap, and going live without 2008 is your
   call. Stock futures before 2013 are in the raw F&O archive, not the
   store: build those years for the test. Each January the window rolls forward (RF1, from Jan 2027): the past year joins the test window and the new year becomes the sealed holdout. Also
   the store and its data hash.
5. **Costs and sizing.** Every instrument at its own current cost model,
   at its dated rates: `nse_engine.costs` for stocks and ETFs, `fno_costs`
   for F&O, and MCX's and bonds' own models (built with the stream if
   missing; your rule, 17 Oct). `python -m nse_engine.validation.rates`
   lists every dated rate with its source, and the published rates the
   models do not apply yet (PL-15); a test holds the models to that table. Size against broker-feasible capital, never
   at the maximum loss alone (OX3).
6. **Pass rules** (section 5) and what a pass leads to.

Intraday and same-day rules are in scope only as their own family, on minute
data, at these same gates, and only where they add to CAGR and Sharpe (your
amendment, 31 Oct 2026; was out of scope). `order_service.intraday_refusal`
stays on until a stream passes. Otherwise Centurion is swing and positional.

## 3. Running

- **One environment:** Kaggle, for every recorded trial in a family that
  runs the engine. The manifest's runtime stamp and LN-T26's warnings check
  this. A family whose trials are plain arithmetic on recorded series (no
  engine decisions: leverage 5ae–5af, bonds 5ag) may run on the Mac, stated
  as (A) in its pre-registration, with all of its trials in one place.
- **Debugging runs:** short windows, never recorded. If one leads to a
  change, the change is logged (section 4). Precedent: the 5x sizing
  clarification after a 2014-only run.
- **Scoping looks:** arithmetic on returns already recorded, labelled "one
  look, not a trial", with nothing recorded. Examples: the leverage and
  factor-ETF scoping in the golden-target review.
- **Counting:** every recorded configuration counts in its family's N and is
  never deleted. A re-run of the same configuration on new data replaces it
  in the matrix (newest run wins). It is not a new trial.

### How new data is used

- **Daily:** live and paper decisions read every new close. The GitHub paper
  workflow re-syncs NSE before each run, so the regime gate, trends and
  rankings respond to new data through the rules themselves.
- **Weekly:** the research stores (equity, F&O, MCX, fundamentals) are
  refreshed by `runners/refresh_data.py` (DR1). Forward-gate checks,
  scorecards and diagnostics run on current data.
- **Quarterly:** every book is re-scored on the refreshed data (GT12).
- **Never:** new data does not re-tune a configuration. 2026 stays the
  sealed holdout until it is opened, once per family.

## 4. Changes after pre-registration

- **Before any run:** clarifications are allowed, dated in the plan, with
  the reason. Examples: O9's "largest fall since the base began", and 5x's
  sizing.
- **After a run:** only bug fixes. Each is dated, with its effect on the
  result stated. Examples: GT13's NIFTYBEES stray opens, and LN-T20's
  settlement re-baseline.
- **Never after a run:** change a parameter or a pass rule.

## 5. Gates

| Gate | Test | Applies to |
|---|---|---|
| **1, alone** | Deflated Sharpe ≥ 0.95 at the family's N, on excess returns over the family's risk-free convention (books 6.5%; options sleeves 0). Its Sharpe variance is widened for autocorrelation by κ = Newey-West long-run variance ÷ variance, floored at 1 (AC1, 27 Oct 2026, your decision; plan 5an). | Every configuration |
| **New signal** | t ≥ 3 for a newly discovered signal. t ≥ 2 for the replication of a published effect (GT13). | Signals and event studies |
| **2, beside the live book** | Must raise excess Sharpe **and** alpha against NIFTY 50 TRI. CAGR and MaxDD are reported, not conditions (CAGR: your directive of 16 Nov 2026, Sharpe first, tracker GTR9; it was "must raise CAGR, excess Sharpe and alpha". MaxDD: GT13, 25 Oct 2026; it was "no more than 2 points worse"). | Overlays: book + 0.25 × strategy. Sleeves funded from the core: 0.75 × book + 0.25 × sleeve. |
| **Out of sample** | Walk-forward 2017–25 for anything with fitted parameters. | Passers |

**Also reported:**
- the combined book's deflated Sharpe at the total trial count across
  families;
- the 2007–25 window;
- the trades and exit reasons.

**Before trusting gate 2's CAGR and alpha, check that marks are clean.**
Mark noise that swings −30% then +30% has a positive arithmetic mean, so an
overlay of it inflates both with no real profit (OP1). Sharpe is the
reliable check.

A low-Sharpe uncorrelated sleeve can fail gate 1 at a large N even when it
would help the book. Judging overlays on gate 2 plus a significance test is
your decision, parked at OX6.

**A rule that takes capital in and out of the market** also reports `validation.timing.timing_skill`: the rotation p, the
capture and the corrected lower boundary (tracker MIT1). A rotation p above 0.05 means it is not picking days: it may
stay as risk control if the gates say so, but no exposure is added on it and no gain is credited to skill.

**A high-turnover rule** reports its break-even cost, on point-in-time names with next-day fills, before any gross figure is quoted: a rule that wins gross and loses at 15 bp a side has not won
(tracker OPS1). Bad prices are refused, never replaced with a small number: one such fill turned 1,115x into 4.5 billion x on the paper's own method.

**A price forecast** is scored against tomorrow = today and on returns, out of sample, never by R-squared, RMSE or MAPE on price levels: a model that learned only "up" scored 0.9996 on levels and -0.002 on returns on NIFTY (tracker RQ1).

**Before a signal takes a core slot,** `run_nse_engine signal-slopes` shows, cheaply, whether it adds to the forecast with beta, size and earnings yield held fixed (tracker FF1). It is a look: a weak slope saves the slot, a strong one earns nothing but the test.

**A numerical optimiser or a seeded model** reports its iterations and how far it moved from its start, and a seeded result its spread over 20 seeds. A solution equal to its start is a failure, however good the result: a published NCO that never left equal weight read as an optimum, and one HMM seed gave 1.6% where 20 gave -1.8% to 28.2% (tracker REG1).

### 5.1 The diversifier gate (your decision, 19 Oct 2026; settles OX6; amended 25 Oct 2026, GT13)

For a stream added beside the book to diversify it, this gate replaces
gate 2's "must raise CAGR" and gate 1's deflated Sharpe of 0.95.

**Amendment, 25 Oct 2026 (GT13, your decision).** MaxDD is no longer a
condition anywhere in this gate. It is measured and reported for every
stream. Your reason: sleeves were thrown out on a MaxDD breach. This
replaces the 19 Oct words "minimising MaxDD matters as much as maximising
Sharpe or CAGR". Calmar is a metric to improve and report, never a reason to
reject. The drawdown route below is retired; it stays written out because
DG2 judged gilts and MCX-B by it.
- **Base:** the honest base, on two books where they exist, over 2008–25
  (or the stream's own span when its data starts later):
  1. the deployed rules' backtest with the drawdown rule;
  2. their walk-forward.

  Both use the current cost model. It is never the 2013–25 in-sample
  book.
- **Weight,** fixed before any result:
  - **Sharpe levers: equal risk.**
    - Each month, the stream is sized so that its trailing 252-session
      volatility matches the book's. Funded sleeves are (1 − w) × book +
      w × stream. Overlays, whose margin is pledged from the book, are
      book + w × stream.
    - Caps: a sleeve at 50% of capital; an overlay at 3×.
    - The stream's tested weight (e.g. 25%) is reported beside it.
  - **Drawdown levers (retired 25 Oct, GT13): their own fixed sleeve
    weight** (your decision, 19 Oct 2026). The weight must be written in
    the stream's pre-registration before any result: gilts 25% (5ag), MCX-B
    25% (5y). Equal risk over-allocates a low-Sharpe stream and lowers the
    book's Sharpe.
- **Idle cash and collateral** earn the liquid rate (the 1D rate less a
  0.10% expense ratio), never nothing.
  - **Correction, 25 Oct 2026 (LN-T29d):** this credit is an upper bound. It
    is cost-free, same-day and at a 0.10% expense ratio. A realistic sweep
    (LIQUIDCASE at 0.27%, its trades at statutory charges plus 1–5 bp,
    BD1's hysteresis, cash freed a session before the buys) earns about 0.6
    point and 0.06 Sharpe less on the walk-forward book. Cost model 5
    (LN-T29) replaces this rule; until then, read honest-base figures as
    about that much high.
- **A stream passes on both books as a Sharpe lever:** combined excess
  Sharpe above the book's, with one-sided p ≤ 0.10 in a paired stationary
  bootstrap (63-session mean blocks, 2,000 resamples). (Until 25 Oct also
  "MaxDD no more than 1 point worse".) A stream whose 2013–25 was seen must
  also hold its gain in 2008–12.
- **Reported for every stream, never a reason to reject:** MaxDD; Calmar
  on the full window and as the median of rolling 3-year windows; CAGR;
  alpha; the deflated Sharpe at the family's N; the year-by-year split;
  and, where the stream trades, turnover, hit rate, win/loss ratio, profit
  factor, average P&L per trade and costs.
- **Retired 25 Oct (GT13), kept for DG2's record:**
  - **Drawdown lever:** at its own fixed weight, all three hold:
    1. MaxDD at least 3 points shallower;
    2. combined Sharpe no more than 0.02 below the book's;
    3. in the same paired bootstrap, MaxDD 3+ points shallower in at least
       80% of resamples. MaxDD is one path, so this checks it is not one
       lucky crash.
  - **Two or more drawdown levers** are tested together, at their own
    weights, before they run together, and go to paper only as that tested
    set.
  - The gilt and MCX-B paper books passed by this route. They keep running
    and are judged after their paper period on the focus metrics.
- **A pass whose 2026 holdout was already seen is provisional.** Its 60
  paper sessions and 5 dry runs are the fresh evidence, and paper must agree
  with its shadow backtest before anything else follows.
- **CAGR, alpha and the deflated Sharpe at the family's N** are reported,
  not gates.
- **Risk controls are not metrics.** The drawdown rule (20/30/35) and the
  kill switch keep guarding paper and live money; GT13 changes how
  research is judged, not those controls.
- **Overfitting control is your five steps** (section 6): 2008–25, a
  walk-forward for anything fitted, and the 2026 holdout opened once with a
  check written down before it is opened. Then paper and dry runs.

## 6. Paper, then live

**Before real money (your rule, 17 Oct 2026).** A configuration goes live
only after these steps, in order, each passed before the next:
1. a backtest over 2008–25 on the current cost model;
2. a walk-forward over 2008–25;
3. the out-of-sample holdout, opened once;
4. paper for at least 60 sessions;
5. 5 dry-run episodes: the live path builds the real orders without
   placing them.

Every data store a stream uses reaches back through 2008, so the MaxDD of a
repeat crisis is measured, not guessed.

1. **Paper:** a passer is paper-traded for at least 60 sessions (options:
   and at least 6 cycles), tracked against a shadow backtest G4-style:
   tracking error, cost ratio, drawdown.
   - **Judge paper on tracking, not Sharpe.** It takes about 2 years of live
     data to show a Sharpe is above 0, and decades to tell 1.2 from 0.8.
2. **Planning live:** expect 0.6–0.7× the backtest Sharpe for a new sleeve
   (published decay: McLean & Pontiff; live CTAs; NSE factor indices after
   launch), and 0.85× for the core (D2).
3. **Live:** at small size, under the kill switch and the live risk limits.
   A drawdown beyond the simulated 95th percentile triggers a review.
4. **Leverage:**
   - futures only.  Your call, 17 Oct 2026: MTF was reconsidered and
     dropped, because its 14.6% interest lowers CAGR and Sharpe, while
     futures barely do (L6, L11).
   - up to 1.75x, accepted with a MaxDD of about −40% (17 Oct);
   - at most half-Kelly on a haircut Sharpe of 0.7;
   - only after 12+ months of live tracking (GT8).

## 7. Never

- book-level volatility targeting (scoped: it hurts this book);
- naked option selling outside a defined-risk structure;
- more price signals inside the core (plan 6, item 5);
- re-tuning a failed configuration;
- committing third-party sources (books and papers go in the gitignored
  `research_inbox/`).

## 8. Recording a result

- **Headline numbers (your rule, 17 Oct 2026):** lead with the honest
  base: 2008–25, walk-forward, current cost model, real instruments, after
  the live haircut. Anything rosier (in-sample, a shorter window, a
  synthetic model) is labelled as such.
- **Discarding a stream:** only after a recorded test. A desk study or a
  regulatory bar is labelled as such, never as "tested", with what would
  reopen it.
- **The plan section's result:**
  - a table;
  - what the runs say, in plain words;
  - diagnostics, labelled as not trials;
  - what carries forward.
- **The tracker:** a DONE entry with the numbers; new IDs for follow-ups.
- **Scorecards:** only when a book's configuration or data changes.
- **The metrics journal:** those changes as backtest and walk-forward rows,
  and every concluded experiment that changed no book (FAIL, CLOSED or
  NO-GO) as an experiment row, with the whole book's 2013–25 numbers when
  the test gave them:
  `python -m nse_engine.journal experiment --ref <ID> --date <verdict date>
  --verdict <FAIL|CLOSED|NO-GO> --event "<what was tried>" --note "<the
  result in plain words>"`.
  This step is checked (PL-01): `python -m nse_engine.journal check`, run
  by a test, names every tracker verdict from 2 Nov 2026 with no row. It
  reads an entry's opening words, so state the verdict there.
- **The post-mortem (PL-06, rows from 15 Nov 2026):** the same command
  takes `--phase-stopped` ("0 feasibility", "1 pre-registration", "2 run",
  "3 gate" or "4 paper"), `--hours`, `--trials-used`, `--compute`,
  `--earliest-stop` (the phase at which a check could have stopped it, and
  which check), `--lesson-ids` (ids in `docs/lessons.jsonl`, or
  "none: <why>"), `--cleanup`, `--idea-type` and `--market`. The first
  five are required; the check names a row without them.
- **The lesson (PL-02):** a lesson counts only when something executable
  holds it. Mark its guard test `@pytest.mark.lesson("L-<id>", ...)` or add
  it to `tools/lessons.py`, then `python -m tools.lessons build`.
- **Cleanup (PL-07):** `python -m tools.study close --id <ID>` lists the
  study's files; they are deleted after the owner approves.
- **The store guards (PL-13):** the tests that need the data stores skip in
  CI. Before a handover that touched the engine, the stores or the costs,
  and at least weekly, run `python -m tools.guards` (about seven minutes on
  the Mac). The preflight shows the last run and flags one that is over a
  week old, failed, or skipped a guard.
- **The cost rates (PL-15):** after each Budget (1 Feb) and each 1 April
  and 1 October, read the published schedule against
  `python -m nse_engine.validation.rates` and move its `CHECKED` date. A
  rate that changed goes in `PENDING` with an open lesson until a new
  cost-model version applies it.

## Pre-registration template

```
## 5?. <title> (<tracker ID>; pre-registered <stamped by `tools.prereg new`>)
Phase 0 (before anything else is written or downloaded):
  Prior art: <ids and verdicts from `tools.prereg prior-art`, or "none found">
  Data: <source>; reachable by script and allowed by its terms: <yes / no>
  coverage 2008-25: <from - to, gaps>; point-in-time: <yes / no>; delisted names: <yes / no>
  Cost model for this instrument: <exists, version / to be built>
  Spanning (new stock signals only): <GO / STOP, p and rise from `runners.run_spanning`; n/a: not a stock signal>
  Phase 0 verdict: <GO / STOP (reason)>
Source / hypothesis: <why the return exists>
Family and budget: <family>, <k> of <max> configurations; N before -> after
Data and window: 2013-01-01..2025-12-31 (test); 2007-25 reported; 2026 sealed
Rules: <exact, with every parameter; translations marked (A)>
Costs and sizing: <cost model; broker-feasible sizing>
Pass rules: gate 1 <...>; gate 2 <...>; then <paper / walk-forward>
Stop rules and cap: <hours, downloads, what ends it early>
Files this study will create: <paths, recorded with `tools.study start`; deleted with a FAIL after approval>
```
