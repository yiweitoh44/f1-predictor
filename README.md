# f1-predictor

See [COMMANDS.md](COMMANDS.md) for copy-paste terminal commands and all weekend names.
An experimental F1 predictor using Python, OpenF1 and XGBoost for qualifying, sprint and race predictions. Adapted from existing work and being developed further.

# F1 Predictor

A personal project to learn about machine learning through Formula 1 predictions.

The current version uses Python, OpenF1 and XGBoost to estimate qualifying, sprint qualifying, sprint and race outcomes using available session data and recent performance.

## Credits

I started with the prediction scripts by [farhansh911](https://github.com/farhansh911):

- [baku-2026](https://github.com/farhansh911/baku-2026)
- [bahrain-malaysia-2026](https://github.com/farhansh911/bahrain-malaysia-2026)

Those projects credit [Mariana Antaya’s prediction work](https://github.com/mar-antaya/2026_f1_predictions).

I used these scripts as the starting point for a reusable predictor and have been adapting the code with assistance from ChatGPT. This repository will track further changes, testing and results.

## Current version

The predictor now uses OpenF1 for schedules, drivers, historical classifications,
practice/Sprint lap evidence and weather. FastF1 is no longer a dependency and no
F1TV account is required. Published-grid source preference and the model's scoring
policy are retained. Completed-session data is cached outside Git.

Run `python -m pip install -r requirements.txt`, then
`python predict_anytime.py --year 2026 --race Austin --session qualifying`.
The first download can take several minutes; later runs reuse the cache.

Repeat runs also reuse verified processed session summaries under
`~/F1Data/cache/processed_sessions`, outside Git. Raw OpenF1 freshness checks
still run. Changed source data, cutoff eligibility, entry lists, processing code
or pace settings trigger processing again. Models and simulations still run.
Use `--rebuild-summaries` to rebuild these summaries; add `--offline` to forbid
downloads. `--refresh` refreshes sources and rebuilds summaries. Cache counts are
recorded in `run_info.json` as `processed_session_cache`.
Within each command, identical native training jobs also share their fitted
trees; `training_reuse` records hits and misses. This memory is discarded when
the command finishes. Predictions, backtests and simulations still run, and no
trained-model cache is saved between commands.

Temporary connection failures and service errors now retry automatically for
OpenF1, FIA and F1 document downloads. Each download has at most four attempts
and 60 seconds of retry/pacing waits, alongside its connection/read timeouts.
Longer server wait instructions stop the download with a clear message.
A single exhausted response pauses that query, so healthy data can still load.
Two recently failed queries without a successful response pause the provider;
connection failures and rate limits pause it immediately after retry exhaustion.
OpenF1 downloads also reject redirects to a different resource before caching.
Offline mode still forbids downloads; retries, cooldown scope and any cached
document warnings appear in `run_info.json`.

See [START_HERE.txt](START_HERE.txt) for all commands, source cutoffs, derived lap
quality, output columns and validation limits. Simulation shares
are not calibrated real-world probabilities. Section telemetry stays disabled.

Lap audits distinguish missing evidence from excluded laps. If a session's
driver list omits a number present in its lap feed, only that driver's laps
stay unverified; other drivers' valid pace is retained and a warning is printed.
Missing feeds are reported. When pit records are missing, observed lap flags
and same-stint continuation can retain checked interior laps; uncertain stint
ends and missing boundary evidence stay unverified. Other drivers' usable laps
and Sprint classifications are retained. Empty timing, tyre or flag feeds still
cannot supply validated pace.
Pit entry/exit
mapping and cache renewal are checked explicitly. FP1 reserve drivers no longer
automatically replace the assumed competitive entrants; confirmed substitutions
can be supplied with `--roster`. Historical comparisons use matching roster rules
and actual winner identities. See START_HERE for results and remaining limits.

## v3 development and the v2 checkpoint

The [v2 release](https://github.com/yiweitoh44/f1-predictor/releases/tag/v2)
preserves the FastF1-based predictor. This branch develops the OpenF1 version;
it does not read FastF1 caches or require an F1TV account.

Each run now exports `data_coverage.csv` and `source_manifest.json` beside the
prediction files. The manifest identifies the downloaded responses used, and
local snapshots preserve them when the cache refreshes. These are observations
from download time, not proof of what was available at an earlier race cutoff.
See START_HERE.txt for the data limitations and qualifying experiments.

The data-resilience update validates whole-lap tyre ages and stint identifiers,
keeps malformed tyre evidence out of pace scoring, and reports the reason in the
lap audit. A missing or damaged active OpenF1 cache file can be restored from a
verified local snapshot. Keep the complete `cache/openf1` folder for offline use;
this recovers saved data and does not supply sessions that were never downloaded.


## Qualifying practice evidence

GP qualifying after practice, without completed SQ/Sprint evidence, now gives
native XGBoost separate FP1/FP2/FP3 pace scores, matched gaps and support/context.
Missing session scores remain unknown; they are not replaced with historical
form. The explicit history/practice budgets and 85% evidence / 15% learned blend
are retained. Race, Sprint and competitively anchored GP qualifying keep
their existing models. SQ has the separate treatment below. Section telemetry
stays disabled.

Q/SQ rows export the practice fields in `prediction_inputs.csv` and `training.csv`.
`run_info.json` identifies the actual model columns and which extra fields are
active. Lap counts and comparison-field sizes are context, not confidence.

The expanded review covered 139 settings across 5,580 forecast attempts,
including controls and failed cases. The selected input treatment retained
9/19 GP pole picks, improved top-three matches from 28/57 to 29/57 and reduced
ranking error from 2.000 to 1.977 over 16 complete fields. These are inspected
historical cases, including the original Mexico forecast stage, not unseen
future validation. That review left Race/Sprint/SQ results unchanged. Alternative lap-matching
methods were tested and the current matching was retained. See START_HERE for
method coverage, stage-specific results and limits.

## Sprint qualifying

After FP1, SQ now uses a dedicated native model with separate compound pace,
comparison support and earlier SQ form. It compares all validated tyre ages
within the existing compound, freshness-proxy, age and time bands; it still
requires two matched laps per compound and four usable comparison drivers.
No fuel or engine correction is assumed. Other requested formats are unchanged.

With sufficient earlier-season history, SQ uses the learned score directly,
rather than blending a small adjustment into the history-heavy anchor. This is
not 100% practice: history remains an input. Early-season SQ retains the labelled
evidence-only fallback. `run_info.json` records the actual policy and columns;
`prediction_inputs.csv` contains the `sq_*` evidence. Commands are unchanged.

The review covered 1,132 trial settings including controls, or 6,792 forecast
attempts across the same six SQ weekends. Pole picks improved from 1/6 to 3/6,
top-three matches from 9/18 to 10/18; ranking error stayed at 1.773 over only two
complete fields. The pole gain held across five fixed simulation seeds. These
are extensively inspected historical cases, not an estimate of future accuracy.
See START_HERE for method coverage, individual picks and limits.

## Early season and saved forecasts

Rounds 1–4 can use a labelled evidence-only fallback when training history is
insufficient. It uses available current-season evidence and refuses an arbitrary
ranking when no evidence distinguishes drivers. Later model scoring is retained.

Each run also saves a forecast copy outside `latest`, with inputs, source/code
hashes and runtime versions. After the session, score it against a published-results
CSV using `python predict_anytime.py --score-forecast "<saved folder>" --actual-results "results.csv"`.
See START_HERE.txt for CSV columns, coverage checks and validation limits.

## Qualifying pole correction

After FP3, normal-weekend qualifying uses a separate pole model to reorder the
main model's predicted top five. Other score values and the simulation spread
are retained. Before FP3 and after SQ/Sprint, the existing policy stays active.

The same 19-event comparison improves poles **9/19 → 11/19**, top-three matches
**29/57 → 30/57**, and average ranking error **1.977 → 1.943** over 16 complete
fields. The two-pole gain held across five fixed simulation seeds. Monaco's
podium prediction worsened; these historical results do not establish future
accuracy. The separate after-FP2 comparison is unchanged.

The auxiliary model can consider one accepted matched lap per compound with four
usable comparison drivers. The main model keeps its two-lap rule and all raw
quality checks remain. Both components use native XGBoost. Saved forecasts include
`pole_model.json` and `qualifying_front.csv` when this correction is active.
See START_HERE for the policy and saved-model formula.

## Sprint winner correction

After FP1 and SQ have loaded, a Sprint specialist averages three native models
to reorder the main model's predicted top eight, keeping the same score values
and base simulation spread. It uses
earlier Sprint/GP form, SQ performance, the starting grid and existing FP1 pace
comparisons. Early-season runs use an evidence-only version. Before FP1/SQ, the
existing policy remains active.

The same six-event historical comparison improves winner picks **3/6 → 5/6**,
retains **14/18** podium-driver matches and reduces ranking error **1.273 → 1.091**
on the only complete Sprint field available. Miami and Silverstone winner picks
improve; Zandvoort remains wrong. The winner gain holds across five fixed
simulation seeds. Six inspected events and one complete ranking are limited
retrospective evidence, not a future success-rate estimate.

Active saved forecasts include `sprint_model.json` and `sprint_front.csv`.
For trained Sprints, the model JSON contains all three native members and their
averaging formula; early evidence files remain explicitly untrained.
GP race, qualifying and SQ predictions retain their existing models. Commands,
dependencies, lap-quality checks and the two-lap comparison rule are unchanged.
See START_HERE for the auxiliary model and validation details.

## GP race correction

With FP1, a completed Sprint and qualifying available, GP forecasts use two small
ordering models: one retains the existing session-score emphasis, and one uses
separate GP/Sprint history and FP1 long runs. Their equal mean-rank vote reorders
only the existing top three, preserving base score values and simulation spread.
Normal weekends and earlier stages keep the existing model.

The same saved benchmark improves winners **15/19 → 16/19**, retains **37/57**
podium-driver matches, and improves average places out **3.344 → 3.330** over
19 complete fields. Silverstone changes from Antonelli to the correct Leclerc
pick; no previously correct winner becomes wrong. Montreal, Monza and Mexico
remain winner misses. Original Mexico forecasts are retained unchanged.

The winner gain holds across five simulation seeds. A broader top-five treatment
reached one extra podium match but lowered the latest normal-weekend rolling
backtest from 7/8 to 6/8, so it was rejected. This conservative version keeps that
7/8 and improves the latest Sprint-weekend GP checks from 6/8 to 7/8. These are
inspected historical cases, not an estimate of future accuracy.

Active forecasts include `race_score_model.json`, `race_long_model.json` and
`race_front.csv`. Qualifying, SQ and Sprint models, commands, dependencies and
lap-quality checks are unchanged. See START_HERE for formulas and limits.

## Recovery from a poor starting position

Race and Sprint forecasts now allow a bounded recovery adjustment after the
existing ordering models. A driver starting outside the front quarter can move
closer to the performance suggested by qualifying, recent driver/team form and
accepted practice long runs. This requires an independently known starting grid;
confirmed pit-lane starters retain their existing treatment. Missing evidence
stays missing. No extra data feed or dependency is required.

The retained 50-event benchmark keeps GP winners **16/19**, Sprint winners
**5/6**, qualifying poles **11/19** and SQ poles **3/6**. GP average places out
improves **3.330 → 3.316**; Sprint improves **1.091 → 1.000**, with only one
complete Sprint field available. Across 23 non-pit GP driver-event cases starting
behind their qualifying position, error falls **2.83 → 2.39 places**. Individual
weekends can worsen. These are inspected historical comparisons.

The review covered 292 settings across 16 practical method families, including
separate learned recovery models. The bounded rule retains all winner/podium
picks across five fixed simulation seeds and all saved rolling backtest counts.
Original Mexico forecasts remain preserved. See START_HERE for the formula,
comparison coverage and the existing CSV columns used to inspect adjustments.

## Validation and saved-result scoring

Backtests now keep original published positions and show separate eligible
counts for winner hits, top-three hits and full-field average places out. Missing
P1 cannot promote P2 to a winner. A partial classification cannot become a
complete ranking by renumbering its remaining drivers. Derived retirement orders
remain available to the existing training process, but are not presented as
published positions in the internal accuracy report. Exclusions appear in the
existing backtest CSVs. Model/baseline comparisons now match the same weekends
separately for winners, top-three drivers and complete-field error, with separate
counts. A partial classification can support the first two without supporting the
last. run_info.json records common_rounds_by_metric; common_rounds retains the
legacy complete-field list.

Saved forecasts with qualifying, Sprint or GP specialist models can now be
scored correctly. Their active model/audit files are required and checked for
changes. Old forecasts remain supported. Predictions, simulation shares and
the current retained 50-event benchmark are unchanged by scoring: **GP 16/19, qualifying 12/19,
Sprint 6/6, SQ 3/6**. Reporting corrections can change internal ranking figures
or make them unavailable when published positions are incomplete.

Earlier OpenF1, official F1 and FIA checks agree on published numeric positions.
NC/DNS/DQ entries are not assigned invented positions. With the subsequent roster
correction, the retained benchmark has one complete Sprint field and three SQ
fields. See START_HERE for scoring commands and limits.

Saved-result scoring also evaluates the simulation probabilities: how much share
the actual winner received, winner Brier error and top-three membership Brier
error. Lower errors are better; equal shares provide a simple reference. Known
winner/podium identities suffice without complete tail classifications. A missing
forecast entrant receives zero share, rather than being dropped from scoring.
Zero sampled wins produce an explicitly infinite log loss in the evaluation
record; shares are not silently smoothed. Older files without shares retain
their position scoring and report probability scoring as unavailable.

The November validation review rescored all 50 saved forecasts. Winner Brier
errors are Race **0.600**, qualifying **0.751**, Sprint **0.387**, SQ **0.815**,
versus **0.955** for equal shares on these fields. This weak reference does not
establish an advantage over useful alternatives: on 13 matching Race cases,
an earlier-fitted grid-rank probability benchmark scores **0.481** versus the
model's **0.547**. The small inspected sample does not establish either method's
future superiority. Of the 50 retained cases, 48 are historical replays and two
are original Mexico forecasts saved before their sessions. Keep that distinction
when interpreting hit rates. Probability scoring changes no prediction or
uncertainty setting and appears only in the existing post-session scoring flow.

## Simulation uncertainty

Mean positions are now calculated directly from the selected probability model.
Random draws still provide winner/top-three shares and close-call percentages,
but cannot shuffle a close predicted order just because of sampling noise.

Trained GP forecasts and final-stage GP qualifying now learn separate winner and
podium spreads from earlier published outcomes. The simulation averages plausible
spreads and generates complete finishing orders, so shares, close calls and mean
positions describe the same probability model. At least three earlier complete
forecast fields with published podiums are required. Qualifying without admitted
FP3 or Sprint/SQ evidence retains its existing uncertainty. The native scores
and training inputs are unchanged.

Without enough history, trained GP forecasts use the existing Gumbel score noise
and qualifying uses Gaussian noise. Sprint retains its joint residual calibration
below (Gumbel when history is insufficient). SQ and early-season forecasts remain
unchanged. Percentages are experimental model shares, with no claim of calibrated
real-world chances.

On 19 matched current-source replays per format, winner probability error falls
from **0.601 to 0.471 for Race** and **0.750 to 0.701 for qualifying** (lower is
better). Podium probability error also improves overall; picks and full-field
ranking accuracy stay unchanged. Some individual weekends worsen, and the
qualifying improvement has weaker statistical support. These are inspected
historical comparisons, not prospective accuracy estimates. The official
benchmark still preserves the original Mexico forecasts separately.

`run_info.json` → `simulation_uncertainty.rank_probability_policy` records the
earlier rounds, exclusions, fitted spreads, mixture weights and activation reason.
Existing backtest hit counts continue to measure finishing-order picks.

On the same retained 50-event benchmark, qualifying poles improve **11/19 → 12/19**
and qualifying ranking error improves **1.943 → 1.932**. Suzuka's close pole pick
changes from Russell to the correct Antonelli. This comes from consistent
numerical integration; model training and evidence weights are unchanged.
GP **16/19** and SQ **3/6** remain unchanged. Sprint calibration below now improves
its winner count to **6/6**. Original Mexico forecasts remain preserved.

The expanded review included native-model block ensembles, learned error scales,
driver covariance, Bayesian and Gaussian-process models, conformal/quantile
intervals, PIT/multiclass calibration, exact likelihoods and variance reduction.
The selected Sprint residual calibration is now enabled for sufficient history.
Against the current analytic baseline, it retains every event's podium-driver
count; the earlier reported Singapore loss used an older sampled-order baseline.
See START_HERE for research sources, coverage limits and uncertainty metadata.

### Sprint residual calibration

Trained Sprint forecasts now use the tested earlier-weekend residual adjustment
once three earlier residual weekends exist. It uses the latest eight such weekends,
with all fold models trained strictly before their held-out weekend. Race,
qualifying and SQ forecasts retain their existing methods. Early or sparse Sprint
history keeps the existing forecast too.

Across the same six Sprint forecasts, winner picks improve **5/6 → 6/6**;
correct podium-driver counts remain **14/18**, with no per-event count loss against
the current analytic baseline. Whole-field error improves **1.00 → 0.91** on the
one complete field. These are inspected historical results, not a future guarantee.

`sprint_calibration.npz` saves the fitted adjustment, training features, prior
rounds and joint covariance; active files are frozen and verified with the forecast.
`run_info.json` identifies activation and assumptions. Shares and close calls use
the same joint Gaussian draws; expected positions use the corresponding analytic
mean. Existing terminal backtests assess the base predictor before this final
adjustment; the six-event calibration result is a separate saved-forecast check.
The SQ research candidate is not enabled.

### Expanded recovery review

The existing bounded recovery rule remains selected after a wider review of
pairwise models, ordinal finishing distributions, assignment-based orders,
regularized/kernel residuals, driver shrinkage and small neural residual models.
No additional race or Sprint winners were gained. Some variants slightly reduce
historical race ranking error while worsening other weekends or recovery cohorts.
The recent Sprint calibration remains enabled; qualifying and SQ keep their
existing methods. Results are experimental and selected historical comparisons
cannot establish future accuracy.

### Further recovery improvement review

The 23 November review retains the existing recovery rule. New experiments
learned the size of the allowance from evidence agreement, fitted corrections
to driver-pair comparisons, and extended robust/ordinal models with the strength
of cars ahead. These used earlier weekends only, bounded changes, native model
ensembles and separate confirmed-penalty/poor-qualifying applications.

The strongest recovery-focused trial kept 16/19 Race winners and 37/57 podium
matches. Its penalised-driver error fell from 2.43 to 2.13 places across 23
driver-event records, consistently across three seed groups. However, the
whole-field replay gain was only 3.3110 to 3.3062 places and came entirely from
the diagnostic Mexico replay; some other weekends worsened. Penalty-only use
and selection based on earlier results worsened overall ranking error. Fully
refitted Sprint trials tied or worsened the current 6/6, 14/18, 0.8182 result
(ranking error is measurable on one complete Sprint field).

No new prediction code is enabled. The original Mexico forecast and the retained
benchmark remain unchanged. These are repeatedly inspected historical comparisons,
not evidence that recovery is solved or that future accuracy is guaranteed.

### Confirmed entrants and substitutions

Entry-list checks remember dated driver-change, withdrawal and recalled-list
notices across runs. An offline or incomplete later catalogue cannot silently
restore an older list as confirmed. A later verified revision can resolve the
notice; simultaneous conflicts require confirmation. Cached conflicting rosters
are not chosen arbitrarily. These checks preserve historical publication cutoffs
and the existing manual/unconfirmed fallback paths.

Automatic roster selection now checks dated FIA entry lists before the prediction
cutoff, including eligible revisions. Practice-only substitutes stay separate from race
entrants. A later complete competitive session can supersede an older entry list;
incomplete lists cannot. `--roster` remains the explicit override. Missing or
unreadable confirmation keeps the existing fallback and prints a warning.

FP1/FP2/FP3-specific entry lists and explicitly practice-only change notices do
not replace the competitive roster. A notice merely mentioning practice can
still describe a permanent replacement, so it continues to require confirmation.

Entrant numbers from clean, unambiguous lists can restore a missing OpenF1 driver
identity only when that number appears in observed session data. Footnoted numbers
are not guessed, existing identities are never overwritten, and the same lap
quality/support checks still apply. Mexico's omitted FP3 Lawson identity is a
verified example. Source documents, publication/issue times, hashes, warnings and
practice-only names are recorded in `run_info.json` under `roster_selection`.

These are roster/data corrections, with no changes to model weights. Historical
forecasts remain experimental; newly scoreable full fields are reported separately
from comparisons on the previously eligible fields.

### Optional driver explanations

Append `--explain VER` to a prediction command to inspect one driver; repeat it
for more drivers or use `--explain all`. The normal prediction table stays the
same. The extra view shows the grid separately from qualifying performance,
explicit evidence weights, earlier form, the learned score change, specialist
selection, recovery and Sprint adjustments, plus admitted practice comparisons
and recorded lap exclusions. Scores are not finishing places or causal effects.

The optional view now shows the learned component's three largest feature
contributions, marks missing inputs, and compares that component with the driver
immediately above (the runner-up when explaining P1). Contributions are scaled
by the saved learned share; score clipping is accounted for separately. They
describe the native learned component, not the full forecast or causal effects.

Each recorded correction also shows its effect on the driver's order by score
across the saved field—for example, Russell's Singapore recovery changes P11 to
P8. This intermediate order precedes simulation uncertainty; the final table
continues to use mean simulated positions. The viewer checks the full field's
score transitions before reporting these movements.

You can inspect a saved forecast without downloads, fitting or another prediction:

```powershell
python predict_anytime.py --explain-forecast "C:\path\to\forecasts\saved-copy" --explain VER
```

Use the immutable forecast-copy path printed by the prediction command. The
viewer verifies its hashes and reads only that saved evidence. Older copies can
show their score trace while reporting detailed lap exclusions as unavailable.
New copies include a hashed `driver_evidence.json`. Missing evidence stays unknown;
zero explicit weight does not mean a feature is unused by every model component.

## Qualifying practice review

The November 2026 Astra review retained the current practice inputs and pole
model. Additional regularized, robust, nonlinear and learned-reliability
corrections, plus selection using earlier weekends, were compared across the
same 19 qualifying forecasts and 12 after-FP2 stages. The strongest passing
adaptive follow-up improved two after-FP2 podium comparisons, but did not improve
pole picks or the main 19-event results. Its gains appeared only in the later
sample, so the additional selection system was not adopted. These repeatedly
inspected historical cases do not establish future accuracy.

## Lap-matching review

The expanded Astra review retained the current lap matching after comparing
22 alternatives with the baseline across 63 saved forecast stages each.
These covered optimal lap pairing, connected and robust comparisons, overlapping
time windows, observed time/tyre-age adjustments and conservative fallbacks.
The full predictor was rerun for Race, qualifying, Sprint and Sprint qualifying.

No alternative earned adoption under the earlier/later evaluation checks.
One SQ treatment kept poles at 3/6 and improved top-three matches from 10/18 to
11/18, but the net gain came from one later event; earlier pole picks traded
one success for another. That limited result does not justify a separate SQ
matching policy. Scoring, lap-quality rules and the saved benchmark are unchanged.

## Expanded specialist review

The November 2026 item 3 review retains the qualifying, SQ and GP race models.
Sprint now averages native regressions trained with three fixed seeds, reducing
dependence on one training draw. Inputs, the 50/50 evidence/model blend, the
top-eight limit and early fallback are unchanged. Chronological backtests and
the existing Sprint residual adjustment use the same averaged specialist.

Across the same six Sprint forecasts, winners stay **6/6**, podium-driver matches
stay **14/18**, and average places out improves **0.909 → 0.818** on the one
complete field, Silverstone. Separate three- and five-member groups retain that
result. This is a small ranking improvement with limited coverage, not evidence
of better future winner accuracy. Training fits three small specialist models
instead of one; commands and dependencies are unchanged.

### Dedicated Race review

The 20 November 2026 review retains the existing GP race model. It compared
84 training configurations, different ways to combine the models, and extensions
to ordinary weekends using the same frozen pre-race evidence. None improved
the **16/19 winner picks**. Candidates with more podium matches either worsened
other ranking checks or lacked an improvement in the earlier comparison period.

The sole candidate that also preserved all rolling winner/podium reports kept
**37/57 podium matches** and reduced replay error from **3.311 to 3.306 places**.
That gain came entirely from one Monaco ordering change, held with four training
seeds and tied with a fifth, and did not improve the later races. It does not
justify adding several ordinary-weekend model fits. The production model,
commands and dependencies remain unchanged. The saved as-used benchmark stays
**3.3158 places out**; it preserves the original Mexico forecast and is distinct
from the current-code replay comparison. These are inspected historical results,
not estimates of future accuracy.


### Dedicated qualifying review

The 22 November 2026 review retains the qualifying specialist. Across 19 saved
qualifying forecasts it keeps **12/19 poles**, **30/57 top-three matches**, and
**1.9318 average places out** on 16 complete fields. The review also checks
12 earlier forecasts made after FP2, preserving their separate results.

The dedicated work compared 44 training configurations and 553 policy settings,
including controls, and reused 78 archived settings without refitting them.
Alternatives cover Q-only/shared training, pole-example weighting, depth, fixed
ensembles, finishing-band and regression targets, pairwise/NDCG ranking, front
sizes and conservative combinations. The strongest new podium-focused combination
reaches 32/57 matches and 1.9261 places out but loses three pole picks (12/19 to
9/19). No candidate improves the required earlier/later comparisons without a
trade-off. Prediction code, commands and dependencies are unchanged. These are
repeatedly inspected historical cases, not a future accuracy estimate.


### Dedicated Sprint qualifying review

The 22 November 2026 review retains the current SQ model: **3/6 poles**,
**10/18 top-three matches**, and **1.9091 places out** on three complete fields.
New approaches included a GP qualifying model adjusted using earlier SQ errors,
ensemble-disagreement weighting, cumulative finishing bands, pole/ranking targets
and conservative combinations. No candidate improved the pole count.

A gradual early-season transition plus a three-model ensemble reaches 11/18
top-three matches and 1.8788 places out. The extra podium match disappears with
other fixed seed groups. Their ranking gains remain confined to later weekends,
and a disjoint seed group loses a top-three match in four rolling reports. The
disagreement rule adds no measured benefit over the simpler ensemble. These
limited retrospective gains do not justify replacing the current model.
