# Predictor command reference

Run these commands in the VS Code terminal **inside the `f1-predictor` folder**. Examples below work in Windows PowerShell. Paste one command at a time; do not add a trailing `\`.

## Get the latest merged version

If you are in the parent `F1 Predictions ML` folder, enter the repository first:

```powershell
cd .\f1-predictor\
```

Then update main and its dependencies:

```powershell
git switch main
git pull --ff-only origin main
python -m pip install -r requirements.txt
python -m pip check
```

If Git reports local changes or a failed pull, keep your changes and read the message before continuing.

## List all weekends / show help

```powershell
python predict_anytime.py --year 2026 --list-races
python predict_anytime.py --help
```

Help must follow `python predict_anytime.py`; typing `-h` by itself is not a command.

## The four prediction commands

Change the year and race as needed:

```powershell
python predict_anytime.py --year 2026 --race "Las Vegas" --session qualifying
python predict_anytime.py --year 2026 --race "Las Vegas" --session race
python predict_anytime.py --year 2026 --race Austin --session sprint-qualifying
python predict_anytime.py --year 2026 --race Austin --session sprint
```

| `--session` value | Predicts |
|---|---|
| `qualifying` | GP qualifying order and pole share |
| `race` | GP race order and mean finishing position |
| `sprint-qualifying` | Sprint qualifying order and pole share |
| `sprint` | Sprint race order and mean finishing position |

Sprint/SQ only work when the selected weekend has those sessions. There is no practice-prediction command: completed practice supplies evidence for the predictions above. If omitted, `--session` defaults to `race` and `--year` to `2026`; keeping both explicit is easier to read.

### Names containing spaces need quotes

Use `--race "Las Vegas"`, **not** `--race Las Vegas`. The same applies to `"Abu Dhabi"`, `"Mexico City"` and `"Miami Grand Prix"`. Quoting any race name is fine.

You can also select the round shown by `--list-races`:

```powershell
python predict_anytime.py --year 2026 --race 21 --session race
```

Round numbers follow the provider's selected year's schedule, excluding testing and cancelled meetings. Check the list when changing years. Names match event, location or country, ignoring case. An ambiguous name stops the command; use the full event name or round number.

## All 2026 weekend names

These are the event names in the OpenF1 schedule checked on 1 December 2026. Copy the quoted value after `--race`. Use `--list-races` for the current provider listing; the table follows that listing rather than assuming another calendar.

| Round | Weekend | Value after `--race` |
|---:|---|---|
| 1 | Australia | `"Australian Grand Prix"` |
| 2 | China | `"Chinese Grand Prix"` |
| 3 | Japan | `"Japanese Grand Prix"` |
| 4 | Miami | `"Miami Grand Prix"` |
| 5 | Canada | `"Canadian Grand Prix"` |
| 6 | Monaco | `"Monaco Grand Prix"` |
| 7 | Barcelona | `"Barcelona Grand Prix"` |
| 8 | Austria | `"Austrian Grand Prix"` |
| 9 | Britain | `"British Grand Prix"` |
| 10 | Belgium | `"Belgian Grand Prix"` |
| 11 | Hungary | `"Hungarian Grand Prix"` |
| 12 | Netherlands | `"Dutch Grand Prix"` |
| 13 | Italy / Monza | `"Italian Grand Prix"` |
| 14 | Spain / Madrid | `"Spanish Grand Prix"` |
| 15 | Azerbaijan / Baku | `"Azerbaijan Grand Prix"` |
| 16 | Bahrain (provider event name) | `"Bahrain Grand Prix"` |
| 17 | Singapore | `"Singapore Grand Prix"` |
| 18 | United States / Austin | `"United States Grand Prix"` |
| 19 | Mexico | `"Mexico City Grand Prix"` |
| 20 | Brazil | `"São Paulo Grand Prix"` |
| 21 | Las Vegas | `"Las Vegas Grand Prix"` |
| 22 | Qatar | `"Qatar Grand Prix"` |
| 23 | Abu Dhabi | `"Abu Dhabi Grand Prix"` |

Convenient shorter examples:

```powershell
python predict_anytime.py --year 2026 --race Singapore --session race
python predict_anytime.py --year 2026 --race Mexico --session qualifying
python predict_anytime.py --year 2026 --race Brazil --session race
python predict_anytime.py --year 2026 --race Austin --session qualifying
python predict_anytime.py --year 2026 --race Qatar --session race
python predict_anytime.py --year 2026 --race "Abu Dhabi" --session race
```

## Run again after practice or qualifying

Run the same prediction command again. Newly available completed sessions can contribute automatically; recent API responses may remain cached for 15 minutes.

To explicitly fetch fresh responses and renew summaries:

```powershell
python predict_anytime.py --year 2026 --race "Abu Dhabi" --session race --refresh
```

Refreshing can take longer because it also refreshes historical data. The first run can take several minutes while prior weekends download. No command can supply data the provider has not published.

## Offline: use data already on this computer

```powershell
python predict_anytime.py --year 2026 --race Singapore --session race --offline
python predict_anytime.py --year 2026 --list-races --offline
```

Offline forbids downloads. Missing cached data can stop the run or reduce coverage. Pulling the Git repository does not download the historical data cache.

Recalculate processed summaries from existing raw cached responses:

```powershell
python predict_anytime.py --year 2026 --race Singapore --session race --offline --rebuild-summaries
```

`--rebuild-summaries` alone reuses raw caches where allowed but can download missing/expired responses. It differs from `--refresh`, which requests fresh source data.

## Past sessions and the y/N question

If a session's scheduled start has passed, the ordinary command asks whether to continue using only completed sessions from before that start. Type `y` and press Enter to continue; `n` or Enter cancels.

To choose an explicit historical cutoff instead:

```powershell
python predict_anytime.py --year 2026 --race Singapore --session race --as-of "2026-10-10T00:00:00Z"
```

`Z` means UTC, eight hours behind Singapore time. The cutoff must be in the past and **before the target session starts**. Only evidence available before that cutoff is eligible. The example uses an early cutoff and may omit later practice/qualifying. Historical downloads can contain later source corrections: a replay is not proof of what the API originally published then.

## Explain a driver's prediction

Append one or more driver codes to a normal prediction:

```powershell
python predict_anytime.py --year 2026 --race "Abu Dhabi" --session race --explain VER
python predict_anytime.py --year 2026 --race "Abu Dhabi" --session race --explain ANT --explain RUS
python predict_anytime.py --year 2026 --race "Abu Dhabi" --session qualifying --explain all
```

Use codes present in that forecast, such as `VER`, `LEC`, `ANT`, `RUS`, `NOR` or `HAM`.

Inspect an already saved forecast without downloading data or running a new prediction. Replace the example folder below with the full path of the immutable forecast copy printed by your run:

```powershell
python predict_anytime.py --explain-forecast "C:\path\to\forecasts\timestamp_id" --explain VER
```

For this saved-view command, omit `--year`, `--race`, `--session` and prediction-changing options. Older forecasts may lack newer explanation evidence.

## Starting grid and entrant overrides

Normal Race/Sprint commands automatically try published grids, with source/cutoff checks and qualifying order as fallback.

Explicitly use qualifying order instead of a published penalised grid:

```powershell
python predict_anytime.py --year 2026 --race "Abu Dhabi" --session race --grid-source qualifying
```

Supply your own verified complete grid CSV:

```powershell
python predict_anytime.py --year 2026 --race "Abu Dhabi" --session race --grid "C:\path\to\grid.csv"
```

The file needs `driver,grid` columns and the full entrant grid, not just the drivers you want to change. Use the same driver codes as the prediction.

Supply a confirmed entrant CSV:

```powershell
python predict_anytime.py --year 2026 --race "Abu Dhabi" --session race --roster "C:\path\to\roster.csv"
```

The file needs `driver,team` columns; `name` is optional. It must describe the confirmed field. See START_HERE.txt for the detailed grid and roster rules.

## Score a saved forecast against actual results

Replace both paths with your files:

```powershell
python predict_anytime.py --score-forecast "C:\path\to\forecasts\timestamp_id" --actual-results "C:\path\to\actual-results.csv"
```

Actual-results CSV columns: `year,round,session,driver,position`. Session codes in this CSV are `R`, `Q`, `S` or `SQ` (unlike the full names in the prediction command). Use actual published positions and the matching event. The scorer reports coverage and omits full-field ranking error when classifications are incomplete. Scoring does not train or rerun the forecast.

## Other supported options

| Option | Purpose |
|---|---|
| `--simulations 50000` | Change joint simulation draws; default is 25000. More draws take longer and can stabilise displayed shares/close calls; they do not guarantee better accuracy. |
| `--tracks "C:\path\to\tracks.csv"` | Use a custom circuit-profile file. Normally keep the supplied default. |
| `--air-temp 30` | Record a temperature scenario in Celsius; diagnostic only, no score effect. |
| `--wet 1` | Record a wet scenario (`0` = dry); diagnostic only, no score effect. |

Example:

```powershell
python predict_anytime.py --year 2026 --race "Abu Dhabi" --session race --simulations 50000
```

## Where your files are saved

Cache: `%USERPROFILE%\F1Data\cache`

Latest prediction files: `%USERPROFILE%\F1Data\outputs\<year>_<round>_<session>\latest`

Immutable saved forecast copies: `%USERPROFILE%\F1Data\outputs\<year>_<round>_<session>\forecasts\<timestamp_id>`

The program prints the exact output paths. Repeating a prediction replaces `latest`; saved forecast copies remain separate. `predictions.csv` holds the table, `run_info.json` explains coverage/sources, and `lap_quality.csv` records lap acceptance/rejection details.

Data caches and generated predictions stay outside the Git repository. See [START_HERE.txt](START_HERE.txt) for further source and model details.
