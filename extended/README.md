# Reproducing the extended household comparison

The first question is whether a controller reduces the import bill relative to PV-First Greedy (PFG). The second is what happens to cycling, peak demand and the risk of paying more. Read the cost and physical outcomes together. A lower mean bill can come with a higher peak or greater battery throughput.

## Check the saved results

Run from the repository root. The first command uses only the Python 3.11+ standard library.

```sh
python3 extended/check.py verify
```

This checks the release hashes, compares row keys with the design, reconciles billed and shadow costs, checks admission counts and independently recomputes paired mean cost differences. It prints stored intervals. To recompute the intervals and regenerate all 38 CSV tables, use the tested Python 3.14 environment.

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python extended/check.py tables --output runs/tables
```

The tables command uses saved case summaries and daily contributions. It runs 10,000 paired bootstrap draws per specification, then compares regenerated CSVs with the distributed references. It reports exact matches, differences in line endings and numeric agreement separately. The numeric comparison uses relative and absolute tolerances of 1e-10. Output directories must be new. Omit `--output` for a temporary check.

## Replay from the measured data

See the [data source and attribution](../data/README.md). The commands below use the exact preservation copy of the Ausgrid archive. If you already have it, skip the download and pass its location to `--ausgrid`. Use a C compiler on macOS or Linux. The extended commands build their own temporary libraries. Run Python with assertions enabled.

```sh
python reproduce.py fetch-data
python extended/check.py screen --ausgrid data/raw/ausgrid.zip --output runs/screen
python extended/check.py tests --ausgrid data/raw/ausgrid.zip
python extended/check.py sample --ausgrid data/raw/ausgrid.zip --jobs 2
```

- **screen** checks archive and member hashes, then rebuilds eligibility for all four starts. It checks each 58-day input against a digest of the load and PV arrays in that order, stored as little-endian float64 values. It also reports how many compressed files match the original bytes. Compression differences can occur across platforms.
- **tests** runs the simulator, controller and execution tests, followed by 240 zero-fee checks, 672 exhaustive fee cases and 240 signed-price comparisons with linear programming.
- **sample** runs five time-of-use policies on each of two windows. It includes the original held command and variants with current local power.

For a broader check covering all six result groups, run the five windows below. This includes two delay regression cases and a diagnostic window.

```sh
python extended/check.py replay --ausgrid data/raw/ausgrid.zip \
  --cases A039_20120701 A248_20120301 A001_20130101 A004_20120701 A248_20110901 \
  --jobs 4 --output runs/five
```

To replay the entire extended comparison, allow several hours depending on your machine. Reduce `--jobs` to limit memory and CPU use.

```sh
python extended/check.py replay --ausgrid data/raw/ausgrid.zip \
  --cases all --jobs 4 --output runs/extended
```

Each worker rebuilds decisions and battery trajectories from the measurements. It checks the resulting metrics and daily contributions against the references to within 1e-8. The randomized controls use leave-one-household-out rejection probabilities recomputed from the archived SCR-H results and checked against the saved rates. Replay writes case metrics, input checks, progress and a final verification report. It discards full interval traces. Historical trace filenames and hashes in the compressed CSVs identify the original run. No external trace directory is needed.

## Which observations are included?

| Periods | Eligible windows by start | Distinct households | Total windows |
| --- | --- | ---: | ---: |
| Original | July 2012 (137), January 2013 (132) | 138 | 269 |
| Additional | September 2011 (138), March 2012 (138) | 139 | 276 |

All 138 original households appear in the additional sample. The additional dates test temporal transfer under fixed controller parameters. The data come from the same historical archive. The four-start intersection contains 130 households. The analyses give each household equal weight after averaging its eligible windows within the relevant set.

Each window uses 28 days of history and 30 continuous days of operation. General and controlled load are summed. Gross generation provides PV. Grid charging is allowed and export is disabled. In the main comparison the battery starts empty, has 15 kWh of usable capacity, 5 kW limits and 95% efficiency in each direction. Prices are known synthetic scenarios. The primary forecasts average the same half-hour one to four weeks earlier. Immediate local power is a simulation assumption based on the reconstructed half-hour mean.

| Compressed CSV in `out/` | Rows | Scope |
| --- | ---: | --- |
| `archive.csv.gz` | 11,304 | Original windows with 12 primary variants and selected diagnostics |
| `seasonal.csv.gz` | 8,280 | Ten variants for each additional window and tariff |
| `extension.csv.gz` | 29,590 | Allowances, capacity at 2.5 kW, discharge fees, signed prices and counterfactual tariffs |
| `stress.csv.gz` | 36,315 | Five delays and two randomized controls with 20 replicates each |
| `first_slot_amended.csv.gz` | 6,456 | Current versus future information on the original windows |
| `season_local_checked.csv.gz` | 3,312 | Current local information with weekday forecasts on additional windows |

These 95,257 rows include repeated controls and some original results. Do not add them to the original matrix as independent observations. The [original comparison](../docs/REPRODUCIBILITY.md) retains the 807 expected parameter-domain failures. The extended matrices describe different configurations. The two admission CSVs summarize decisions on the repair trajectory separately from independently executed controller bills.

## Reading the outputs

- [Original contrasts](out/blocks.csv) and [additional contrasts](out/seasonal_blocks.csv) report A minus B. For `metric=cost`, negative values favour A. The unit is currency units (CU) per 30 days. Columns `joint7_lo` and `joint7_hi` give the 95% percentile interval from household resampling and shared circular seven-day blocks within each start. Three- and fourteen-day blocks are sensitivity checks. Blocks resample realised daily differences without splicing battery states.
- [Physical outcomes](tables/primary_by_period.csv) include equivalent full cycles (EFC), half-hour peak import in kW and energy in kWh. [Household trade-offs](tables/local_tradeoff_totals.csv) count households meeting the savings, cycling and peak conditions together.
- Model predictive control (MPC) proposes battery actions. Shadow-Certified Reserve (SCR) limits cumulative excess energy cost against a parallel greedy trajectory under the specified execution assumptions. The main allowance is 1 CU per window. [Delay tests](summaries/delay.csv) show violations with stale measurements. The energy allowance does not cap peak demand or discharge fees.
- The H variants hold the original battery request. PV variants prioritise direct PV use at nonnegative prices. PV-M also matches the planner to that allocation rule. [First-move diagnostics](tables/first_move_risk.csv) separate local information from perfect future information. Perfect forecasts are diagnostic only. [Fee tests](tables/wear_rankings.csv) distinguish re-optimisation from charging the fee to an unchanged trajectory. These fees represent throughput costs, not physical ageing estimates.

## Provenance

[Design notes](design/protocol.json) preserve the model, selection and uncertainty choices. The additional dates were fixed locally after the original outcomes were known. No independent registration is claimed. [PV contrasts](design/pv.json) record the earlier planning comparisons. The information tests are exploratory. The corrected forecast-first diagnostic keeps the current interval forecast separate from the perfect continuation. The delay tests use the [amended event scheduling rule](stress_amendment.json) and [follow-up check](stress_preflight_note.json). Only completed final rows enter the distributed results.

[Release hashes](../provenance/release-files.json) cover the distributed code, design and results. Earlier snapshot, build and trace hashes describe historical inputs. The public commands use the portable code in this directory and the shared simulator in `src/`. The source code uses the [MIT license](../LICENSE). Credit Ausgrid and Pierre Haessig for the data and preservation copy. The [data terms](../data/README.md) continue to apply to the derived household data.
