# TexasGrid

Electricity Price Spikes During Battery Expansion

Kaiyi Zhu (kz2588) | Xiangpeng Huang (xh2696) | Tianle Liu (tl3445)

EECS E6893 Big Data Analytics, Fall 2026.

The project combines ERCOT prices, EIA balances and generator inventories, and ERA5 weather. It includes conditional price-tail comparisons, physical battery dispatch, temporal risk forecasting, a directed price network, live ingestion, historical replay and a locally served evidence assistant.

Demonstration video: https://youtu.be/SYfB73CdJUc

The implementation, frozen data and research outputs are included in this repository and in the source ZIP. The proposal, report, presentation and demonstration video are in the repository's `submission/` folder; the source ZIP leaves that folder out because these files are submitted separately.

## Run the dashboard

Use Python 3.11. The source package contains the frozen input data and derived snapshot.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
.\.venv\Scripts\python.exe -m texasgrid.app
```

Open http://127.0.0.1:8765 in a browser. On Windows, SETUP.cmd performs installation and START_DEMO.cmd starts the application after setup. Keep the server terminal open during use.

On macOS or Linux, install Python 3.11 (`brew install python@3.11` on macOS), then run the two scripts from the project folder.

```bash
bash setup_mac.sh
bash start_mac.sh
```

setup_mac.sh creates `.venv` and installs the pinned packages. start_mac.sh starts the server and, on macOS, opens the dashboard in the browser. `PORT=8770 bash start_mac.sh` uses another port. In the PowerShell commands below, macOS and Linux use `.venv/bin/python` and forward slashes.

Historical exploration, the fitted risk model, all result tables and replay work from the archived data. The Live monitor button retrieves the latest four official MIS reports. The stored snapshot retains its original timestamp. The chart of this view shows the latest stretch of stored hub prices, at most 24 hours. A period of more than an hour that was not captured takes no room in it, and a shorter one can stay as a break in the line. The seasonal model is validated on July-October, so winter live views provide prices and a historical forecast replay.

The dashboard has six views. Historical evidence compares the four seasons. Event replay plays one archived day and marks the hours for which the held-out model raised an alert. Node prices compares every archived resource node with the hub average in the same 15-minute interval. Live monitor, Price network and Evidence assistant show the latest stored prices, the connectedness graph and cited answers. A view can be opened directly, for example http://127.0.0.1:8765/#/nodes.

## Reproduce the research

```powershell
.\.venv\Scripts\python.exe run_pipeline.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe tools\build_report.py
.\.venv\Scripts\python.exe tools\build_documents.py
```

`tools/build_report.py` builds the IEEE report, `submission/xh2696_TexasGrid_Report.pdf`, from `report/TexasGrid_IEEE.tex`. Every number in the report is a LaTeX macro that the script computes from `results/` and `data/`; `report/generated/MACROS.md` lists each one with its source file and formula. The script also draws the report's figures, and it replaces the submission copy only when the PDF has fewer than 10 pages and embeds all fonts. It needs a LaTeX installation with pdflatex, BibTeX and the IEEEtran class (TeX Live or MiKTeX). `--no-pdf` writes the numbers and figures without LaTeX. `tools/build_documents.py` rebuilds the presentation PDF. The pipeline records the platform and Python version but not the processor or memory, which were added by hand on the laptop that produced the committed results; after a re-run, `tools/build_report.py` prints a warning and the report names the machine of that run, with its timings.

`tools/check_demo.py` drives all six dashboard views in a headless browser while the application runs, and writes `results/demo_checks.json` and one screenshot per view to `results/screenshots/`. It needs `pip install playwright` (not part of requirements.txt) and a Chrome or Chromium binary, named by the `TEXASGRID_CHROME` variable outside Windows. It re-ingests the selected replay day into `data/stream.sqlite` (an identical retry changes no stored price) and never fetches from ERCOT.

The default pipeline verifies the bundled source checksums and recomputes the numerical study. `python run_pipeline.py --download` fetches missing official inputs before processing. The cached URL and checksum are recorded with every source. Later remote revisions can change results, so the frozen raw files provide the exact snapshot used in this report.

The pipeline runs these modules in order.

1. `texasgrid.etl` harmonizes the source schemas and validates all joins.
2. `texasgrid.analysis` produces descriptive, matching, forecasting and query-benchmark outputs.
3. `texasgrid.markets` solves storage dispatch and estimates connectedness.
4. `texasgrid.evidence` rebuilds the evidence corpus.
5. `texasgrid.figures` regenerates all research figures.

Stop a serving application before rebuilding its research snapshot. A pipeline status file records running, failed and complete builds.

Browser checks use requirements-dev.txt (Playwright) and Chrome or Chromium, as described above. The video in `submission/` combines the team's recorded narration with the final slides and a browser recording of the dashboard. The pipeline does not rebuild it.

## Local language model

The numerical study and dashboard use their archived artifacts independently of the generation server. The evidence assistant serves cited extracts whenever that server is unavailable.

The full local project directory includes a CPU llama.cpp runtime and Qwen2.5-1.5B Instruct Q4_K_M weights. START_LLM.cmd starts it on 127.0.0.1 port 8766. The repository excludes the large third-party weights and runtime. To install them after cloning this repository, use the official Qwen GGUF model and llama.cpp Windows runtime linked in THIRD_PARTY.md, placing the model in `models/` and the runtime in `runtime/llama/`. An OpenAI-compatible local endpoint can also be set with TEXASGRID_LLM_URL.

The supplied evaluation records 30 authored questions, 26 answerable questions, four abstentions and eight local generation cases. Inspect `results/evidence_evaluation.json` for raw and guarded responses. Numeric and citation guards have limited semantic coverage.

After starting the local model server, repeat the generation experiment with `python -m texasgrid.evidence --evaluate`. The default numeric pipeline preserves the recorded generation evaluation.

## Collect live observations

```powershell
.\.venv\Scripts\python.exe -m texasgrid.stream --reports 128
.\.venv\Scripts\python.exe -m texasgrid.stream --watch --interval 60
```

The first command initializes roughly 32 hours of 15-minute reports. The second polls at most once per minute. Each report is archived by document ID and consumed in a SQLite transaction. The primary key includes mode, timestamp, point and type. Repeating a report leaves identical observations unchanged. Revised values update their source receipt.

## Node price archive

ERCOT lists each 15-minute settlement-point report for about seven days, and each report holds about 1,150 prices, most of them for resource nodes. After that, ERCOT offers them only through its Public API archive, which needs an account (see the end of this section). The archived reports in `data/raw/live/` are therefore the project's own copy of the node prices for the captured periods.

```powershell
.\.venv\Scripts\python.exe -m texasgrid.nodes --capture
.\.venv\Scripts\python.exe -m texasgrid.nodes
```

The first command downloads every listed report that is not archived yet and then exports it. CAPTURE_NODES.cmd on Windows and `bash capture_mac.sh` on macOS or Linux run this command from the project folder. Running it at least once a week keeps the archive continuous. A download is stored only when it is a complete zip file. The capture ends with the line `Done. Every listed report is in the archive.` When listed reports could not be downloaded, it says how many and ends with exit code 2, and the next run fetches only those. A capture changes only the project folder it runs in. The second command only exports the reports that are already archived. The export writes one Parquet file per Central-time day to `data/processed/nodes/` and records the exported reports in `manifest.json`. It parses each report once, keeps one row per timestamp, point and type, and leaves the files unchanged when it is repeated. Every live poll runs the same export, and a lock file keeps two programs from exporting at the same time. A poll never removes an archived report.

When a day file is missing, the next export restores it from the archived reports and leaves the other days unchanged. `python -m texasgrid.nodes --rebuild` writes every day file again. It changes nothing and reports the count when exported reports are missing from `data/raw/live/` or cannot be read there, because a rebuild would drop their prices.

At the last commit the archive held 3,789 reports and 4,355,399 rows, without a gap from November 6, 2026, 12:45 PM to the end of December 15 (Central time). The Node prices view shows the current count. The 1,758 reports from November 7, 8:45 PM to November 25, 11:45 PM and from December 7, 7:15 PM to 11:45 PM were not captured before ERCOT removed them from its public list. They were downloaded on December 16, 2026 from ERCOT's Public API archive (report NP6-905-CD) with `tools/backfill_node_archive.py`. The script needs an ERCOT API Explorer account with the Public API subscription, and it asks for the account's email, password and Primary key. `python3 tools/backfill_node_archive.py --save-to data/raw/live --dry-run` first lists the reports of these two stretches that `data/raw/live/` does not hold. With the committed archive there are none, and it stops there. When some are missing, it signs in and checks what ERCOT has without downloading anything. Without `--dry-run` it downloads them, and `python -m texasgrid.nodes` then exports them. `--from` and `--to` select other stretches, and `--help` lists every option. The script keeps a log of its downloads (`download_log.tsv`) and ERCOT's raw replies (`_received/`) in the save folder. Git and the packaging script leave both out.

## Research protocol

- The central study uses July 1 through October 31 in 2023-2026, with 2,952 hours per year.
- The price lake retains LZ and LZEW as distinct products. The 15-node network uses standard LZ records.
- EIA hour-ending times are reduced by an hour before joining UTC interval starts. Missing historical battery dispatch remains missing.
- September generator-inventory vintages provide 3,156.4, 5,707.4, 10,977.1 and 19,194.6 MW of ERCO battery nameplate capacity.
- Matched comparisons use net-load quintile, 5°C temperature bin, three-hour block and month. Intervals use 300 resamples of local days.
- The risk model uses 2023-2024 for training, 2025 for selection, and 2026 for temporal testing. A one-hour publication buffer excludes current-hour prices. The fitted model and protocol are in `results/`.
- Storage dispatch uses 1 MW power, 2 or 4 MWh capacity and 85% round-trip efficiency, with empty daily endpoints. Mixed-integer mode constraints correct relaxation schedules that cycle simultaneously.
- The price network uses order-2 VARs on transformed price changes and a 24-hour generalized variance decomposition.

The report explains market-design confounding, common-support restrictions, preliminary inventory vintages, the 31-event forecast test sample, low alert recall, price revisions, mechanical connectedness and limitations of the evidence assistant.

## Files

| Location | Contents |
|---|---|
| submission/ | Report, proposal slides, final slides (PDF and PowerPoint), live-demo script, narrated video, subtitles and transcript, in the repository only. The source ZIP is not stored in the repository and leaves this folder out: `python tools/package_project.py` builds it (about 187 MB) |
| src/texasgrid/ | Downloading, ETL, experiments, storage, graph, evidence, ingestion and web API |
| web/index.html | Local dashboard without a frontend build step |
| data/raw/ | Frozen bulk downloads, metadata and captured live reports |
| data/processed/ | Compressed study and price partitions, and daily node-price partitions in `nodes/` |
| results/ | Tables, fitted model, protocols, figures, evaluations and screenshots |
| tests/ | Thirty-three regression checks on identified scientific, ingestion and node-archive failure modes |
| report/ | IEEE report source (`TexasGrid_IEEE.tex`, `references.bib`, the architecture figure) and the numbers and figures that `tools/build_report.py` generates |
| tools/ | Report and presentation generation, browser checks, API timing (`measure_api.py`), node-archive backfill and packaging |
| setup_mac.sh, start_mac.sh | Installation and start scripts for macOS and Linux |
| capture_mac.sh, CAPTURE_NODES.cmd | Download the listed node reports that are not archived yet |
| project.json | Editable author names, UNI and project metadata |

## Attribution

The implementation uses the MIT license. Data and model attributions are listed in THIRD_PARTY.md. OpenAI Codex and Anthropic Claude Code assisted with implementation, analysis execution and writing. The final experiments were run against the archived official sources. The video narration was recorded by the three team members over an actual recording of the application.
