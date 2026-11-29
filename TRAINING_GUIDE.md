# Training guide: from synthetic sanity check to paper results

Deadline: **18 December 2026** (EasyChair, IEEE format, 6–10 pages).
All commands are run from the `petrov-layer-icmcis2027/` folder.

---

## 0. Setup (once, ~15 min)

```bash
python -m venv .venv
```
```bash
.venv\Scripts\activate
```
```bash
pip install -r requirements.txt
```

A GPU is **not needed**. Each ensemble member has about 30k parameters, and a full five-member ensemble trains in ~4 minutes on your laptop CPU. Don't spend time on CUDA.

---

## 1. Phase 0: synthetic sanity check (today, 10 min)

```bash
python scripts/make_synthetic.py
```
```bash
python scripts/run_experiment.py --data data/synthetic_alerts.csv --out runs/synthetic
```
```bash
python scripts/make_figures.py --run runs/synthetic --obs data/synthetic_cell_month_obs.csv
```

### What the training log means
- `seed 3 epoch 12 train 0.61 val 0.43`: one ensemble member's loss. The training loss stays higher than the validation loss because training uses label smoothing and hides random sensors (modality dropout). That gap is expected, not a bug.
- Training stops when validation loss hasn't improved for `patience` epochs, and the best checkpoint is kept.
- `temperature = 0.85`: calibration factor fitted on validation. Below 1 means the raw ensemble was *under*-confident; above 1 means over-confident.

### What to open afterwards
| File | What to check |
|---|---|
| `table_clean.csv` | macro-F1, ECE (calibration error, lower is better), escalation FAR / recall |
| `table_faults.csv` | the core result: escalation false-alarm rate under each fault |
| `evidence_records.jsonl` | open one record and read it as an analyst would; is every field meaningful? |
| `figures/*.png` | operating curves, faults, reliability, attention, observability |

### How to read the key numbers
- **Escalation false-alarm rate (FAR):** the share of *non-conflict* alerts that reach `CORROBORATED_CONFLICT_INDICATOR`. This is the 1983 failure mode. It is your headline metric.
- **Escalation recall:** the share of conflict alerts that get escalated. The Petrov Layer is deliberately conservative here. Alerts it doesn't escalate are **held** as `UNCORROBORATED_CONFLICT_INDICATOR` or `INSUFFICIENT_OBSERVABILITY`, not thrown away. Say this explicitly in the paper.
- **The recall ceiling** (~49% on synthetic data): an alert can only be escalated if ≥2 independent sensors saw an event, so recall can never exceed the share of conflict alerts that were observable by two sensors. That is a finding about observation, not a weakness of the model. Compute it for the real data:
  ```python
  import pandas as pd, json, sys; sys.path.insert(0, ".")
  from petrov.rules import corroboration
  df = pd.read_csv("data/real_alerts.csv"); cfg = json.load(open("configs/default.json"))
  c = corroboration(df[df.label == 2], cfg["rules"])
  print("share of conflict alerts with >=2 corroborating sensors:", (c.n_corroborating >= 2).mean())
  ```

---

## 2. Phase 1: real data (week 1–2, mostly waiting on downloads)

### 2.1 Pick and freeze the study area
Pick one oblast-sized box with conflict activity, agriculture **and** wildfires, so that all three classes appear. Suggested period: 2022-03-01 → 2024-02-29, i.e. two full fire seasons and two winters, the winters being when observability is worst. **Write the box and period into the paper now and don't change them after seeing results.**

### 2.2 FIRMS (thermal)
Use the archive download for multi-year data: https://firms.modaps.eosdis.nasa.gov/download/
- Request **VIIRS S-NPP**, **VIIRS NOAA-20** and **MODIS C6.1**, as CSV, for your box and period.
- Use *standard processing* (archive) data, not NRT. Only the archive files contain the `type` column that the labelling needs.
- Unzip everything into `data/firms/`.

Alternative: use `data_pipeline/fetch_firms.py` with your own MAP_KEY.

```bash
python data_pipeline/build_candidates.py --firms data/firms --out data/candidates.csv
```
Check: the number of candidates (expect tens of thousands) and the date range it prints.

### 2.2b Lead-in and LABEL FIRST (do this before Earth Engine)
Two changes to the order above, found in the pipeline review:

1. **Lead-in for persistence.** Request FIRMS from **30 days before** the study start (e.g. 2022-01-30 for a 2022-03-01 start) and build candidates with
   ```bash
   python data_pipeline/build_candidates.py --firms data/firms --keep-from 2022-03-01 --out data/candidates.csv
   ```
   Otherwise `viirs_persist_30d` is biased low for the first month. The script now stops if the FIRMS `type` column is missing.
2. **Label before you export.** Do section 2.4 (ACLED) first, then
   ```bash
   python data_pipeline/label_preview.py --candidates data/candidates.csv --acled data/acled_ukraine.csv
   ```
   It prints class counts for several radius settings and by month, and writes `data/candidates_labelled.csv`. **Check the environmental-fire count here.** That class requires no conflict event within 25 km and 3 days, so in an active war zone it can be tiny and come only from quiet places and periods. If it is under about 500, enlarge the box or period, or shrink `--r-clear` / `--dt-clear`, and write the choice into the paper. Use the labelled file for the Earth Engine export (2.3) and pass it to `assemble.py --candidates`. This usually halves the Earth Engine workload.

### 2.3 Google Earth Engine (optical, radar, CO, weather, land cover)
1. Register a noncommercial project at https://code.earthengine.google.com/register.
2. Run these once:
   ```bash
   pip install earthengine-api
   ```
   ```bash
   earthengine authenticate
   ```
3. Start the exports:
   ```bash
   python data_pipeline/gee_features.py alerts --project YOUR_PROJECT --candidates data/candidates.csv
   ```
   ```bash
   python data_pipeline/gee_features.py observability --project YOUR_PROJECT --candidates data/candidates.csv
   ```
4. Watch the tasks at https://code.earthengine.google.com/tasks. Expect **hours, maybe a day** for ~50k alerts. Start this the moment candidates exist.
5. If a chunk fails with "computation timed out" or "memory limit", rerun with `--chunk 500`.
6. Download the CSVs from Drive folder `petrov_layer/` into `data/gee/`.

**Do this first:** run on 200 candidates (`head -201 data/candidates.csv > data/cand_small.csv`). Download that result and check that the columns are not all empty *before* launching the full job. Wrong band names or windows show up as empty columns.

### 2.4 ACLED (weak labels)
Create a research account at https://acleddata.com, then use the Data Export Tool to download your country and period as CSV into `data/acled_ukraine.csv`. Read their terms: attribution is required and you may not redistribute the raw file. Never commit it to a public repository.

### 2.5 Assemble
```bash
python data_pipeline/assemble.py --acled data/acled_ukraine.csv --out data/real_alerts.csv
```
Check what it prints:
- **Class counts.** If `conflict_related` is under ~500, widen `--r-conflict` to 10 km or enlarge the area.
- **Availability.** Expect optical to be clearly lower in winter. If optical availability is near 0 or 1 everywhere, something is wrong.
- **Unlabelled share.** It's normal for it to be large. Report it.

Plot the labelled alerts on a map (e.g. with QGIS) and eyeball it. Conflict labels should cluster along the front, and environmental labels should sit on farmland in spring and late summer.

---

## 3. Phase 2: train on real data (week 3)

For real data, use a **temporal hold-out** on top of the spatial blocks, which reviewers will ask about. Copy the config:
```bash
copy configs\default.json configs\real.json
```
In `configs/real.json`, set `"temporal_holdout_from": "2023-09-01"`. Training then uses only data before that date, and everything after is test.

```bash
python scripts/run_experiment.py --data data/real_alerts.csv --config configs/real.json --out runs/real_v1 --ablations
```
```bash
python scripts/make_figures.py --run runs/real_v1 --obs data/real_cell_month_obs.csv
```

### If results look bad
| Symptom | Likely cause | What to try |
|---|---|---|
| val loss rises from epoch 1 | learning rate too high / tiny data | `lr` 0.001, `hidden` 32 |
| all predictions one class | severe imbalance or broken labels | check class counts; check `label_rule` column |
| ECE > 0.1 after calibration | val split too small or unrepresentative | larger `val_frac`; check the val class balance |
| GBT clearly beats the Petrov Layer on clean macro-F1 | fine and expected on tabular data | your claim is about *escalation under faults* and *calibration*, not raw F1 |
| AUROC near 0.5 | features empty / not joined | check `data/real_alerts.csv` columns for NaN share |

---

## 4. Phase 3: tune without cheating (week 3)

The decision thresholds in `configs/*.json → decision` and `rules` are choices. Tune them **on the validation split only**. `--load` reuses the trained model, so each try takes seconds:

```bash
python scripts/run_experiment.py --data data/real_alerts.csv --config configs/real.json --out runs/real_tune --load runs/real_v1/model.pt --eval-split val
```

What to tune, in order:
1. `rules.dnbr_thr`, `dvv_thr` and `co_thr`: per-sensor "event observed" thresholds. Set each so that roughly 80–90% of *environmental* alerts with clear optical data count as optical-positive (burn scars should be visible).
2. `decision.max_single_source_dependence`: lower means stricter against spoofing and lower recall.
3. `decision.p_escalate`: pick an operating point from the validation operating curve, for example the point where FAR ≤ 2%.

Then **freeze `configs/real.json`** and run once with `--eval-split test`. That run is your paper result. If you change anything after looking at the test results, say so in the paper.

---

## 5. Phase 4: the experiments the paper needs (week 4)

| Experiment | How | Goes into |
|---|---|---|
| Main result | `runs/real_v1` (frozen config, test split) | Tables clean + faults, Fig. operating curves |
| Seeds | rerun with `"seed": 1` and `2` in copies of the config; report mean ± sd | error bars |
| Ablations | `--ablations` flag (no modality dropout); no-checks and no-dependence are automatic | ablation rows |
| Label sensitivity | `assemble.py --r-conflict 10 --out data/real_alerts_r10.csv`, rerun | 1 sentence + footnote |
| Observability audit | `make_figures.py --obs data/real_cell_month_obs.csv` | Fig. observability, the "Z%" in the abstract |
| Example record | pick one clean and one spoofed record from `evidence_records.jsonl` | listing in Sec. IV |

Export to the paper (never copy numbers by hand):
```bash
python scripts/export_paper_assets.py --run runs/real_v1 --tag real
```
Then in `paper/main.tex`, switch `syn_` figures to `real_` and `\input{tables/real_clean.tex}`.

---

## 6. Pitfalls reviewers will catch

- **Location leakage.** Never add lat/lon or distance-to-front as features. The model would learn where the war is instead of what a fire looks like. The current feature set has no location; keep it that way.
- **Spatial or temporal leakage.** Never use a random row split. The block split and temporal hold-out are already implemented, so use them.
- **The label–feature overlap.** `static_or_artefact` labels come from the FIRMS `type` column, and `viirs_persist_30d` is correlated with it. That is legitimate, because recurrence is real evidence, but say it, so it doesn't look like leakage.
- **Weak labels are not ground truth.** Write "co-located with a reported conflict event", never "caused by conflict".
- **Synthetic spoofing is not real deception.** Present it as a stress test of the decision logic, not as proof of adversarial robustness. Report the two-sensor spoof result honestly: it is a limitation, and stating it makes the paper stronger.
- **Calibration claims.** ECE is computed on test data, with the temperature fitted on validation. Never fit on test.

---

## 7. Timeline (from 7 Nov 2026)

| Week | Dates | Goal |
|---|---|---|
| 1 | 7–13 Nov | Synthetic run understood · area/period frozen · FIRMS + ACLED downloaded · GEE test on 200 alerts |
| 2 | 14–20 Nov | Full GEE export · assemble · label sanity map · **write Intro + Military Rationale + Related Work** |
| 3 | 21–27 Nov | real_v1 training · tune on val · freeze config · write Method |
| 4 | 28 Nov–4 Dec | Test run · seeds · ablations · label sensitivity · figures/tables exported |
| 5 | 5–11 Dec | Results + Discussion · architecture diagram · full draft · ask one person to read it |
| 6 | 12–18 Dec | Cut to ≤10 pages · check refs · similarity check vs your concept note · **submit by 16 Dec** (buffer) |

Submission checklist:
- [ ] Author name, affiliation (**DUTh, Greece**) and email in the PDF
- [ ] Acknowledgment sentence copied verbatim from the CfP (already in `main.tex`)
- [ ] Early-career award: note in your bio that you are under 37 at presentation
- [ ] No red TODOs (search `todo`) · `\nocite{*}` removed
- [ ] All text rewritten relative to the Petrov Layer concept note (similarity check), which is cited
- [ ] Public Release: open data only, no sensitive locations highlighted beyond what ACLED already publishes
