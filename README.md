# Petrov Layer

Code for the paper "Not Observed Is Not Calm: Where Open Sensors Go Blind and How to Verify Alerts for C2" (Folina and Folinas, ICMCIS 2027, submitted).

The paper looks at satellite fire alerts in Ukraine and asks how often the sensors could actually have seen what happened on the ground.

## Folders

- `petrov/` the model and the checks
- `data_pipeline/` building the alerts and labels
- `scripts/` the analyses and figures in the paper
- `preregistrations/` the analysis plans, written before each analysis was run, with the results added after
- `runs/` file hashes recorded before each pre-registered run

## Running it

    pip install -r requirements.txt
    python scripts/make_synthetic.py
    python scripts/run_experiment.py --data data/synthetic_alerts.csv --out runs/synthetic

This runs on made-up data. For the real data see `TRAINING_GUIDE.md` and `DATA.md`.

## Data

No data is included. Most of it is public (see `DATA.md`). The ACLED data can't be shared under ACLED's terms, so you need your own ACLED access for those parts. The answers from the human label check are not included either.

Some of the recorded hashes no longer match: four plans had their results added afterwards, and a few scripts were fixed after their hash was taken (listed in `runs/HASHES_NOTE.md`).

## Also

The tool used for the human label check: https://doi.org/10.5281/zenodo.24503805

## Licence

MIT
