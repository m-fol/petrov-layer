# Running the real analyses

Get the data first (see DATA.md). Then build the alerts and labels:

    python data_pipeline/build_candidates.py --firms data/firms --keep-from 2022-03-01 --out data/candidates.csv
    python data_pipeline/gee_features.py alerts --project YOUR_PROJECT --candidates data/candidates.csv
    python data_pipeline/gee_features.py observability --project YOUR_PROJECT --candidates data/candidates.csv
    python data_pipeline/assemble.py --candidates data/candidates.csv --gee data/gee --acled data/ucdp_ged.csv --out data/real_alerts.csv

The last step takes the UCDP file even though the option is called `--acled`; the code was first written for ACLED and reads either.

Then train and evaluate:

    python scripts/run_experiment.py --data data/real_alerts.csv --config configs/real.json --out runs/real_v1

Every other analysis in the paper is a script in `scripts/`, and the first lines of each script show how to run it. The figures come from `scripts/make_paper_figures.py`, with the map outlines in `scripts/mapdata/` (Natural Earth, public domain).
