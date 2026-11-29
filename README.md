# Petrov Layer

Code for "Not Observed Is Not Calm: Where Open Sensors Go Blind and How to Verify Alerts for C2" by Maria-Theodora Folina and Konstantinos Folinas (ICMCIS 2027, submitted).

`petrov/` is the model and the checks, `data_pipeline/` builds the alerts and the labels, and `scripts/` has the analyses and the figures. `preregistrations/` has the analysis plans. Each was written before its analysis was run, and the results were added at the end. The hashes taken before each run are in `runs/`, and HASHES.md explains the few that no longer match.

To try it without downloading anything:

    pip install -r requirements.txt
    python scripts/make_synthetic.py
    python scripts/run_experiment.py --data data/synthetic_alerts.csv --out runs/synthetic

There is no data in the repository. DATA.md says where to get it and HOWTO.md how to run the real analyses. ACLED data can't be shared, so those parts need your own ACLED access.

The viewer we used for the human label check is at https://doi.org/10.5281/zenodo.24503805.

MIT licence.
