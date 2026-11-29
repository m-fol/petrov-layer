"""Evidence records: the unit the Petrov Layer hands to a human.

A record is a self-describing JSON object. It states the claim, the
confidence, *why* (which sensors, which confounders), *under what
observation conditions*, and *how to reproduce it* (hashes of the input row,
the model weights, the configuration and the code). Anyone holding the same
data and code can recompute the same record and check the hashes; anyone who
disagrees can point at the specific field they dispute.

Field names loosely follow W3C PROV (entity / activity / wasDerivedFrom).
"""
from __future__ import annotations

import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .schema import CLASSES, MODALITIES, OBSERVABILITY, SENSOR_MODALITIES, SOURCES

SCHEMA_VERSION = "petrov-evidence/0.1"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_json(obj) -> str:
    return sha256_bytes(json.dumps(obj, sort_keys=True, default=_jsonable).encode())


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_hash(ensemble) -> str:
    buf = io.BytesIO()
    torch.save(ensemble.state(), buf)
    return sha256_bytes(buf.getvalue())


def code_hash() -> str:
    pkg = Path(__file__).parent
    h = hashlib.sha256()
    for p in sorted(pkg.glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def _jsonable(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return None if np.isnan(x) else round(float(x), 6)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def _clean(v):
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else round(float(v), 6)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


def build_record(row, pred_i: dict, corr_row, conf_row, obs_score: float, status: str,
                 provenance: dict, fault: str = "clean", dependence=None) -> dict:
    inputs = {c: _clean(row[c]) for m in MODALITIES.values() for c in m}
    inputs.update({c: _clean(row[c]) for c in OBSERVABILITY})
    inputs.update({f"avail_{m}": _clean(row[f"avail_{m}"]) for m in SENSOR_MODALITIES})
    probs = pred_i["probs"]
    att = pred_i["attention"]
    verdict_name = {1: "event_observed", 0: "observed_no_event", -1: "not_observed"}
    return {
        "schema": SCHEMA_VERSION,
        "claim": {
            "alert_id": row["alert_id"], "date": row["date"],
            "location": {"lat": _clean(row["lat"]), "lon": _clean(row["lon"]), "cell_id": _clean(row["cell_id"])},
            "status": status,
            "escalate": status == "CORROBORATED_CONFLICT_INDICATOR",
            "most_likely": CLASSES[int(np.argmax(probs))],
            "probabilities": {c: round(float(p), 4) for c, p in zip(CLASSES, probs)},
        },
        "uncertainty": {
            "total_entropy": round(float(pred_i["total_uncertainty"]), 4),
            "aleatoric": round(float(pred_i["aleatoric"]), 4),
            "epistemic_mutual_information": round(float(pred_i["epistemic"]), 4),
            "observability_score": round(float(obs_score), 4),
        },
        "evidence": {
            "sensors": {m: verdict_name[int(corr_row[m])] for m in SENSOR_MODALITIES},
            "independent_sources_reporting_event": int(corr_row["n_corroborating"]),
            "sources_that_could_observe": int(corr_row["n_observed"]),
            "model_attention": {m: round(float(a), 3) for m, a in zip(MODALITIES, att)},
            "conflict_probability_drop_if_sensor_removed": (
                None if dependence is None else
                {m: round(float(x), 4) for m, x in zip(SENSOR_MODALITIES, dependence)}),
            "confounders": {k: bool(conf_row[k]) for k in conf_row.index if k != "n_confounders"},
        },
        "observation_conditions": {c: _clean(row[c]) for c in OBSERVABILITY},
        "provenance": {
            "entity_input_sha256": sha256_json(inputs),
            "wasDerivedFrom": {m: SOURCES[m] for m in MODALITIES if
                               m not in SENSOR_MODALITIES or int(row[f"avail_{m}"]) == 1},
            "activity": {**provenance, "fault_injected": fault,
                         "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")},
        },
        "inputs": inputs,
        "advisory_notice": ("Advisory decision support only. This record does not identify, "
                            "attribute or target; it states how far the available observations "
                            "support a claim. Human judgement is required for any action."),
    }


def write_jsonl(records, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, default=_jsonable) + "\n")
