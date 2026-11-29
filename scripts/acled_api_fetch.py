"""Fetch ACLED event-level data for Ukraine through the ACLED API (run by the account holder, on her own machine).

    python scripts/acled_api_fetch.py            # asks for your myACLED email and password (the password is not shown and is never saved)
    python scripts/acled_api_fetch.py --test     # only checks what the account may download (1 row), then stops

Writes data/acled/ukraine_events.csv (kept private: not part of the code release; ACLED terms apply).
Date range fixed by PREREGISTRATION_acled.md: 2021-01-01 to 2025-11-23 (the Research level excludes the most recent 12 months).
"""
import csv
import getpass
import json
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "acled"
OUT.mkdir(parents=True, exist_ok=True)
TOKEN_URL = "https://acleddata.com/oauth/token"
DATA_URL = "https://acleddata.com/api/acled/read"
FIELDS = ["event_id_cnty", "event_date", "time_precision", "event_type", "sub_event_type", "latitude", "longitude", "geo_precision", "fatalities", "notes"]
START, END = "2021-01-01", "2025-11-23"
test = "--test" in sys.argv

email = input("myACLED email: ").strip()
password = getpass.getpass("myACLED password (hidden): ")
r = requests.post(TOKEN_URL, data={"username": email, "password": password, "grant_type": "password", "client_id": "acled", "scope": "authenticated"}, timeout=60)
del password
if r.status_code != 200:
    sys.exit(f"Login failed ({r.status_code}): {r.text[:300]}")
tok = r.json()["access_token"]
H = {"Authorization": f"Bearer {tok}"}
params = {"_format": "json", "country": "Ukraine", "event_date": f"{START}|{END}", "event_date_where": "BETWEEN", "fields": "|".join(FIELDS),
          "limit": 1 if test else 5000, "with_total": "true", "cursor": 0}


def get(p):
    for k in range(4):
        x = requests.get(DATA_URL, params=p, headers=H, timeout=180)
        if x.status_code == 200:
            return x.json()
        if x.status_code in (429, 500, 502, 503, 504):
            time.sleep(5 * (k + 1))
            continue
        sys.exit(f"Request failed ({x.status_code}): {x.text[:300]}")
    sys.exit("Request failed after retries")


j = get(params)
print("status:", j.get("status"), "| rows on this page:", len(j.get("data", [])), "| total_count:", j.get("total_count"))
print("restrictions reported by ACLED:", json.dumps(j.get("data_query_restrictions"), indent=1)[:1500])
if test:
    print("first row:", (j.get("data") or [None])[0])
    sys.exit(0)
rows, n = [], 0
while True:
    rows += j.get("data", [])
    n += 1
    print("page", n, "rows so far", len(rows), flush=True)
    nxt = j.get("next_cursor")
    if not nxt:
        break
    params["cursor"] = nxt
    j = get(params)
with open(OUT / "ukraine_events.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
print("saved", len(rows), "events to", OUT / "ukraine_events.csv")
