"""Step 1 - download NASA FIRMS active-fire detections for a bounding box.

Two ways to get the data (pick one):

A) Archive download (recommended for multi-year studies, one request):
   https://firms.modaps.eosdis.nasa.gov/download/  -> "Create New Request",
   draw/enter the bounding box, pick VIIRS S-NPP (375 m), VIIRS NOAA-20 and
   MODIS (C6.1), date range, CSV. You get an email with zip files. Unzip them
   into data/firms/ and skip this script. Archive ("SP", standard processing)
   files contain the `type` column (0 = presumed vegetation fire,
   2 = other static land source, 3 = offshore), which build_candidates uses.

B) This script, using the FIRMS area API with your own MAP_KEY
   (free: https://firms.modaps.eosdis.nasa.gov/api/map_key/). The API returns
   at most a few days per call, so it loops in chunks. Respect the per-key
   transaction limit; the script sleeps between calls.

    python data_pipeline/fetch_firms.py --key YOUR_MAP_KEY \
        --bbox 35.0,47.5,38.5,50.0 --start 2022-03-01 --end 2024-02-29

bbox = west,south,east,north (the default is a placeholder region in eastern
Ukraine; choose your own study area and justify it in the paper).
"""
import argparse
import io
import os
import time
from pathlib import Path

import pandas as pd
import requests

SOURCES = ["VIIRS_SNPP_SP", "VIIRS_NOAA20_SP", "MODIS_SP"]
URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/{src}/{bbox}/{days}/{date}"

ap = argparse.ArgumentParser()
ap.add_argument("--key", default=os.environ.get("FIRMS_MAP_KEY"))
ap.add_argument("--bbox", default="35.0,47.5,38.5,50.0")
ap.add_argument("--start", required=True)
ap.add_argument("--end", required=True)
ap.add_argument("--chunk-days", type=int, default=5, help="days per API call (API maximum may change; 5 is safe)")
ap.add_argument("--sources", default=",".join(SOURCES))
ap.add_argument("--out", default="data/firms")
ap.add_argument("--sleep", type=float, default=1.5)
a = ap.parse_args()
assert a.key, "pass --key or set FIRMS_MAP_KEY"

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
for src in a.sources.split(","):
    frames = []
    day = pd.Timestamp(a.start)
    end = pd.Timestamp(a.end)
    while day <= end:
        n = min(a.chunk_days, (end - day).days + 1)
        url = URL.format(key=a.key, src=src, bbox=a.bbox, days=n, date=day.strftime("%Y-%m-%d"))
        for attempt in range(4):
            r = requests.get(url, timeout=120)
            body = r.text.strip()
            # A good answer is a CSV (header present even with no detections) or an empty body.
            # Anything else, e.g. a quota or key message returned with HTTP 200, is an error and
            # must not be mistaken for "no fires that day".
            if r.status_code == 200 and (body == "" or "latitude" in body[:300].lower()):
                break
            time.sleep(10 * (attempt + 1))
        else:
            raise RuntimeError(f"{src} {day.date()}: HTTP {r.status_code} {r.text[:200]}")
        if r.text.strip() and "latitude" in r.text[:200]:
            frames.append(pd.read_csv(io.StringIO(r.text)))
        print(f"{src} {day.date()} +{n}d  rows so far: {sum(len(f) for f in frames)}")
        day += pd.Timedelta(days=n)
        time.sleep(a.sleep)
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    df["source"] = src
    df.to_csv(out / f"{src}.csv", index=False)
    print(f"wrote {out / f'{src}.csv'} ({len(df)} detections)")
