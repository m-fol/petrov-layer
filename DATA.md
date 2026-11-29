# Data sources

None of these data are included in the repository. Paths in the scripts expect them under `data/` as described in `TRAINING_GUIDE.md`.

| Source | Used for | Access and terms |
|---|---|---|
| NASA FIRMS (VIIRS S-NPP, VIIRS NOAA-20, MODIS; standard processing) | candidate alerts, thermal features, recurrence | Archive download from https://firms.modaps.eosdis.nasa.gov/download/ (no key needed), or the FIRMS area API with your own MAP_KEY (`data_pipeline/fetch_firms.py`) |
| Copernicus Sentinel-1, Sentinel-2, Sentinel-5P | radar, optical and atmospheric features, observability | Through Google Earth Engine with your own project (`data_pipeline/gee_*.py`); Copernicus data policy |
| ERA5-Land (Copernicus Climate Change Service / ECMWF) | weather features | Through Google Earth Engine |
| ESA WorldCover 10 m 2021 v200 | land cover | Public tiles (CC BY 4.0) |
| UCDP Georeferenced Event Dataset, version 26.1 | weak labels, event-centred audit test, event prior | https://ucdp.uu.se/downloads/ |
| VIINA 2.0 (Zhukov and Ayers) | second event source | https://github.com/zhukovyuri/VIINA, Open Database License (ODbL); contains information from VIINA, which is made available here under the ODbL |
| ACLED | third event source | Requires an ACLED account with event-level access; data may not be redistributed. Export with `scripts/acled_api_fetch.py` (asks for your own credentials; nothing is stored) |
| DeepState map archive (cyterat/deepstate-map-data) | front-line side analysis | https://github.com/cyterat/deepstate-map-data |
| Microsoft Planetary Computer (Sentinel-2 L2A, ESA WorldCover) | images for the audit viewer | Public STAC and data API, no account needed |

Study areas: main box 35.0-38.5 E, 47.5-50.0 N (1 March 2022 to 29 February 2024; forward test to 31 December 2025), southern area 32.0-36.0 E, 45.8-47.5 N, Luhansk 38.5-40.1 E, 48.4-49.8 N, and three fresh boxes (Zaporizhzhia, Azov coast, Mykolaiv) defined in the pre-registrations.
