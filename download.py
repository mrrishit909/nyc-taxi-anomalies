"""Step 1: hourly yellow-taxi pickups for New York City, January 2022 to August 2026, and the Central Park daily weather.

    ~/tools/venv/bin/python download.py   -> data/hourly_counts.csv, data/USW00094728.csv.gz, results/pull.json

The trips: the NYC Taxi & Limousine Commission (TLC) Trip Record Data, one yellow-taxi Parquet file per month
(https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page, files on https://d37ci6vzurychx.cloudfront.net/trip-data/). TLC's page states no
licence or restriction on use, only a disclaimer that TLC makes no representations as to the accuracy of the data (collected by the taxi technology providers).
Cite: NYC Taxi and Limousine Commission, Trip Record Data. The files are fetched one month at a time (about 40 to 75 MB each), only the pickup timestamp is read, the
pickups are counted by local clock hour, and the Parquet file is deleted at once: only the counts are kept (data/hourly_counts.csv, one row per
hour, 0 where no trip began; data/months/ holds the per-month counts so an interrupted run resumes). Trips stamped outside the month of their file
(a handful have 2002 or 2008 dates) are counted and dropped. The weather: NOAA GHCN-Daily, Central Park station USW00094728 (NOAA states no licence beyond asking for citation),
used only to label snowy and very wet days. Nothing in data/ is committed; results/pull.json has the sizes, checksums and row counts.
"""
import hashlib
import json
import ssl
import time
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path

import certifi
import pyarrow.compute as pc
import pyarrow.parquet as pq

HERE = Path(__file__).parent
D = HERE / "data"
CTX = ssl.create_default_context(cafile=certifi.where())
TLC = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_{}.parquet"
GHCND = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/by_station/USW00094728.csv.gz"
UA = {"User-Agent": "research-portfolio (Rishit Raj Mathur)"}
START, LAST_MONTH = (2022, 1), (2026, 8)


def fetch(url, path):
    for attempt in range(5):
        try:
            h, n = hashlib.sha256(), 0
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), context=CTX, timeout=120) as r, open(path, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk); h.update(chunk); n += len(chunk)
            return n, h.hexdigest()
        except OSError:
            if attempt == 4: raise
            time.sleep(5 * (attempt + 1))


def months():
    y, m = START
    while (y, m) <= LAST_MONTH:
        yield f"{y}-{m:02d}", y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def one_month(tag, y, m):
    meta_f = D / "months" / f"{tag}.json"
    if meta_f.exists(): return json.loads(meta_f.read_text())
    url, tmp = TLC.format(tag), D / "tmp.parquet"
    nbytes, sha = fetch(url, tmp)
    col = pq.ParquetFile(tmp).read(columns=["tpep_pickup_datetime"]).column(0).combine_chunks()
    lo, hi = datetime(y, m, 1), datetime(y + (m == 12), m % 12 + 1, 1)
    inside = col.filter(pc.and_(pc.greater_equal(col, lo), pc.less(col, hi)))
    counts = pc.value_counts(pc.floor_temporal(inside, unit="hour"))
    rows = {t.as_py().strftime("%Y-%m-%d %H:00"): c.as_py() for t, c in zip(counts.field("values"), counts.field("counts"))}
    meta = {"url": url, "bytes": nbytes, "sha256": sha, "rows": len(col), "rows_in_month": len(inside), "rows_outside_month": len(col) - len(inside),
            "first_pickup_in_month": min(rows), "last_pickup_in_month": max(rows), "counts": rows}
    meta_f.write_text(json.dumps(meta)); tmp.unlink()
    return meta


def main():
    (D / "months").mkdir(parents=True, exist_ok=True); (HERE / "results").mkdir(exist_ok=True)
    info = {"pulled": date.today().isoformat(), "files": {}}
    allc = {}
    for tag, y, m in months():
        meta = one_month(tag, y, m)
        allc.update(meta.pop("counts")); info["files"][f"yellow_tripdata_{tag}.parquet"] = meta
        print(tag, meta["rows"], meta["rows_outside_month"], meta["last_pickup_in_month"], flush=True)
    t, end = datetime(START[0], START[1], 1), datetime(LAST_MONTH[0] + (LAST_MONTH[1] == 12), LAST_MONTH[1] % 12 + 1, 1)
    with open(D / "hourly_counts.csv", "w") as f:
        f.write("hour,pickups\n")
        while t < end:
            k = t.strftime("%Y-%m-%d %H:00"); f.write(f"{k},{allc.get(k, 0)}\n"); t += timedelta(hours=1)
    n, sha = fetch(GHCND, D / "USW00094728.csv.gz")
    info["files"]["USW00094728.csv.gz"] = {"url": GHCND, "bytes": n, "sha256": sha}
    (HERE / "results" / "pull.json").write_text(json.dumps(info, indent=2) + "\n")
    print("trips kept", sum(allc.values()))


if __name__ == "__main__":
    main()
