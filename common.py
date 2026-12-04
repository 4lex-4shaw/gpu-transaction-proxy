"""Shared helpers for the txn (transaction-proxy) pipeline. Append-only: raw responses are
gzip-archived under txn/data/raw/<source>/<YYYY-MM-DD>/<HHMMSSZ>_<sha10>.<ext>.gz and never
overwritten; tabular rows are written as new parquet files under txn/data/<table>/date=YYYY-MM-DD/."""
from __future__ import annotations
import gzip, hashlib, json, os, sys, time, datetime as dt
from pathlib import Path
import requests

TXN = Path(__file__).resolve().parent
# Root of the NVDA offer tracker whose append-only snapshots (data/raw/vast, data/raw/shadeform, data/obs) the
# inferred-fills and comparison steps read (read-only). Override with NVDA_TRACKER_ROOT; collectors work without it.
NVDA = Path(os.environ.get("NVDA_TRACKER_ROOT", str(TXN.parent)))
import gpucanon as core  # noqa: E402  (vendored canon_gpu + UA)

DATA = Path(os.environ.get("TXN_DATA", str(TXN / "data")))
RAW = DATA / "raw"
UA = core.UA

def utcnow():
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0)

def session():
    s = requests.Session(); s.headers.update({"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"})
    return s

def archive(source: str, content: bytes, ext: str, ts: dt.datetime) -> str:
    d = RAW / source / ts.strftime("%Y-%m-%d"); d.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(content).hexdigest()[:10]
    base = f"{ts.strftime('%H%M%SZ')}_{h}"
    p = d / f"{base}.{ext}.gz"; i = 1
    while p.exists():
        p = d / f"{base}_{i}.{ext}.gz"; i += 1
    with gzip.open(p, "wb") as f:
        f.write(content)
    return str(p.relative_to(TXN))

def fetch(s, source, url, ts, method="GET", ext="json", timeout=(15, 40), retries=2, **kw):
    last = None
    for a in range(retries):
        try:
            r = s.request(method, url, timeout=timeout, **kw)
            r.raw_ref = archive(source, r.content, ext, ts)
            if r.status_code >= 400:
                raise RuntimeError(f"HTTP {r.status_code} {url[:120]}")
            return r
        except Exception as ex:
            last = ex
            if a + 1 < retries: time.sleep(2 * (a + 1))
    raise last

def write_rows(table: str, source: str, rows: list[dict], ts: dt.datetime, day: str | None = None):
    """Append rows as a new parquet file; never overwrites."""
    import pandas as pd
    if not rows: return None
    day = day or ts.strftime("%Y-%m-%d")
    d = DATA / table / f"date={day}"; d.mkdir(parents=True, exist_ok=True)
    p = d / f"{source}_{ts.strftime('%H%M%SZ')}.parquet"; i = 1
    while p.exists():
        p = d / f"{source}_{ts.strftime('%H%M%SZ')}_{i}.parquet"; i += 1
    df = pd.DataFrame(rows)
    for c in df.columns:
        if df[c].dtype == object and df[c].map(lambda v: isinstance(v, (dict, list))).any():
            df[c] = df[c].map(lambda v: json.dumps(v) if isinstance(v, (dict, list)) else v)
    df.to_parquet(p, index=False)
    return p

def read_table(table: str, days: list[str] | None = None):
    import pandas as pd, glob
    pat = str(DATA / table / "date=*" / "*.parquet")
    fs = sorted(glob.glob(pat))
    if days: fs = [f for f in fs if any(f"date={d}" in f for d in days)]
    if not fs: return pd.DataFrame()
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)

def log_run(source, ts, status, rows, note=""):
    p = DATA / "runs.csv"; p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    with open(p, "a") as f:
        if new: f.write("ts_utc,source,status,rows,note\n")
        f.write(f"{ts.isoformat()},{source},{status},{rows},\"{str(note)[:200].replace(chr(34), chr(39))}\"\n")
