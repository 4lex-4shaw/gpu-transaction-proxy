"""Ornn OCPI (transaction-based, volume-weighted settled index) via Ornn's free no-key JSON:
 - daily settle history (public 3 months): data.ornn.com/api/public-index/gpu/<GPU>/index-history
 - intraday live value: api.ornnai.com/api/gpu/<GPU>
Not individual trade prints (those are behind paid tiers), but built from executed deals."""
import urllib.parse
from common import session, fetch, write_rows, log_run, utcnow, core

GPUS = ["H100 SXM", "H200", "B200", "B300", "A100 SXM4", "RTX 5090", "RTX PRO 6000 WS"]

def collect(ts=None):
    ts = ts or utcnow(); s = session(); rows = []; errs = []
    for g in GPUS:
        q = urllib.parse.quote(g)
        try:
            r = fetch(s, "ornn_txn", f"https://api.ornnai.com/api/gpu/{q}", ts)
            d = r.json().get("data") or {}
            rows.append({"snap_utc": ts.isoformat(), "kind": "live", "gpu_name": g, "gpu_model": core.canon_gpu(g),
                         "as_of_utc": d.get("last_updated"), "usd_per_gpu_hr": d.get("index_value"), "raw_ref": r.raw_ref})
        except Exception as ex: errs.append(f"live {g}: {ex}")
        try:
            r = fetch(s, "ornn_txn", f"https://data.ornn.com/api/public-index/gpu/{q}/index-history", ts)
            for p in r.json().get("data", []):
                rows.append({"snap_utc": ts.isoformat(), "kind": "settle", "gpu_name": g, "gpu_model": core.canon_gpu(g),
                             "as_of_utc": p.get("timestamp"), "usd_per_gpu_hr": p.get("index_value"), "raw_ref": r.raw_ref})
        except Exception as ex: errs.append(f"hist {g}: {ex}")
    write_rows("ornn_index", "ornn_txn", rows, ts)
    log_run("ornn_txn", ts, "ok" if not errs else ("partial" if rows else "error"), len(rows), "; ".join(errs))
    return rows, errs

if __name__ == "__main__":
    rows, e = collect()
    import collections
    print(collections.Counter((r["gpu_name"], r["kind"]) for r in rows)); print([r for r in rows if r["kind"] == "live"]); print(e)
