"""RunPod stock grid: stockStatus (High/Medium/Low/None) and lowest price per GPU type x gpuCount x cloud.
RunPod exposes no offer ids or counts publicly (maxUnreservedGpuCount etc. return null), so this is a
scarcity index only, not fill detection."""
import json
from common import session, fetch, write_rows, log_run, utcnow, core

COUNTS = [1, 2, 4, 8]

def collect(ts=None):
    ts = ts or utcnow(); s = session(); rows = []; errs = []
    for secure in (True, False):
        for n in COUNTS:
            q = {"query": "query { gpuTypes { id displayName lowestPrice(input:{gpuCount:%d, secureCloud:%s}){ uninterruptablePrice minimumBidPrice stockStatus } } }" % (n, "true" if secure else "false")}
            try:
                r = fetch(s, "runpod_stock", "https://api.runpod.io/graphql", ts, method="POST", data=json.dumps(q), headers={"Content-Type": "application/json"})
                for g in r.json()["data"]["gpuTypes"]:
                    lp = g.get("lowestPrice") or {}
                    if lp.get("stockStatus") is None and lp.get("uninterruptablePrice") is None: continue
                    rows.append({"snap_utc": ts.isoformat(), "gpu_type": g["id"], "gpu_model": core.canon_gpu(f"{g['id']} {g['displayName']}"),
                                 "cloud": "secure" if secure else "community", "gpu_count": n, "stock": lp.get("stockStatus"),
                                 "price_per_gpu": (lp["uninterruptablePrice"] / n) if lp.get("uninterruptablePrice") else None,
                                 "bid_per_gpu": (lp["minimumBidPrice"] / n) if lp.get("minimumBidPrice") else None, "raw_ref": r.raw_ref})
            except Exception as ex:
                errs.append(f"{secure}/{n}: {ex}")
    write_rows("runpod_stock", "runpod_stock", rows, ts)
    log_run("runpod_stock", ts, "ok" if rows and not errs else ("partial" if rows else "error"), len(rows), "; ".join(errs))
    return rows, errs

if __name__ == "__main__":
    rows, e = collect()
    for r in rows:
        if r["gpu_model"] in ("H100_SXM", "H200", "B200", "B300"): print(r["gpu_model"], r["cloud"], r["gpu_count"], r["stock"], r["price_per_gpu"])
    print(len(rows), e)
