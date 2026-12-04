"""Vast.ai occupancy snapshot. Queries every listed offer, both rentable=True and rentable=False
(the public bundles API returns occupied machines' offers with rentable=False), and reduces them to
one row per physical GPU (gpu_ids are stable host-side GPU ids). A GPU is 'free' if it is in any
rentable offer; otherwise 'occupied' (rented, or listed-but-unavailable). Results >=64 are split by
num_gpus to get under the API's 64-row cap."""
import json, urllib.parse
from common import session, fetch, write_rows, log_run, utcnow, core

GPUS = ["H100 SXM", "H100 PCIE", "H100 NVL", "H200", "H200 NVL", "B200", "B300", "GB300", "GB200", "GH200",
        "A100 SXM4", "A100 PCIE", "A100X", "L40S", "RTX PRO 6000 S", "RTX PRO 6000 WS", "RTX 6000Ada",
        "RTX A6000", "RTX 5090", "RTX 4090"]
CAP = 64
SPLITS = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16]
URL = "https://console.vast.ai/api/v0/bundles/?q="

def _q(s, ts, g, rentable, n=None):
    q = {"gpu_name": {"eq": g}, "rentable": {"eq": rentable}, "type": "on-demand", "limit": 500}
    if rentable: q["rented"] = {"eq": False}
    if n is not None: q["num_gpus"] = {"eq": n}
    r = fetch(s, "vast_occ", URL + urllib.parse.quote(json.dumps(q)), ts)
    return r.json().get("offers", [])

def offers_for(s, ts, g, rentable):
    o = _q(s, ts, g, rentable); trunc = False
    if len(o) >= CAP:
        o = []
        for n in SPLITS:
            part = _q(s, ts, g, rentable, n); o += part
            trunc |= len(part) >= CAP
    return o, trunc

DC_GPUS = ["H100 SXM", "H100 PCIE", "H100 NVL", "H200", "H200 NVL", "B200", "B300", "GB300", "GB200", "A100 SXM4", "A100 PCIE", "L40S", "RTX PRO 6000 S"]

def collect(ts=None, gpus=None):
    ts = ts or utcnow(); s = session(); rows = []; errs = []
    for g in (gpus or GPUS):
        try:
            free, t1 = offers_for(s, ts, g, True)
            occ, t2 = offers_for(s, ts, g, False)
        except Exception as ex:
            errs.append(f"{g}: {ex}"); continue
        per = {}
        for o, rentable in [(x, True) for x in free] + [(x, False) for x in occ]:
            n = o.get("num_gpus") or 1; ids = o.get("gpu_ids") or []
            if not ids or not o.get("dph_total"): continue
            pg = o["dph_total"] / n
            for gid in ids:
                k = (o["machine_id"], gid)
                d = per.setdefault(k, {"snap_utc": ts.isoformat(), "gpu_name": o.get("gpu_name") or g,
                    "gpu_model": core.canon_gpu((o.get("gpu_name") or g) + (" 40GB" if "A100" in g and (o.get("gpu_ram") or 0) < 50000 else "")),
                    "machine_id": o["machine_id"], "host_id": o.get("host_id"), "gpu_id": gid, "free": False,
                    "ask_per_gpu": pg, "ask_1gpu": None, "min_bid_per_gpu": None, "geolocation": o.get("geolocation"),
                    "verification": o.get("verification"), "reliability": o.get("reliability2"),
                    "machine_end_date": o.get("end_date"), "truncated": bool(t1 or t2)})
                d["free"] |= rentable
                d["ask_per_gpu"] = min(d["ask_per_gpu"], pg)
                if n == 1: d["ask_1gpu"] = o["dph_total"]
                if o.get("min_bid"):
                    b = o["min_bid"] / n
                    d["min_bid_per_gpu"] = b if d["min_bid_per_gpu"] is None else min(d["min_bid_per_gpu"], b)
        rows += list(per.values())
    write_rows("vast_occ", "vast_occ" if gpus is None else "vast_occ_dc", rows, ts)
    log_run("vast_occ", ts, "ok" if rows and not errs else ("partial" if rows else "error"), len(rows), "; ".join(errs))
    return rows, errs

if __name__ == "__main__":
    import sys; sys.path.insert(0, ".")
    rows, errs = collect(gpus=DC_GPUS if "--dc" in sys.argv else None)
    import collections
    c = collections.Counter((r["gpu_model"], r["free"]) for r in rows)
    for k in sorted(c): print(k, c[k])
    print("errors:", errs)
