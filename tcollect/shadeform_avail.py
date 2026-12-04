"""Shadeform availability: one row per (cloud, instance_type, region) with available flag and list price.
Stable key = cloud:instance_type:region. Same public endpoint the main tracker uses, archived separately."""
from common import session, fetch, write_rows, log_run, utcnow, core

def parse(j, ts_iso, raw_ref=None):
    rows = []
    for it in j.get("instance_types", []):
        c = it.get("configuration", {}); g = c.get("gpu_type", ""); n = c.get("num_gpus") or 1
        if c.get("gpu_manufacturer") not in (None, "nvidia"): continue
        gr = g + (" PCIe" if c.get("interconnect") == "pcie" and "H100" in g else "") + (f" {c.get('vram_per_gpu_in_gb')}GB" if "A100" in g else "")
        for a in it.get("availability", []):
            rows.append({"snap_utc": ts_iso, "cloud": it.get("cloud"), "instance_type": it.get("cloud_instance_type"),
                         "region": a.get("region"), "gpu_model": core.canon_gpu(gr), "num_gpus": n,
                         "usd_per_gpu_hr": it["hourly_price"] / 100.0 / n, "available": bool(a.get("available")),
                         "key": f"{it.get('cloud')}:{it.get('cloud_instance_type')}:{a.get('region')}", "raw_ref": raw_ref})
    return rows

def collect(ts=None):
    ts = ts or utcnow(); s = session()
    try:
        r = fetch(s, "shadeform_avail", "https://api.shadeform.ai/v1/instances/types", ts)
        rows = parse(r.json(), ts.isoformat(), r.raw_ref)
    except Exception as ex:
        log_run("shadeform_avail", ts, "error", 0, ex); return [], [str(ex)]
    write_rows("shadeform_avail", "shadeform_avail", rows, ts); log_run("shadeform_avail", ts, "ok", len(rows))
    return rows, []

if __name__ == "__main__":
    rows, e = collect(); print(len(rows), sum(r["available"] for r in rows), e)
