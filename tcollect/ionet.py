"""io.net explorer market snapshot (public, no auth): per GPU model list prices and total/hired/idle
device counts. Occupancy signal, not trade prints."""
from common import session, fetch, write_rows, log_run, utcnow, core

def collect(ts=None):
    ts = ts or utcnow(); s = session()
    try:
        r = fetch(s, "ionet", "https://api.io.solutions/v1/io-explorer/network/market-snapshot", ts)
        d = r.json().get("data", [])
    except Exception as ex:
        log_run("ionet", ts, "error", 0, ex); return []
    rows = [{"snap_utc": ts.isoformat(), "hardware_name": x.get("hardware_name"), "gpu_model": core.canon_gpu(x.get("hardware_name") or ""),
             "price": x.get("price"), "baremetal_price": x.get("baremetal_price"), "kubernetes_price": x.get("kubernetes_price"),
             "caas_price": x.get("caas_price"), "vmaas_price": x.get("vmaas_price"), "total": x.get("total"), "hired": x.get("hired"),
             "idle": x.get("idle"), "raw_ref": r.raw_ref} for x in d if x.get("type") == "GPU"]
    write_rows("ionet_market", "ionet", rows, ts); log_run("ionet", ts, "ok", len(rows))
    return rows

if __name__ == "__main__":
    for r in collect():
        if r["gpu_model"] not in ("UNMAPPED",): print(r["hardware_name"], r["gpu_model"], r["price"], r["total"], r["hired"], r["idle"])
