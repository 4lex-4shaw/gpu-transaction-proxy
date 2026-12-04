"""Nosana (Solana) executed jobs via the public dashboard indexer (no auth).
Each completed job carries market (-> GPU), timeStart/timeEnd and usdRewardPerHour (host reward;
tenant pays + network_fee_percentage). Jobs running the Folding@home filler image are flagged
filler=True (network keep-busy work, not organic demand)."""
import json, time
import pandas as pd
from common import session, fetch, write_rows, log_run, utcnow, core, read_table

B = "https://dashboard.k8s.prd.nos.ci/api"
SRC = "nosana"

def _image(j):
    try: return (j.get("jobDefinition") or {}).get("ops", [{}])[0].get("args", {}).get("image", "")
    except Exception: return ""

def collect(ts=None, lookback_h=None, max_pages=400):
    ts = ts or utcnow(); s = session()
    mk = fetch(s, SRC, f"{B}/markets", ts).json()
    markets = {m["address"]: m for m in mk}
    mrows = [{"snap_utc": ts.isoformat(), "market": m["address"], "name": m.get("name"), "type": m.get("type"),
              "gpu_model": core.canon_gpu(m.get("name") or ""), "usd_reward_per_hour": m.get("usd_reward_per_hour"),
              "network_fee_pct": m.get("network_fee_percentage")} for m in mk]
    write_rows("nosana_markets", SRC, mrows, ts)
    prev = read_table("nosana_jobs")
    seen = set(prev.job_id) if len(prev) else set()
    cutoff = time.time() - 3600 * (lookback_h or (26 if len(prev) else 24 * 7))
    rows, off, pages, note = [], 0, 0, ""
    while pages < max_pages:
        J = None
        for wait in (0, 20, 60):
            time.sleep(wait or 0.7)
            try:
                J = fetch(s, SRC, f"{B}/jobs?state=COMPLETED&limit=50&offset={off}", ts, retries=1).json().get("jobs", []); break
            except Exception as ex:
                err = str(ex)
        if J is None:
            note = f"stopped at offset {off}: {err}"; break
        pages += 1; off += 50
        if not J: break
        for j in J:
            if j["id"] in seen or not j.get("timeEnd"): continue
            m = markets.get(j.get("market"), {})
            img = _image(j); dur = (j["timeEnd"] - j["timeStart"]) / 3600 if j.get("timeStart") else None
            rows.append({"snap_utc": ts.isoformat(), "job_id": j["id"], "market": j.get("market"), "market_name": m.get("name"),
                         "market_type": m.get("type"), "gpu_model": core.canon_gpu(m.get("name") or ""), "node": j.get("node"),
                         "time_start_utc": pd.Timestamp(j["timeStart"], unit="s", tz="UTC").isoformat() if j.get("timeStart") else None,
                         "time_end_utc": pd.Timestamp(j["timeEnd"], unit="s", tz="UTC").isoformat(), "duration_h": dur,
                         "status": j.get("jobStatus"), "usd_reward_per_hour": j.get("usdRewardPerHour"),
                         "usd_paid_per_hour_est": (j["usdRewardPerHour"] * (1 + (m.get("network_fee_percentage") or 0) / 100)) if j.get("usdRewardPerHour") else None,
                         "price_raw": j.get("price"), "image": img[:120], "filler": "foldingathome" in img})
        if min(x.get("timeEnd") or 9e12 for x in J) < cutoff: break
    write_rows("nosana_jobs", SRC, rows, ts)
    log_run(SRC, ts, "ok" if not note else "partial", len(rows), f"pages={pages} {note}")
    return mrows, rows

if __name__ == "__main__":
    m, r = collect()
    df = pd.DataFrame(r); print(len(df), "jobs;", df.filler.sum(), "filler")
    d = df[~df.filler & (df.status == "success")]
    print(d.groupby("gpu_model").agg(jobs=("job_id", "size"), gpu_h=("duration_h", "sum"), med=("usd_paid_per_hour_est", "median")).sort_values("jobs").tail(15).to_string())
