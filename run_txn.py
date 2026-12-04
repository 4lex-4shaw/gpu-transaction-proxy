#!/usr/bin/env python3
"""Entry point for the GPU transaction-proxy pipeline (separate from ../run_collect.py).

  run_txn.py               daily run: collect each source not yet OK today (ET), recompute fills, build report once
  run_txn.py --force       re-collect everything and write a new _vN report
  run_txn.py --snapshot    intraday: one paired Vast datacenter snapshot + Shadeform + RunPod (no report, no once-a-day check)
  run_txn.py --report-only rebuild nothing but the report (new _vN if one exists)
Reads the main tracker's data/raw read-only; writes only under txn/. Safe to run any number of times."""
import sys, os, time, datetime as dt, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from common import TXN, DATA, utcnow, log_run
ET = dt.timezone(dt.timedelta(hours=-5))

def ok_today(source, day):
    p = DATA / "runs.csv"
    if not p.exists(): return False
    r = pd.read_csv(p)
    r["d"] = pd.to_datetime(r.ts_utc, utc=True).dt.tz_convert(ET).dt.strftime("%Y-%m-%d")
    return bool(((r.source == source) & (r.d == day) & (r.status == "ok")).any())

def _vast_pair():
    from tcollect import vast_occ
    rows, e = vast_occ.collect()                         # full snapshot
    vast_occ.collect(gpus=vast_occ.DC_GPUS)              # back-to-back datacenter re-snapshot (flicker control)
    return rows, e

def sources():
    from tcollect import shadeform_avail, runpod_stock, akash_chain, nosana, ionet, ornn_txn
    return [("vast_occ", _vast_pair), ("shadeform_avail", shadeform_avail.collect), ("runpod_stock", runpod_stock.collect),
            ("akash_chain", akash_chain.collect), ("nosana", nosana.collect), ("ionet", ionet.collect), ("ornn_txn", ornn_txn.collect)]

def main(argv):
    force = "--force" in argv; snap = "--snapshot" in argv; report_only = "--report-only" in argv
    now = utcnow(); day = now.astimezone(ET).strftime("%Y-%m-%d")
    os.chdir(TXN)
    if snap:
        from tcollect import vast_occ, shadeform_avail, runpod_stock
        for k in (1, 2): vast_occ.collect(gpus=vast_occ.DC_GPUS)
        shadeform_avail.collect(); runpod_stock.collect(); print("snapshot ok"); return 0
    status = {}
    if not report_only:
        for name, fn in sources():
            if not force and ok_today(name, day):
                status[name] = "skip (ok today)"; continue
            t = time.time()
            try:
                fn(); status[name] = f"ran {time.time()-t:.0f}s"
            except Exception as ex:
                log_run(name, utcnow(), "error", 0, repr(ex)); status[name] = f"ERROR {ex!r}"[:160]
                traceback.print_exc()
        import fills
        try:
            fills.run(write=True, events_since=(pd.Timestamp(day) - pd.Timedelta(days=3)).strftime("%Y-%m-%d"))
            status["fills"] = "ok"
        except Exception as ex:
            status["fills"] = f"ERROR {ex!r}"; traceback.print_exc()
    import txn_report as report
    from common import NVDA
    tracker = (NVDA / "data" / "raw" / "vast").exists()
    main_vast_today = (not tracker) or (NVDA / "data" / "raw" / "vast" / now.strftime("%Y-%m-%d")).exists()
    if not main_vast_today and not (force or report_only):
        status["report"] = "deferred: main tracker has not collected Vast today yet (re-run after run_collect.py)"
    elif force or report_only or not (TXN / "reports" / f"{day}.md").exists():
        p, ps = report.build(day); status["report"] = str(p)
    else:
        status["report"] = "exists (use --force for a new version)"
    for k, v in status.items(): print(f"{k}: {v}")
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
