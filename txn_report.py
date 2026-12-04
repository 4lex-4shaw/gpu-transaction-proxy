"""Daily txn-proxy report: txn/reports/YYYY-MM-DD.md, txn/reports/YYYY-MM-DD_summary.md (compact block for the
main daily report) and txn/data/daily_summary/date=.../*.parquet. Re-runs write _vN files; nothing is overwritten."""
from __future__ import annotations
import datetime as dt, json
from pathlib import Path
import pandas as pd, numpy as np
import fills
from common import TXN, DATA, read_table, write_rows, utcnow

REP = TXN / "reports"
KEY = ["H100_SXM", "H100_PCIe", "H200", "B200", "B300", "GB300", "A100_80G_SXM", "RTX_PRO_6000_BW"]
ET = dt.timezone(dt.timedelta(hours=-5))

def _p(x, d=2):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"${x:.{d}f}"
def _pct(x):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x*100:+.0f}%"
def _n(x):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{int(x)}"

def md_table(df, cols, headers):
    if not len(df): return "_no data_\n"
    out = "| " + " | ".join(headers) + " |\n|" + "---|" * len(headers) + "\n"
    for _, r in df.iterrows(): out += "| " + " | ".join(str(f(r)) for f in cols) + " |\n"
    return out

def _out_path(day, suffix=""):
    p = REP / f"{day}{suffix}.md"; v = 2
    while p.exists():
        p = REP / f"{day}{suffix}_v{v}.md"; v += 1
    return p

def akash_stats(L, since):
    if not len(L): return pd.DataFrame()
    L = L.copy(); L["created"] = pd.to_datetime(L.created_utc_est, utc=True, format="ISO8601")
    L = L.sort_values("snap_utc").drop_duplicates("lease_id", keep="last")
    L = L[(L.created >= since) & (L.close_reason.fillna("") != "lease_closed_reason_manifest_timeout")]
    rows = []
    for g, d in L.groupby("gpu_model"):
        d1 = d[(d.duration_h >= 1)]
        rows.append({"gpu_model": g, "leases": len(d), "leases_1h": len(d1), "gpus_1h": int(d1.gpus.sum()), "owners_1h": d1.owner.nunique(),
                     "providers_1h": d1.provider.nunique(), "med_1h": d1.usd_per_gpu_hr.median() if len(d1) else None,
                     "p25_1h": d1.usd_per_gpu_hr.quantile(.25) if len(d1) else None, "p75_1h": d1.usd_per_gpu_hr.quantile(.75) if len(d1) else None,
                     "top_owner_share": d1.owner.value_counts(normalize=True).iloc[0] if len(d1) else None})
    return pd.DataFrame(rows)

def build(day: str | None = None):
    now = utcnow(); day = day or now.astimezone(ET).strftime("%Y-%m-%d")
    days = fills.history_days()
    v, ev, li, s, rp, sd = fills.run(write=False, days=[d for d in days if d <= day])
    occ = fills.occ_snapshots()
    lines = [f"# GPU transaction-proxy report — {day}", "",
             "Public proxies for executed GPU rental prices, built alongside the offer tracker. "
             "Vast/Shadeform/RunPod fills are *inferred* from snapshots; Akash/Nosana are on-chain executed leases/jobs; Ornn OCPI is a transaction-based index. All USD per GPU-hour.", ""]
    summ = []
    # --- runs
    runs = pd.read_csv(DATA / "runs.csv") if (DATA / "runs.csv").exists() else pd.DataFrame()
    if len(runs):
        runs["et_day"] = pd.to_datetime(runs.ts_utc, utc=True).dt.tz_convert(ET).dt.strftime("%Y-%m-%d")
        r = runs[runs.et_day == day].groupby("source").agg(status=("status", "last"), rows=("rows", "last"), runs=("status", "size")).reset_index()
        lines += ["## Sources today", md_table(r, [lambda x: x.source, lambda x: x.status, lambda x: x.rows, lambda x: x.runs], ["source", "last status", "rows", "runs"]), ""]
    # --- Vast occupancy
    if len(occ):
        o = occ[occ.snap.dt.tz_convert(ET).dt.strftime("%Y-%m-%d") <= day]
        lat = fills.occ_latest(o); lat = lat[lat.gpu_model.isin(KEY)]
        snaps = sorted(o.snap.unique())
        prev_day_snaps = [x for x in snaps if pd.Timestamp(x).tz_convert(ET).strftime("%Y-%m-%d") < day]
        prev = fills.occ_latest(o[o.snap == prev_day_snaps[-1]]) if prev_day_snaps else pd.DataFrame()
        pm = dict(zip(prev.gpu_model, prev.occupancy)) if len(prev) else {}
        lines += ["## Vast.ai occupancy (direct: listed GPUs that are not rentable)",
                  f"Latest snapshot {pd.Timestamp(snaps[-1]).tz_convert(ET).strftime('%Y-%m-%d %H:%M ET')}; {len(snaps)} snapshots on file.", "",
                  md_table(lat, [lambda x: x.gpu_model, lambda x: x.gpus_listed, lambda x: x.gpus_free, lambda x: f"{x.occupancy*100:.0f}%",
                                 lambda x: (f"{(x.occupancy - pm[x.gpu_model])*100:+.0f}pp" if x.gpu_model in pm else "–"),
                                 lambda x: _p(x.free_ask_median), lambda x: _p(x.occupied_ask_median)],
                           ["GPU", "listed", "free", "occupied", "Δ vs prior day", "free ask med", "occupied ask med"]), ""]
        tr = fills.occ_transitions(o, snaps=[x for x in snaps if pd.Timestamp(x) >= pd.Timestamp(snaps[-1]) - pd.Timedelta(hours=26)])
        if len(tr):
            t = tr[tr.gpu_model.isin(KEY)].groupby("gpu_model").agg(starts=("rent_starts", "sum"), ends=("rent_ends", "sum"), gone=("free_to_absent", "sum"), hours=("hours", "sum")).reset_index()
            lines += ["### Raw state changes between consecutive snapshots, last ~24h (includes API flicker)",
                      md_table(t, [lambda x: x.gpu_model, lambda x: x.starts, lambda x: x.ends, lambda x: x.gone, lambda x: f"{x.hours:.1f}"],
                               ["GPU", "rent starts", "rent ends", "free→delisted", "hours covered"]), ""]
        pt = fills.paired_transitions(o[o.snap >= pd.Timestamp(snaps[-1]) - pd.Timedelta(hours=26)])
        if len(pt):
            q = pt[pt.gpu_model.isin(KEY)].groupby("gpu_model").agg(free=("stable_free_t0", "mean"), starts=("rent_starts", "sum"), ends=("rent_ends", "sum"),
                                                                     gone=("free_to_absent", "sum"), flick=("flicker_rate_t1", "mean"), hours=("hours", "sum")).reset_index()
            lines += ["### Paired-snapshot rental starts/ends, last ~24h (noisy: Vast API is non-deterministic; trust occupancy levels more than counts)",
                      md_table(q, [lambda x: x.gpu_model, lambda x: f"{x.free:.0f}", lambda x: x.starts, lambda x: x.ends, lambda x: x.gone, lambda x: f"{x.flick*100:.1f}%", lambda x: f"{x.hours:.1f}"],
                               ["GPU", "avg stable free", "rent starts", "rent ends", "free→delisted", "flicker rate", "hours covered"]), ""]
        for _, x in lat[lat.gpu_model.isin(["H100_SXM", "H200", "B200", "B300"])].iterrows():
            summ.append(f"{x.gpu_model} {x.occupancy*100:.0f}% occ")
    # --- inferred fills (history method)
    if len(v):
        last = v[v.date == v.date.max()]; last = last[last.gpu_model.isin(KEY)]
        lines += [f"## Vast.ai inferred fills (from tracker snapshots), {last.prev_date.iloc[0] if len(last) else ''} → {v.date.max()}",
                  "Implied fill = GPU free in one daily snapshot and not free in the next, with its machine still listed (partial) or listed again later (whole). Price = its last ask.", "",
                  md_table(last, [lambda x: x.gpu_model, lambda x: x.implied_fills, lambda x: x.fill_machines, lambda x: x.pending_whole,
                                  lambda x: f"{_p(x.fill_px_median)} ({_p(x.fill_px_p25)}–{_p(x.fill_px_p75)})", lambda x: _p(x.listed_px_median_prev),
                                  lambda x: x.free_gpus, lambda x: f"{x.free_change:+d}"],
                           ["GPU", "fills (GPUs)", "machines", "pending*", "fill med (IQR)", "listed med", "free GPUs", "Δ free"]),
                  "_*pending = whole-machine disappearances on the latest interval; classified as fill or exit once later snapshots show whether the machine returns._", ""]
        for window, start in [("trailing 7 days", (pd.Timestamp(day) - pd.Timedelta(days=7)).strftime("%Y-%m-%d")), ("all history since 2026-10-10", None)]:
            sm = fills.summary(ev, li, sd, start=start, end=day)
            orn = read_table("ornn_index")
            if len(orn):
                o2 = orn[orn.kind == "settle"].copy(); o2["d"] = pd.to_datetime(o2.as_of_utc, utc=True).dt.tz_convert(ET).dt.strftime("%Y-%m-%d")
                o2 = o2.drop_duplicates(["gpu_model", "d"], keep="last")
                if start: o2 = o2[o2.d >= start]
                o2 = o2[o2.d <= day]; om = o2.groupby("gpu_model").usd_per_gpu_hr.median().to_dict()
                sm["ornn_med"] = sm.gpu_model.map(om)
            else: sm["ornn_med"] = None
            sm = sm[sm.gpu_model.isin(KEY)]
            lines += [f"### Pooled, {window}",
                      md_table(sm, [lambda x: x.gpu_model, lambda x: x.fills, lambda x: x.fill_machines, lambda x: f"{_p(x.fill_med)} ({_p(x.fill_p25)}–{_p(x.fill_p75)})",
                                    lambda x: _p(x.listed_med), lambda x: _pct(x.fill_vs_listed), lambda x: _p(x.sd_index_med), lambda x: _p(x.ornn_med)],
                               ["GPU", "fills", "machines", "fill med (IQR)", "listed med", "fill vs listed", "Silicon Data idx med", "Ornn OCPI med"]), ""]
    # --- Shadeform
    if len(s):
        last = s[(s.date == s.date.max()) & s.gpu_model.isin(KEY)]
        lines += [f"## Shadeform sell-outs, {s.date.max()} (instance×region flipped available→unavailable)",
                  md_table(last, [lambda x: x.gpu_model, lambda x: x.avail_keys, lambda x: f"{x.avail_change:+d}", lambda x: x.sellouts, lambda x: x.restocks, lambda x: _p(x.sellout_px_median), lambda x: _p(x.avail_px_median)],
                           ["GPU", "available listings", "Δ", "sell-outs", "restocks", "sell-out px med", "available px med"]), ""]
    # --- RunPod stock
    rs = read_table("runpod_stock")
    if len(rs):
        rs = rs[rs.snap_utc == rs.snap_utc.max()]; rs = rs[rs.gpu_model.isin(KEY)]
        piv = rs.pivot_table(index=["gpu_model", "cloud"], columns="gpu_count", values="stock", aggfunc="first").reset_index()
        cols = [c for c in piv.columns if isinstance(c, (int, np.integer))]
        lines += ["## RunPod stock status (latest snapshot; no offer ids exposed)",
                  md_table(piv, [lambda x: x.gpu_model, lambda x: x.cloud] + [(lambda c: (lambda x: x[c] if isinstance(x[c], str) else "–"))(c) for c in cols],
                           ["GPU", "cloud"] + [f"{c}×" for c in cols]), ""]
    # --- Akash
    L = read_table("akash_leases"); A = read_table("akash_active")
    if len(L):
        end = pd.Timestamp(day, tz=ET) + pd.Timedelta(days=1)
        for label, since in [("last 24h", end - pd.Timedelta(days=1)), ("trailing 7 days", end - pd.Timedelta(days=7)), ("since 2026-10-10", pd.Timestamp("2026-10-10", tz="UTC"))]:
            st = akash_stats(L, since); st = st[st.gpu_model.isin(KEY + ["H100_unspec"])] if len(st) else st
            lines += [f"## Akash executed leases (on-chain), {label}, leases created in window",
                      "Price = lease rate for the whole deployment group ÷ GPUs (ACT ≈ $1). Stats use leases that ran ≥1h.", "",
                      md_table(st, [lambda x: x.gpu_model, lambda x: x.leases, lambda x: x.leases_1h, lambda x: x.gpus_1h, lambda x: f"{_p(x.med_1h)} ({_p(x.p25_1h)}–{_p(x.p75_1h)})",
                                    lambda x: x.owners_1h, lambda x: x.providers_1h, lambda x: _pct(x.top_owner_share).replace('+', '')],
                               ["GPU", "leases", "ran ≥1h", "GPUs", "med (IQR)", "tenants", "providers", "top tenant share"]), ""]
            if label == "trailing 7 days" and len(st):
                h = st[st.gpu_model == "H100_SXM"]
                if len(h) and h.med_1h.iloc[0]: summ.append(f"Akash H100 leases 7d {_p(h.med_1h.iloc[0])} (n={int(h.leases_1h.iloc[0])})")
    if len(A):
        a = A[A.snap_utc == A.snap_utc.max()]; a = a[a.gpu_model.isin(KEY + ["H100_unspec"])]
        g = a.groupby("gpu_model").agg(leases=("lease_id", "size"), gpus=("gpus", "sum"), med=("usd_per_gpu_hr", "median")).reset_index()
        lines += ["### Akash active GPU leases (open book, latest snapshot)", md_table(g, [lambda x: x.gpu_model, lambda x: x.leases, lambda x: x.gpus, lambda x: _p(x.med)], ["GPU", "leases", "GPUs", "median"]), ""]
    # --- Nosana
    N = read_table("nosana_jobs")
    if len(N):
        N = N.drop_duplicates("job_id"); N["end"] = pd.to_datetime(N.time_end_utc, utc=True, format="ISO8601")
        end = pd.Timestamp(day, tz=ET) + pd.Timedelta(days=1); n = N[(N.end >= end - pd.Timedelta(days=1)) & (N.end < end)]
        org = n[~n.filler]
        g = org.groupby("gpu_model").agg(jobs=("job_id", "size"), gpu_h=("duration_h", "sum"), med=("usd_paid_per_hour_est", "median")).reset_index().sort_values("gpu_h", ascending=False).head(10)
        lines += [f"## Nosana completed jobs (on-chain), last 24h — {len(n)} jobs, {int(n.filler.sum())} Folding@home filler excluded",
                  "Price = market's fixed host reward + network fee; useful mainly for volume.", "",
                  md_table(g, [lambda x: x.gpu_model, lambda x: x.jobs, lambda x: f"{x.gpu_h:.0f}", lambda x: _p(x.med, 3)], ["GPU", "jobs", "GPU-hours", "paid/hr med"]), ""]
    # --- Indices
    orn = read_table("ornn_index")
    if len(orn):
        live = orn[orn.kind == "live"].sort_values("snap_utc").drop_duplicates("gpu_model", keep="last")
        st = orn[orn.kind == "settle"].sort_values(["snap_utc", "as_of_utc"]).drop_duplicates(["gpu_model", "as_of_utc"], keep="last")
        lastset = st.sort_values("as_of_utc").groupby("gpu_model").tail(1)
        w = st.copy(); w["t"] = pd.to_datetime(w.as_of_utc, utc=True)
        ago = {g: d.set_index("t").usd_per_gpu_hr.asof(d.t.max() - pd.Timedelta(days=7)) for g, d in w.groupby("gpu_model")}
        tbl = lastset.merge(live[["gpu_model", "usd_per_gpu_hr", "as_of_utc"]], on="gpu_model", suffixes=("", "_live"))
        sdl = sd.sort_values("date").drop_duplicates(["gpu_model", "tier"], keep="last") if len(sd) else pd.DataFrame()
        sdm = dict(zip(sdl[sdl.tier == "neocloud"].gpu_model, sdl[sdl.tier == "neocloud"].sd_index)) if len(sdl) else {}
        tbl = tbl[tbl.gpu_model.isin(KEY)]
        lines += ["## Transaction-based indices",
                  md_table(tbl, [lambda x: x.gpu_model, lambda x: _p(x.usd_per_gpu_hr), lambda x: pd.Timestamp(x.as_of_utc).tz_convert(ET).strftime("%m-%d"),
                                 lambda x: _pct(x.usd_per_gpu_hr / ago[x.gpu_model] - 1) if ago.get(x.gpu_model) else "–", lambda x: _p(x.usd_per_gpu_hr_live), lambda x: _p(sdm.get(x.gpu_model))],
                           ["GPU", "Ornn OCPI settle", "settle date", "7d", "Ornn live", "Silicon Data (latest)"]), ""]
        for gname in ["H100_SXM", "B200"]:
            r = tbl[tbl.gpu_model == gname]
            if len(r): summ.append(f"OCPI {gname} {_p(r.usd_per_gpu_hr.iloc[0])}")
    # --- io.net
    io = read_table("ionet_market")
    if len(io):
        io = io[io.snap_utc == io.snap_utc.max()]; io = io[io.gpu_model.isin(KEY + ["GB300"])]
        lines += ["## io.net explorer (list price, hired/total devices; hired=total in every snapshot so far — treat occupancy as unreliable)",
                  md_table(io, [lambda x: x.hardware_name, lambda x: _p(x.price), lambda x: _n(x.hired), lambda x: _n(x.total)], ["hardware", "price", "hired", "total"]), ""]
    # --- write
    REP.mkdir(exist_ok=True)
    p = _out_path(day); p.write_text("\n".join(lines))
    # compact summary block
    sv = []
    if len(v):
        sm7 = fills.summary(ev, li, sd, start=(pd.Timestamp(day) - pd.Timedelta(days=7)).strftime("%Y-%m-%d"), end=day)
        for _, x in sm7[sm7.gpu_model.isin(["H100_SXM", "H200", "B200", "B300"])].iterrows():
            if x.fill_med: sv.append(f"{x.gpu_model} {_p(x.fill_med)} ({_pct(x.fill_vs_listed)} vs listed, n={x.fills})")
    block = ["**Transaction proxies** (separate pipeline; see txn report)",
             "- Vast implied-fill prices, 7d: " + ("; ".join(sv) if sv else "n/a"),
             "- " + "; ".join(summ) if summ else "- n/a"]
    ps = _out_path(day, "_summary"); ps.write_text("\n".join(block) + "\n")
    write_rows("daily_summary", "report", [{"day": day, "built_utc": now.isoformat(), "report": str(p.relative_to(TXN)), "summary": "\n".join(block)}], now)
    return p, ps

if __name__ == "__main__":
    import sys
    p, ps = build(sys.argv[1] if len(sys.argv) > 1 else None)
    print(p); print(ps.read_text())
