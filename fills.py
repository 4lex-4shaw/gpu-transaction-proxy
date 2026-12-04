"""Inferred fills from the main tracker's append-only snapshots (read-only use of ../data/raw).

Vast.ai: each offer lists gpu_ids (stable per physical GPU) and machine_id. We reduce each daily snapshot
to the set of free GPUs with their per-GPU ask (min dph_total/num_gpus over offers containing the GPU).
Between consecutive snapshots t0 -> t1, a GPU that was free at t0 and is not free at t1 is an
'implied fill', priced at its t0 ask. Tiers:
  partial   - its machine still lists other free GPUs at t1 (strongest rental signal)
  whole     - machine absent from the free list at t1 but listed again later (rented, or offline)
  exit      - machine absent at t1 and never listed again in our history (likely delisting; excluded)
GPU-name queries that hit the API's 64-offer cap that day are excluded (truncated lists fake churn).
Shadeform: key cloud:instance_type:region; available True->False is a 'sell-out' (weak fill signal).
RunPod: no offer ids; daily stockStatus only."""
from __future__ import annotations
import gzip, json, glob, os, statistics as st
from pathlib import Path
import pandas as pd, numpy as np
from common import NVDA, core, write_rows, utcnow, read_table

MAIN_RAW = NVDA / "data" / "raw"
FOCUS = ["H100_SXM", "H100_PCIe", "H100_NVL", "H200", "B200", "B300", "GB200", "GB300", "A100_80G_SXM", "A100_80G_PCIe",
         "L40S", "RTX_PRO_6000_BW"]
CAP = 64

def _model(o):
    g = o.get("gpu_name") or ""
    return core.canon_gpu(g + (" 40GB" if "A100" in g and (o.get("gpu_ram") or 0) < 50000 else ""))

def vast_day(day: str):
    """-> (DataFrame free GPUs, set of truncated gpu_names)"""
    per, trunc = {}, set()
    for f in sorted(glob.glob(str(MAIN_RAW / "vast" / day / "*.json.gz"))):
        try: offs = json.load(gzip.open(f)).get("offers", [])
        except Exception: continue
        if len(offs) >= CAP and offs: trunc.add(offs[0].get("gpu_name"))
        for o in offs:
            n = o.get("num_gpus") or 1
            if not o.get("dph_total") or not o.get("gpu_ids"): continue
            pg = o["dph_total"] / n
            for gid in o["gpu_ids"]:
                k = (o["machine_id"], gid)
                if k in per: per[k]["ask"] = min(per[k]["ask"], pg)
                else: per[k] = {"machine_id": o["machine_id"], "gpu_id": gid, "gpu_name": o.get("gpu_name"), "gpu_model": _model(o), "ask": pg}
    df = pd.DataFrame(per.values())
    if len(df): df = df[~df.gpu_name.isin(trunc)]
    return df, trunc

def _q(x):
    x = [v for v in x if v is not None and not pd.isna(v)]
    if not x: return (None, None, None)
    a = np.array(x); return (float(np.median(a)), float(np.percentile(a, 25)), float(np.percentile(a, 75)))

def vast_fills(days: list[str]):
    snaps = {d: vast_day(d) for d in days}
    # machines seen free on each day (for 'listed again later')
    mach_by_day = {d: set(s[0].machine_id) if len(s[0]) else set() for d, s in snaps.items()}
    out, events, listed = [], [], []
    for d, (df, _) in snaps.items():
        if len(df): listed.append(df.assign(date=d)[["date", "gpu_model", "machine_id", "gpu_id", "ask"]])
    for i in range(1, len(days)):
        d0, d1 = days[i - 1], days[i]
        a, tr0 = snaps[d0]; b, tr1 = snaps[d1]
        if not len(a) or not len(b): continue
        later = set().union(*[mach_by_day[d] for d in days[i + 1:]]) if i + 1 < len(days) else None
        gap = (pd.Timestamp(d1) - pd.Timestamp(d0)).days
        for g in sorted(set(a.gpu_model) | set(b.gpu_model)):
            A = a[(a.gpu_model == g) & ~a.gpu_name.isin(tr1)]; B = b[(b.gpu_model == g) & ~b.gpu_name.isin(tr0)]
            if not len(A) and not len(B): continue
            ka = set(zip(A.machine_id, A.gpu_id)); kb = set(zip(B.machine_id, B.gpu_id)); mb = set(B.machine_id)
            gone = A[np.array([k not in kb for k in zip(A.machine_id, A.gpu_id)], dtype=bool)]
            partial = gone[gone.machine_id.isin(mb)]
            whole_all = gone[~gone.machine_id.isin(mb)]
            if later is None:   # last interval: can't tell exit vs return yet
                whole, exit_, pending = whole_all.iloc[0:0], whole_all.iloc[0:0], len(whole_all)
            else:
                whole = whole_all[whole_all.machine_id.isin(later)]; exit_ = whole_all[~whole_all.machine_id.isin(later)]; pending = 0
            fills = pd.concat([partial, whole])
            for tier, df_ in [("partial", partial), ("whole", whole), ("exit", exit_), ("pending", whole_all if later is None else whole_all.iloc[0:0])]:
                if len(df_): events.append(df_.assign(date=d1, prev_date=d0, tier=tier)[["date", "prev_date", "gpu_model", "machine_id", "gpu_id", "ask", "tier"]])
            new = B[np.array([k not in ka for k in zip(B.machine_id, B.gpu_id)], dtype=bool)]
            fm, f25, f75 = _q(fills.ask); lm, l25, l75 = _q(A.ask); lm1, _, _ = _q(B.ask)
            out.append({"date": d1, "prev_date": d0, "gap_days": gap, "source": "vast", "gpu_model": g,
                        "free_gpus_prev": len(A), "free_gpus": len(B), "free_change": len(B) - len(A),
                        "free_machines": int(B.machine_id.nunique()) if len(B) else 0,
                        "implied_fills": len(fills), "fill_machines": int(fills.machine_id.nunique()) if len(fills) else 0, "fills_partial": len(partial), "fills_whole": len(whole),
                        "exits": len(exit_), "pending_whole": pending, "new_free_gpus": len(new),
                        "fill_px_median": fm, "fill_px_p25": f25, "fill_px_p75": f75,
                        "listed_px_median_prev": lm, "listed_px_p25_prev": l25, "listed_px_p75_prev": l75,
                        "listed_px_median": lm1, "new_px_median": _q(new.ask)[0],
                        "fill_vs_listed": (fm / lm - 1) if fm and lm else None})
    ev = pd.concat(events, ignore_index=True) if events else pd.DataFrame()
    li = pd.concat(listed, ignore_index=True) if listed else pd.DataFrame()
    return pd.DataFrame(out), ev, li

def shadeform_day(day):
    from tcollect.shadeform_avail import parse
    fs = sorted(glob.glob(str(MAIN_RAW / "shadeform" / day / "*.json.gz")))
    if not fs: return pd.DataFrame()
    return pd.DataFrame(parse(json.load(gzip.open(fs[0])), day))

def shadeform_fills(days):
    snaps = {d: shadeform_day(d) for d in days}; out = []
    for i in range(1, len(days)):
        d0, d1 = days[i - 1], days[i]; a, b = snaps[d0], snaps[d1]
        if not len(a) or not len(b): continue
        for g in sorted(set(a.gpu_model) | set(b.gpu_model)):
            A = a[a.gpu_model == g]; B = b[b.gpu_model == g]
            av0 = set(A[A.available].key); av1 = set(B[B.available].key); keys1 = set(B.key)
            off = A[A.key.isin(av0 - av1) & A.key.isin(keys1)]          # still listed, no longer available
            on = B[B.key.isin(av1 - av0)]
            fm, f25, f75 = _q(off.usd_per_gpu_hr); lm, _, _ = _q(B[B.available].usd_per_gpu_hr)
            out.append({"date": d1, "prev_date": d0, "gap_days": (pd.Timestamp(d1) - pd.Timestamp(d0)).days, "source": "shadeform",
                        "gpu_model": g, "avail_keys_prev": len(av0), "avail_keys": len(av1), "avail_change": len(av1) - len(av0),
                        "avail_gpus": int(B[B.available].num_gpus.sum()) if len(B) else 0,
                        "sellouts": len(off), "restocks": len(on), "sellout_px_median": fm, "sellout_px_p25": f25, "sellout_px_p75": f75,
                        "avail_px_median": lm})
    return pd.DataFrame(out)

def runpod_stock_daily(days):
    rows = []
    for d in days:
        for f in glob.glob(str(NVDA / "data" / "obs" / f"date={d}" / "runpod_*.parquet")):
            df = pd.read_parquet(f, columns=["gpu_model", "tier", "price_type", "usd_per_gpu_hr", "stock_status"])
            df = df[df.price_type == "on_demand"]
            for _, r in df.iterrows():
                rows.append({"date": d, "source": "runpod", "gpu_model": r.gpu_model, "cloud": r.tier, "stock": r.stock_status, "price": r.usd_per_gpu_hr})
    return pd.DataFrame(rows)

def silicondata_daily(days):
    rows = []
    for d in days:
        for f in glob.glob(str(NVDA / "data" / "obs" / f"date={d}" / "silicondata_*.parquet")):
            df = pd.read_parquet(f, columns=["gpu_model", "tier", "usd_per_gpu_hr", "as_of"])
            for _, r in df.iterrows(): rows.append({"date": d, "gpu_model": r.gpu_model, "tier": r.tier, "sd_index": r.usd_per_gpu_hr, "as_of": r.as_of})
    return pd.DataFrame(rows)

def history_days():
    d = MAIN_RAW / "vast"
    return sorted(os.listdir(d)) if d.exists() else []   # tracker absent -> no backfill, collectors still run

def run(write=True, days=None, events_since=None):
    days = days or history_days()
    v, ev, li = vast_fills(days); s = shadeform_fills(days); rp = runpod_stock_daily(days); sd = silicondata_daily(days)
    if write:
        ts = utcnow()
        evw = ev[ev.date >= events_since] if (events_since and len(ev)) else ev
        for name, df in [("fills_vast", v), ("fills_vast_events", evw), ("fills_shadeform", s), ("runpod_stock_daily", rp)]:
            if len(df):
                df = df.assign(computed_utc=ts.isoformat())
                write_rows(name, name, df.to_dict("records"), ts, day=ts.strftime("%Y-%m-%d"))
    return v, ev, li, s, rp, sd

def summary(ev, li, sd, start=None, end=None):
    """Pooled per-model comparison: implied-fill asks vs all listed (free) GPU-day asks vs Silicon Data index."""
    rows = []
    if start: ev, li, sd = ev[ev.date >= start], li[li.date >= start], sd[sd.date >= start] if len(sd) else sd
    if end: ev, li, sd = ev[ev.date <= end], li[li.date <= end], sd[sd.date <= end] if len(sd) else sd
    f = ev[ev.tier.isin(["partial", "whole"])] if len(ev) else ev
    for g in FOCUS:
        F = f[f.gpu_model == g] if len(f) else f; L = li[li.gpu_model == g]
        S = sd[(sd.gpu_model == g) & (sd.tier == "neocloud")] if len(sd) else sd
        if not len(F) and not len(L): continue
        fm, f25, f75 = _q(F.ask) if len(F) else (None,)*3; lm, l25, l75 = _q(L.ask)
        pm = _q(F[F.tier == "partial"].ask)[0] if len(F) else None
        sdm = float(S.sd_index.median()) if len(S) else None
        rows.append({"gpu_model": g, "fills": len(F), "fill_machines": int(F.machine_id.nunique()) if len(F) else 0,
                     "fills_partial": int((F.tier == "partial").sum()) if len(F) else 0,
                     "fill_med": fm, "fill_p25": f25, "fill_p75": f75, "partial_fill_med": pm,
                     "listed_med": lm, "listed_p25": l25, "listed_p75": l75, "listed_gpu_days": len(L),
                     "fill_vs_listed": (fm / lm - 1) if fm and lm else None,
                     "sd_index_med": sdm, "fill_vs_sd": (fm / sdm - 1) if fm and sdm else None})
    return pd.DataFrame(rows)

if __name__ == "__main__":
    v, ev, li, s, rp, sd = run(write=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(v[v.gpu_model.isin(FOCUS)].tail(20).to_string())
    print(summary(ev, li, sd).round(3).to_string())
    print(ev.groupby("tier").size())

# ---------- forward-looking: Vast occupancy snapshots (txn/data/vast_occ) ----------
def occ_snapshots():
    df = read_table("vast_occ")
    if not len(df): return df
    df["snap"] = pd.to_datetime(df.snap_utc)
    return df

def occ_transitions(df, snaps=None):
    """Between consecutive vast_occ snapshots: free->occupied = confirmed rental start (GPU still listed,
    now not rentable); occupied->free = rental end; free->absent = delisted/offline (not a fill)."""
    out = []
    S = sorted(df.snap.unique()) if snaps is None else snaps
    for a, b in zip(S[:-1], S[1:]):
        A = df[df.snap == a]; B = df[df.snap == b]
        common = set(A.gpu_name) & set(B.gpu_name); A = A[A.gpu_name.isin(common)]; B = B[B.gpu_name.isin(common)]
        hrs = (pd.Timestamp(b) - pd.Timestamp(a)).total_seconds() / 3600
        for g in sorted(set(A.gpu_model) | set(B.gpu_model)):
            Ag = A[(A.gpu_model == g) & ~A.truncated]; Bg = B[(B.gpu_model == g) & ~B.truncated]
            if not len(Ag) or not len(Bg): continue
            sa = dict(zip(zip(Ag.machine_id, Ag.gpu_id), Ag.free)); sb = dict(zip(zip(Bg.machine_id, Bg.gpu_id), Bg.free))
            pa = dict(zip(zip(Ag.machine_id, Ag.gpu_id), Ag.ask_per_gpu))
            f2o = [k for k, v in sa.items() if v and k in sb and not sb[k]]
            o2f = [k for k, v in sa.items() if not v and k in sb and sb[k]]
            f2x = [k for k, v in sa.items() if v and k not in sb]
            fm, f25, f75 = _q([pa[k] for k in f2o])
            out.append({"t0": pd.Timestamp(a).isoformat(), "t1": pd.Timestamp(b).isoformat(), "hours": round(hrs, 3), "gpu_model": g,
                        "gpus_listed": len(sb), "gpus_free": int(Bg.free.sum()), "gpus_occupied": int((~Bg.free).sum()),
                        "occupancy": float((~Bg.free).mean()), "rent_starts": len(f2o), "rent_ends": len(o2f), "free_to_absent": len(f2x),
                        "rent_start_machines": len({k[0] for k in f2o}),
                        "rent_start_px_median": fm, "rent_start_px_p25": f25, "rent_start_px_p75": f75,
                        "free_ask_median": _q(Bg[Bg.free].ask_per_gpu)[0], "occupied_ask_median": _q(Bg[~Bg.free].ask_per_gpu)[0]})
    return pd.DataFrame(out)

def occ_latest(df):
    """Occupancy and asks from the latest snapshot per GPU model."""
    if not len(df): return pd.DataFrame()
    last = df[df.snap == df.snap.max()]
    rows = []
    for g, d in last.groupby("gpu_model"):
        rows.append({"gpu_model": g, "snap_utc": str(df.snap.max()), "gpus_listed": len(d), "gpus_free": int(d.free.sum()),
                     "occupancy": float((~d.free).mean()), "machines": d.machine_id.nunique(), "truncated": bool(d.truncated.any()),
                     "free_ask_median": _q(d[d.free].ask_per_gpu)[0], "occupied_ask_median": _q(d[~d.free].ask_per_gpu)[0],
                     "occupied_ask_p25": _q(d[~d.free].ask_per_gpu)[1], "occupied_ask_p75": _q(d[~d.free].ask_per_gpu)[2]})
    return pd.DataFrame(rows)

def snapshot_groups(df, max_gap_min=4):
    """Cluster vast_occ snapshots taken back-to-back (<= max_gap_min apart) into groups."""
    S = sorted(df.snap.unique()); groups, cur = [], []
    for s_ in S:
        if cur and (pd.Timestamp(s_) - pd.Timestamp(cur[-1])).total_seconds() > max_gap_min * 60:
            groups.append(cur); cur = []
        cur.append(s_)
    if cur: groups.append(cur)
    return groups

def group_states(df, grp):
    """Measured 2026-12-04: Vast's bundles API is non-deterministic. Back-to-back queries a minute apart return
    ~85-100% of the same free GPUs and only ~80-88% of the same occupied (rentable=False) GPUs. So within a group of
    back-to-back snapshots: 'free' = free in every snapshot; 'notfree' = free in none; 'flicker' = mixed.
    Machine presence = listed (any state) in any snapshot of the group."""
    parts = [df[df.snap == s_] for s_ in grp]
    names = set.intersection(*[set(p.gpu_name) for p in parts])
    cnt, meta, machines = {}, {}, set()
    for p in parts:
        p = p[p.gpu_name.isin(names) & ~p.truncated]
        machines |= set(p.machine_id)
        for k, f, g, a in zip(zip(p.machine_id, p.gpu_id), p.free, p.gpu_model, p.ask_per_gpu):
            cnt[k] = cnt.get(k, 0) + bool(f); meta.setdefault(k, (g, a))
    out = {k: (meta[k][0], meta[k][1], "free" if c == len(grp) else "notfree" if c == 0 else "flicker") for k, c in cnt.items()}
    return out, machines

def paired_transitions(df):
    """Denoised transitions between snapshot groups that have >=2 snapshots.
    rent_start = free in all of group t0, free in none of group t1, machine still listed at t1.
    rent_end   = not free in all of t0 (but listed), free in all of t1. delisted = free at t0, machine absent at t1."""
    gs = [g for g in snapshot_groups(df) if len(g) >= 2]; out = []
    for a, b in zip(gs[:-1], gs[1:]):
        A, ma = group_states(df, a); B, mb = group_states(df, b)
        hrs = (pd.Timestamp(b[0]) - pd.Timestamp(a[0])).total_seconds() / 3600
        for g in sorted({v[0] for v in A.values()} | {v[0] for v in B.values()}):
            Ak = {k: v for k, v in A.items() if v[0] == g}; Bk = {k: v for k, v in B.items() if v[0] == g}
            st = lambda D, k: D.get(k, (0, 0, "absent"))[2]
            starts = [k for k, v in Ak.items() if v[2] == "free" and k[0] in mb and st(Bk, k) in ("notfree", "absent")]
            ends = [k for k, v in Ak.items() if v[2] == "notfree" and st(Bk, k) == "free"]
            gone = [k for k, v in Ak.items() if v[2] == "free" and k[0] not in mb]
            nfree = sum(v[2] == "free" for v in Bk.values()); nfl = sum(v[2] == "flicker" for v in Bk.values())
            out.append({"t0": str(a[0]), "t1": str(b[0]), "hours": round(hrs, 3), "gpu_model": g,
                        "stable_free_t0": sum(v[2] == "free" for v in Ak.values()), "listed_t1": len(Bk),
                        "flicker_t1": nfl, "flicker_rate_t1": nfl / max(nfree + nfl, 1),
                        "rent_starts": len(starts), "rent_ends": len(ends), "free_to_absent": len(gone),
                        "rent_start_px_median": _q([Ak[k][1] for k in starts])[0]})
    return pd.DataFrame(out)
