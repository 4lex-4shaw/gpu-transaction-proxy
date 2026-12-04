#!/usr/bin/env python3
"""GPU-hour price history chart: one panel per chip, several public series.

  .venv/bin/python history_chart.py
  .venv/bin/python history_chart.py -o charts/price_history_2026-12-04.png

Writes a PNG only (no data files). Reads the offer tracker (NVDA_TRACKER_ROOT) and
this repo's txn/data append-only tables; does not modify them.

Series (plotted only where a chip has data):
  (a) cross-provider on-demand list median, same method as the tracker daily report
  (b) Vast.ai inferred-fill median (indicative; dashed)
  (c) Akash on-chain lease daily median (leases that ran ≥1 hour); thin-n days labeled
  (d) Ornn OCPI daily settles
  (e) Silicon Data neocloud index (as-of date, not collection date)

Lines are not drawn across calendar gaps (tracker missed 2026-10-18, 10-24, 10-25, 10-27).
"""
from __future__ import annotations
import argparse, datetime as dt, glob, os, sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import NVDA, TXN, DATA, read_table, utcnow
import fills

ET = ZoneInfo("America/New_York")
CHIPS = [
    ("H100_SXM", "H100 SXM"),
    ("H200", "H200"),
    ("B200", "B200"),
    ("B300", "B300"),
    ("GB300", "GB300"),
    ("A100_80G_SXM", "A100 80G SXM"),
    ("GB200", "GB200"),
]
LIST_SEGS = ["hyperscaler", "neocloud", "marketplace", "aggregator_listing"]
SHADEFORM_DIRECT = {
    "lambdalabs", "nebius", "verda", "hyperstack", "digitalocean", "denvr",
    "voltagepark", "crusoe", "latitude", "paperspace", "vultr",
}
# Colorblind-friendly, consistent across panels
C_LIST = "#0072B2"
C_FILL = "#E69F00"
C_AKASH = "#009E73"
C_ORNN = "#6A3D9A"
C_SD = "#D55E00"
KNOWN_GAPS = [dt.date(2026, 10, 18), dt.date(2026, 10, 24), dt.date(2026, 10, 25), dt.date(2026, 10, 27)]


def _to_date(s):
    return pd.to_datetime(s).dt.date


def daily_index(start, end):
    return pd.date_range(start, end, freq="D").date


def reindex_break(series: pd.Series, calendar) -> pd.Series:
    """Daily series with NaN on days that have no observation, so matplotlib breaks the line."""
    s = series.copy()
    s.index = pd.to_datetime(s.index)
    cal = pd.DatetimeIndex(pd.to_datetime(list(calendar)))
    return s.reindex(cal)


def load_list_medians(gpus):
    """Cross-provider on-demand list median, matching /workspace/nvda/report.py _allmed."""
    files = glob.glob(str(NVDA / "data" / "obs" / "date=*" / "*.parquet"))
    if not files:
        return pd.DataFrame(columns=["date", "gpu_model", "usd_per_gpu_hr", "n_providers"])
    cols = ["collected_at_utc", "source", "provider", "segment", "sku_raw", "region_raw",
            "price_type", "tier", "gpu_model", "usd_per_gpu_hr", "sanity_ok", "parser_version",
            "raw_file_ref", "as_of"]
    parts = []
    for f in files:
        d = pd.read_parquet(f)
        use = [c for c in cols if c in d.columns]
        parts.append(d[use])
    df = pd.concat(parts, ignore_index=True)
    if "sanity_ok" in df:
        df = df[df["sanity_ok"].fillna(False)]
    df["pv"] = pd.to_numeric(df.get("parser_version"), errors="coerce").fillna(1)
    if "raw_file_ref" in df:
        mx = df.groupby("raw_file_ref")["pv"].transform("max")
        df = df[df["pv"] == mx]
    for c in ["tier", "as_of", "sku_raw", "region_raw", "provider"]:
        if c in df:
            df[c] = df[c].astype(object).where(df[c].notna(), "")
    if "provider" in df:
        dup = df["provider"].str.startswith("Shadeform:") & df["provider"].str.split(":").str[1].isin(SHADEFORM_DIRECT)
        df = df[~dup]
    df["ts"] = pd.to_datetime(df["collected_at_utc"], utc=True).dt.tz_convert(ET)
    df["date"] = df["ts"].dt.date
    df = df[df.gpu_model.isin(gpus) & df.price_type.eq("on_demand") & df.segment.isin(LIST_SEGS)]
    k = ["source", "provider", "sku_raw", "region_raw", "price_type", "tier", "gpu_model", "as_of"]
    snap = df.sort_values("ts").groupby(["date", *k], dropna=False).tail(1)
    pm = snap.groupby(["date", "gpu_model", "provider"], dropna=False)["usd_per_gpu_hr"].median().reset_index()
    out = pm.groupby(["date", "gpu_model"], dropna=False).agg(
        usd_per_gpu_hr=("usd_per_gpu_hr", "median"), n_providers=("provider", "nunique")
    ).reset_index()
    return out


def load_fills(gpus):
    _v, ev, _li, _s, _rp, _sd = fills.run(write=False)
    if ev is None or not len(ev):
        return pd.DataFrame(columns=["date", "gpu_model", "usd_per_gpu_hr", "n"])
    f = ev[ev.tier.isin(["partial", "whole"]) & ev.gpu_model.isin(gpus)].copy()
    if not len(f):
        return pd.DataFrame(columns=["date", "gpu_model", "usd_per_gpu_hr", "n"])
    f["date"] = _to_date(f["date"])
    out = f.groupby(["date", "gpu_model"], dropna=False).agg(
        usd_per_gpu_hr=("ask", "median"), n=("ask", "size")
    ).reset_index()
    return out


def load_akash(gpus):
    L = read_table("akash_leases")
    if not len(L):
        return pd.DataFrame(columns=["date", "gpu_model", "usd_per_gpu_hr", "n"])
    L = L.copy()
    L["created"] = pd.to_datetime(L.created_utc_est, utc=True, format="ISO8601")
    L = L.sort_values("snap_utc").drop_duplicates("lease_id", keep="last")
    L = L[(L.duration_h >= 1) & (L.close_reason.fillna("") != "lease_closed_reason_manifest_timeout")]
    L = L[L.gpu_model.isin(gpus)]
    if not len(L):
        return pd.DataFrame(columns=["date", "gpu_model", "usd_per_gpu_hr", "n"])
    L["date"] = L.created.dt.tz_convert(ET).dt.date
    out = L.groupby(["date", "gpu_model"], dropna=False).agg(
        usd_per_gpu_hr=("usd_per_gpu_hr", "median"), n=("lease_id", "size")
    ).reset_index()
    return out


def load_ornn(gpus):
    o = read_table("ornn_index")
    if not len(o):
        return pd.DataFrame(columns=["date", "gpu_model", "usd_per_gpu_hr"])
    o = o[o.kind.eq("settle") & o.gpu_model.isin(gpus)].copy()
    if not len(o):
        return pd.DataFrame(columns=["date", "gpu_model", "usd_per_gpu_hr"])
    o["date"] = pd.to_datetime(o.as_of_utc, utc=True).dt.tz_convert(ET).dt.date
    o = o.sort_values("snap_utc").drop_duplicates(["gpu_model", "date"], keep="last")
    return o[["date", "gpu_model", "usd_per_gpu_hr"]]


def load_silicondata(gpus):
    files = glob.glob(str(NVDA / "data" / "obs" / "date=*" / "silicondata_*.parquet"))
    if not files:
        return pd.DataFrame(columns=["date", "gpu_model", "usd_per_gpu_hr"])
    rows = [pd.read_parquet(f, columns=["gpu_model", "tier", "usd_per_gpu_hr", "as_of", "collected_at_utc"]) for f in files]
    sd = pd.concat(rows, ignore_index=True)
    sd = sd[sd.tier.eq("neocloud") & sd.gpu_model.isin(gpus)].copy()

    def parse_asof(s):
        if pd.isna(s) or s == "":
            return pd.NaT
        for fmt in ("%b %d, %Y", "%B %d, %Y", "%b %d %Y"):
            try:
                return dt.datetime.strptime(str(s), fmt).date()
            except ValueError:
                pass
        return pd.NaT

    sd["date"] = sd.as_of.map(parse_asof)
    sd = sd.dropna(subset=["date"])
    sd["ts"] = pd.to_datetime(sd.collected_at_utc, utc=True)
    sd = sd.sort_values("ts").drop_duplicates(["gpu_model", "date"], keep="last")
    return sd[["date", "gpu_model", "usd_per_gpu_hr"]]


def series_starts(frames):
    """Return {name: {gpu: first_date or None}} for a dict of DataFrames with date, gpu_model."""
    out = {}
    for name, df in frames.items():
        out[name] = {}
        if df is None or not len(df):
            continue
        for g, d in df.groupby("gpu_model"):
            out[name][g] = min(d["date"])
    return out


def print_starts(starts, chips, end):
    print(f"Chart window: earliest series {min((d for s in starts.values() for d in s.values()), default='n/a')} → {end}")
    header = f"{'GPU':<16} {'list median':<12} {'Vast fills':<12} {'Akash ≥1h':<12} {'Ornn settle':<12} {'Silicon Data':<12}"
    print(header)
    for g, label in chips:
        def fmt(name):
            d = starts.get(name, {}).get(g)
            return d.isoformat() if d else "—"
        print(f"{label:<16} {fmt('list'):<12} {fmt('fills'):<12} {fmt('akash'):<12} {fmt('ornn'):<12} {fmt('sd'):<12}")


def plot(list_m, fills_m, akash, ornn, sd, chips, out: Path, end):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    import matplotlib.ticker as mticker

    starts = []
    for df in (list_m, fills_m, akash, ornn, sd):
        if len(df):
            starts.append(min(df["date"]))
    start = min(starts) if starts else dt.date(2026, 9, 5)
    calendar = daily_index(start, end)

    # drop chips with no series at all
    present = []
    for g, label in chips:
        has = any(len(df) and (df.gpu_model == g).any() for df in (list_m, fills_m, akash, ornn, sd))
        if has:
            present.append((g, label))
    if not present:
        raise SystemExit("no series to plot")

    n = len(present)
    fig, axes = plt.subplots(n, 1, sharex=True, figsize=(11.5, 2.15 * n + 1.6),
                             gridspec_kw={"hspace": 0.18})
    if n == 1:
        axes = [axes]
    fig.suptitle(
        f"GPU rental prices — USD per GPU-hour  ·  {start:%d %b %Y} to {end:%d %b %Y}",
        fontsize=13, fontweight="bold", y=0.995, x=0.55,
    )

    plotted = {"list": False, "fills": False, "akash": False, "ornn": False, "sd": False}
    for ax, (g, label) in zip(axes, present):
        def series(df):
            if not len(df):
                return pd.Series(dtype=float)
            d = df[df.gpu_model == g]
            if not len(d):
                return pd.Series(dtype=float)
            return d.set_index("date")["usd_per_gpu_hr"].sort_index()

        s_list = reindex_break(series(list_m), calendar)
        s_fill = reindex_break(series(fills_m), calendar)
        s_ak = reindex_break(series(akash), calendar)
        s_orn = reindex_break(series(ornn), calendar)
        s_sd = reindex_break(series(sd), calendar)

        def line(s, **kw):
            if s.notna().any():
                ax.plot(s.index, s.values, **kw)
                return True
            return False

        if line(s_list, color=C_LIST, lw=1.85, zorder=3):
            plotted["list"] = True
        if line(s_fill, color=C_FILL, lw=1.5, ls=(0, (4, 2.2)), marker="o", ms=3,
                markerfacecolor="white", markeredgewidth=0.9, zorder=4):
            plotted["fills"] = True
        if s_ak.notna().any():
            ax.plot(s_ak.index, s_ak.values, color=C_AKASH, lw=1.4, marker="s", ms=4.2,
                    zorder=5)
            plotted["akash"] = True
            ntab = akash[akash.gpu_model == g].set_index("date")["n"]
            ak_pts = s_ak.dropna()
            # If every Akash point is thin and sits far below the other series, one panel note
            # beats a pile of n=1 labels on the axis.
            other = pd.concat([s_list, s_fill, s_orn, s_sd]).dropna()
            ak_vals = ak_pts.astype(float)
            isolated_low = (
                len(other) > 0
                and float(ak_vals.max()) < 0.4 * float(other.min())
                and bool((ntab.fillna(0) < 5).all())
            )
            if isolated_low:
                n_tot = int(ntab.sum()) if len(ntab) else len(ak_pts)
                ax.annotate(
                    f"Akash ≥1h  ${ak_vals.median():.2f}  ({len(ak_pts)} days, {n_tot} leases, all n<5)",
                    xy=(ak_pts.index[len(ak_pts)//2], ak_vals.median()),
                    xytext=(8, 14), textcoords="offset points",
                    fontsize=7, color=C_AKASH, ha="left",
                    arrowprops=dict(arrowstyle="-", color=C_AKASH, lw=0.6),
                )
            else:
                last_x = None
                for t, v in ak_pts.items():
                    key = t.date() if hasattr(t, "date") else pd.Timestamp(t).date()
                    n_ = int(ntab.get(key, 0))
                    if n_ <= 0 or n_ >= 5:
                        continue
                    if last_x is not None and (t - last_x).days < 6:
                        continue
                    ax.annotate(f"n={n_}", (t, v), textcoords="offset points", xytext=(3, 7),
                                fontsize=6.5, color=C_AKASH, ha="left")
                    last_x = t
        if line(s_orn, color=C_ORNN, lw=1.6, zorder=2):
            plotted["ornn"] = True
        if line(s_sd, color=C_SD, lw=1.5, marker="D", ms=2.6, zorder=3):
            plotted["sd"] = True

        ax.set_ylabel(label, fontsize=9.5, fontweight="normal", rotation=0, ha="right", va="center", labelpad=14)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("$%g"))
        ax.grid(True, axis="y", alpha=0.35, lw=0.6)
        ax.grid(True, axis="x", alpha=0.2, lw=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xlim(pd.Timestamp(start) - pd.Timedelta(days=1), pd.Timestamp(end) + pd.Timedelta(days=1))
        vals = pd.concat([s_list, s_fill, s_ak, s_orn, s_sd]).dropna()
        if len(vals):
            lo, hi = float(vals.min()), float(vals.max())
            pad = max((hi - lo) * 0.12, 0.15)
            # High-priced chips with a narrow range (GB200/GB300, 2–4 providers): start at 0
            # so a listing-mix step is not visually exaggerated.
            thin_list = False
            if len(list_m):
                lp = list_m[list_m.gpu_model == g]
                thin_list = len(lp) > 0 and int(lp.n_providers.max()) <= 4
            if (lo >= 8 and (hi - lo) / max(hi, 1e-9) < 0.4) or thin_list:
                ymin = 0
            else:
                ymin = 0 if lo < 1.2 else max(0, lo - pad)
            ax.set_ylim(ymin, hi + pad)
        nprov = None
        if len(list_m):
            lp = list_m[list_m.gpu_model == g]
            if len(lp):
                nprov = (int(lp.n_providers.min()), int(lp.n_providers.max()))
        if nprov and nprov[1] <= 4:
            ax.text(0.01, 0.92, f"list: {nprov[0]}–{nprov[1]} providers", transform=ax.transAxes,
                    fontsize=7, color="#555", va="top")

    axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
    axes[-1].xaxis.set_minor_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axes[-1].tick_params(axis="x", which="major", labelsize=9, pad=4)
    # mid-month labels so Sep–Dec is readable
    axes[-1].xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %-d"))

    handles = []
    labels = []
    from matplotlib.lines import Line2D
    if plotted["list"]:
        handles.append(Line2D([0], [0], color=C_LIST, lw=1.85))
        labels.append("List median (cross-provider, on-demand)")
    if plotted["fills"]:
        handles.append(Line2D([0], [0], color=C_FILL, lw=1.5, ls=(0, (4, 2.2)), marker="o",
                              markerfacecolor="white", ms=4))
        labels.append("Vast.ai inferred fill (indicative)")
    if plotted["akash"]:
        handles.append(Line2D([0], [0], color=C_AKASH, lw=1.4, marker="s", ms=5))
        labels.append("Akash on-chain lease (≥1h; n<5 labeled)")
    if plotted["ornn"]:
        handles.append(Line2D([0], [0], color=C_ORNN, lw=1.6))
        labels.append("Ornn OCPI daily settle")
    if plotted["sd"]:
        handles.append(Line2D([0], [0], color=C_SD, lw=1.5, marker="D", ms=4))
        labels.append("Silicon Data index")
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               fontsize=8.2, bbox_to_anchor=(0.55, 0.968), columnspacing=1.3, handletextpad=0.5)
    gap_txt = ", ".join(d.strftime("%b %-d") for d in KNOWN_GAPS)
    fig.text(0.5, 0.008,
             f"USD per GPU-hour. Tracker list/fill gaps with no snapshot: {gap_txt} (lines break). "
             "Inferred fills are not executed trades.",
             ha="center", va="bottom", fontsize=7.5, color="#444")
    fig.subplots_adjust(left=0.15, right=0.98, top=0.89, bottom=0.055)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    plt.close(fig)
    return start, present


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--out", help="output PNG (default: charts/price_history_YYYY-MM-DD.png, ET today)")
    ap.add_argument("--end", help="end date YYYY-MM-DD (default: today ET, or latest data if earlier)")
    args = ap.parse_args(argv)

    now = utcnow().astimezone(ET)
    gpus = [g for g, _ in CHIPS]
    list_m = load_list_medians(gpus)
    fills_m = load_fills(gpus)
    akash = load_akash(gpus)
    ornn = load_ornn(gpus)
    sd = load_silicondata(gpus)

    latest = []
    for df in (list_m, fills_m, akash, ornn, sd):
        if len(df):
            latest.append(max(df["date"]))
    end = dt.date.fromisoformat(args.end) if args.end else (max(latest) if latest else now.date())
    out = Path(args.out) if args.out else TXN / "charts" / f"price_history_{end.isoformat()}.png"

    start, present = plot(list_m, fills_m, akash, ornn, sd, CHIPS, out, end)
    starts = series_starts({"list": list_m, "fills": fills_m, "akash": akash, "ornn": ornn, "sd": sd})
    print_starts(starts, present, end)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
