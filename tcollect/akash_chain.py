"""Akash on-chain executed leases (public Cosmos REST + CometBFT RPC; no console API).

Lease price is uact per block for the whole deployment group (GPU + CPU/RAM/storage). Since BME
(AEP-76, final 2026-03-23) all lease pricing is in ACT, a protocol USD-pegged credit: 1 ACT ~= $1,
uact = 1e-6 ACT. Legacy uakt leases are converted with CoinGecko AKT/USD.
USD/GPU-hr = price_per_block * blocks_per_hour / 1e6 / gpus_in_group.
GPU model comes from the group's gpu attributes, resolved against the winning provider's
advertised capabilities when the tenant allowed several models or '*'."""
from __future__ import annotations
import json, re, time, glob, datetime as dt
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from common import session, fetch, archive, write_rows, log_run, utcnow, core, read_table, DATA

RESTS = ["https://akash-rest.publicnode.com", "https://akash-api.polkachu.com", "https://rest-akash.ecostake.com", "https://api.akashnet.net"]
RPCS = ["https://akash-rpc.publicnode.com", "https://akash-rpc.polkachu.com", "https://rpc-akash.ecostake.com"]
MKT, DEP, PROV = "/akash/market/v1beta5", "/akash/deployment/v1beta4", "/akash/provider/v1beta4"
MIN_UACT_PER_BLOCK = 100     # ~$0.06/hr; below this a lease is never a GPU lease worth tracking
SRC = "akash_chain"

def _get(s, path, ts, params=None, bases=RESTS, save=True, timeout=(10, 120)):
    last = None
    for b in bases:
        try:
            r = s.get(b + path, params=params, timeout=timeout)
            if save: r.raw_ref = archive(SRC, r.content, "json", ts)
            if r.status_code >= 400: raise RuntimeError(f"HTTP {r.status_code} {b}{path}")
            return r.json()
        except Exception as ex:
            last = ex
    raise last

def paged(s, path, ts, params, key, limit=1000, save=True):
    out, nk = [], None
    while True:
        p = dict(params, **{"pagination.limit": limit})
        if nk: p["pagination.key"] = nk
        j = _get(s, path, ts, p, save=save); out += j.get(key, [])
        nk = (j.get("pagination") or {}).get("next_key")
        if not nk: return out

def chain_clock(s, ts):
    h = _get(s, "/cosmos/base/tendermint/v1beta1/blocks/latest", ts)["block"]["header"]
    H = int(h["height"]); t1 = pd.Timestamp(h["time"])
    h0 = _get(s, f"/cosmos/base/tendermint/v1beta1/blocks/{H - 10000}", ts)["block"]["header"]
    bt = (t1 - pd.Timestamp(h0["time"])).total_seconds() / 10000
    return H, t1, bt

def akt_usd(s, ts):
    try:
        r = fetch(s, SRC, "https://api.coingecko.com/api/v3/simple/price?ids=akash-network&vs_currencies=usd", ts)
        return float(r.json()["akash-network"]["usd"])
    except Exception:
        return None

def to_usd_per_block(price, akt):
    a = float(price["amount"]); d = price["denom"]
    if d == "uact": return a / 1e6
    if d == "uakt": return a / 1e6 * akt if akt else None
    if "ibc/" in d: return a / 1e6       # legacy USDC leases
    return None

_MRX = re.compile(r"vendor/nvidia/model/([^/]+)(?:/ram/([^/]+))?(?:/interface/([^/]+))?")

def _parse(k):
    m = _MRX.search(k); return (m.group(1).lower(), m.group(2), m.group(3)) if m else None

def provider_caps(provs):
    caps = {}
    for p in provs:
        c = set()
        for a in p.get("attributes", []):
            if a["key"].startswith("capabilities/gpu/vendor/nvidia/model/") and str(a.get("value")).lower() == "true":
                x = _parse(a["key"])
                if x: c.add(x)
        caps[p["owner"]] = c
    return caps

def canon(model, ram, iface):
    m = model.replace("pro6000", "RTX PRO 6000 ").replace("rtx", "RTX ").upper()
    if re.fullmatch(r"\d{4}", model): m = "RTX " + model
    if model.startswith("h100") and iface: m += " SXM" if iface == "sxm" else " PCIe"
    if model.startswith("a100") and ram and ram.startswith("40"): m += " 40GB"
    if model.startswith("a100") and iface == "pcie": m += " PCIe"
    g = core.canon_gpu(m)
    if g == "H100_SXM" and not iface: g = "H100_unspec"
    if g == "UNMAPPED": g = "other:" + model
    return g

def resolve(attrs, provider, caps):
    want = [_parse(a["key"]) for a in attrs]; want = [w for w in want if w]
    names = {w[0] for w in want}
    pc = caps.get(provider, set())
    cand = pc if (not names or "*" in names) else {c for c in pc if c[0] in names}
    cand_models = {c[0] for c in cand}
    if len(names) == 1 and "*" not in names:
        model = next(iter(names))
    elif len(cand_models) == 1:
        model = next(iter(cand_models))
    else:
        return "AMBIGUOUS", ",".join(sorted(names))
    ram = next((w[1] for w in want if w[0] == model and w[1]), None) or next((c[1] for c in cand if c[0] == model and c[1]), None)
    ifs = {w[2] for w in want if w[0] == model and w[2]} or {c[2] for c in cand if c[0] == model and c[2]}
    return canon(model, ram, next(iter(ifs)) if len(ifs) == 1 else None), model

def gpu_groups(deps):
    g = {}
    for d in deps:
        for grp in d.get("groups", []):
            n, attrs = 0, []
            for r in grp["group_spec"]["resources"]:
                u = int(r["resource"]["gpu"]["units"]["val"]) * int(r.get("count") or 1)
                if u > 0: n += u; attrs += r["resource"]["gpu"]["attributes"]
            if n: g[(grp["id"]["owner"], str(grp["id"]["dseq"]), int(grp["id"]["gseq"]))] = (n, attrs)
    return g

def lease_rows(leases, groups, caps, H, t_now, bt, akt, ts, kind):
    rows = []
    for l in leases:
        L = l.get("lease", l); i = L["id"]
        k = (i["owner"], str(i["dseq"]), int(i["gseq"]))
        if k not in groups: continue
        n, attrs = groups[k]
        upb = to_usd_per_block(L["price"], akt)
        model, req = resolve(attrs, i["provider"], caps)
        created = int(L.get("created_at") or 0); closed = int(L.get("closed_on") or 0)
        rows.append({"snap_utc": ts.isoformat(), "kind": kind, "lease_id": f"{i['owner']}/{i['dseq']}/{i['gseq']}/{i['oseq']}/{i['provider']}",
                     "owner": i["owner"], "dseq": str(i["dseq"]), "provider": i["provider"], "state": L.get("state"),
                     "created_height": created, "closed_height": closed or None,
                     "created_utc_est": (t_now - pd.Timedelta(seconds=(H - created) * bt)).isoformat() if created else None,
                     "duration_h": ((closed or H) - created) * bt / 3600 if created else None,
                     "close_reason": L.get("reason") if closed else None,
                     "gpus": n, "gpu_model": model, "gpu_req": req, "denom": L["price"]["denom"], "price_per_block": float(L["price"]["amount"]),
                     "usd_per_gpu_hr": (upb * 3600 / bt / n) if upb is not None else None, "block_time_s": bt})
    return rows

def _dep_info(s, ts, owner, dseq):
    try: return _get(s, f"{DEP}/deployments/info", ts, {"id.owner": owner, "id.dseq": dseq}, save=False, timeout=(10, 30))
    except Exception: return None

def fetch_deps(s, ts, keys, workers=8):
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(lambda k: _dep_info(s, ts, *k), keys))
    res = [r for r in res if r]
    archive(SRC, json.dumps(res).encode(), "deployinfo.json", ts)      # one combined archive
    return res

def new_leases_since(s, ts, h_from, h_to):
    """EventLeaseCreated via CometBFT tx_search over (h_from, h_to]."""
    out, page = [], 1
    q = f"\"message.action='/akash.market.v1beta5.MsgCreateLease' AND tx.height>{h_from} AND tx.height<={h_to}\""
    while True:
        j = _get(s, "/tx_search", ts, {"query": q, "per_page": 100, "page": page, "order_by": '"asc"'}, bases=RPCS)["result"]
        for tx in j["txs"]:
            for e in tx["tx_result"]["events"]:
                if e["type"].endswith("EventLeaseCreated"):
                    a = {x["key"]: x["value"] for x in e["attributes"]}
                    out.append({"lease": {"id": json.loads(a["id"]), "price": json.loads(a["price"]), "created_at": tx["height"], "state": "unknown"}})
        if page * 100 >= int(j["total_count"]): return out
        page += 1

def last_scanned_height():
    df = read_table("akash_scan")
    return int(df.scanned_to.max()) if len(df) else None

def collect(ts=None, backfill_from_utc=None):
    ts = ts or utcnow(); s = session()
    H, t_now, bt = chain_clock(s, ts); akt = akt_usd(s, ts)
    provs = paged(s, f"{PROV}/providers", ts, {}, "providers"); caps = provider_caps(provs)
    active = paged(s, f"{MKT}/leases/list", ts, {"filters.state": "active"}, "leases")
    deps = paged(s, f"{DEP}/deployments/list", ts, {"filters.state": "active"}, "deployments")
    groups = gpu_groups(deps)
    rows = lease_rows(active, groups, caps, H, t_now, bt, akt, ts, "active")
    write_rows("akash_active", SRC, rows, ts)
    prev = last_scanned_height()
    if backfill_from_utc is not None:
        h_from = H - int((t_now - pd.Timestamp(backfill_from_utc)).total_seconds() / bt)
        closed = paged(s, f"{MKT}/leases/list", ts, {"filters.state": "closed"}, "leases", limit=5000)
        cand = [l for l in closed + active if int(l["lease"]["created_at"]) > h_from]
    else:
        h_from = prev if prev else H - int(86400 / bt)
        cand = new_leases_since(s, ts, h_from, H)
    cand = [l for l in cand if (to_usd_per_block(l["lease"]["price"], akt) or 0) * 1e6 >= MIN_UACT_PER_BLOCK]
    keys = sorted({(l["lease"]["id"]["owner"], str(l["lease"]["id"]["dseq"])) for l in cand})
    infos = fetch_deps(s, ts, keys) if keys else []
    g2 = gpu_groups(infos)
    if backfill_from_utc is None and cand:   # refresh state (closed_on etc.) for tx_search hits
        def li(l):
            i = l["lease"]["id"]
            try:
                return _get(s, f"{MKT}/leases/info", ts, {"id.owner": i["owner"], "id.dseq": i["dseq"], "id.gseq": i["gseq"], "id.oseq": i["oseq"], "id.provider": i["provider"]}, save=False, timeout=(10, 30))
            except Exception: return None
        cand = [l for l in cand if (l["lease"]["id"]["owner"], str(l["lease"]["id"]["dseq"]), int(l["lease"]["id"]["gseq"])) in g2]
        with ThreadPoolExecutor(8) as ex: res = list(ex.map(li, cand))
        archive(SRC, json.dumps([r for r in res if r]).encode(), "leaseinfo.json", ts)
        cand = [r if r else l for r, l in zip(res, cand)]
    new = lease_rows(cand, g2, caps, H, t_now, bt, akt, ts, "executed")
    write_rows("akash_leases", SRC, new, ts)
    write_rows("akash_scan", SRC, [{"snap_utc": ts.isoformat(), "scanned_from": h_from, "scanned_to": H, "block_time_s": bt, "akt_usd": akt,
                                    "active_gpu_leases": len(rows), "executed_gpu_leases": len(new)}], ts)
    log_run(SRC, ts, "ok", len(rows) + len(new), f"active_gpu={len(rows)} executed={len(new)} H={H}")
    return rows, new

if __name__ == "__main__":
    import sys
    bf = sys.argv[1] if len(sys.argv) > 1 else None
    rows, new = collect(backfill_from_utc=bf)
    df = pd.DataFrame(rows); nf = pd.DataFrame(new)
    print("active gpu leases", len(df)); print(df.groupby("gpu_model").agg(n=("gpus", "size"), gpus=("gpus", "sum"), med=("usd_per_gpu_hr", "median")).to_string())
    if len(nf):
        print("executed", len(nf)); print(nf.groupby("gpu_model").agg(n=("gpus", "size"), gpus=("gpus", "sum"), med=("usd_per_gpu_hr", "median")).to_string())
