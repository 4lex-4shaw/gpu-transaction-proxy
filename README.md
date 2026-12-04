# txn/ — public proxies for GPU *transaction* prices

Collects public data that sits closer to *executed* GPU rental prices than list prices: on-chain leases (Akash, Nosana),
Vast.ai occupancy and rental starts, inferred fills from an offer tracker's snapshot history, and transaction-based indices (Ornn OCPI).
Plain Python, no API keys, no LLM. All prices normalised to USD per GPU-hour.

Runs standalone. Optionally reads an NVDA offer tracker's append-only snapshots (read-only) for the inferred-fills backfill and
Silicon Data / RunPod comparisons. Environment:
- `NVDA_TRACKER_ROOT` — tracker root containing `data/raw/vast`, `data/raw/shadeform`, `data/obs` (default: parent of this repo). If absent, backfill/comparison sections are skipped.
- `TXN_DATA` — where to write data (default: `./data`).
No credentials are used or needed.

## Setup
    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

## Run
    .venv/bin/python run_txn.py            # daily, idempotent (skips sources already OK today, ET)
    .venv/bin/python run_txn.py --snapshot # optional intraday Vast/Shadeform/RunPod snapshot
    ... --force | --report-only
    .venv/bin/python history_chart.py              # charts/price_history_YYYY-MM-DD.png (gitignored)
Outputs: `reports/YYYY-MM-DD.md`, `reports/YYYY-MM-DD_summary.md` (compact block for the main daily report),
parquet under `data/<table>/date=YYYY-MM-DD/`, raw responses under `data/raw/<source>/<day>/<HHMMSSZ>_<sha>.<ext>.gz`,
run log `data/runs.csv`. Re-runs add files (`_vN`, `_1` suffixes); nothing is overwritten.

## Price-history chart

`history_chart.py` rebuilds a multi-panel PNG (one chip each: H100 SXM, H200, B200, B300, GB300, A100 80G, and GB200 when data exist) with, where available:

- cross-provider on-demand list median (same method as the offer-tracker daily report)
- Vast.ai inferred-fill median (dashed; indicative, not an executed trade)
- Akash on-chain lease daily median (leases that ran ≥1 hour; thin samples labeled)
- Ornn OCPI daily settles (free ~90-day history; this is the longest series, from 5 Sep 2026)
- Silicon Data neocloud index (plotted on the index as-of date)

The shared x-axis starts at the earliest series. Lines break on days with no observation (tracker gaps: 18, 24, 25 and 27 Oct 2026). The PNG is written under `charts/` and is not committed.

## Output schema (parquet tables, `data/<table>/date=YYYY-MM-DD/<source>_<HHMMSSZ>.parquet`)
| table | one row per | key columns |
|---|---|---|
| vast_occ | physical GPU per snapshot | snap_utc, gpu_name, gpu_model, machine_id, host_id, gpu_id, free, ask_per_gpu, ask_1gpu, min_bid_per_gpu, geolocation, verification, reliability, truncated |
| shadeform_avail | instance type × region per snapshot | snap_utc, cloud, instance_type, region, key, gpu_model, num_gpus, usd_per_gpu_hr, available |
| runpod_stock | GPU type × count × cloud per snapshot | snap_utc, gpu_type, gpu_model, cloud, gpu_count, stock, price_per_gpu, bid_per_gpu (rows written before 2026-12-04 18:40Z have total-not-per-GPU price for count>1) |
| akash_active | active GPU lease per snapshot | snap_utc, lease_id, owner, provider, dseq, created_height, created_utc_est, duration_h, gpus, gpu_model, gpu_req, denom, price_per_block, usd_per_gpu_hr, block_time_s |
| akash_leases | executed GPU lease (first seen / refreshed) | same as akash_active + state, closed_height, close_reason; dedupe on lease_id keeping latest snap_utc |
| akash_scan | collector run | scanned_from, scanned_to (block heights), block_time_s, akt_usd |
| nosana_markets / nosana_jobs | market per snapshot / completed job | job_id, market, gpu_model, time_start_utc, time_end_utc, duration_h, status, usd_reward_per_hour, usd_paid_per_hour_est, image, filler |
| ornn_index | index print | kind (settle/live), gpu_name, gpu_model, as_of_utc, usd_per_gpu_hr |
| ionet_market | hardware model per snapshot | hardware_name, gpu_model, price, *_price, total, hired, idle |
| fills_vast | GPU model × daily interval | date, prev_date, free_gpus(_prev), free_change, implied_fills, fills_partial, fills_whole, exits, pending_whole, fill_px_median/p25/p75, listed_px_median(_prev), fill_vs_listed, computed_utc |
| fills_vast_events | implied-fill GPU | date, prev_date, gpu_model, machine_id, gpu_id, ask, tier (partial/whole/exit/pending) |
| fills_shadeform | GPU model × daily interval | avail_keys, avail_change, sellouts, restocks, sellout_px_median, avail_px_median |
| daily_summary | report build | day, report path, summary text |
Derived tables are recomputed each run and appended with `computed_utc`; read the latest `computed_utc`.

## Sources
| source | what | type |
|---|---|---|
| vast_occ | every listed Vast offer, rentable=True **and** rentable=False, reduced to one row per physical GPU (machine_id, gpu_id) | direct occupancy + rental starts |
| fills.py (vast) | backfill from tracker snapshots since 2026-10-10: GPU free on day t, not free on t+1 | inferred fills |
| shadeform_avail / fills.py | instance×region availability flips | weak sell-out signal |
| runpod_stock | stockStatus grid (1/2/4/8 GPUs × secure/community) | scarcity only (no ids) |
| akash_chain | Akash Cosmos REST + CometBFT RPC: active leases, deployments (GPU specs), providers; new leases via tx_search | **executed on-chain leases** |
| nosana | Nosana indexer: completed jobs with market (GPU) and USD/hr | executed jobs (fixed market prices; mostly Folding@home filler) |
| ornn_txn | Ornn OCPI daily settles (3 months, free JSON) + intraday live value | transaction-based index |
| ionet | io.net explorer market snapshot (price, hired/total) | list price; hired always = total so far |

## Known limits
- Vast's bundles API is non-deterministic (measured 2026-12-04, 10 snapshots over 1 h): back-to-back queries a minute apart share
  only ~85-100% of free GPUs and ~80-88% of occupied GPUs. Occupancy *levels* are stable (within ~±2-3pp across snapshots) and
  are the robust metric. GPU-level fill/rental-start counts are noise-dominated: counts over 10, 16 and 33 min intervals did not
  scale with interval length. Daily runs take a second datacenter snapshot right after the full one and
  `fills.paired_transitions` only counts states that agree across the pair, but residual flicker remains.
  The backfill (single daily snapshots) inherits this: implied fills include flicker, which is price-neutral and pulls
  fill-price medians toward listed medians.
- Vast queries return at most 64 offers; results at the cap are split by num_gpus (vast_occ) or excluded (backfill).
- Akash lease price covers the whole deployment group (CPU/RAM/storage too) ÷ GPUs. Some tenants dominate (see top-tenant share);
  the B300 leases (~$0.31) are a single tenant and look non-arm's-length.
- Ornn gives settled index values, not trade prints. SF Compute fills need an API token (401). Silicon Data: paid API.

## Quarterly fundamentals (not built)
CoreWeave (CRWV) 10-Q/10-K: revenue, RPO/backlog, contracted power, GPU count → revenue per GPU-hour and reserved-pricing check.
Nebius (NBIS) 6-K/20-F: ARR, GPU fleet, capex. Oracle (ORCL) 10-Q: RPO (OCI backlog). Applied Digital (APLD), IREN, Lambda (if/when
filing), Microsoft/Amazon/Alphabet segment disclosures for capacity commentary; NVIDIA 10-Q for data-center revenue and cloud
commitments (multi-year cloud service agreements disclosed in purchase obligations).
