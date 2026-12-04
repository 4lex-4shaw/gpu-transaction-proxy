#!/usr/bin/env bash
# One-off experiment: N paired (back-to-back) datacenter-GPU Vast snapshots, M minutes apart; pairs let us
# separate API flicker from real state changes.
cd "$(dirname "$0")"; mkdir -p logs
N=${1:-6}; M=${2:-20}
for i in $(seq 1 $N); do
  echo "pair $i $(date -Is)"
  for k in 1 2; do PYTHONPATH=. timeout 300 ${PY:-.venv/bin/python} tcollect/vast_occ.py --dc >/dev/null 2>&1 && echo " vast_dc ok $k $(date +%T)"; done
  PYTHONPATH=. timeout 120 ${PY:-.venv/bin/python} tcollect/shadeform_avail.py >/dev/null 2>&1 && echo " shadeform ok"
  [ $i -lt $N ] && sleep $((M*60))
done
echo "done $(date -Is)"
