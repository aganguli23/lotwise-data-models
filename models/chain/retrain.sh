#!/bin/bash
# The retrain, every January: the fundamentals model goes stale within a year or two (split_why.py), the other parts keep longer. About 5 minutes.
# First refresh the raw city files in pipelines/.cache (sales, permits, newest PLUTO: see the top of pipelines/universe_cre.py).
set -e
cd "$(dirname "$0")/../../api"
PY="../models/.venv/bin/python -u -W ignore"; LIB=../pipelines/.cache/hist/lib:../pipelines/.cache/lead_test/lib
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
if [ "$1" != "--same-data" ]; then rm -f ../pipelines/.cache/err/buildings.npz; PYTHONPATH=$LIB $PY ../pipelines/universe_cre.py; fi
export PYTHONPATH=.:../models/chain:../models/areas:../pipelines:$LIB
$PY ../models/chain/blend.py       # full rolling test of the 4 and 10 year copies and their blend
$PY ../models/chain/ship.py        # this year's recipe, installed
$PY ../models/chain/handover.py       # the same test with the gradual handover between yearly models
$PY ../models/chain/history_check.py  # the live engine must match the model of every year (gap near 0%)
$PY -m lotwise.calibrate_v2        # air rights and ground lease multiples on the new land values
.venv/bin/python -m pytest -q ../tests/test_seller_v2.py
git checkout -q -- catboost_info 2>/dev/null || true
