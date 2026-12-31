#!/usr/bin/env bash
# Repeat training blocks until finished, dropping the GPU lock between them.
set -u
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
lock="${GPU_LOCK:-/tmp/gpu.lock}"
while true; do
  flock "$lock" nice -n 15 .venv/bin/python scripts/train.py "$@"
  status=$?
  [ "$status" -eq 75 ] || exit "$status"
  sleep 5 # gives a waiting process the chance to take the lock
done
