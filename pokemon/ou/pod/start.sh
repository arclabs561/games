#!/usr/bin/env bash
# start.sh THREADS   On the rented machine: builds the engine and runs the plan. rent.sh starts it.
# Use one thread for each real core, less one: on 16 cores 15 threads took 11.9 s a round, 24 took 12.7 and 31 took 13.6.
set -eo pipefail
cd /root/t
date
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
lscpu | grep 'Model name'
{
  apt-get -qq update
  apt-get -qq install -y rustup build-essential libmimalloc2.0
  rustup set profile minimal
  rustup default stable
} > apt.txt 2>&1
mkdir -p engine
tar -xzf engine.tar.gz -C engine
(cd engine/src/rust_env && cargo build --release --locked -q --target-dir target)
# With mimalloc a round took 7.4 s and not 8.4.
export PYTHONPATH=/root/t GEN3AI_DIR=/root/t/engine LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libmimalloc.so.2
python -m pokemon.ou.pod.run plan.json teams.json field.json "$1"
