#!/usr/bin/env bash

# Try to start a local version memcached, but fail gracefully if we can't.
memcached -u root -d -m 1024 || true
ngpu=1
tport=$((12000 + RANDOM % 50000))

python -m torch.distributed.run \
    --nproc_per_node=${ngpu} \
    --node_rank=0 \
    --local-rank=0 \
    --local_rank=0 \
    --master_port=${tport} \
    slicer_cli_web.cli_list_entrypoint "$@"