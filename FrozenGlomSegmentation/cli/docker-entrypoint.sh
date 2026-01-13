#!/usr/bin/env bash

memcached -u root -d -m 1024 || true

python -m slicer_cli_web.cli_list_entrypoint "$@"