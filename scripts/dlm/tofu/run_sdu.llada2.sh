#!/usr/bin/env bash
set -euo pipefail

MODEL=llada2.0 exec bash "$(dirname "$0")/run_sdu.sh" --sweep "$@"
