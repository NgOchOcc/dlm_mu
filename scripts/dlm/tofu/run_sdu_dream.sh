#!/usr/bin/env bash
set -euo pipefail

MODEL=dream exec bash "$(dirname "$0")/run_sdu.sh" --sweep "$@"
