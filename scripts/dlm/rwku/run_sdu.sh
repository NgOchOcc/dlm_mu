#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: SDU_MASK_CACHE=<cache.json|directory> $0 <dream|llada|llada2> <gpus> <forget.json|directory> [Hydra overrides]"
    echo "Build the cache with scripts/dlm/sdu_precompute.py --data-file <forget.json>."
    echo "For multiple corpora, name each cache file after its corpus JSON file."
}

if [[ "${1:-}" == --help ]]; then
    usage
    exit 0
fi
if (( $# < 3 )) || [[ -z "$2" ]]; then
    usage >&2
    exit 2
fi

source "$(dirname "$0")/train_common.sh"
rwku_setup "$1" "$2" "$3"
shift 3

for arg in "$@"; do
    [[ "$arg" != trainer=* ]] || die "run_sdu.sh uses DiffusionSDU"
done
for file in "${RWKU_FILES[@]}"; do
    setting=$(python3 scripts/dlm/rwku/corpus_info.py setting "$file")
    rwku_train DiffusionSDU "$file" "$setting" "$@"
done
