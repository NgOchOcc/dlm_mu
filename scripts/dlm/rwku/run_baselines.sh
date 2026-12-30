#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: $0 <dream|llada|llada2> <gpus> <forget.json|directory> [methods] [Hydra overrides]"
    echo "Methods: GA, GD, NPO, SimNPO, WGA, MDU, BST, SelectiveUnlearning, WHP"
    echo "Default: GA. Use a comma-separated list. WHP needs WHP_LABELS."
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

methods=${METHODS:-GA}
if [[ -n "${1:-}" && "$1" != *=* && "$1" != -* ]]; then
    methods=$1
    shift
fi
extra=()
for arg in "$@"; do
    case "$arg" in
        trainer=*) methods=${arg#trainer=} ;;
        *) extra+=("$arg") ;;
    esac
done
parse_methods "$methods"
(( ${#METHODS_LIST[@]} )) || die "no baseline methods selected"
for trainer in "${METHODS_LIST[@]}"; do
    case "$trainer" in
        DiffusionSDU) die "use run_sdu.sh for SDU" ;;
        DiffusionFinetune) die "select a diffusion unlearning trainer" ;;
    esac
done

for file in "${RWKU_FILES[@]}"; do
    setting=$(python3 scripts/dlm/rwku/corpus_info.py setting "$file")
    for trainer in "${METHODS_LIST[@]}"; do
        rwku_train "$trainer" "$file" "$setting" ${extra[@]+"${extra[@]}"}
    done
done
