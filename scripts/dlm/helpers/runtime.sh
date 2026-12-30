detect_gpus() {
    local n i out=""
    if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
        n=$(awk -F',' '{c=0; for (i=1; i<=NF; i++) if ($i ~ /[0-9]/) c++; print c}' \
            <<< "$CUDA_VISIBLE_DEVICES")
    else
        n=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)
    fi
    (( n > 0 )) || { echo 0; return; }
    for ((i = 0; i < n; i++)); do
        out+="${out:+,}$i"
    done
    echo "$out"
}

ngpus() { awk -F',' '{n=0; for (i=1; i<=NF; i++) if ($i ~ /[0-9]/) n++; print n}' <<< "$1"; }

assert_gpus() {
    local want have idx
    want=$(ngpus "$GPUS")
    (( want > 0 )) || die "GPUS is empty (got '$GPUS')"
    have=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)
    (( have > 0 )) || return 0
    for idx in ${GPUS//,/ }; do
        (( idx < have )) || die "GPUS='$GPUS' asks for device $idx but only $have GPU(s) present"
    done
}

free_port() {
    local port=$1
    while python -c "import socket,sys; s=socket.socket(); sys.exit(0 if s.connect_ex(('127.0.0.1',$port))==0 else 1)" 2>/dev/null; do
        port=$((port + 10))
    done
    echo "$port"
}

set_batch() {
    local n; n=$(ngpus "$GPUS")
    (( TRAIN_BS * n <= $1 )) || TRAIN_BS=$(( $1 / n ))
    GRAD_ACCUM=$(( $1 / (TRAIN_BS * n) ))
    (( TRAIN_BS * GRAD_ACCUM * n == $1 )) || die "effective batch $1 does not split over $n GPU(s)"
    export TRAIN_BS GRAD_ACCUM
}

_accelerate_run() {
    local accel=$1; shift
    local nproc port
    assert_gpus
    nproc=$(ngpus "$GPUS")
    port=$(free_port "${MAIN_PORT:-$DLM_PORT}")
    CUDA_VISIBLE_DEVICES=${GPUS} accelerate launch \
        --config_file "${accel}" \
        --num_processes "${nproc}" \
        --main_process_port "${port}" \
        "$@"
}

_dlm_init() {
    _dlm_load runtime
    export NCCL_NVLS_ENABLE NCCL_IB_DISABLE
    local user="${USER:-${SLURM_JOB_USER:-${LOGNAME:-$(id -un 2>/dev/null || echo user)}}}"
    export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/$user/triton_cache}"
    export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/$user/inductor_cache}"
    mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" 2>/dev/null || true

    local accel="$DLM_STANDARD_ACCEL"
    if [[ "${OFFLOAD:-1}" == 1 ]]; then
        accel="$DLM_OFFLOAD_ACCEL"
    fi
    TRAIN_ACCEL="${TRAIN_ACCEL:-$accel}"
    UNLEARN_ACCEL="${UNLEARN_ACCEL:-$accel}"
    EVAL_ACCEL="${EVAL_ACCEL:-$DLM_EVAL_ACCEL}"
    TRAIN_BS="${TRAIN_BS:-$DLM_TRAIN_BS}"
    GRAD_ACCUM="${GRAD_ACCUM:-$DLM_GRAD_ACCUM}"
    GPUS="${GPUS:-$(detect_gpus)}"
    EXP_OVERRIDE="${EXP:-}"
    read -r -a DEFAULT_METHODS <<< "$TOFU_METHODS"
}
