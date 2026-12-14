#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
out=$(realpath -m ../../cache/glm_fp8)
mkdir -p "$out"
flags=()
mode=${1:?build, cpu or test}
shift
case "$mode" in
    build)
        set -- bash -ec 'cmake -S /work -B /out/build -DCMAKE_BUILD_TYPE=Release
            cmake --build /out/build -j4' ;;
    cpu) flags+=(-e TORCH_DEVICE_BACKEND_AUTOLOAD=0) ;;
    test)
        card=10
        info=$(sudo -n npu-smi info)
        grep -Eq "No running processes found in NPU $card[[:space:]]" <<<"$info" &&
        grep -Eq "[|] $card[[:space:]]+910B4-1[[:space:]]+[|] OK" <<<"$info" ||
            { echo "NPU $card unavailable" >&2; exit 1; }
        mapfile -t running < <(sudo -n docker ps -q)
        if (( ${#running[@]} )); then
            mapped=$(sudo -n docker inspect --format '{{range .HostConfig.Devices}}{{.PathOnHost}} {{end}}' "${running[@]}")
            if grep -Eq "/dev/davinci$card[[:space:]]" <<<"$mapped"; then
                echo "NPU $card reserved" >&2; exit 1
            fi
        fi
        flags+=(--device /dev/davinci10 --device /dev/davinci_manager
            --device /dev/devmm_svm --device /dev/hisi_hdc
            -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro
            -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro
            -v /etc/ascend_install.info:/etc/ascend_install.info:ro
            -v /usr/local/dcmi:/usr/local/dcmi:ro)
        set -- python3 -u bench.py "$@" ;;
    *) exit 2 ;;
esac
exec sudo -n docker run --rm --init -i --name "glm-fp8-b-$mode" --network none --ipc private     -w /work -v "$PWD:/work:ro" -v "$out:/out" -v /data1/apo/GLM-5.3-Flash:/model:ro     -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1     -e TASK_QUEUE_ENABLE=0 -e ASCEND_CACHE_PATH=/out/ascend "${flags[@]}" qwen4-ascend:baseline "$@"
