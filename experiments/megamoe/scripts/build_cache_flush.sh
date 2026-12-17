#!/usr/bin/env bash
# Build only the cache-control library used by the Ascend950 eager benchmark.
set -euo pipefail
if [[ $# != 1 || $1 != /* ]]; then
    echo "usage: bash build_cache_flush.sh /absolute/build-directory" >&2
    exit 2
fi
: "${ASCEND_HOME_PATH:?source the target CANN environment first}"
sdk=$ASCEND_HOME_PATH
compiler="$sdk/tools/bisheng_compiler/bin/bisheng"
identity=$(sha256sum "$sdk/compiler/version.info")
source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../kernels/cache_flush" && pwd)
build_dir=$1
mkdir -p -- "$build_dir"
exec 9>"$build_dir/cache-flush-build.lock"
flock -n 9 || { echo "An active builder owns $build_dir" >&2; exit 1; }
output="$build_dir/libmegamoe_cache_flush.so"
stage=$(mktemp -- "$build_dir/.libmegamoe_cache_flush.XXXXXXXX.so")
trap 'rm -f -- "$stage"' EXIT
arch_dir="$sdk/$(uname -m)-linux"
"$compiler" -std=c++17 -O2 -fPIC -shared -xasc --npu-arch=dav-3510 \
    --cce-auto-infer-kernel-type=false --cce-fatobj-link \
    "-DMEGAMOE_CACHE_CANN_SHA256=\"${identity%% *}\"" \
    -I"$sdk/include" -I"$arch_dir/include" -I"$sdk/include/experiment/runtime" \
    -I"$sdk/pkg_inc/runtime" -I"$arch_dir/pkg_inc/runtime" \
    -I"$sdk/compiler/tikcpp/tikcfw" -I"$sdk/compiler/tikcpp/tikcfw/interface" \
    -I"$sdk/compiler/tikcpp/tikcfw/impl" "$source_dir/cache_flush.cpp" \
    -Wl,-soname,libmegamoe_cache_flush.so -L"$sdk/lib64" -L"$arch_dir/lib64" \
    -lascendcl -lruntime -ldl -lstdc++ -o "$stage"
chmod 755 "$stage"
mv -f -- "$stage" "$output"
sha256sum -- "$output"
