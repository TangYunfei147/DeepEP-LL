# MiniMax M3.1 Prefill on Ascend 950DT

本路径在 lueelu/DeepEP 的 `b4adf14e8e5195a57b354c177830bd8cba8c5174` 基础上开发。目标为同板 EP4，每卡 4096 行，H6144、I3072、E128、TopK4、S1。EP 和 TP 用同一组卡，路由专家按完整矩阵计算。均衡路由中每卡有 16384 个槽，4096 个本地，12288 个跨卡，32 个本地专家各处理 512 行。

## 计算与内存

- `mma_type="fp4xfp4_fp8xfp4"` 只允许直接 URMA 通道、原始 BF16 输入、一个 E4M3FN ND 共享专家，使用默认 SwiGLU、无截断、GMM2 后乘路由权重、BF16 回传。已有 W4A8 接口名保持不变。请显式传 `x=x_bf16`。不要预量化输入。
- 一个量化阶段从同一 BF16 块独立产生路由 E2M1 与共享 E4M3FN。每 32 个元素一个 E8M0，最大 BF16 指数分别减 2 和 8，按最近偶数舍入。共享输入保留原量化区，路由输入使用独立打包区。Dispatch 的 X 和 scale 每行分别 3072 和 192 字节，路由描述及就绪信号分开。BF16 Combine 每行 12288 字节。
- 原生 A4W4 使用 M256、物理 N256、K256，成对处理 gate128 和 up128。两个 L1 输入槽分别装下 32 KiB A 和 32 KiB B。AIV0 只为第二层解包 FP4。GMM1 经 FIX 输出 BF16，门控激活在 FP32 计算后转 BF16，按组量化至 E4M3FN。GMM2 沿用 A8W4。共享两层 A8W8 均使用 E4M3FN。回传后按 TopK 槽位顺序在 FP32 加权累加，再加入共享 BF16 结果，最后一次转 BF16。
- `PrepareDeviceRoutes` 已完成输入与标志复位同步，共享 GMM1 可在路由摘要生成时执行。首次路由计算之前仍等待摘要。EP4 每波 12 个 M 片段，激活环 64 组，GMM2 环每远端 peer 16 个 CV，保留 FIX 完成与 CQE 回收约束。
- 为兼容无法直接从对端显存读取握手信息的环境，Plan 构造时通过已有主机通信组交换拓扑和端点记录，使用 Hcomm 注册和建链。设备端数据仍由直接 URMA WQE 传输。JIT 编译参数包含路由精度、共享模式和核数。

## 接入

以下示例假设已经选择当前 rank 的 NPU，创建通信组 `group` 并准备好本卡输入与权重。`ids` 为 INT32，`weights` 为 FP32，形状均为 [4096,4]。输入 `x_bf16` 和预分配输出 `y` 均为 BF16 [4096,6144]。若只需要本次调用的专家计数，调用前将 INT32 [32] 的 `counts` 清零。

```python
from deep_ep_experimental.megamoe import (
    SymmBuffer, fp8_fp4_mega_moe, prepare_weights_for_mega_moe,
    transform_weights_for_mega_moe,
)

buf = SymmBuffer(group, 128, 4096, 4, 6144, 3072,
                 num_shared_experts=1, ranks_per_node=4,
                 mma_type="fp4xfp4_fp8xfp4")
# raw_w1 / raw_w2 均为 (packed_uint8, e8m0)。权重在计时外准备。
w1, w2 = transform_weights_for_mega_moe(raw_w1, raw_w2, layout="urma_q5", keep_planar=False)
buf.topk_idx[:4096].copy_(ids)
buf.topk_weights[:4096].copy_(weights)
buf.validate_inputs(4096, x=x_bf16)
buf.prepare(4096)
fp8_fp4_mega_moe(y, w1, w2, buf, shared_l1_weights=q2_w1,
                 shared_l2_weights=q2_w2, x=x_bf16,
                 cumulative_local_expert_recv_stats=counts)
assert buf.last_launched_backend == "urma"
```

原始 ND 路由权重形状为 [32,6144,3072] 和 [32,6144,1536]，每字节低半先放，scale 为 [32,6144,96,2] 与 [32,6144,48,2]。共享权重对为 [1,6144,6144] 和 [1,6144,3072]，scale 形状将 32 个专家替换为 1 个。若已持有 CANN Q5 W1 FRACTAL_NZ 与 W2 FRACTAL_NZ_C0_32，使用 `owner = prepare_weights_for_mega_moe(nz_w1, nz_w2, input_layout="cann_q5", fp4_dispatch=True)`，传入 `owner.l1, owner.l2`，保留 owner 直至所有调用结束。转换只逆排原始字节再同步重排 gate/up 与对应 scale。各 rank 同序销毁 buffer 和通信组。

## 复现

从仓库根目录开始。先激活装有 Torch、torch_npu 和 NumPy 的 Python 3.11 环境，加载本机 CANN 的 `set_env.sh`，将 `HCCL_SOCKET_IFNAME` 设为本机可用的通信网卡。默认使用同板 0–3 卡和两个示例端口，运行前确认设备和端口空闲。`M31_WORK_ROOT` 可指定具有足够空间的本机盘目录，默认使用当前用户主目录。

已验证环境为 aarch64、CANN 9.3.0、Torch 2.11.0+cu130、torch_npu 2.11.0.post2。构建使用锁定版本 pybind11 3.0.4。脚本保留 SHMEM SDK 的版本、头文件和库校验。依赖准备见[构建指南](../../docs/build.md)。

```bash
set -eo pipefail
: "${ASCEND_HOME_PATH:?source the CANN environment first}"
: "${HCCL_SOCKET_IFNAME:?select the HCCL network interface}"
src=$PWD
work=$(mktemp -d "${M31_WORK_ROOT:-$HOME}/m31-urma.XXXXXXXX")
echo "Run directory $work"
mkdir -p "$work"/{tmp,cache}
export TMPDIR="$work/tmp" ASCEND_CACHE_PATH="$work/cache"
export HCCL_OP_EXPANSION_MODE=AIV DEEPEP_MEGAMOE_BACKEND=urma
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3} HCCL_SOCKET_IFNAME GLOO_SOCKET_IFNAME=lo
export MASTER_PORT=${MASTER_PORT:-29572} SHMEM_PORT=${SHMEM_PORT:-27572} DEEPEP_MEGAMOE_URMA_AIC=28
export DEEPEP_MEGAMOE_URMA_CLOS=1 DEEPEP_NPU_ARCH=Ascend950 DEEPEP_BUILD_MEGAMOE=ON
export CMAKE_BUILD_PARALLEL_LEVEL=24
git submodule update --init --recursive
python -m pip install --no-deps --target "$work/build-deps" -r requirements-build.txt
base_pythonpath="$work/build-deps${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONPATH="$base_pythonpath"
export SHMEM_ROOT="$src/third-party/shmem/install/shmem" CATLASS_ROOT="$src/third-party/catlass"
export LD_LIBRARY_PATH="${CONDA_PREFIX:+$CONDA_PREFIX/lib:}$SHMEM_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python scripts/build_shmem.py --if-needed
bash experiments/megamoe/scripts/build_cache_flush.sh "$work/flush"
export CACHE_FLUSH_LIB="$work/flush/libmegamoe_cache_flush.so"
build_m31_wheel() {
    local mode=$1
    cd "$src"
    export PYTHONPATH="$base_pythonpath"
    DEEPEP_MEGAMOE_TIMER=$mode python -m pip wheel . --no-deps --no-build-isolation -w "$work/$mode"
    python -m pip install --no-index --no-deps --target "$work/$mode/pkg" "$work/$mode"/*.whl
    export PYTHONPATH="$work/$mode/pkg:$base_pythonpath"
    cd "$work"
}
build_m31_wheel OFF
for route in balanced random skewed; do
    sizes=4096
    if [[ $route == balanced ]]; then sizes=32,4096; fi
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m deep_ep_experimental.megamoe.golden \
        --config minimax_m31_prefill --ep-size 4 --ranks 0-3 --bs-values "$sizes" \
        --input bf16 --routing "$route" --golden-dir "$work/golden" --workers 36 --chunk-tokens 512
done
runner="$src/experiments/megamoe/scripts/run_m31_prefill.sh"
bash "$runner" "$work" verify accuracy balanced 32,4096
bash "$runner" "$work" uniform perf
bash "$runner" "$work" random perf random
bash "$runner" "$work" skewed perf skewed
build_m31_wheel ON
bash "$runner" "$work" diagnostic timer
```

`DEEPEP_MEGAMOE_URMA_CLOS=0` 选择 FullMesh，设为 1 时在支持的 EP4 上启用 Hybrid。对照纯 CLOS 时同时设 `DEEPEP_MEGAMOE_URMA_CLOS_ONLY=1`。核数对照用 `unset DEEPEP_MEGAMOE_URMA_AIC` 恢复实际核数。变更后重新建 buffer。检查日志中所有 rank 的 `direct=1`、实际路径及 `native_backend=urma`，再核对 CSV 中的 `mega_moe_urma_jit`、Block Num 和 Mix Block Num。

`out/<RUN_ID>/rank_*/bs_4096` 包含前后 Golden、原始 profiler、内核样本与 profiling.json。均衡、随机与极偏均检查全量输出和计数，额外要求相对 RMSE ≤ 0.02。正式 20 次，每次依次刷新 L2、全 EP FP32 单元素 AllReduce SUM、64 KiB ICache NOP、完整前向。每卡取最后 10 次，P99 按 R7。主指标先对齐每轮取四卡最大，再取后 10 次中位数。timer 开启时另存每卡原始 counters、trace、阶段与有效带宽。通信时间跨度包含等待，AIC 时间是提交区间，二者的交集只能说明时间重叠。
