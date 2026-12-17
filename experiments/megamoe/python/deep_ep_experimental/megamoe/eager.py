# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Eager v2 device-kernel measurements."""

import csv
import json
import os
from decimal import Decimal, InvalidOperation
import math
from pathlib import Path
import re
import statistics


EAGER_PROTOCOL = "moe_comm_bench_eager_v2"
EAGER_TAIL_ROUNDS = 10
# CANN 可导出同一设备入口的 demangled 名或 Bisheng 的 template 符号。
_MEGAMOE_KERNEL = re.compile(r"(?:\bmega_moe_urma_jit\b|\bmega_moe_kernel\b|\b_Z15mega_moe_kernelI)", re.IGNORECASE)


def read_kernel_samples(directory, iterations, *, strict_kernel=False):
    """Read only this rank/case's fresh profiler export; never subtract device clocks."""
    samples = []
    paths = sorted(Path(directory).rglob("kernel_details*.csv"))
    for path in paths:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            for index, row in enumerate(reader):
                row = {key.strip(): value for key, value in row.items() if key is not None}
                names = [row.get(key, "") for key in ("Name", "Type", "Kernel Name", "Op Name")]
                name = " ".join(names)
                if strict_kernel:
                    matched = any(_MEGAMOE_KERNEL.search(field) or field.lower() == "megamoe" for field in names)
                else:
                    matched = "megamoe" in name.replace("_", "").lower()
                if not matched:
                    continue
                try:
                    start = Decimal(row["Start Time(us)"])
                    duration = float(row["Duration(us)"])
                except (KeyError, ValueError, InvalidOperation) as error:
                    raise ValueError(f"Invalid MegaMoE profiler row {path}:{index + 2}: {row}") from error
                if not math.isfinite(start) or not math.isfinite(duration) or duration <= 0:
                    raise ValueError(f"Nonfinite/nonpositive MegaMoE timing: {path}:{index + 2}")
                samples.append(
                    dict(
                        start_us=float(start),
                        start_us_decimal=str(start),
                        duration_us=duration,
                        name=name,
                        stream_id=row.get("Stream ID"),
                        device_id=row.get("Device_id"),
                        blocks=row.get("Block Num"),
                        mix_blocks=row.get("Mix Block Num"),
                        file=str(path),
                        row=index + 2,
                    )
                )
    samples.sort(key=lambda sample: Decimal(sample["start_us_decimal"]))
    keys = [(s["device_id"], s["stream_id"], Decimal(s["start_us_decimal"])) for s in samples]
    if len(keys) != len(set(keys)):
        raise ValueError(f"Duplicate MegaMoE kernel samples under {directory}; refuse misaligned rounds")
    if len(samples) != iterations:
        raise ValueError(
            f"{directory}: expected {iterations} MegaMoE kernels, found {len(samples)} "
            f"in {len(paths)} kernel_details CSV files; inspect the raw profiler export"
        )
    return samples


def warmup_eager(call, torch, device):
    """先拉频，再让目标算子完成首次初始化。两段在正式采集前各同步一次。"""
    left = torch.randn((4096, 4096), dtype=torch.float16, device=device)
    right = torch.randn((4096, 4096), dtype=torch.float16, device=device)
    for _ in range(20):
        torch.matmul(left, right)
    del left, right
    torch.npu.synchronize()
    for _ in range(5):
        call()
    torch.npu.synchronize()


def collect_eager_profile(call, torch, flush, iterations, directory, timer=None):
    """采集一批正式 eager v2 调用，CSV 只选完整 MegaMoE 设备入口。"""
    import torch_npu

    if type(iterations) is not int or iterations < EAGER_TAIL_ROUNDS:
        raise ValueError("Eager profiling requires at least 10 formal iterations")
    dist = torch.distributed
    sync_word = torch.zeros(1, dtype=torch.float32, device=flush.device)
    profiler = torch_npu.profiler
    experimental = profiler._ExperimentalConfig(
        export_type=profiler.ExportType.Text,
        profiler_level=profiler.ProfilerLevel.Level1,
        aic_metrics=profiler.AiCMetrics.AiCoreNone,
        l2_cache=False,
        data_simplification=False,
    )
    with profiler.profile(
        activities=[profiler.ProfilerActivity.NPU, profiler.ProfilerActivity.CPU],
        on_trace_ready=profiler.tensorboard_trace_handler(str(directory)),
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        experimental_config=experimental,
    ):
        for _ in range(iterations):
            flush.flush_l2()
            # 全 EP 完成 L2 刷新后，当前流再刷 ICache 并提交 MegaMoE。
            dist.all_reduce(sync_word, op=dist.ReduceOp.SUM, async_op=False)
            flush.flush_icache()
            if timer is None:
                call()
            else:
                call(timer)
    torch.npu.synchronize()
    return read_kernel_samples(directory, iterations, strict_kernel=True)


def summarize_eager_rank(rank, durations_us):
    """按本 rank 的调用顺序选最后十次目标 kernel Duration，再计算分位数。"""
    if len(durations_us) < EAGER_TAIL_ROUNDS:
        raise ValueError("Eager statistics require at least 10 formal iterations per rank")
    if any(type(x) not in (float, int) or not math.isfinite(x) or x <= 0 for x in durations_us):
        raise ValueError("Invalid MegaMoE timing sample (expected finite positive microseconds)")
    ordered = sorted(durations_us[-EAGER_TAIL_ROUNDS:])
    median = statistics.median(ordered)
    # R7 线性插值；例如 10 个样本的 P99 位于升序第 9 到第 10 个值之间。
    position = (len(ordered) - 1) * 0.99
    lower = math.floor(position)
    p99 = ordered[lower] + (position - lower) * (ordered[lower + 1] - ordered[lower])
    return dict(
        rank=rank,
        used_count=EAGER_TAIL_ROUNDS,
        median_us=median,
        p50_us=median,
        p99_us=p99,
        avg_us=statistics.mean(ordered),
        min_us=ordered[0],
        max_us=ordered[-1],
    )


def summarize_eager_rounds(per_rank, *, timer_pass=False):
    if not per_rank or any(len(values) != len(per_rank[0]) for values in per_rank):
        raise ValueError("Missing ranks or mismatched eager profiling rounds")
    rank_stats = [summarize_eager_rank(rank, values) for rank, values in enumerate(per_rank)]
    samples = [values[-EAGER_TAIL_ROUNDS:] for values in per_rank]
    minima = [min(column) for column in zip(*samples)]
    maxima = [max(column) for column in zip(*samples)]
    recorded = len(per_rank[0])
    return dict(
        protocol=EAGER_PROTOCOL,
        metric="megamoe_kernel_duration_us",
        iteration_selection="last_10",
        recorded_rounds=recorded,
        first_selected_iteration=recorded - EAGER_TAIL_ROUNDS,
        rounds=EAGER_TAIL_ROUNDS,
        percentile_method="linear_r7",
        per_rank_rounds_us=samples,
        per_rank_stats=rank_stats,
        diagnostics=dict(
            rank_min_rounds_us=minima,
            rank_max_rounds_us=maxima,
            rank_min_mean_us=statistics.mean(minima),
            rank_max_mean_us=statistics.mean(maxima),
        ),
        timer_pass=bool(timer_pass),
    )


def validate_eager_report(report, world):
    """从保存的后十轮 Duration 复算报告，供拉起脚本和离线比较共用。"""
    if type(world) is not int or world < 1 or not isinstance(report, dict):
        raise ValueError("Expected an eager report and a positive world size")
    protocol = report.get("protocol")
    if protocol != EAGER_PROTOCOL:
        raise ValueError(f"Invalid eager report protocol: {protocol}")
    recorded = report.get("recorded_rounds")
    samples = report.get("per_rank_rounds_us")
    timer_pass = report.get("timer_pass", False)
    if type(timer_pass) is not bool:
        raise ValueError("Invalid eager report field timer_pass")
    if type(recorded) is not int or recorded < EAGER_TAIL_ROUNDS:
        raise ValueError("Invalid recorded_rounds for eager statistics")
    if (
        not isinstance(samples, list)
        or len(samples) != world
        or any(not isinstance(row, list) or len(row) != EAGER_TAIL_ROUNDS for row in samples)
    ):
        raise ValueError("Expected the last 10 samples from each eager rank")
    expected = summarize_eager_rounds(samples, timer_pass=timer_pass)
    expected.update(protocol=protocol, recorded_rounds=recorded, first_selected_iteration=recorded - EAGER_TAIL_ROUNDS)
    for key, value in expected.items():
        if key not in report or type(report[key]) is not type(value) or report[key] != value:
            raise ValueError(f"Invalid eager report field {key}")
    return expected["per_rank_stats"]


def init_eager(torch, group, args, manifest):
    from .cache_flush import make_cache_flusher
    from .validation import collective_check

    dist = torch.distributed
    error = None
    metadata = {}
    try:
        if bool(manifest["build"]["megamoe"]["timer"]) != args.timer:
            raise RuntimeError("Use a timer-OFF build for primary timings and timer-ON with --timer for diagnostics")
        cache = make_cache_flusher(torch, torch.device("npu", int(os.environ["LOCAL_RANK"])), args.cache_flush_lib)
        metadata = cache.metadata()
    except Exception as failure:
        error = str(failure)
    collective_check(
        group, "eager cache initialization", error, {key: value for key, value in metadata.items() if key != "library"}
    )
    store = dist.PrefixStore(group._prefix + "perf-hccl/", group._store)
    dist.init_process_group("hccl", store=store, rank=group.rank(), world_size=group.size())
    manifest.update(
        engine="eager",
        protocol=EAGER_PROTOCOL,
        cache_flush=metadata,
        power_warmup_matmuls=20,
        operator_warmup_calls=5,
        formal_iterations=manifest["config"]["iters"],
        per_round_allreduce=dict(backend="hccl", op="sum", dtype="float32", numel=1),
        profiler=dict(level="Level1", aic_metrics="AiCoreNone", profile_memory=False, data_simplification=False),
    )
    return cache


def profile_case(torch, args, config, group, case, bs, call, result, buffer, cache, accuracy, manifest):
    from .backend import get_backend_override

    rank, world = group.rank(), group.size()
    counts = torch.zeros(config["model"]["num_experts"] // world, dtype=torch.int32, device=result.device)
    call(stats=counts)
    torch.npu.synchronize()
    backend = buffer.last_launched_backend
    if get_backend_override() == "urma" and backend != "urma":
        raise RuntimeError(f"URMA requested but launched {backend}")
    manifest.setdefault("backend_by_bs", {})[str(bs)] = backend
    manifest["device_communication"] = "shmem_" + backend
    print(f"[LAUNCH] rank={rank} BS={bs} mma_type={manifest['mma_type']} native_backend={backend}", flush=True)

    def verify(phase, output, stats):
        rows = accuracy(
            config,
            rank,
            world,
            bs,
            output,
            stats,
            0,
            args.routing,
            group=group,
            golden_dir=args.golden_dir,
            input_kind=args.input,
        )
        (case / f"accuracy_{phase}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        if not all(item["passed"] for item in rows):
            raise AssertionError(f"BS={bs}: {phase} profile Golden failed")

    verify("before", result, counts)
    timer = buffer.allocate_timer() if args.timer and rank in manifest["timer_ranks"] else None
    torch.distributed.barrier()
    warmup_eager(call, torch, result.device)
    result.fill_(float("nan"))
    torch.npu.synchronize()
    torch.distributed.barrier()
    samples = collect_eager_profile(call, torch, cache, config["iters"], case / "profiler", timer=timer)
    (case / "kernel_samples.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")
    # Check the last measured output. Re-read counters on a separate untimed call.
    final_output = result.clone()
    counts.zero_()
    call(stats=counts)
    torch.npu.synchronize()
    verify("after", final_output, counts)
    if backend == "urma" and any("mega_moe_urma_jit" not in s["name"].lower() for s in samples):
        raise RuntimeError("Unexpected kernel name for URMA")
    per_rank = group.all_gather([item["duration_us"] for item in samples], f"profiling BS={bs}")
    report = summarize_eager_rounds(per_rank, timer_pass=args.timer)
    report.update(
        measurement="full_moe",
        backend=backend,
        mma_type=manifest["mma_type"],
        golden_verified=True,
        kernel_names=sorted({item["name"] for item in samples}),
        slowest_each_round_us=[max(row) for row in zip(*per_rank)],
        slowest_p50_us=statistics.median(report["diagnostics"]["rank_max_rounds_us"]),
    )
    (case / "profiling.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if rank == 0:
        print(f"[PERF] slowest P50={report['slowest_p50_us']:.3f} us", report["per_rank_stats"], flush=True)
    if args.timer:
        if backend != "urma":
            raise RuntimeError("Eager timer export is implemented for URMA")
        from .urma_timer import save_urma_timer

        save_urma_timer(args.output_dir / f"bs_{bs}" / "timer", timer, rank, group, bs)
