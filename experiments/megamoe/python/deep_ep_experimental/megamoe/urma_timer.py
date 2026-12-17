"""Export URMA timer-ON diagnostics from the final instrumented forward."""

from collections import defaultdict
import json
from pathlib import Path

from . import urma_trace


def split_timer(buffer):
    """Plan::forward writes the aggregate counters first, then the per-engine trace."""
    if buffer.ndim != 1 or buffer.dtype.kind not in "iu" or buffer.dtype.itemsize != 8:
        raise ValueError("Expected flat 64-bit URMA timer storage")
    counter_words = len(urma_trace.PHASES) * 16
    offsets = []
    # The host supports up to 64 AICs with two companion AIVs each. Infer
    # the active number from the recorded schema and capacity, not kAic.
    for engines in range(3, 3 * 64 + 1, 3):
        offset = engines * counter_words
        if offset + 1 >= buffer.size or int(buffer[offset]) != urma_trace.TRACE_SCHEMA:
            continue
        capacity = int(buffer[offset + 1])
        words = urma_trace.HEADER_WORDS + capacity * urma_trace.RECORD_WORDS
        if 1 <= capacity <= 65536 and buffer.size == offset + engines * words:
            offsets.append(offset)
    if len(offsets) != 1:
        raise ValueError(f"Expected one URMA trace header after aggregate counters, found {len(offsets)}")
    offset = offsets[0]
    return buffer[:offset], buffer[offset:]


def _write_json(path, value):
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False, ensure_ascii=False, separators=(",", ":"))


def _union_ticks(intervals):
    total = end = 0
    for left, right in sorted(intervals):
        if right > end:
            total += right - max(left, end)
            end = right
    return total


def stage_summary(trace, bandwidth):
    """Separate first-to-last spans, union across engines and per-engine totals."""
    clock = trace["metadata"]["clock_mhz"]
    origin = int(trace["metadata"]["origin_tick"])
    stages = defaultdict(list)
    cube = []
    for event in trace["traceEvents"]:
        if event["ph"] != "X":
            continue
        args = event["args"]
        name = urma_trace.EVENTS[args["event_id"]]
        left, right = int(args["start_tick"]), int(args["end_tick"])
        tid = event["tid"]
        engine = ("AIC", "AIV0", "AIV1")[tid % 3]
        stages[f"{engine}.{name}"].append((left, right, tid))
        if tid % 3 == 0 and name.startswith(("Gmm", "SharedGmm")):
            cube.append((left, right))
    scopes = {}
    for name, rows in sorted(stages.items()):
        duration = defaultdict(int)
        for left, right, tid in rows:
            duration[tid] += right - left
        start = min(left for left, _, _ in rows)
        end = max(right for _, right, _ in rows)
        scopes[name] = dict(
            count=len(rows),
            engines=len(duration),
            first_us=(start - origin) / clock,
            last_us=(end - origin) / clock,
            span_us=(end - start) / clock,
            union_us=_union_ticks((left, right) for left, right, _ in rows) / clock,
            max_engine_sum_us=max(duration.values()) / clock,
            all_engine_sum_us=sum(duration.values()) / clock,
        )
    exchange = [
        (row["first_tick"], row["last_tick"])
        for row in bandwidth["classes"]
        if row["payload_bytes"] and row["envelope_ticks"]
    ]
    communication_ticks = _union_ticks(exchange)
    cube_ticks = _union_ticks(cube)
    overlap_ticks = communication_ticks + cube_ticks - _union_ticks(exchange + cube)
    return dict(
        scope="Final timer-ON call, local rank clock only. Stage spans include gaps. "
        "AIC submissions/drains and first-to-last communication spans are diagnostic proxies, "
        "not measured hardware utilization or hidden latency.",
        clock_mhz=clock,
        aic_gmm_scope_union_us=cube_ticks / clock,
        exchange_span_union_us=communication_ticks / clock,
        exchange_aic_intersection_us=overlap_ticks / clock,
        stages=scopes,
    )


def export_rank_timer(timer, directory, rank, world, *, timer_ranks=None, clock_mhz=1000.0):
    """Save raw files before decoding. Do not discard records or merge engine clocks."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    buffer = timer.cpu().numpy()
    try:
        counters, raw = split_timer(buffer)
    except ValueError:
        buffer.astype("<i8", copy=False).tofile(directory / "urma_combined.bin")
        raise
    counters.astype("<i8", copy=False).tofile(directory / "urma_timer.bin")
    raw.astype("<i8", copy=False).tofile(directory / "urma_trace.bin")
    # Secondary QP blocks carry real payload even though only the primary
    # writes DispatchReceiveComplete. Infer only QPs with recorded traffic.
    owners = counters.reshape(-1, 3, 8, 16)[:, 2]
    active = [i for i, row in enumerate(owners) if row[1, 3] or row[5, 3]]
    qps = 1 + max(active, default=0) // (world - 1)
    bandwidth = urma_trace.communication_bandwidth(counters, rank, world=world, qps_per_peer=qps, clock_mhz=clock_mhz)
    bandwidth.update(diagnostic_only=True, selected_timer_ranks=timer_ranks)
    _write_json(directory / "communication_bandwidth.json", bandwidth)
    trace = urma_trace.decode_trace(raw, rank=rank, clock_mhz=clock_mhz)
    _write_json(directory / "urma_trace.json", trace)
    stages = stage_summary(trace, bandwidth)
    _write_json(directory / "stages.json", stages)
    return dict(
        rank=rank,
        aic=trace["metadata"]["engine_count"] // 3,
        record_count=trace["metadata"]["record_count"],
        bandwidth=bandwidth,
    )


def save_urma_timer(timer_dir, timer, rank, group, bs):
    """Collect small summaries only. Non-selected ranks still join the export check."""
    timer_dir = Path(timer_dir)
    error = row = None
    if timer is not None:
        try:
            row = export_rank_timer(timer, timer_dir / f"rank_{rank}", rank, group.size())
            print(f"[URMA TIMER] rank={rank} BS={bs} records={row['record_count']} AIC={row['aic']}", flush=True)
        except Exception as exc:
            error = f"rank={rank}: {exc}"
    reports = group.all_gather((error, row), f"URMA timer export BS={bs}")
    failures = [problem for problem, _ in reports if problem]
    if failures:
        raise ValueError("URMA timer export failed: " + "; ".join(failures))
    if rank == 0:
        ranks = [entry for _, entry in reports if entry is not None]
        result = dict(bs=bs, scope="last instrumented invocation", ranks=ranks)
        if len(ranks) == group.size():
            result["bandwidth"] = urma_trace.summarize_bandwidth([entry["bandwidth"] for entry in ranks])
        timer_dir.mkdir(parents=True, exist_ok=True)
        _write_json(timer_dir / "summary.json", result)
