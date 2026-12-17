"""CPU tests for URMA-only profiling and rank-tail statistics."""

import csv
import pytest

from deep_ep_experimental.megamoe.eager import read_kernel_samples, summarize_eager_rounds


def test_urma_profiler_rounds(tmp_path):
    with (tmp_path / "kernel_details.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Name", "Start Time(us)", "Duration(us)", "Device_id", "Block Num", "Mix Block Num"])
        writer.writerow(["megamoe_cache_read", 1, 5, 0, 28, 56])
        for i in range(20, 0, -1):
            writer.writerow(["mega_moe_urma_jit", i + 1, 1000 + i, 0, 28, 56])
    rows = read_kernel_samples(tmp_path, 20, strict_kernel=True)
    assert len(rows) == 20 and rows[0]["blocks"] == "28" and rows[0]["mix_blocks"] == "56"
    with pytest.raises(ValueError, match="expected 21"):
        read_kernel_samples(tmp_path, 21, strict_kernel=True)
    values = [r["duration_us"] for r in rows]
    result = summarize_eager_rounds([values, values[::-1]])
    assert result["per_rank_stats"][0]["p50_us"] == 1015.5
    assert result["per_rank_stats"][0]["p99_us"] == pytest.approx(1019.91)
    assert result["diagnostics"]["rank_max_rounds_us"] == values[-10:]
