"""Native URMA timer storage order and bidirectional/QP attribution."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from deep_ep_experimental.megamoe import urma_timer, urma_trace


def _combined(aic):
    # Two QP workers per remote peer. Only primary workers report incoming edges.
    counters = np.zeros((aic, 3, 8, 16), dtype=np.int64)
    for owner in range(6):
        counters[owner, 2, 1, :7] = [1000, 1600, 500, 3264, 1, 1, 1]
        counters[owner, 2, 5, :8] = [2000, 2300, 250, 12288, 1, 1, 1, 2600 + owner * 100]
        if owner < 3:
            counters[owner, 2, 1, 5:10] = [2, 1, 1900 + owner * 50, 2 * 3264, 2]
    raw = np.zeros((3 * aic, 3, 16), dtype=np.int64)
    raw[:, 0, 0:2] = [1, 2]
    raw[:, 0, 4] = np.arange(3 * aic)
    raw[0, 0, 2] = 2
    raw[0, 1, :3] = [1000, 2000, 15]
    raw[0, 2, :3] = [2100, 2900, 19]
    raw[3, 0, 2] = 1
    raw[3, 1, :3] = [1500, 2100, 15]
    return np.concatenate([counters.ravel(), raw.ravel()])


@pytest.mark.parametrize("aic", [28, 32])
def test_export_multilane_diagnostics(tmp_path, aic):
    buffer = _combined(aic)
    tensor = SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: buffer))
    group = SimpleNamespace(size=lambda: 4, all_gather=lambda row, stage: [row] + [(None, None)] * 3)
    urma_timer.save_urma_timer(tmp_path, tensor, 0, group, 4096)
    directory = tmp_path / "rank_0"
    counters = np.fromfile(directory / "urma_timer.bin", "<i8")
    raw = np.fromfile(directory / "urma_trace.bin", "<i8")
    np.testing.assert_array_equal(np.concatenate([counters, raw]), buffer)
    summary = json.loads((tmp_path / "summary.json").read_text())
    rank = summary["ranks"][0]
    assert rank["aic"] == aic and rank["record_count"] == 3
    assert not rank["bandwidth"]["includes_self_copy_in_intra"]
    dispatch, _, combine, _ = rank["bandwidth"]["classes"]
    assert dispatch["payload_bytes"] == dispatch["received_payload_bytes"] == 6 * 3264
    assert dispatch["peers"] == [1, 2, 3, 1, 2, 3]
    assert dispatch["envelope_ticks"] == 1000
    assert combine["payload_bytes"] == 6 * 12288
    assert combine["envelope_ticks"] == 1100
    stages = json.loads((directory / "stages.json").read_text())
    assert stages["aic_gmm_scope_union_us"] == stages["exchange_aic_intersection_us"] == 1.9
    assert stages["stages"]["AIC.Gmm1Tile"]["all_engine_sum_us"] == 1.6
    assert stages["stages"]["AIC.Gmm1Tile"]["union_us"] == 1.1
    assert stages["stages"]["AIC.Gmm1Tile"]["max_engine_sum_us"] == 1.0


def test_secondary_missing_completion_never_reports_bandwidth():
    counters, _ = urma_timer.split_timer(_combined(28))
    counters.reshape(-1, 3, 8, 16)[4, 2, 5, 7] = 0
    report = urma_trace.communication_bandwidth(counters, 0, world=4, qps_per_peer=2)
    assert report["classes"][2]["bandwidth_gbps"] is None
    assert report["classes"][2]["missing_completion_peers"] == [2]
    with pytest.raises(ValueError, match="outside"):
        urma_trace.communication_bandwidth(counters, 0, world=4, qps_per_peer=1)


def test_input_quant_and_dependency_trace_categories():
    _, raw = urma_timer.split_timer(_combined(28))
    rows = raw.reshape(-1, 3, 16)
    rows[1, 0, 2] = 1
    rows[1, 1, :3] = [100, 170, 66]
    for i, event_id in enumerate((67, 68, 69, 29, 18, 64), start=4):
        rows[i, 0, 2] = 1
        rows[i, 1, :3] = [185, 200, event_id]
    trace = urma_trace.decode_trace(raw, rank=0, clock_mhz=1000)
    events = [e for e in trace["traceEvents"] if e["ph"] == "X"]
    assert events[0]["name"] == "InputQuant" and events[0]["dur"] == 0.07
    assert len([e for e in events if e["cat"] == "wait.sync"]) == 6


def test_invalid_timers_preserved_and_rejected(tmp_path):
    raw = np.zeros(500, dtype=np.int64)
    tensor = SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: raw))
    with pytest.raises(ValueError, match="trace header"):
        urma_timer.export_rank_timer(tensor, tmp_path, 0, 4)
    np.testing.assert_array_equal(np.fromfile(tmp_path / "urma_combined.bin", "<i8"), raw)


def test_unselected_rank_still_joins_timer_summary(tmp_path):
    import json

    def gather(local, stage):
        assert local == (None, None)
        assert "timer export" in stage
        return [local, (None, {"rank": 1, "record_count": 2})]

    group = SimpleNamespace(size=lambda: 2, all_gather=gather)
    urma_timer.save_urma_timer(tmp_path, None, 0, group, 4096)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["ranks"] == [{"rank": 1, "record_count": 2}]
    assert "bandwidth" not in summary
