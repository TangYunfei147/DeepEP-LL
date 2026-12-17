"""CPU contracts for native MXFP4 dispatch plus MXFP8 activation and shared input."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from api_test_support import Tensor, quantized_backend as quantized_backend, weights
from deep_ep_experimental.megamoe import api, golden, reference
from deep_ep_experimental.megamoe import backend as policy
from deep_ep_experimental.megamoe.benchmark import accuracy, inputs, load_config


def test_mxfp4_group_exponent_saturation_nearest_even_and_nibbles():
    x = np.zeros((1, 96), dtype=np.float32)
    x[0, :8] = [0.25, -0.75, 1.25, -1.75, 2.5, -3.5, 5.0, -7.5]
    x[0, 32:40] = x[0, :8] * 0.125
    packed, scales = reference.quantize_input_fp4(x)
    np.testing.assert_array_equal(scales, [[127, 124, 0]])
    assert packed.shape == (1, 48) and packed.dtype == np.uint8
    np.testing.assert_array_equal(packed[0, :4], [0xA0, 0xC2, 0xE4, 0xF6])
    np.testing.assert_array_equal(packed[0, 16:20], packed[0, :4])
    assert not packed[0, 32:].any()
    for invalid in (np.full((1, 32), np.inf), np.ones((1, 33))):
        with pytest.raises(ValueError):
            reference.quantize_input_fp4(invalid)


def test_balanced_ep4_m31_routes():
    config = load_config("minimax_m31_prefill")
    assert config["mma_type"] == policy.MIXED_MMA and config["shared_weight_bits"] == 8
    assert config["model"] == dict(
        hidden=6144, intermediate_hidden=3072, num_experts=128, num_topk=4, num_shared_experts=1
    )
    config["model"]["hidden"] = 32  # Only check routing here.
    for rank in range(4):
        _, ids, probs = inputs(config, rank, 4096, world=4)
        np.testing.assert_array_equal(np.bincount(ids.ravel()), np.full(128, 128))
        np.testing.assert_array_equal(ids // 32, np.tile(np.arange(4), (4096, 1)))
        np.testing.assert_allclose(probs.sum(axis=1), 1, atol=2e-7)


@pytest.mark.parametrize("routing", ["balanced", "random", "skewed"])
def test_q5_q2_independent_branches_and_cache_keys(routing):
    config = load_config("minimax_m31_prefill")
    config["model"].update(hidden=64, intermediate_hidden=64, num_experts=8)
    spec = golden.contract(config, 4, 8, "bf16", routing, 0)
    other = golden.contract(dict(config, mma_type="fp8xfp4"), 4, 8, "bf16", routing, 0)
    assert spec != other
    with pytest.raises(ValueError, match="BF16"):
        golden.contract(config, 4, 8, "fp8", routing, 0)
    outputs = golden.generate(config, spec, [0, 1, 2, 3], workers=2, chunk_tokens=4)
    counts = np.zeros(8, np.int64)
    raw = [reference.make_weights(2, 64, 64, config["seed"] + owner) for owner in range(4)]
    shared = reference.make_weights(1, 64, 64, config["seed"] + 100000, weight_bits=8)
    shared_w = [reference.unpack_weight(pair, weight_bits=8)[0] for pair in shared]
    for rank in range(4):
        x, ids, probs = inputs(config, rank, 8, routing, world=4)
        counts += np.bincount(ids.ravel(), minlength=8)
        q5 = reference.unpack_weight(reference.quantize_input_fp4(x))
        q2 = reference.dequantize_input(*reference.quantize_input(x))
        assert not np.array_equal(q5, q2)
        expected = np.zeros_like(x)
        for row, token_ids in enumerate(ids):
            for k, expert in enumerate(token_ids):
                pair = raw[expert // 2]
                w1, w2 = [reference.unpack_weight(p)[expert % 2] for p in pair]
                expected[row] += reference.expert_forward(q5[row : row + 1], w1, w2)[0] * probs[row, k]
        expected += reference.expert_forward(q2, *shared_w)
        np.testing.assert_array_equal(outputs[rank][0], reference.bf16(expected))
    np.testing.assert_array_equal(np.concatenate([outputs[r][1] for r in range(4)]), counts)


def test_mixed_refuses_to_fall_back(monkeypatch):
    def check_shape(*args, fp4_dispatch=False):
        return fp4_dispatch and args[6] and args[0] == 4

    ext = SimpleNamespace(urma_shape_supported=check_shape)
    args = (4, 128, 4096, 4, 6144, 3072, policy.MIXED_MMA, 1)
    buf = SimpleNamespace(_urma_capable=True, mma_type=policy.MIXED_MMA)
    monkeypatch.setattr(policy, "_board_supports_udma", lambda: True)
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "urma")
    assert not policy.mte_config_supported(*args)
    assert policy.select_session_backend(ext, *args) == "urma"
    assert policy.select_call_backend(buf, 1) == "urma"
    with pytest.raises(ValueError, match="does not support"):
        policy.select_session_backend(ext, 8, *args[1:])
    with pytest.raises(ValueError, match="full URMA"):
        policy.select_call_backend(buf, 64, compute_replay=True)
    monkeypatch.setattr(policy, "_board_supports_udma", lambda: False)
    with pytest.raises(ValueError, match="UDMA"):
        policy.select_session_backend(ext, *args)
    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "mte")
    with pytest.raises(ValueError, match="full URMA"):
        policy.select_call_backend(buf, 4096)


def test_mixed_accuracy_rejects_wrong_dispatch_even_below_absolute_floor(tmp_path):
    config = load_config("minimax_m31_prefill")
    config["model"].update(hidden=1024, intermediate_hidden=256, num_experts=8)
    spec = golden.prepare(config, 4, 64, [0], tmp_path, workers=2)
    expected, counts, _ = golden.load(tmp_path, spec, 0)
    a8_config = dict(config, mma_type="fp8xfp4")
    a8_spec = golden.contract(a8_config, 4, 64, "bf16", "balanced", 0)
    a8_output = golden.generate(a8_config, a8_spec, [0], workers=2)[0][0]
    assert golden.compare(a8_output, expected)["passed"]

    def tensor(values):
        return SimpleNamespace(float=lambda: tensor(values), cpu=lambda: SimpleNamespace(numpy=lambda: values))

    def verify(values):
        return accuracy(
            config,
            0,
            4,
            64,
            tensor(values),
            tensor(counts),
            0,
            group=SimpleNamespace(all_gather=lambda report, stage: [report]),
            golden_dir=tmp_path,
            input_kind="bf16",
        )[0]

    assert verify(expected)["passed"]
    report = verify(a8_output)
    assert report["counts_equal"]
    assert not report["passed"] and not report["relative_rmse_passed"]
    assert report["relative_rmse"] > report["relative_rmse_limit"] == 0.02
    # A single large error must still fail the existing mixed-error check,
    # even when it barely changes the aggregate relative error.
    outlier = expected.copy()
    outlier[0, 0] += 0.05
    report = verify(outlier)
    assert report["relative_rmse_passed"] and not report["passed"]


def test_cann_q5_format_import_preserves_payload_and_scale(backend, monkeypatch):
    from deep_ep_experimental.megamoe.weights import _unpack_q5_layout

    def to_nd(tensor, fmt):
        assert fmt == 2 and tensor.npu_format in (50, 51)
        return tensor.clone()

    monkeypatch.setattr(sys.modules["torch_npu"], "npu_format_cast", to_nd)
    for first, fmt in ((True, 51), (False, 50)):
        data = Tensor(np.arange(16 * 64, dtype=np.uint8).reshape(16, 64), "uint8")
        scale = Tensor(np.full((16, 2, 2), 120, dtype=np.uint8), "float8_e8m0fnu")
        data.npu_format = fmt
        raw, unchanged = _unpack_q5_layout((data, scale), first=first)
        assert raw.npu_format == 2 and unchanged is scale
        np.testing.assert_array_equal(data.data, raw.data)
        with pytest.raises(ValueError, match="NZ"):
            _unpack_q5_layout((data, scale), first=not first)


def test_mixed_layout_native_arguments_and_weight_identity(backend, monkeypatch):
    from deep_ep._store import StoreGroup

    monkeypatch.setenv("DEEPEP_MEGAMOE_BACKEND", "urma")
    monkeypatch.setattr(policy, "_board_supports_udma", lambda: True)
    group = StoreGroup(None, 0, 4, prefix="q5-contract")
    group.all_gather = lambda value, stage: [value] * 4
    native = backend.ext
    native.urma_shape_supported = lambda *args, fp4_dispatch: fp4_dispatch and args[6] is True
    native.buffer_size = lambda *args, fp4_dispatch: 1024 if args[6] == "urma" and fp4_dispatch else 0
    calls = []

    class Plan(native.Plan):
        def __init__(self, example, *args, **kwargs):
            assert kwargs == {"backend": "urma", "fp4_dispatch": True}
            assert example.dtype == "bfloat16" and args[5] is True
            super().__init__(example, *args)

        def forward(self, *args):
            calls.append(args)
            return args[13], Tensor([1, 2], "int32")

    native.Plan = Plan
    torch_npu = sys.modules["torch_npu"]
    previous = torch_npu.npu_format_cast

    def cast(tensor, fmt, **kwargs):
        if kwargs:
            return previous(tensor, fmt, **kwargs)
        assert tensor.dtype == "uint8" and fmt == 29
        result = tensor.clone()
        result.npu_format = 51
        return result

    monkeypatch.setattr(torch_npu, "npu_format_cast", cast)
    b = api.SymmBuffer(group, 8, 17, 2, 1024, 256, num_shared_experts=1, mma_type=policy.MIXED_MMA)
    try:
        assert b._mte_symm_bytes == 0 and b.symmetric_buffer_bytes == 1024
        assert b.x.dtype == "bfloat16" and b.x_sf is None
        b.topk_idx.data[:] = [0, 2]
        b.topk_weights.data[:] = [0.3, 0.7]
        b.validate_inputs(17)
        b.prepare(17)
        raw = weights()
        rng = np.random.default_rng(7)
        for w, s in raw:
            w.npu_format = 2
            w.data[:] = rng.integers(0, 256, w.shape, dtype=np.uint8)
            s.data[:] = rng.integers(0, 255, s.shape, dtype=np.uint8)
        routed = api.transform_weights_for_mega_moe(*raw, layout="urma_q5")
        order = np.r_[0:128, 256:384, 128:256, 384:512]
        assert routed[0][0].npu_format == 51 and routed[1][0].npu_format == 50
        for i in range(2):
            np.testing.assert_array_equal(routed[0][i].data, raw[0][i].data[:, order])
            np.testing.assert_array_equal(routed[1][i].data, raw[1][i].data)
        shared_raw = [
            (Tensor(np.zeros((1, n, k)), "float8_e4m3fn"), Tensor(np.full((1, n, k // 64, 2), 127), "float8_e8m0fnu"))
            for n, k in [(512, 1024), (1024, 256)]
        ]
        shared = api.transform_weights_for_mega_moe(*shared_raw, shared=True, layout="urma_q5")
        y = Tensor(np.zeros((17, 1024)), "bfloat16")
        api.fp8_fp4_mega_moe(y, *routed, b, *shared)
        assert calls[0][0].dtype == "bfloat16" and calls[0][1] is None and calls[0][-1] is False
        assert calls[0][4] is routed[0][0] and calls[0][5] is routed[1][0]
        assert calls[0][9].npu_format == calls[0][10].npu_format == 2
        with pytest.raises(ValueError, match="layout"):
            api.fp8_fp4_mega_moe(y, *weights(), b, *shared)
        with pytest.raises(ValueError, match="layout"):
            api.fp8_fp4_mega_moe(y, *routed, backend.buffer)
        with pytest.raises(ValueError, match="BF16 input"):
            api.mega_moe((backend.buffer.x, backend.buffer.x_sf), b.topk_idx, b.topk_weights, *routed, b)
        with pytest.raises(RuntimeError, match="full URMA"):
            b.enable_compute_replay()
        assert len(calls) == 1
    finally:
        b.destroy()
