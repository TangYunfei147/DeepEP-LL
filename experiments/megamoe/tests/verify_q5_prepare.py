"""Single-NPU Q5/Q2 storage test. Run directly on an idle, visible NPU."""

import json

import numpy as np


def main():
    import torch
    import torch_npu
    from deep_ep_experimental.megamoe import prepare_weights_for_mega_moe

    torch.npu.set_device(0)
    rng = np.random.default_rng(20260922)
    hidden, intermediate = 1024, 256
    raw = []
    for n, k in ((2 * intermediate, hidden), (hidden, intermediate)):
        weight = rng.integers(0, 256, (n, k // 2), dtype=np.uint8)
        weight.flat[:256] = np.arange(256, dtype=np.uint8)
        scales = rng.integers(1, 254, (n, k // 64, 2), dtype=np.uint8)
        raw.append((weight, scales))
    # Independent order for [gate_0,up_0,gate_1,up_1], 128 rows per chunk.
    order = np.r_[0:128, 256:384, 128:256, 384:512]
    expected = [tuple(arr[order] for arr in raw[0]), raw[1]]

    def routed_pairs(list_mode):
        for i, (weight, scales) in enumerate(raw):
            data = torch.from_numpy(weight if list_mode else weight[None]).npu()
            sf = torch.from_numpy(scales if list_mode else scales[None]).npu().view(torch.float8_e8m0fnu)
            if i == 0:
                nz = torch_npu.npu_format_cast(data, 29)
            else:
                nz = torch_npu.npu_format_cast(
                    data, 29, customize_dtype=torch.float8_e4m3fn, input_dtype=torch_npu.float4_e2m1fn_x2
                )
            np.testing.assert_array_equal(torch_npu.npu_format_cast(nz, 2).cpu().numpy(), data.cpu().numpy())
            yield [(nz, sf)] if list_mode else (nz, sf)

    for list_mode in (False, True):
        owner = prepare_weights_for_mega_moe(*routed_pairs(list_mode), fp4_dispatch=True, input_layout="cann_q5")
        l1, l2, table = owner.select_for_call("fused")
        if list_mode:
            assert table.cpu().tolist() == [[t.data_ptr()] for t in (l1[0], l2[0], l1[1], l2[1])]
        else:
            assert table is None
        for i, (nz, scale) in enumerate((l1, l2)):
            data = torch_npu.npu_format_cast(nz, 2).cpu().numpy()[0]
            sf = scale.view(torch.uint8).cpu().numpy()[0]
            np.testing.assert_array_equal(data, expected[i][0])
            np.testing.assert_array_equal(sf, expected[i][1])
            print(
                json.dumps(
                    dict(
                        projection=f"W{i + 1}",
                        tensor_list=list_mode,
                        format=int(torch_npu.get_npu_format(nz)),
                        verified_bytes=data.size,
                        verified_scales=sf.size,
                        distinct_bytes=np.unique(data).size,
                    )
                ),
                flush=True,
            )

    shared = []
    for n, k in ((2 * intermediate, hidden), (hidden, intermediate)):
        data = rng.integers(0, 127, (1, n, k), dtype=np.uint8)
        scales = rng.integers(1, 254, (1, n, k // 64, 2), dtype=np.uint8)
        shared.append(
            (
                torch.from_numpy(data).npu().view(torch.float8_e4m3fn),
                torch.from_numpy(scales).npu().view(torch.float8_e8m0fnu),
            )
        )
    owner = prepare_weights_for_mega_moe(*shared, shared=True, fp4_dispatch=True)
    shared1, shared2, _ = owner.select_for_call("tiled")
    for src, dst in zip(shared, (shared1, shared2)):
        assert torch_npu.get_npu_format(dst[0]) == 2
        for before, after in zip(src, dst):
            assert torch.equal(before.view(torch.uint8).cpu(), after.view(torch.uint8).cpu())
    print("[PASS] Q5 NZ import, W1 gate/up and scale order, W2 byte order, Q2 ND", flush=True)


if __name__ == "__main__":
    main()
