// Copyright (c) 2026, Lu Lu

#pragma once

#include "kernels/mega_moe_urma/catlass_gmm/mega_moe_continuous_matmul.hpp"

namespace MegaMoeUrma {

// The continuous A8W4 pipeline owns the events, L0C and the Unit Flag stream.
// Its two 64 KiB A slots each fit a complete A4/B4 K256 pair. The four B
// slots remain exclusively owned by the GMM2 AIV0 prologue, which can run
// ahead even while GMM1 is reading both packed operands directly on AIC.
template <uint32_t K, uint32_t N>
struct RoutedMxFp4Gmm1 {
    using Arch = Catlass::Arch::Ascend950;
    using Resource = Catlass::Gemm::Block::MegaMoeResource;
    using Banks = UrmaMegaMoeImpl::GmmKernel::A8W4BDeepResources;
    using F = fp4x2_e2m1_t;
    using E = fp8_e8m0_t;
    using Row = Catlass::layout::RowMajor;
    using Col = Catlass::layout::ColumnMajor;
    using NZ = Catlass::layout::nZ;
    using SA = decltype(tla::MakeMxScaleLayout<E, Row, false>(uint32_t{}, uint32_t{}));
    using SB = decltype(tla::MakeMxScaleLayout<E, Col, true>(uint32_t{}, uint32_t{}));
    using Copy = Catlass::Gemm::Tile::PackedMxTileCopyTla<Arch, F, Row, F, NZ, E, SA, E, SB, bfloat16_t, Row>;
    using Mmad = Catlass::Gemm::Tile::TileMmadTla<Arch, F, Copy::LayoutTagL1A>;
    static constexpr uint32_t tileK = 256U, tileN = 256U, maxM = 256U;
    static constexpr uint32_t scaleK = K / 32U, slotBytes = tileN * tileK / 2U;
    static_assert(K % tileK == 0U && N % tileN == 0U);
    static_assert(Catlass::SizeOfBits<F>::value == 4U);
    static_assert(Banks::AStages == 2U && Banks::ScaleStages == 2U && 2U * slotBytes == Banks::ABytes);
    static_assert(maxM * scaleK <= Banks::ScaleStages * Banks::ScaleBytes);
    static_assert(2U * slotBytes <= Arch::L0A_SIZE && 2U * slotBytes <= Arch::L0B_SIZE);

    __aicore__ static inline void Prefetch(const Resource& res, const ContinuousComputeRows& input,
                                           const AscendC::GlobalTensor<uint8_t>& weight, uint32_t row, uint32_t n,
                                           uint32_t rows, uint32_t k)
    {
        const uint32_t slot = (k / tileK) & 1U;
        const uint32_t base = Banks::ABase + slot * Banks::ABytes;
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
        // SegmentedRowIO accepts byte offsets and preserves each segment's
        // exact M extent. A byte C0 is 32 bytes or 64 logical FP4 columns.
        auto a = tla::MakeTensor(res.l1Buf.GetBufferByByte<uint8_t>(base),
                                 tla::MakeLayout<uint8_t, Catlass::layout::zN>(rows, tileK / 2U),
                                 Catlass::Arch::PositionL1{});
        input.Gather(a, row, rows, k / 2U, tileK / 2U);
        // Prepared W1 is [K/64, N, 32 bytes] with adjacent gate128/up128.
        // The DMA block length and gap are both measured in 32-byte units.
        AscendC::DataCopyParams p{};
        p.blockCount = tileK / 64U;
        p.blockLen = tileN;
        p.srcStride = N - tileN;
        AscendC::DataCopy(res.l1Buf.GetBufferByByte<uint8_t>(base + slotBytes),
                          weight[(uint64_t(k / 64U) * N + n) * 32U], p);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
    }

    __aicore__ static inline void Compute(const UrmaMegaMoeImpl::GMMAddrInfo& addr, const ContinuousComputeRows& input,
                                          uint32_t row, uint32_t n, uint32_t rows)
    {
        Resource res;
        AscendC::GlobalTensor<uint8_t> w;
        w.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(addr.bGlobal));
        AscendC::GlobalTensor<E> sa, sb;
        sa.SetGlobalBuffer(reinterpret_cast<__gm__ E*>(addr.aScaleGlobal));
        sb.SetGlobalBuffer(reinterpret_cast<__gm__ E*>(addr.bScaleGlobal));
        auto ga = tla::MakeTensor(sa, tla::MakeMxScaleLayout<E, Row, false>(rows, scaleK), Catlass::Arch::PositionGM{});
        auto gb = tla::MakeTensor(sb, tla::MakeMxScaleLayout<E, Col, true>(scaleK, N), Catlass::Arch::PositionGM{});
        auto ta = tla::GetTile(ga, tla::MakeCoord(row, 0U), tla::MakeShape(rows, scaleK));
        auto tb = tla::GetTile(gb, tla::MakeCoord(0U, n), tla::MakeShape(scaleK, tileN));
        auto la = tla::MakeTensor(res.l1Buf.GetBufferByByte<E>(Banks::ScaleABase),
                                  tla::MakeMxScaleLayout<E, Copy::LayoutTagL1MxScaleA, false>(rows, scaleK),
                                  Catlass::Arch::PositionL1{});
        auto lb = tla::MakeTensor(res.l1Buf.GetBufferByByte<E>(Banks::ScaleBBase),
                                  tla::MakeMxScaleLayout<E, Copy::LayoutTagL1MxScaleB, true>(scaleK, tileN),
                                  Catlass::Arch::PositionL1{});
        // Borrow both scale slots for one complete K span. Events 2 and 3
        // are the MTE1->MTE2 scale credits used by MegaMoeBlockMmadA8W4.
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(Banks::AStages);
        AscendC::WaitFlag<AscendC::HardEvent::MTE1_MTE2>(Banks::AStages + 1U);
        typename Copy::template CopyGmToL1MxScaleA<decltype(ta)> loadSA;
        typename Copy::template CopyGmToL1MxScaleB<decltype(tb)> loadSB;
        loadSA(la, ta);
        loadSB(lb, tb);
        Prefetch(res, input, w, row, n, rows, 0U);

        auto c = tla::MakeTensor(res.l0CBuf.GetBufferByByte<float>(0), tla::MakeLayoutL0C(rows, tileN),
                                 Catlass::Arch::PositionL0C{});
        Copy::CopyL1ToL0A loadA;
        Copy::CopyL1ToL0B loadB;
        Mmad mma;
        for (uint32_t k = 0; k < K; k += tileK) {
            if (k + tileK < K) Prefetch(res, input, w, row, n, rows, k + tileK);
            const uint32_t slot = (k / tileK) & 1U;
            const uint32_t base = Banks::ABase + slot * Banks::ABytes;
            // CATLASS LoadData computes CeilDiv on both coordinates. Use
            // uint32_t coordinates, as in GetTile, instead of a static tla::_0.
            auto a = tla::MakeTensor(res.l1Buf.GetBufferByByte<F>(base),
                                     tla::MakeLayout<F, Copy::LayoutTagL1A>(rows, tileK), tla::MakeCoord(0U, 0U),
                                     Catlass::Arch::PositionL1{});
            auto b = tla::MakeTensor(res.l1Buf.GetBufferByByte<F>(base + slotBytes),
                                     tla::MakeLayout<F, Copy::LayoutTagL1B>(tileK, tileN), tla::MakeCoord(0U, 0U),
                                     Catlass::Arch::PositionL1{});
            auto a0 = tla::MakeTensor(res.l0ABuf.GetBufferByByte<F>(slot * slotBytes),
                                      tla::MakeLayout<F, Copy::LayoutTagL0A>(rows, tileK), Catlass::Arch::PositionL0A{});
            auto b0 = tla::MakeTensor(res.l0BBuf.GetBufferByByte<F>(slot * slotBytes),
                                      tla::MakeLayout<F, Copy::LayoutTagL0B>(tileK, tileN), Catlass::Arch::PositionL0B{});
            auto as = tla::GetTile(la, tla::MakeCoord(0U, k / 32U), tla::MakeShape(rows, tileK / 32U));
            auto bs = tla::GetTile(lb, tla::MakeCoord(k / 32U, 0U), tla::MakeShape(tileK / 32U, tileN));
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE1>(slot);
            AscendC::WaitFlag<AscendC::HardEvent::M_MTE1>(slot);
            loadA(a0, a, as);
            loadB(b0, b, bs);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(slot);
            AscendC::SetFlag<AscendC::HardEvent::MTE1_M>(slot);
            AscendC::WaitFlag<AscendC::HardEvent::MTE1_M>(slot);
            mma(c, a0, b0, rows, tileN, tileK, k == 0U, k + tileK == K ? 0b11 : 0b10);
            AscendC::SetFlag<AscendC::HardEvent::M_MTE1>(slot);
        }
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(Banks::AStages);
        AscendC::SetFlag<AscendC::HardEvent::MTE1_MTE2>(Banks::AStages + 1U);

        // Native FP4 has no W4->FP8 prologue scaling. Cast the accumulator
        // directly to BF16 in the paired AIV1 mailbox, then let the existing
        // RoutedFixChannel publish the hardware completion.
        AscendC::LocalTensor<bfloat16_t> ub(AscendC::TPosition::VECCALC, 0U, maxM * tileN);
        auto dst = tla::MakeTensor(ub, tla::MakeLayout<bfloat16_t, Row>(rows, tileN), Catlass::Arch::PositionUB{});
        Catlass::Gemm::Tile::CopyL0CToUBTla<Arch, decltype(c), decltype(dst),
                                            Catlass::Gemm::Tile::CopyL0CToUBMode::NO_SPLIT,
                                            Catlass::Gemm::Tile::ScaleGranularity::NO_QUANT, false>
            store;
        store(dst, c, true, 0b11);
    }
};
}  // namespace MegaMoeUrma
