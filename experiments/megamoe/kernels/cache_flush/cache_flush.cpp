#include <cstdint>

#include "kernel_operator.h"

// 每个 AIC 读取独立连续分片。volatile 保证每条 512 B 缓存行都产生一次真实的 GM 访问。
extern "C" [[bisheng::core_ratio(1, 0)]] __global__ __aicore__ void benchmark_read_l2_lines(GM_ADDR buffer,
                                                                                            uint64_t bytes_per_core)
{
#if defined(__NPU_DEVICE__)
    const uint64_t start = static_cast<uint64_t>(AscendC::GetBlockIdx()) * bytes_per_core;
    const volatile __gm__ uint8_t* data = buffer + start;
    for (uint64_t offset = 0; offset < bytes_per_core; offset += 512) {
        (void)data[offset];
    }
#endif
}

extern "C" [[bisheng::core_ratio(1, 2)]] __global__ __aicore__ void benchmark_fill_icache()
{
#if defined(__NPU_DEVICE__)
    // 展开为 64 KiB 不同指令地址。普通运行时循环只会反复执行很小的一段指令。
    asm volatile(".rept 16384\n\tnop\n\t.endr\n");
#endif
}

extern "C" const char* megamoe_cache_cann_sha256()
{
    return MEGAMOE_CACHE_CANN_SHA256;
}

extern "C" void megamoe_cache_read_async(uint8_t* src, uint64_t bytes_per_core, uint32_t cores, void* stream)
{
    benchmark_read_l2_lines<<<cores, 0, stream>>>(src, bytes_per_core);
}

extern "C" void megamoe_cache_nop_async(uint32_t cores, void* stream)
{
    benchmark_fill_icache<<<cores, 0, stream>>>();
}
