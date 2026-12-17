"""Device cache control for the Ascend950 eager performance runner."""

import ctypes
import hashlib
import os
from pathlib import Path


LINE_BYTES = 512
ICACHE_BYTES = 64 * 1024


def _geometry(props, l2_bytes, aic_count):
    if any(type(value) is not int or value < 0 for value in (l2_bytes, aic_count)):
        raise ValueError("L2 byte count and AIC count must be nonnegative integers")
    capacity = l2_bytes or getattr(props, "L2_cache_size", 0)
    cores = aic_count or getattr(props, "cube_core_num", 0)
    if not capacity or capacity < 0:
        raise ValueError("Device L2_cache_size is unavailable; pass --l2-flush-mb for this device")
    if not cores or not 1 <= cores <= 2**32 - 1:
        raise ValueError("Device cube_core_num is unavailable or invalid; pass --aic-count")
    stripe_bytes = cores * LINE_BYTES
    total_bytes = ((capacity + stripe_bytes - 1) // stripe_bytes) * stripe_bytes
    if total_bytes > 2**63 - 1:
        raise ValueError("L2 buffer is too large for a tensor")
    return capacity, cores, total_bytes


def _function(lib, name, arguments, result):
    fn = getattr(lib, name)
    fn.argtypes, fn.restype = arguments, result
    return fn


class _CacheFlusher:
    def __init__(self, torch, device, lib_path, l2_bytes, aic_count):
        self.npu = torch.npu
        self.device = device
        props = self.npu.get_device_properties(device)
        capacity, self.cores, self.size = _geometry(props, l2_bytes, aic_count)
        path = Path(lib_path).resolve(strict=True)
        self.lib = ctypes.CDLL(str(path))
        # 使用已激活的 CANN。库内记录的版本文件摘要由构建时的实际 SDK 生成。
        self.acl = ctypes.CDLL("libascendcl.so")
        ptr, u64, u32, size = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_size_t
        identity = _function(self.lib, "megamoe_cache_cann_sha256", [], ctypes.c_char_p)().decode("ascii")
        version_info = Path(os.environ["ASCEND_HOME_PATH"]) / "compiler/version.info"
        if identity != hashlib.sha256(version_info.read_bytes()).hexdigest():
            raise RuntimeError(f"Cache flush library {path} was built for a different CANN installation")
        self.read_lines = _function(self.lib, "megamoe_cache_read_async", [ptr, u64, u32, ptr], None)
        self.nops = _function(self.lib, "megamoe_cache_nop_async", [u32, ptr], None)
        self.copy = _function(self.acl, "aclrtMemcpyAsync", [ptr, size, ptr, size, ctypes.c_int, ptr], ctypes.c_int)
        self.prefetch = _function(self.acl, "aclrtCmoAsync", [ptr, size, ctypes.c_int, ptr], ctypes.c_int)
        self.src, self.dst, self.cmo = (torch.empty(self.size, dtype=torch.uint8, device=device) for _ in range(3))
        self._metadata = dict(
            library=str(path),
            library_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            cann_version_info_sha256=identity,
            architecture="dav-3510",
            aic_count=self.cores,
            l2_cache_bytes=capacity,
            buffer_bytes=self.size,
            buffer_num=3,
            line_bytes=LINE_BYTES,
            l2_steps=["aic_read", "d2d_copy", "cmo_prefetch"],
            icache_bytes=ICACHE_BYTES,
            icache_nops=ICACHE_BYTES // 4,
            icache_task_type="MIX_AIC_1_2",
        )

    def flush_l2(self):
        stream = self.npu.current_stream(self.device).npu_stream
        self.read_lines(self.src.data_ptr(), self.size // self.cores, self.cores, stream)
        # acl_rt.h: ACL_MEMCPY_DEVICE_TO_DEVICE = 3, ACL_RT_CMO_TYPE_PREFETCH = 0.
        rc = self.copy(self.dst.data_ptr(), self.size, self.src.data_ptr(), self.size, 3, stream)
        if rc:
            raise RuntimeError(f"aclrtMemcpyAsync(D2D) returned {rc}")
        rc = self.prefetch(self.cmo.data_ptr(), self.size, 0, stream)
        if rc:
            raise RuntimeError(f"aclrtCmoAsync(PREFETCH) returned {rc}")

    def flush_icache(self):
        self.nops(self.cores, self.npu.current_stream(self.device).npu_stream)

    def metadata(self):
        return self._metadata.copy()


def make_cache_flusher(torch, device, lib_path, l2_bytes=0, aic_count=0):
    """Allocate rank-local buffers before warm-up; keep them live through the final sync."""
    if not lib_path:
        raise ValueError("Pass --cache-flush-lib with the dav-3510 benchmark library path")
    return _CacheFlusher(torch, device, lib_path, l2_bytes, aic_count)
