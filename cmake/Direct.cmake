# Resolve the host Torch runtime once for Direct and the optional MegaMoE extension.
execute_process(COMMAND "${Python_EXECUTABLE}" -c
    "import os, importlib.util; os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'; import torch; from pathlib import Path; print(torch.utils.cmake_prefix_path); print(Path(importlib.util.find_spec('torch_npu').origin).parent); print(Path(torch.__file__).parent); print(int(bool(torch._C._GLIBCXX_USE_CXX11_ABI))); print(int(bool(torch.version.cuda)))"
    OUTPUT_VARIABLE framework_paths OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
string(REPLACE "\n" ";" framework_paths "${framework_paths}")
list(GET framework_paths 0 torch_cmake)
list(GET framework_paths 1 torch_npu_root)
list(GET framework_paths 2 torch_root)
list(GET framework_paths 3 torch_cxx11_abi)
list(GET framework_paths 4 torch_has_cuda)
if(NOT torch_has_cuda)
    list(APPEND CMAKE_PREFIX_PATH "${torch_cmake}")
    find_package(Torch REQUIRED)
else()
    # Ascend hosts may have a PyPI CUDA-tagged torch wheel installed without nvcc;
    # MegaMoE only links the host CPU/Python Torch runtime plus torch_npu.
    set(TORCH_INSTALL_PREFIX "${torch_root}")
    set(TORCH_INCLUDE_DIRS "${torch_root}/include" "${torch_root}/include/torch/csrc/api/include")
    set(TORCH_CXX_FLAGS "-D_GLIBCXX_USE_CXX11_ABI=${torch_cxx11_abi}")
    find_library(TORCH_C10_LIBRARY c10 PATHS "${torch_root}/lib" NO_DEFAULT_PATH REQUIRED)
    find_library(TORCH_CPU_LIBRARY torch_cpu PATHS "${torch_root}/lib" NO_DEFAULT_PATH REQUIRED)
    set(TORCH_LIBRARIES "${TORCH_C10_LIBRARY}" "${TORCH_CPU_LIBRARY}")
endif()
set(_torch_root "${torch_root}")
set(_torch_npu_root "${torch_npu_root}")
set(_torch_abi "${torch_cxx11_abi}")
find_library(_torch_python NAMES torch_python PATHS "${_torch_root}/lib" NO_DEFAULT_PATH REQUIRED)
find_library(_torch_npu NAMES torch_npu PATHS "${_torch_npu_root}/lib" NO_DEFAULT_PATH REQUIRED)
find_library(_tiling NAMES tiling_api PATHS "${ASCEND_HOME_PATH}/lib64" REQUIRED)
find_library(_platform NAMES platform PATHS "${ASCEND_HOME_PATH}/lib64" REQUIRED)

set(_direct_root "${CMAKE_SOURCE_DIR}/csrc/direct")
pybind11_add_module(_clos_C NO_EXTRAS
    "${_direct_root}/bindings/pybind.cpp" "${_direct_root}/bindings/torch_classes.cpp"
    "${_direct_root}/ops/launcher.cpp" "${_direct_root}/runtime/shmem_instance.cpp"
    "${_direct_root}/runtime/buffer_runtime.cpp" "${_direct_root}/runtime/kernel_trace.cpp"
    "${_direct_root}/ops/unpermute.cpp" "${_direct_root}/ops/combine.cpp"
    "${_direct_root}/ops/dispatch.cpp" "${_direct_root}/ops/permute.cpp")
target_include_directories(_clos_C PRIVATE "${_direct_root}" "${CMAKE_SOURCE_DIR}/csrc"
    ${TORCH_INCLUDE_DIRS} "${_torch_npu_root}/include" "${_torch_npu_root}/.."
    "${ASCEND_HOME_PATH}/include" "${ASCEND_HOME_PATH}/include/experiment/runtime"
    "${SHMEM_ROOT}/include" "${SHMEM_ROOT}/src")
target_compile_definitions(_clos_C PRIVATE TORCH_EXTENSION_NAME=_clos_C
    _GLIBCXX_USE_CXX11_ABI=${_torch_abi} ASCEND_DEEPEP_ARCH=3510 EP_NUM_TOPK_IDX_BITS=64)
target_compile_options(_clos_C PRIVATE -O2)
target_link_libraries(_clos_C PRIVATE ${TORCH_LIBRARIES} "${_torch_python}" "${_torch_npu}"
    ascendcl ascend_runtime shmem deepep_clos_device deepep_instances "${_tiling}" "${_platform}" ${CMAKE_DL_LIBS})
set_target_properties(_clos_C PROPERTIES INSTALL_RPATH "$ORIGIN" INSTALL_RPATH_USE_LINK_PATH FALSE)
install(TARGETS _clos_C LIBRARY DESTINATION .)
