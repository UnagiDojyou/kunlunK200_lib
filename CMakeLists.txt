cmake_minimum_required(VERSION 3.22)
project(KunlunK200 VERSION 0.8.0 LANGUAGES CXX)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
find_package(Threads REQUIRED)

set(KUNLUN_XRE "$ENV{XRE}" CACHE PATH "External XRE 4.33 root")
if(NOT KUNLUN_XRE)
    set(KUNLUN_XRE "/usr/local/xpu-4.33.0")
endif()
set(KUNLUN_XDNN "$ENV{XDNN}" CACHE PATH "External KL1 XDNN root")
set(KUNLUN_XTDK "$ENV{XTDK_DIR}" CACHE PATH "External native x86 XTDK root")
set(KUNLUN_PREBUILT_KERNELS "" CACHE PATH "Optional directory of previously compiled kernels")
option(KUNLUN_BUILD_BENCHMARKS "Build general library and original SDK benchmarks" ON)
find_path(KUNLUN_RUNTIME_INCLUDE xpu/runtime.h PATHS "${KUNLUN_XRE}/include" NO_DEFAULT_PATH REQUIRED)
find_path(KUNLUN_XDNN_INCLUDE xpu/xdnn.h PATHS "${KUNLUN_XDNN}/include" NO_DEFAULT_PATH REQUIRED)
find_library(KUNLUN_XPURT xpurt PATHS "${KUNLUN_XRE}/lib64" "${KUNLUN_XRE}/lib" NO_DEFAULT_PATH REQUIRED)
find_library(KUNLUN_XPUAPI xpuapi PATHS "${KUNLUN_XDNN}/so" NO_DEFAULT_PATH REQUIRED)
get_filename_component(KUNLUN_RUNTIME_LIBDIR "${KUNLUN_XPURT}" DIRECTORY)
get_filename_component(KUNLUN_XDNN_LIBDIR "${KUNLUN_XPUAPI}" DIRECTORY)
set(CMAKE_BUILD_RPATH "${KUNLUN_RUNTIME_LIBDIR};${KUNLUN_XDNN_LIBDIR}")
set(CMAKE_INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR};$ORIGIN;${KUNLUN_RUNTIME_LIBDIR};${KUNLUN_XDNN_LIBDIR}")
set(kernel_output "${CMAKE_CURRENT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}/kunlunk200/kernels")
file(MAKE_DIRECTORY "${kernel_output}")
file(GLOB native_headers CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/native-q4/*.h" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/q4-device.h")
file(GLOB_RECURSE common_headers CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/common-q4/*.h" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/common-q4/*.xpu")
file(GLOB root_kernel_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/*.xpu")
list(APPEND native_headers "${CMAKE_CURRENT_SOURCE_DIR}/kernels/q4-q8-common.h" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/pp4-m1-stream.h")
list(APPEND native_headers ${common_headers} ${root_kernel_sources} "${CMAKE_CURRENT_SOURCE_DIR}/kernels/fp16-device.h" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/attention-config.h" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flash-config.h" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flash-decode-config.h" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flash-online-simd8.h" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flash-online-unroll16.h" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flash-online-device.h" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flash-kq-device.h" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/flash-decode-config.h")
foreach(name kunlun-row-pair-7b kunlun-row-pair-tiny kunlun-row-pair-join kunlun-common-main-pack kunlun-common-residual-pack kunlun-common-max-exact kunlun-common-main-exact kunlun-common-residual-exact kunlun-common-sum-pair-fast kunlun-common-gemv-pair-dma-const-nmajor kunlun-common-gemv-pair-dma-const-stream kunlun-common-gemv-pair-dma-const-preaddr-nmajor kunlun-common-gemv-pair-dma-const-preaddr-stream kunlun-common-gemv-pair-preaddr-nmajor kunlun-common-gemv-pair-preaddr-stream kunlun-common-gemv-pair-nmajor kunlun-common-gemv-pair-stream kunlun-common-sum-pair kunlun-common-sum-fast kunlun-common-gemv-addr32-stream kunlun-common-gemv-addr32-nmajor kunlun-get-rows-f32 kunlun-get-rows kunlun-q6-onchip kunlun-q6-sdnn kunlun-q6-quant kunlun-q6-join kunlun-flash-kq-kv-group kunlun-flash-pv-kv-group kunlun-flash-decode-kq-kv-group kunlun-flash-decode-pv-kv-group kunlun-flash-decode-pv-head-kv-group kunlun-flash-online-simd8 kunlun-flash-decode-online-simd8 kunlun-flash-decode-online-head-simd8 kunlun-flash-online-unroll16 kunlun-flash-pipeline-profile-kq kunlun-flash-pipeline-profile-online kunlun-flash-pipeline-profile-pv kunlun-kv-max-writer kunlun-kv-max-build kunlun-kv-max-reduce kunlun-flash-decode-kq-head kunlun-flash-decode-pv-head-affinity kunlun-flash-profile-decode-kq-head kunlun-flash-profile-decode-pv-head kunlun-flash-profile-kq kunlun-flash-profile-pv kunlun-flash-profile-decode-kq kunlun-flash-profile-decode-pv kunlun-flash-profile-online kunlun-flash-profile-decode-online kunlun-flash-profile-decode-reduce kunlun-flash-decode-online-head kunlun-flash-decode-pv-head kunlun-flash-decode-reduce-head kunlun-flash-decode-kq kunlun-flash-decode-pv kunlun-flash-decode-online kunlun-flash-decode-reduce kunlun-flash-kq-reuse1024 kunlun-flash-online-ordered kunlun-flash-pv-wide kunlun-flash-set-rows kunlun-flash-range kunlun-flash-kq kunlun-flash-pv kunlun-flash-online kunlun-attention-range-dma kunlun-attention-softmax-typed kunlun-attention-softmax-fast kunlun-attention-range kunlun-attention-sdnn kunlun-attention-pack kunlun-attention-matmul kunlun-attention-softmax kunlun-attention-copy kunlun-attention-rope-phase kunlun-attention-rope kunlun-swiglu kunlun-elementwise-broadcast kunlun-common-gemv-nmajor kunlun-common-gemv kunlun-common-gemv-stream kunlun-common-combined kunlun-common-wide kunlun-common-rows64 kunlun-common-rows128 kunlun-common-rows128-owners kunlun-common-combo4-owners kunlun-common-combo2 kunlun-common-combo4 kunlun-common-quant-partial kunlun-common-quant-row-fused kunlun-common-quant-row-serial-fused kunlun-common-join-slices kunlun-common-max kunlun-common-main kunlun-common-residual kunlun-common-sum kunlun-common-io kunlun-common-fallback kunlun-matvec kunlun-elementwise kunlun-copy-rows kunlun-set-rows kunlun-rms-partial kunlun-rms-output kunlun-combine kunlun-native-q4 kunlun-native-q4-n32 kunlun-native-q4-max kunlun-native-q4-main kunlun-native-q4-residual kunlun-native-q4-sum kunlun-native-q4-fallback
    kunlun-tp-pair-sum-glu kunlun-tp-absmax kunlun-kv-max-prefill-writer kunlun-tp-wo-sum kunlun-tp-wo-gemv kunlun-tp-wo-shared-max kunlun-tp-wo-shared-main kunlun-tp-wo-shared-residual kunlun-tp-quant-partial kunlun-tp-quant-row kunlun-tp-quant-main-m1 kunlun-tp-quant-residual-m1 kunlun-tp-quant-max-m1 kunlun-tp-sum-inplace kunlun-quant-2pass-i8 kunlun-combine-2pass
    kunlun-split-i16-to-2xi8
    kunlun-combine-2pass-pt kunlun-v7-dequant-w8 kunlun-combine-2pass-pt-tile kunlun-quant-perrow-sdnn kunlun-combine-2pass-sdnn
    kunlun-q4-q8-gemv-super96 kunlun-q4-q8-gemv-gen
    kunlun-m1-sum-res-rms-mul-q8 kunlun-m1-sum-res-rms-mul-q8-4cl kunlun-m1-swiglu-q8 kunlun-m1-quant-q8
    kunlun-m1-rope-kv-qpeak kunlun-m1-attn-softmax kunlun-m1-flash-kq kunlun-m1-flash-pv
    kunlun-lmhead-w8-m1 kunlun-gu-swiglu-q8 kunlun-m1-flash-attn-fused kunlun-q4-q8-gemv-down-u86 kunlun-q4-q8-gemv-wo-u64 kunlun-m1-rope-kv-qpeak-h32 kunlun-m1-flash-attn-fused-h32 kunlun-q4-q8-gemv-down-k11008 kunlun-q4-q8-gemv-wave102 kunlun-gu-swiglu-q8-wave102 kunlun-v7-wave102-dequant-w8 kunlun-m1-rope-flash-attn-h32 kunlun-q4-q8-gemv-wave60 kunlun-q4-q8-gemv-wave60-gen kunlun-gen-m1-rms-pt kunlun-gen-m1-rope-fa kunlun-gen-gu-swiglu-wave60 kunlun-gen-pp-rope-kv-f16 kunlun-gen-pp-flash-attn kunlun-gen-pp-neox-to-norm-f16 kunlun-gen-pp-swiglu-q8 kunlun-gen-m1-wave60 kunlun-gu-swiglu-q8-wave60 kunlun-gu-down-wave60 kunlun-qkv1-rms-wave60 kunlun-rope-fa-wo-h16 kunlun-gu-swiglu-q8-pp4 kunlun-down-q8-pp4 kunlun-m1-fused-rope-fa-h32 kunlun-m1-fused-rope-fa-h16 kunlun-sdnn-rms-pt kunlun-lmhead-w8-lf kunlun-q6-pack-lf kunlun-m1-pack-qkv1 kunlun-m1-pack-qkv1-tp kunlun-v7-wave60-dequant-w8
    kunlun-w8-pp-gemm kunlun-w8-pp-gu-swiglu kunlun-w4-pp-gemm kunlun-w4-pp-gu-swiglu kunlun-pp-rms-quant
    kunlun-pp-rope-kv kunlun-pp-kv-unpack kunlun-pp-causal-mask kunlun-pp-attn-out-quant kunlun-pp-chunk-softmax kunlun-pp-flash-attn kunlun-pp-rope-kv-f16
    kunlun-tp-rope-kv-f16 kunlun-tp-wave60-gemv kunlun-tp-wave60-gu kunlun-tp-wave60-fa
    kunlun-v7-wave60-dequant-ppw8 kunlun-v7-wave60-dequant-ppw8-cdnn kunlun-v7-wave60-dequant-ppw8-pair kunlun-pp-deinterleave-qk kunlun-pp-neox-to-norm-f16)
    if(KUNLUN_PREBUILT_KERNELS)
        foreach(ext bin entry)
            configure_file("${KUNLUN_PREBUILT_KERNELS}/${name}.${ext}" "${kernel_output}/${name}.${ext}" COPYONLY)
        endforeach()
    else()
        if(NOT EXISTS "${KUNLUN_XTDK}/bin/clang-10")
            message(FATAL_ERROR "Set KUNLUN_XTDK (tested: 2.7.98.2 x86) or KUNLUN_PREBUILT_KERNELS")
        endif()
        add_custom_command(OUTPUT "${kernel_output}/${name}.bin" "${kernel_output}/${name}.entry"
            COMMAND ${CMAKE_COMMAND} -E env "XTDK_DIR=${KUNLUN_XTDK}"
                bash "${CMAKE_CURRENT_SOURCE_DIR}/cmake/compile-native.sh"
                "${CMAKE_CURRENT_SOURCE_DIR}/kernels/${name}.xpu" "${kernel_output}"
            DEPENDS "kernels/${name}.xpu" ${native_headers} cmake/compile-native.sh VERBATIM)
    endif()
    list(APPEND kernel_files "${kernel_output}/${name}.bin" "${kernel_output}/${name}.entry")
endforeach()
# TP-only CL MAX kernel; all existing validated images remain prebuilt.

add_custom_target(kunlun-kernels DEPENDS ${kernel_files})
add_library(kunlunk200 SHARED
    src/k200.cpp
    src/q4-common.cpp
    src/q4-activation.cpp
    src/q4-pair.cpp
    src/q4-tp.cpp
    src/q4-tp-pair.cpp
    src/get-rows.cpp
    src/get-rows-f32.cpp
    src/q6-k.cpp
    src/attention.cpp
    src/kv-max.cpp
    src/flash.cpp
    src/flash-profile.cpp
    src/flash-decode.cpp
    src/llama7b-m1-decode.cpp
    src/generic-m1-decode.cpp
    src/generic-pp-prefill.cpp
    src/llama7b-pp-prefill.cpp
    src/tp-pp.cpp
    src/q4-layout.cpp
)
add_library(KunlunK200::kunlunk200 ALIAS kunlunk200)
add_dependencies(kunlunk200 kunlun-kernels)
target_compile_features(kunlunk200 PUBLIC cxx_std_14)
target_include_directories(kunlunk200 PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE "${KUNLUN_RUNTIME_INCLUDE}" "${KUNLUN_XDNN_INCLUDE}")
target_link_libraries(kunlunk200 PRIVATE "${KUNLUN_XPUAPI}" "${KUNLUN_XPURT}" Threads::Threads ${CMAKE_DL_LIBS})
target_compile_options(kunlunk200 PRIVATE -Wall -Wextra)
set_target_properties(kunlunk200 PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION 0
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}")
option(KUNLUN_BUILD_TESTS "Build standalone validation programs" ${PROJECT_IS_TOP_LEVEL})
if(KUNLUN_BUILD_TESTS)
    add_subdirectory(tests)
endif()

if(KUNLUN_BUILD_BENCHMARKS)

    add_executable(k200-kv-max-bench bench/kv-max-bench.cpp)
    target_include_directories(k200-kv-max-bench PRIVATE "${KUNLUN_RUNTIME_INCLUDE}")
    target_link_libraries(k200-kv-max-bench PRIVATE KunlunK200::kunlunk200)

    add_executable(k200-flash-online-bench bench/flash-online-bench.cpp)
    target_compile_features(k200-flash-online-bench PRIVATE cxx_std_17)
    target_include_directories(k200-flash-online-bench PRIVATE "${KUNLUN_RUNTIME_INCLUDE}" "${CMAKE_CURRENT_SOURCE_DIR}/kernels")
    target_link_libraries(k200-flash-online-bench PRIVATE KunlunK200::kunlunk200 "${KUNLUN_XPURT}")
    add_executable(k200-flash-kq-bench bench/flash-kq-bench.cpp)
    target_compile_features(k200-flash-kq-bench PRIVATE cxx_std_17)
    target_include_directories(k200-flash-kq-bench PRIVATE "${KUNLUN_RUNTIME_INCLUDE}" "${CMAKE_CURRENT_SOURCE_DIR}/kernels")
    target_link_libraries(k200-flash-kq-bench PRIVATE KunlunK200::kunlunk200 "${KUNLUN_XPURT}")
    add_executable(k200-flash-decode-bench bench/flash-decode-bench.cpp)
    target_include_directories(k200-flash-decode-bench PRIVATE "${KUNLUN_RUNTIME_INCLUDE}")
    target_link_libraries(k200-flash-decode-bench PRIVATE KunlunK200::kunlunk200 "${KUNLUN_XPURT}")
    add_executable(k200-flash-pipeline-perf bench/flash-pipeline-perf.cpp)
    target_include_directories(k200-flash-pipeline-perf PRIVATE "${KUNLUN_RUNTIME_INCLUDE}")
    target_link_libraries(k200-flash-pipeline-perf PRIVATE KunlunK200::kunlunk200 "${KUNLUN_XPURT}")
    add_executable(k200-flash-pipeline-bench bench/flash-pipeline-bench.cpp)
    target_include_directories(k200-flash-pipeline-bench PRIVATE "${KUNLUN_RUNTIME_INCLUDE}")
    target_link_libraries(k200-flash-pipeline-bench PRIVATE KunlunK200::kunlunk200 "${KUNLUN_XPURT}")
    add_executable(k200-flash-kq-api-bench bench/flash-kq-api-bench.cpp)
    target_link_libraries(k200-flash-kq-api-bench PRIVATE KunlunK200::kunlunk200)
    add_executable(k200-flash-online-api-bench bench/flash-online-api-bench.cpp)
    target_link_libraries(k200-flash-online-api-bench PRIVATE KunlunK200::kunlunk200)
    add_executable(k200-flash-bench bench/flash-bench.cpp)
    target_link_libraries(k200-flash-bench PRIVATE KunlunK200::kunlunk200)
    add_executable(k200-attention-prep-bench bench/attention-prep-bench.cpp)
    target_link_libraries(k200-attention-prep-bench PRIVATE KunlunK200::kunlunk200)
    add_executable(k200-softmax-bench bench/softmax-bench.cpp)
    target_link_libraries(k200-softmax-bench PRIVATE KunlunK200::kunlunk200)
    add_executable(k200-attention-bench bench/attention-bench.cpp)
    target_link_libraries(k200-attention-bench PRIVATE KunlunK200::kunlunk200)
    add_executable(k200-swiglu-bench bench/swiglu-bench.cpp)
    target_link_libraries(k200-swiglu-bench PRIVATE KunlunK200::kunlunk200)
    add_executable(k200-q4-mac-bench bench/q4-mac-bench.cpp)
    target_link_libraries(k200-q4-mac-bench PRIVATE KunlunK200::kunlunk200)
    install(TARGETS k200-q4-mac-bench RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    add_executable(k200-q4-activation-bench bench/q4-activation-bench.cpp)
    target_link_libraries(k200-q4-activation-bench PRIVATE KunlunK200::kunlunk200 Threads::Threads)
    install(TARGETS k200-q4-activation-bench RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    add_executable(k200-broadcast-bench bench/broadcast-bench.cpp)
    target_link_libraries(k200-broadcast-bench PRIVATE KunlunK200::kunlunk200)
    add_executable(k200-common-q4-bench bench/common-q4-bench.cpp)
    target_link_libraries(k200-common-q4-bench PRIVATE KunlunK200::kunlunk200 ${CMAKE_DL_LIBS})
    install(TARGETS k200-common-q4-bench RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    add_executable(k200-native-q4-bench bench/native-q4-bench.cpp)
    target_link_libraries(k200-native-q4-bench PRIVATE KunlunK200::kunlunk200 ${CMAKE_DL_LIBS})
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(k200-common-q4-bench PRIVATE OpenMP::OpenMP_CXX)
        target_link_libraries(k200-native-q4-bench PRIVATE OpenMP::OpenMP_CXX)
    endif()
    install(TARGETS k200-native-q4-bench RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    add_executable(k200-fused-bench bench/fused-bench.cpp)
    target_link_libraries(k200-fused-bench PRIVATE KunlunK200::kunlunk200)
    add_executable(k200-rms-bench bench/rms-bench.cpp)
    target_link_libraries(k200-rms-bench PRIVATE KunlunK200::kunlunk200)
    add_executable(k200-q4-dma-addr32-bench bench/q4-dma-addr32-bench.cpp)
    target_link_libraries(k200-q4-dma-addr32-bench PRIVATE KunlunK200::kunlunk200)
    add_executable(k200-set-rows-bench bench/set-rows-bench.cpp)
    target_link_libraries(k200-set-rows-bench PRIVATE KunlunK200::kunlunk200)
    add_executable(k200-data-bench bench/data-bench.cpp)
    target_link_libraries(k200-data-bench PRIVATE KunlunK200::kunlunk200)
    add_executable(k200-bench bench/library-bench.cpp)
    target_link_libraries(k200-bench PRIVATE KunlunK200::kunlunk200)
    foreach(pair "k200-gemm-bench|bench/k200_gemm_bench.cpp" "k200-int4-bench|bench/k200_int4_bench.cpp"
                 "k200-pipe-bench|bench/k200_pipe_bench.cpp" "k200-smoke|setup/k200-smoke.cpp" "k200-vvadd|examples/vvadd_host.cpp")
        string(REPLACE "|" ";" pair "${pair}")
        list(GET pair 0 target)
        list(GET pair 1 source)
        add_executable(${target} ${source})
        target_compile_features(${target} PRIVATE cxx_std_14)
        target_include_directories(${target} PRIVATE "${KUNLUN_RUNTIME_INCLUDE}" "${KUNLUN_XDNN_INCLUDE}")
        target_link_libraries(${target} PRIVATE "${KUNLUN_XPUAPI}" "${KUNLUN_XPURT}")
        install(TARGETS ${target} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    endforeach()
    install(TARGETS k200-bench RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
install(TARGETS kunlunk200 EXPORT KunlunK200Targets LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(FILES ${kernel_files} DESTINATION ${CMAKE_INSTALL_LIBDIR}/kunlunk200/kernels)
install(EXPORT KunlunK200Targets NAMESPACE KunlunK200:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/KunlunK200)
configure_package_config_file(cmake/KunlunK200Config.cmake.in "${CMAKE_CURRENT_BINARY_DIR}/KunlunK200Config.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/KunlunK200)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/KunlunK200ConfigVersion.cmake"
    VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/KunlunK200Config.cmake" "${CMAKE_CURRENT_BINARY_DIR}/KunlunK200ConfigVersion.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/KunlunK200)
install(PROGRAMS tools/thermal-guard.py DESTINATION ${CMAKE_INSTALL_BINDIR} RENAME k200-thermal-guard)
install(FILES LICENSE THIRD_PARTY.md DESTINATION ${CMAKE_INSTALL_DATADIR}/kunlunk200)
