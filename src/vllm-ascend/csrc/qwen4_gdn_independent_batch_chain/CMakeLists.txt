cmake_minimum_required(VERSION 3.18)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
project(qwen4_gdn_independent_batch_chain LANGUAGES C CXX)
set(SOC_VERSION Ascend910B4-1 CACHE STRING "Target")
set(ASCEND_CANN_PACKAGE_PATH /usr/local/Ascend/ascend-toolkit/latest CACHE PATH "CANN")
include(${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake)
endif()
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
ascendc_library(qwen4_gdn_independent_batch_kernel STATIC full.cpp prefetch.cpp)
# Legacy ascendc_library turns source __global__ functions into inline _origin
# helpers. Attach the batch-scheduling attribute to the real generated wrappers
# after SDK preprocessing and before any device compiler consumes that file.
set(batch_kernel qwen4_gdn_independent_batch_kernel)
add_custom_target(${batch_kernel}_batch_schedule
    COMMAND ${ASCEND_PYTHON_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/annotate_kernel_schedule.py
        ${CMAKE_BINARY_DIR}/auto_gen/${batch_kernel}
        --report ${CMAKE_BINARY_DIR}/qwen4_gdn_independent_batch-kernel-schedule-evidence.json
    DEPENDS ${batch_kernel}_preprocess
    VERBATIM)
add_dependencies(${batch_kernel}_aiv_device ${batch_kernel}_batch_schedule)
add_dependencies(${batch_kernel}_aic_device ${batch_kernel}_batch_schedule)
add_library(qwen4_gdn_independent_batch_chain SHARED host.cpp)
target_include_directories(qwen4_gdn_independent_batch_chain PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/include)
target_link_directories(qwen4_gdn_independent_batch_chain PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)
target_link_libraries(qwen4_gdn_independent_batch_chain PRIVATE qwen4_gdn_independent_batch_kernel ascendcl)

if(DEFINED VLLM_ASCEND_INSTALL_PATH)
    install(TARGETS qwen4_gdn_independent_batch_chain DESTINATION ${VLLM_ASCEND_INSTALL_PATH})
endif()
