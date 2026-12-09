# 反汇编正常的 Eigen 回放二进制，复用已有的编译和链接参数。
set(HYPERAD_ERX_SIMD_DIM 20 CACHE STRING "ERX SIMD analysis dimension or full")
set_property(
    CACHE HYPERAD_ERX_SIMD_DIM
    PROPERTY STRINGS ${HYPERAD_DIMENSIONS} full
)
if(HYPERAD_ERX_SIMD_DIM STREQUAL "full")
    set(dimension_label full)
elseif(HYPERAD_ERX_SIMD_DIM IN_LIST HYPERAD_DIMENSIONS)
    set(dimension_label d${HYPERAD_ERX_SIMD_DIM})
else()
    message(
        FATAL_ERROR
        "HYPERAD_ERX_SIMD_DIM must be one of: ${HYPERAD_DIMENSIONS};full"
    )
endif()

if(NOT CMAKE_OBJDUMP)
    message(
        FATAL_ERROR
        "ERX SIMD analysis requires CMAKE_OBJDUMP (GNU or LLVM objdump)"
    )
endif()

set(report_dir "${PROJECT_BINARY_DIR}/simd/$<CONFIG>")
set(disassemble_script "${CMAKE_CURRENT_SOURCE_DIR}/Disassemble.cmake")
foreach(native IN ITEMS off on)
    set(replay_target erx_eigen_${dimension_label}_lto_off_native_${native})
    set(report "${report_dir}/${replay_target}.asm")
    add_custom_command(
        OUTPUT "${report}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${report_dir}"
        COMMAND
            "${CMAKE_COMMAND}" "-DOBJDUMP=${CMAKE_OBJDUMP}"
            "-DBINARY=$<TARGET_FILE:${replay_target}>" "-DREPORT=${report}" -P
            "${disassemble_script}"
        DEPENDS ${replay_target} "${disassemble_script}"
        VERBATIM
    )
    list(APPEND reports "${report}")
endforeach()
add_custom_target(erx_simd_analysis DEPENDS ${reports})
