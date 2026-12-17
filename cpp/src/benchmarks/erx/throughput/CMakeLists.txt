# 按后端、维数、LTO 和 CPU 优化选项生成可单独构建的 ERX 吞吐量目标。

add_custom_target(erx_throughput_all)
add_dependencies(erx_throughput_all erx_convert_scan)
set(driver "${CMAKE_CURRENT_BINARY_DIR}/throughput_driver.cpp")
file(
    GENERATE OUTPUT "${driver}"
    CONTENT
        "int erx_throughput(int, char**);
int main(int argc, char** argv) { return erx_throughput(argc, argv); }
"
)

function(add_erx_throughput backend dimension lto native)
    set(label d${dimension})
    if(dimension STREQUAL "full")
        set(label full)
        set(dimension 0)
    endif()
    set(target erx_${backend}_${label}_lto_${lto}_native_${native})
    add_executable(${target} EXCLUDE_FROM_ALL "${driver}" erx_throughput.cpp)
    target_link_libraries(${target} PRIVATE HyperAD::Headers)
    target_compile_definitions(${target} PRIVATE ERX_DIMENSION=${dimension})
    if(NOT backend STREQUAL "manual")
        target_link_libraries(${target} PRIVATE Eigen3::Eigen)
        target_compile_definitions(${target} PRIVATE ERX_USE_EIGEN)
        if(dimension EQUAL 0)
            target_sources(
                ${target}
                PRIVATE ../../../erx/eigen/eigen_erx_detector.cpp
            )
        endif()
    elseif(dimension EQUAL 0)
        target_sources(
            ${target}
            PRIVATE ../../../erx/baseline/runtime_erx_baseline.cpp
        )
    elseif(dimension EQUAL 5)
        target_sources(
            ${target}
            PRIVATE ../../../erx/baseline/fixed_erx_baseline.cpp
        )
    endif()
    if(native)
        target_link_libraries(${target} PRIVATE HyperAD::Native)
    endif()
    set_target_properties(
        ${target}
        PROPERTIES
            INTERPROCEDURAL_OPTIMIZATION ${lto}
            RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/throughput"
    )
    if(backend STREQUAL "eigen_openmp")
        target_link_libraries(${target} PRIVATE OpenMP::OpenMP_CXX)
    else()
        add_dependencies(erx_throughput_all ${target})
    endif()
    hyperad_enable_vectorization_report(${target})
endfunction()

if(HYPERAD_ERX_FULL_MATRIX)
    foreach(backend IN ITEMS eigen manual)
        foreach(dimension IN ITEMS ${HYPERAD_DIMENSIONS} full)
            foreach(lto IN ITEMS off on)
                foreach(native IN ITEMS off on)
                    add_erx_throughput(${backend} ${dimension} ${lto} ${native})
                endforeach()
            endforeach()
        endforeach()
    endforeach()
else()
    foreach(dimension IN ITEMS ${HYPERAD_DIMENSIONS} full)
        add_erx_throughput(eigen ${dimension} on on)
        # 仅在专项实验中提供对应的无 LTO 对照。
        if(HYPERAD_ERX_ANALYZE_SIMD AND dimension STREQUAL HYPERAD_ERX_SIMD_DIM)
            add_erx_throughput(eigen ${dimension} off off)
            add_erx_throughput(eigen ${dimension} off on)
        elseif(HYPERAD_ERX_ENABLE_OPENMP)
            add_erx_throughput(eigen ${dimension} off on)
        endif()
    endforeach()
endif()

if(HYPERAD_ERX_ENABLE_OPENMP)
    # 与现有的 native_on、lto_off 目标配对，只为实验目标加入 OpenMP。
    foreach(dimension IN ITEMS ${HYPERAD_DIMENSIONS} full)
        add_erx_throughput(eigen_openmp ${dimension} off on)
    endforeach()
endif()

if(HYPERAD_ERX_ENABLE_AOT)
    foreach(backend IN ITEMS aot aot_pixel)
        add_erx_throughput(${backend} 20 on on)
        target_link_libraries(
            erx_${backend}_d20_lto_on_native_on
            PRIVATE HyperAD::ErxAot
        )
    endforeach()
    target_compile_definitions(
        erx_aot_d20_lto_on_native_on
        PRIVATE ERX_AOT_TYPE=AotD20
    )
    target_compile_definitions(
        erx_aot_pixel_d20_lto_on_native_on
        PRIVATE ERX_AOT_TYPE=AotPixelD20
    )
endif()

if(HYPERAD_ERX_ENABLE_TRIALS)
    add_executable(erx_fp8 EXCLUDE_FROM_ALL erx_fp8.cpp)
    target_link_libraries(erx_fp8 PRIVATE HyperAD::ErxFp8)
    set_property(TARGET erx_fp8 PROPERTY INTERPROCEDURAL_OPTIMIZATION ON)
    hyperad_enable_vectorization_report(erx_fp8)

    foreach(
        target
        IN
        ITEMS
            erx_blocks
            erx_storage
            erx_threads
            erx_layout
            erx_pipeline
            erx_hybrid
            erx_local41
            erx_fused
            erx_prefetch
            erx_smt
    )
        add_executable(${target} EXCLUDE_FROM_ALL ${target}.cpp)
        target_link_libraries(
            ${target}
            PRIVATE HyperAD::Headers HyperAD::Native Eigen3::Eigen
        )
        set_property(TARGET ${target} PROPERTY INTERPROCEDURAL_OPTIMIZATION ON)
        hyperad_enable_vectorization_report(${target})
    endforeach()
    target_link_libraries(erx_storage PRIVATE HyperAD::ERX)
    target_link_libraries(erx_blocks PRIVATE HyperAD::ErxAot)
    target_link_libraries(erx_layout PRIVATE HyperAD::ErxAot OpenMP::OpenMP_CXX)
    target_link_libraries(
        erx_local41
        PRIVATE HyperAD::ErxAot OpenMP::OpenMP_CXX
    )
    target_link_libraries(
        erx_prefetch
        PRIVATE HyperAD::ErxAot OpenMP::OpenMP_CXX
    )
    target_link_libraries(erx_smt PRIVATE HyperAD::ErxAot OpenMP::OpenMP_CXX)
    target_link_libraries(erx_fused PRIVATE HyperAD::ErxAot OpenMP::OpenMP_CXX)
    target_link_libraries(erx_hybrid PRIVATE HyperAD::ErxAot OpenMP::OpenMP_CXX)
    target_link_libraries(
        erx_pipeline
        PRIVATE HyperAD::ErxAot OpenMP::OpenMP_CXX
    )
    target_link_libraries(
        erx_threads
        PRIVATE HyperAD::ErxAot OpenMP::OpenMP_CXX
    )
endif()
