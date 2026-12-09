if(NOT CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
    message(
        STATUS
        "ERX vectorization diagnostics are unavailable for ${CMAKE_CXX_COMPILER_ID}"
    )
endif()

function(hyperad_enable_vectorization_report target)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        set(diagnostic_options
            -fopt-info-vec-loop-inline-all
            -fdump-tree-vect-details
        )
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|AppleClang)$")
        # Clang uses the last pattern of each remark kind.
        set(passes "(loop-vectorize|slp-vectorizer|loop-unroll|inline)")
        set(diagnostic_options
            "-Rpass=${passes}"
            "-Rpass-missed=${passes}"
            "-Rpass-analysis=${passes}"
            -fsave-optimization-record
            "-foptimization-record-passes=${passes}"
        )
    else()
        return()
    endif()

    target_compile_options(${target} PRIVATE -g ${diagnostic_options})

    # These ERX executables enable IPO for all configurations or for Release only.
    # Keep the existing linker and IPO settings and collect the Linux LTO backend's remarks.
    get_target_property(target_type ${target} TYPE)
    if(
        NOT CMAKE_SYSTEM_NAME STREQUAL "Linux"
        OR NOT target_type STREQUAL "EXECUTABLE"
    )
        return()
    endif()
    get_target_property(ipo ${target} INTERPROCEDURAL_OPTIMIZATION)
    get_target_property(
        release_ipo
        ${target}
        INTERPROCEDURAL_OPTIMIZATION_RELEASE
    )
    if(ipo)
        target_link_options(${target} PRIVATE ${diagnostic_options})
    elseif(release_ipo)
        target_link_options(
            ${target}
            PRIVATE "$<$<CONFIG:Release>:${diagnostic_options}>"
        )
    endif()
endfunction()
