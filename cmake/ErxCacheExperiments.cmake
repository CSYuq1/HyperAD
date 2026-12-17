# 仅由 erx-cache 配置引入。等主项目建立 AOT、OpenMP 和测试依赖后再加载实验。
if(HYPERAD_ERX_ENABLE_TRIALS)
    if(HYPERAD_BUILD_BENCHMARKS)
        cmake_language(
            DEFER
            CALL include
            cpp/src/benchmarks/erx/cache/CacheBenchmarks.cmake
        )
    endif()
    if(BUILD_TESTING)
        cmake_language(
            DEFER
            CALL include
            cpp/src/tests/erx/cache/CacheValidation.cmake
        )
    endif()
endif()
