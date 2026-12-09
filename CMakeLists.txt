# HyperAD 构建入口。
cmake_minimum_required(VERSION 3.25)
project(HyperAD VERSION 0.1.0 LANGUAGES CXX)

include(cmake/ProjectOptions.cmake)
include(cmake/Vectorization.cmake)
include(cmake/Dependencies.cmake)

if(BUILD_TESTING)
    enable_testing()
endif()

add_subdirectory(cpp)
