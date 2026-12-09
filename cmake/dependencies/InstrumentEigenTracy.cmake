# Inject hooks only in the build-local copy of Eigen. Stop if upstream code changes.
set(copy "${CMAKE_BINARY_DIR}/instrumented")
file(
    COPY "${EIGEN_ROOT}/Eigen"
    DESTINATION "${copy}"
    PATTERN "SparseDenseProduct.h"
    EXCLUDE
)
set(header "Eigen/src/SparseCore/SparseDenseProduct.h")
set_property(
    DIRECTORY
    APPEND
    PROPERTY CMAKE_CONFIGURE_DEPENDS "${EIGEN_ROOT}/${header}"
)
file(READ "${EIGEN_ROOT}/${header}" source)
# 匹配唯一的源码位置，并将具名 Tracy 区间和分位数计时写入 Eigen 副本。
function(insert_profile_zone anchor zone_name timer_arguments description)
    string(FIND "${source}" "${anchor}" first)
    string(FIND "${source}" "${anchor}" last REVERSE)
    if(first LESS 0 OR NOT first EQUAL last)
        message(
            FATAL_ERROR
            "Expected one Eigen hook location for ${zone_name}. Check EIGEN_ROOT."
        )
    endif()
    string(
        CONCAT probe
        "// ${description}\n"
        "#ifdef TRACY_ENABLE\n"
        "    ZoneNamedN(zone, \"${zone_name}\", ::hyperad::profile::current != nullptr);\n"
        "#else\n"
        "    ::hyperad::profile::Timer timer{::hyperad::profile::${timer_arguments}};\n"
        "#endif\n"
    )
    string(REPLACE "${anchor}" "${probe}    ${anchor}" updated "${source}")
    set(source "${updated}" PARENT_SCOPE)
endfunction()
insert_profile_zone(
    "using LhsNested = typename nested_eval<Lhs, ((Rhs::Flags & RowMajorBit) == 0) ? 1 : Rhs::ColsAtCompileTime>::type;"
    "scaleAndAddTo"
    "RowPhase::scale_and_add_to"
    "整行一次。包含准备左右操作数和乘法调用，直到累加写回目标矩阵。"
)
insert_profile_zone(
    "internal::sparse_time_dense_product(lhs, rhs, dst, alpha);"
    "generic_product_impl::run"
    "RowPhase::product_run"
    "整行一次。记录可交换标量乘法路径对稀疏乘稠密内核的调用，包含内核耗时。"
)
insert_profile_zone(
    "sparse_time_dense_product_impl<SparseLhsType, DenseRhsType, DenseResType, AlphaType>::run(lhs, rhs, res, alpha);"
    "sparse_time_dense_product"
    "RowPhase::sparse_dense_product"
    "整行一次。覆盖稀疏乘稠密入口对具体实现的调用，包含全部像素的计算。"
)
insert_profile_zone(
    "LhsEval lhsEval(lhs);\n    Index n = lhs.outerSize();\n\n    // Nothing to add"
    "sparse_time_dense_product_impl::run"
    "RowPhase::sparse_dense_run"
    "整行一次。覆盖稀疏权重求值器准备、空输入检查和所有输入列的遍历，每列对应一个像素。"
)
insert_profile_zone(
    "runColImpl(lhs, rhs, res, alpha, n, c, bool_constant<bool(DenseRhsType::Flags & DirectAccessBit)>());"
    "runCol"
    "ColumnPhase::run_col, c"
    "每列一次。测压缩存储路径对单列内核的分派和计算，包含 runColImpl 子区间。"
)
insert_profile_zone(
    "const Lhs& mat = lhs;\n    const auto* vals = mat.valuePtr();\n    const auto* inds = mat.innerIndexPtr();\n    // Sparse vectors"
    "runColImpl"
    "ColumnPhase::run_col_impl, c"
    "每列一次。测指针路径的存储读取、步长检查、非零权重乘加与结果累加，也包含其步长回退路径。"
)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/SparseDenseProduct.tracy.h" "${source}")
configure_file(
    "${CMAKE_CURRENT_BINARY_DIR}/SparseDenseProduct.tracy.h"
    "${copy}/${header}"
    COPYONLY
)
