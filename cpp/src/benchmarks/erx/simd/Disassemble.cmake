execute_process(
    COMMAND "${OBJDUMP}" -d -C "${BINARY}"
    OUTPUT_FILE "${REPORT}.tmp"
    RESULT_VARIABLE result
)
if(NOT result STREQUAL "0")
    file(REMOVE "${REPORT}.tmp")
    message(FATAL_ERROR "objdump failed for ${BINARY}: ${result}")
endif()
file(RENAME "${REPORT}.tmp" "${REPORT}")
