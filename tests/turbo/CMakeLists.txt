include(${PROJECT_ROOT_DIR}/cmake/bazel.cmake)

file(GLOB_RECURSE ALL_TEST_SRCS *_test.cc)

get_target_property(BEAM_DEFINITIONS zvec_beam_config INTERFACE_COMPILE_DEFINITIONS)
if(NOT "ZVEC_BEAM_AVX512=1" IN_LIST BEAM_DEFINITIONS AND
   NOT "ZVEC_BEAM_NEON=1" IN_LIST BEAM_DEFINITIONS)
  list(REMOVE_ITEM ALL_TEST_SRCS "${CMAKE_CURRENT_SOURCE_DIR}/beam_test.cc")
endif()

foreach(CC_SRCS ${ALL_TEST_SRCS})
  get_filename_component(CC_TARGET ${CC_SRCS} NAME_WE)
  if(CC_TARGET STREQUAL "turbo_opq_rotator_qr_no_malloc_test")
    # Isolated EIGEN_NO_MALLOC check: must not link zvec_turbo or any
    # production Eigen translation unit to avoid cross-TU ODR conflicts.
    cc_gtest(
        NAME ${CC_TARGET}
        STRICT
        SRCS ${CC_SRCS}
        INCS . ${PROJECT_ROOT_DIR}/src/turbo/
      )
    target_include_directories(
        ${CC_TARGET} SYSTEM PRIVATE
        ${PROJECT_ROOT_DIR}/thirdparty/RaBitQ-Library/RaBitQ-Library-0.7.0/include
      )
  else()
    cc_gtest(
        NAME ${CC_TARGET}
        STRICT
        LIBS zvec_ailego core_framework core_metric core_quantizer core_utility zvec_turbo
        SRCS ${CC_SRCS}
        INCS . ${PROJECT_ROOT_DIR}/src/core/ ${PROJECT_ROOT_DIR}/src/turbo/
      )
  endif()
endforeach()