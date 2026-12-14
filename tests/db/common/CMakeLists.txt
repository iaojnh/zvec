include(${PROJECT_ROOT_DIR}/cmake/bazel.cmake)
include(${PROJECT_ROOT_DIR}/cmake/option.cmake)

if(APPLE)
    set(APPLE_FRAMEWORK_LIBS
        -framework CoreFoundation
        -framework CoreGraphics
        -framework CoreData
        -framework CoreText
        -framework Security
        -framework Foundation
        -Wl,-U,_MallocExtension_ReleaseFreeMemory
        -Wl,-U,_ProfilerStart
        -Wl,-U,_ProfilerStop
        -Wl,-U,_RegisterThriftProtocol
    )
endif()

file(GLOB ALL_TEST_SRCS *_test.cc)
foreach(CC_SRCS ${ALL_TEST_SRCS})
    get_filename_component(CC_TARGET ${CC_SRCS} NAME_WE)
    set(TEST_LIBRARY zvec_common)
    if(CC_TARGET STREQUAL "global_resource_test")
        # Startup integration cases create collections through the DB API.
        set(TEST_LIBRARY zvec zvec_core)
    endif()
    cc_gmock(
        NAME ${CC_TARGET} STRICT
        LIBS ${TEST_LIBRARY}
        ${CMAKE_THREAD_LIBS_INIT}
        ${CMAKE_DL_LIBS}
        SRCS ${CC_SRCS}
        INCS .. ../../src
        LDFLAGS ${APPLE_FRAMEWORK_LIBS}
    )
    if(CC_TARGET STREQUAL "global_resource_test")
        db_test_force_load_core(${CC_TARGET})
    endif()
    cc_test_suite(zvec_common ${CC_TARGET})
endforeach()
