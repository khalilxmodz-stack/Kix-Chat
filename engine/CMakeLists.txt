cmake_minimum_required(VERSION 3.22.1)
project(kix_engine LANGUAGES CXX)

option(KIX_BUILD_TESTS "Build Kix native unit tests" OFF)

add_library(kix_core STATIC
    src/tokenizer.cpp
    src/inference.cpp
)

target_include_directories(kix_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_features(kix_core PUBLIC cxx_std_17)
set_target_properties(kix_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(ANDROID)
    add_library(kix_engine SHARED
        src/jni_bridge.cpp
    )
    target_compile_features(kix_engine PRIVATE cxx_std_17)
    target_link_libraries(kix_engine PRIVATE kix_core)
endif()

if(KIX_BUILD_TESTS AND NOT ANDROID)
    enable_testing()

    add_executable(kix_tokenizer_test tests/tokenizer_test.cpp)
    target_link_libraries(kix_tokenizer_test PRIVATE kix_core)
    add_test(NAME kix_tokenizer_test COMMAND kix_tokenizer_test)

    add_executable(kix_inference_test tests/inference_test.cpp)
    target_link_libraries(kix_inference_test PRIVATE kix_core)
    add_test(NAME kix_inference_test COMMAND kix_inference_test)

    add_executable(kix_infer_cli tests/inference_cli.cpp)
    target_link_libraries(kix_infer_cli PRIVATE kix_core)
endif()
