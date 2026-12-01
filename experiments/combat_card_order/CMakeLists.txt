cmake_minimum_required(VERSION 3.19)
project(combat_card_order LANGUAGES CXX)

set(STS_ENV_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../slaythespire_env"
    CACHE PATH "Path to the slaythespire_env checkout")
add_subdirectory("${STS_ENV_DIR}/sim" "${CMAKE_CURRENT_BINARY_DIR}/sim" EXCLUDE_FROM_ALL)

add_executable(combat_card_order probe.cpp)
target_compile_features(combat_card_order PRIVATE cxx_std_17)
if(MSVC)
    target_compile_definitions(combat_card_order PRIVATE NOMINMAX)
    target_compile_options(combat_card_order PRIVATE /permissive- /Zc:__cplusplus)
endif()
target_link_libraries(combat_card_order PRIVATE sts_core)
