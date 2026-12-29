cmake_minimum_required(VERSION 3.25)
project(tenro_sirius_reference CXX)

find_package(sirius_cxx CONFIG REQUIRED)

add_executable(tenro-sirius-reference sirius_reference.cpp)
target_include_directories(tenro-sirius-reference PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
set_property(TARGET tenro-sirius-reference PROPERTY CXX_STANDARD 20)
target_link_libraries(tenro-sirius-reference PRIVATE sirius::sirius_cxx)
