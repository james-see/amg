cmake_minimum_required(VERSION 3.28)
project(amg VERSION 0.1.0 LANGUAGES C CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

add_compile_options(-Wall -Wextra -Wno-unused-parameter)

# ---------------------------------------------------------------------------
# Metal kernels: .metal -> .air -> amg.metallib -> embedded C++ header.
# The .metallib is compiled at build time and embedded in the library as a
# binary blob (amg::embedded::metallib) -- no runtime shader compilation.
# ---------------------------------------------------------------------------
file(GLOB AMG_METAL_SOURCES kernels/*.metal)
set(AMG_AIR_FILES)
foreach(_src ${AMG_METAL_SOURCES})
  get_filename_component(_stem ${_src} NAME_WE)
  set(_air ${CMAKE_CURRENT_BINARY_DIR}/${_stem}.air)
  add_custom_command(
    OUTPUT ${_air}
    COMMAND xcrun -sdk macosx metal -Wall -c ${_src} -o ${_air}
    DEPENDS ${_src}
    COMMENT "Metal compile ${_src}"
    VERBATIM)
  list(APPEND AMG_AIR_FILES ${_air})
endforeach()

set(AMG_METALLIB ${CMAKE_CURRENT_BINARY_DIR}/amg.metallib)
add_custom_command(
  OUTPUT ${AMG_METALLIB}
  COMMAND xcrun -sdk macosx metallib ${AMG_AIR_FILES} -o ${AMG_METALLIB}
  DEPENDS ${AMG_AIR_FILES}
  COMMENT "Metal library link"
  VERBATIM)

set(AMG_METALLIB_EMBED_H ${CMAKE_CURRENT_BINARY_DIR}/amg_metallib.h)
add_custom_command(
  OUTPUT ${AMG_METALLIB_EMBED_H}
  COMMAND ${CMAKE_COMMAND}
    -DAMG_METALLIB_IN=${AMG_METALLIB}
    -DAMG_METALLIB_OUT=${AMG_METALLIB_EMBED_H}
    -P ${CMAKE_CURRENT_SOURCE_DIR}/scripts/embed_metallib.cmake
  DEPENDS ${AMG_METALLIB}
  COMMENT "Embedding amg.metallib"
  VERBATIM)

# ---------------------------------------------------------------------------
# Core static library.
# ---------------------------------------------------------------------------
add_library(amg_core STATIC
  src/api.cpp
  src/dequant.cpp
  src/forward.cpp
  src/gguf.cpp
  src/model.cpp
  src/model_plan.cpp
  src/tokenizer.cpp
  src/metal.mm
  ${AMG_METALLIB_EMBED_H})
set_source_files_properties(${AMG_METALLIB_EMBED_H} PROPERTIES HEADER_FILE_ONLY TRUE)
set_source_files_properties(src/metal.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")

# NOTE: `src` contains internal headers, exposed only to amg's own tools and
# tests. External consumers should use include/amg (the public C API) only.
target_include_directories(amg_core
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_BINARY_DIR}
)
target_link_libraries(amg_core PUBLIC
  "-framework Metal"
  "-framework Foundation"
)

add_custom_target(metallib_gen DEPENDS ${AMG_METALLIB_EMBED_H})
add_dependencies(amg_core metallib_gen)

# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------
add_executable(amg tools/amg/main.cpp)
target_link_libraries(amg PRIVATE amg_core)

# ---------------------------------------------------------------------------
# Tests.
# ---------------------------------------------------------------------------
enable_testing()

add_executable(test_gguf tests/test_gguf.cpp)
target_link_libraries(test_gguf PRIVATE amg_core)
add_test(NAME gguf COMMAND test_gguf)

add_executable(test_metal tests/test_metal.cpp)
target_link_libraries(test_metal PRIVATE amg_core)
add_test(NAME metal COMMAND test_metal)

add_executable(test_model tests/test_model.cpp)
target_link_libraries(test_model PRIVATE amg_core)
add_test(NAME model COMMAND test_model)

add_executable(test_tokenizer tests/test_tokenizer.cpp)
target_link_libraries(test_tokenizer PRIVATE amg_core)
add_test(NAME tokenizer COMMAND test_tokenizer)

add_executable(test_kernels tests/test_kernels.cpp)
target_link_libraries(test_kernels PRIVATE amg_core)
add_test(NAME kernels COMMAND test_kernels)
