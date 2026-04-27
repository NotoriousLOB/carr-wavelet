cmake_minimum_required(VERSION 3.14)
project(carr_wavelet VERSION 0.1.0 LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

# Header-only interface library
add_library(carr_wavelet INTERFACE)
target_include_directories(carr_wavelet INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(carr_wavelet INTERFACE
    -march=native -O3 -Wall -Wextra -Werror -pedantic -Wno-unknown-pragmas)
endif()

# Optional sanitizers: cmake -DCARR_SANITIZE=ON -DCMAKE_BUILD_TYPE=Debug ..
option(CARR_SANITIZE "Enable ASan + UBSan" OFF)
if(CARR_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()

enable_testing()

add_executable(test_carr_wavelet tests/test_carr_wavelet.c)
target_link_libraries(test_carr_wavelet PRIVATE carr_wavelet m)
add_test(NAME unit_tests COMMAND test_carr_wavelet)

add_executable(example_basic examples/example_basic.c)
target_link_libraries(example_basic PRIVATE carr_wavelet m)

if(CMAKE_BUILD_TYPE STREQUAL "Release")
  add_executable(bench_carr benchmarks/bench_carr.c)
  target_link_libraries(bench_carr PRIVATE carr_wavelet m)
endif()
