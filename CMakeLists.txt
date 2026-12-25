cmake_minimum_required(VERSION 3.24)
project(lsmps LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
option(LSMPS_CUDA "Build single-GPU production target (requires CUDA)" ON)
include(CTest)

add_library(lsmps_host STATIC src/case.cpp src/main.cpp)
target_include_directories(lsmps_host PUBLIC src PRIVATE third_party)
target_compile_definitions(lsmps_host PRIVATE LSMPS_CASE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/cases")
function(register_tests target)
  if(BUILD_TESTING)
    add_test(NAME ${target}.accuracy COMMAND ${target} --accuracy)
    add_test(NAME ${target}.kernels COMMAND ${target} --self-test)
    foreach(case hydrostatic rotating_square standing_wave sloshing dam_break channel)
      add_test(NAME ${target}.init.${case} COMMAND ${target} --case ${case} --init-only --check)
    endforeach()
    add_test(NAME ${target}.hydro32 COMMAND ${target} --case hydrostatic --dp 0.03125 --steps 1 --check)
    add_test(NAME ${target}.hydro64 COMMAND ${target} --case hydrostatic --steps 1 --check)
    add_test(NAME ${target}.square51 COMMAND ${target} --case rotating_square --dp 0.02 --steps 1 --check)
    add_test(NAME ${target}.square101 COMMAND ${target} --case rotating_square --steps 1 --check)
    add_test(NAME ${target}.arc_tank COMMAND ${target} --case hydrostatic --dp 0.0625 --steps 40 --check)
    add_test(NAME ${target}.shift_square COMMAND ${target} --case rotating_square --dp 0.05 --steps 30 --check)
    add_test(NAME ${target}.dam COMMAND ${target} --case dam_break --dp 0.025 --steps 20 --dt-max 0.002 --check)
    add_test(NAME ${target}.impact COMMAND ${target} --case dam_break --dp 0.0125 --dt-max .001
             --steps 100 --filter 0 --pair-viscosity 1.1 --projection standard --check)
    add_test(NAME ${target}.compatible COMMAND ${target} --case dam_break --dp .0125 --steps 101
             --dt-max .001 --projection compatible --check)
    add_test(NAME ${target}.compatible_static COMMAND ${target} --case hydrostatic --dp .03125 --steps 30
             --projection compatible --check)
    add_test(NAME ${target}.spray COMMAND ${target} --case dam_break --dp .0125 --dt-max .001
             --steps 101 --splash --rank-repair --check)
    add_test(NAME ${target}.local_ops COMMAND ${target} --case dam_break --dp .0125 --dt-max .0005
             --steps 45 --splash --rank-repair --coupled-gradient --type-b --ddc --surface-smooth --check)
    add_test(NAME ${target}.local_static COMMAND ${target} --case hydrostatic --dp .03125 --dt-max .005
             --steps 30 --splash --rank-repair --coupled-gradient --type-b --ddc --surface-smooth --check)
    add_test(NAME ${target}.tensor COMMAND ${target} --case dam_break --dp .0125 --dt-max .0005
             --steps 150 --splash --shift tensor --wall-shift guarded --check)
    add_test(NAME ${target}.tensor_static COMMAND ${target} --case hydrostatic --dp .03125 --dt-max .005
             --steps 40 --projection compatible --shift tensor --wall-shift guarded --check)
    add_test(NAME ${target}.remap COMMAND ${target} --case dam_break --dp .0125 --dt-max .00025
             --steps 90 --splash --shift tensor --wall-shift guarded --tensor-gain .005
             --remap mechanical --shift-time .0005 --shift-audit --check)
    add_test(NAME ${target}.clearance COMMAND ${target} --case dam_break --dp .025 --dt-max .001
             --steps 12 --splash --shift regular --wall-shift clearance --check)
    add_test(NAME ${target}.wall_model COMMAND ${target} --case dam_break --dp .0125 --dt-max .0005
             --steps 100 --splash --shift tensor --wall-shift clearance --check)
    add_test(NAME ${target}.wall_static COMMAND ${target} --case hydrostatic --dp .03125 --dt-max .005
             --steps 40 --projection compatible --shift tensor --wall-shift clearance --check)
    add_test(NAME ${target}.shift_control COMMAND ${target} --case dam_break --dp .0125
             --dt-max .0005 --steps 20 --shift tensor --shift-time .0005 --remap kinetic --splash
             --predict-shift --adaptive-cap .04 --slide-shift --volume-shift 1 --shift-audit --check)
    foreach(detector count cone sector disk shibata)
      add_test(NAME ${target}.surface.${detector} COMMAND ${target} --case dam_break --dp .0125
               --steps 15 --dt-max .0005 --splash --surface ${detector} --surface-range 1.8 --check)
    endforeach()
    add_test(NAME ${target}.standing COMMAND ${target} --case standing_wave --dp 0.05 --steps 20 --check)
    add_test(NAME ${target}.forced COMMAND ${target} --case sloshing --dp 0.05 --steps 20 --check)
    add_test(NAME ${target}.decay COMMAND ${target} --case channel --case-dir ${CMAKE_CURRENT_SOURCE_DIR}/cases/stress/decay --steps 8 --check)
    add_test(NAME ${target}.ports COMMAND ${target} --case channel --dp 0.002 --dt-max 0.015 --steps 30 --check)
  endif()
endfunction()
if(LSMPS_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 80-real)
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_executable(lsmps src/cuda.cu)
  set_target_properties(lsmps PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)
  target_compile_options(lsmps PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>
                                       $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
  target_link_libraries(lsmps PRIVATE lsmps_host CUDA::cudart CUDA::cusparse CUDA::cublas)
  message(STATUS "CUDA compiler ${CMAKE_CUDA_COMPILER}, libraries ${CUDAToolkit_LIBRARY_DIR}")
  register_tests(lsmps)
endif()
if(BUILD_TESTING OR NOT LSMPS_CUDA)
  add_executable(lsmps_reference src/reference.cpp)
  target_link_libraries(lsmps_reference PRIVATE lsmps_host)
  register_tests(lsmps_reference)
endif()
if(BUILD_TESTING)
  add_executable(shift_replay verification/shift_replay.cpp)
  target_link_libraries(shift_replay PRIVATE lsmps_host)
  add_executable(light_replay verification/light_replay.cpp)
  target_link_libraries(light_replay PRIVATE lsmps_host)
  add_executable(frozen_shift verification/frozen_shift.cpp)
  target_link_libraries(frozen_shift PRIVATE lsmps_host)
endif()
if(BUILD_TESTING)
  add_executable(remap_replay verification/remap_replay.cpp)
  target_link_libraries(remap_replay PRIVATE lsmps_host)
endif()
