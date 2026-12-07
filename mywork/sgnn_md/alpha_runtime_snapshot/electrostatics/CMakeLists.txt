cmake_minimum_required(VERSION 3.24)
project(PhyNEORealFFTOverlay LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(REPO "/mnt/home/rli10/openmm-phyneo-plugin" CACHE PATH "Read-only original API/header source")
set(OPENMM_DIR "$ENV{CONDA_PREFIX}" CACHE PATH "OpenMM conda environment")
find_package(CUDAToolkit REQUIRED)
set(CUDA_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src")
set(CUDA_SOURCE_CLASS CudaPhyNEOKernelSources)
set(CUDA_KERNELS_CPP "${CMAKE_CURRENT_BINARY_DIR}/CudaPhyNEOKernelSources.cpp")
set(CUDA_KERNELS_H "${CMAKE_CURRENT_BINARY_DIR}/CudaPhyNEOKernelSources.h")
file(GLOB KERNELS "${CUDA_SOURCE_DIR}/kernels/*.cu")
add_custom_command(OUTPUT "${CUDA_KERNELS_CPP}" "${CUDA_KERNELS_H}"
    COMMAND "${CMAKE_COMMAND}" -DCUDA_SOURCE_DIR=${CUDA_SOURCE_DIR}
        -DCUDA_SOURCE_CLASS=${CUDA_SOURCE_CLASS} -DCUDA_KERNELS_CPP=${CUDA_KERNELS_CPP}
        -DCUDA_KERNELS_H=${CUDA_KERNELS_H} -P "${REPO}/platforms/cuda/EncodeCUDAFiles.cmake"
    DEPENDS ${KERNELS} "${CUDA_SOURCE_DIR}/CudaPhyNEOKernelSources.cpp.in" "${CUDA_SOURCE_DIR}/CudaPhyNEOKernelSources.h.in")
add_library(PhyNEOPluginCUDA SHARED src/PhyNEOCudaKernels.cpp
    src/PhyNEOCudaKernelFactory.cpp "${CUDA_KERNELS_CPP}")
target_include_directories(PhyNEOPluginCUDA PRIVATE "${CMAKE_CURRENT_BINARY_DIR}"
    "${REPO}/platforms/cuda/src" "${REPO}/platforms/cuda/include"
    "${REPO}/platforms/reference/src/SimTKReference" "${REPO}/serialization/include"
    "${REPO}/openmmapi/include" "${OPENMM_DIR}/include" "${OPENMM_DIR}/include/openmm/cuda")
target_compile_definitions(PhyNEOPluginCUDA PRIVATE OPENMM_BUILDING_SHARED_LIBRARY PhyNEOPluginCUDA_EXPORTS)
target_compile_options(PhyNEOPluginCUDA PRIVATE -O3)
target_link_libraries(PhyNEOPluginCUDA PRIVATE "${OPENMM_DIR}/lib/libOpenMM.so"
    "${OPENMM_DIR}/lib/plugins/libOpenMMCUDA.so" "${OPENMM_DIR}/lib/libPhyNEOPlugin.so"
    CUDA::cuda_driver CUDA::cudart CUDA::cufft)
set_target_properties(PhyNEOPluginCUDA PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/plugins_fixed"
    BUILD_RPATH "${OPENMM_DIR}/lib;${OPENMM_DIR}/lib/plugins;${CUDAToolkit_LIBRARY_DIR}")
add_custom_command(TARGET PhyNEOPluginCUDA POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E create_symlink "${OPENMM_DIR}/lib/plugins/libOpenMMCUDA.so"
        "${CMAKE_CURRENT_SOURCE_DIR}/plugins_fixed/libOpenMMCUDA.so")
enable_testing()
add_executable(TestElectroRealFFT tests/TestElectroRealFFT.cpp)
target_include_directories(TestElectroRealFFT PRIVATE "${OPENMM_DIR}/include" "${REPO}/openmmapi/include")
target_link_libraries(TestElectroRealFFT PRIVATE PhyNEOPluginCUDA
    "${OPENMM_DIR}/lib/libPhyNEOPlugin.so" "${OPENMM_DIR}/lib/libOpenMM.so"
    "${OPENMM_DIR}/lib/plugins/libOpenMMCUDA.so" CUDA::cuda_driver)
add_test(NAME TestElectroRealFFT COMMAND TestElectroRealFFT)
add_test(NAME TestElectroRealFFTMixed COMMAND TestElectroRealFFT mixed)
