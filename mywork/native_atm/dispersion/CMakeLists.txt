# Build an opt-in adapter without touching the validated force or its source.
find_program(PATCH_PROGRAM patch REQUIRED)
set(work "${CMAKE_CURRENT_BINARY_DIR}/src")
file(MAKE_DIRECTORY "${work}")
foreach(file IN ITEMS Engine.h OpenMMForce.cpp CpuEngine.cpp DispersionMath.h MixedCudaEngine.cu CudaEngine.cu)
    configure_file("${ATM_NATIVE_DISPERSION}/src/${file}" "${work}/${file}" COPYONLY)
endforeach()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS shared.patch)
execute_process(COMMAND "${PATCH_PROGRAM}" --batch --fuzz=0 -p0 -i "${CMAKE_CURRENT_SOURCE_DIR}/shared.patch"
                WORKING_DIRECTORY "${work}" RESULT_VARIABLE patch_status)
if(NOT patch_status EQUAL 0)
    message(FATAL_ERROR "Could not apply the shared dispersion adapter")
endif()
add_library(SharedDispersion SHARED "${work}/OpenMMForce.cpp" "${work}/CpuEngine.cpp"
            "${work}/CudaEngine.cu" "${work}/MixedCudaEngine.cu")
set_target_properties(SharedDispersion PROPERTIES CUDA_STANDARD 17
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    BUILD_RPATH "${OPENMM_DIR}/lib;${OPENMM_DIR}/lib/plugins;${CUDAToolkit_LIBRARY_DIR};$ORIGIN")
target_include_directories(SharedDispersion PRIVATE "${PROJECT_SOURCE_DIR}/src" "${OPENMM_DIR}/include"
                           "${CUDAToolkit_INCLUDE_DIRS}" "${ATM_NATIVE_DISPERSION}/vendor")
target_link_libraries(SharedDispersion PRIVATE PhyNEOATM "${OPENMM_DIR}/lib/libOpenMM.so"
                      "${OPENMM_DIR}/lib/plugins/libOpenMMCUDA.so" CUDA::cufft CUDA::cudart)

# A separate build tree keeps the independent device adapter and the
# shared-neighbor experiment from changing each other's Engine definitions.
option(ATM_DEVICE_DISPERSION "Build the device-resident mixed dispersion adapter" OFF)
if(ATM_DEVICE_DISPERSION)
    set(device "${CMAKE_CURRENT_BINARY_DIR}/device")
    file(MAKE_DIRECTORY "${device}")
    foreach(file IN ITEMS Engine.h OpenMMForce.cpp CpuEngine.cpp DispersionMath.h MixedCudaEngine.cu CudaEngine.cu NeighborList.cuh)
        configure_file("${ATM_NATIVE_DISPERSION}/src/${file}" "${device}/${file}" COPYONLY)
    endforeach()
    foreach(file IN ITEMS NOTICE.txt LICENSE.DMFF)
        configure_file("${ATM_NATIVE_DISPERSION}/${file}" "${device}/${file}" COPYONLY)
    endforeach()
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS device.patch)
    execute_process(COMMAND "${PATCH_PROGRAM}" --batch --fuzz=0 -p0 -i "${CMAKE_CURRENT_SOURCE_DIR}/device.patch"
                    WORKING_DIRECTORY "${device}" RESULT_VARIABLE device_status)
    if(NOT device_status EQUAL 0)
        message(FATAL_ERROR "Could not apply the device dispersion adapter")
    endif()
    add_library(DeviceDispersion SHARED "${device}/OpenMMForce.cpp" "${device}/CpuEngine.cpp"
                "${device}/CudaEngine.cu" Device.cu)
    set_target_properties(DeviceDispersion PROPERTIES CUDA_STANDARD 17
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
        BUILD_RPATH "${OPENMM_DIR}/lib;${OPENMM_DIR}/lib/plugins;${CUDAToolkit_LIBRARY_DIR}")
    target_include_directories(DeviceDispersion PRIVATE "${device}" "${CMAKE_CURRENT_SOURCE_DIR}"
        "${OPENMM_DIR}/include" "${CUDAToolkit_INCLUDE_DIRS}" "${ATM_NATIVE_DISPERSION}/vendor")
    target_link_libraries(DeviceDispersion PRIVATE "${OPENMM_DIR}/lib/libOpenMM.so"
        "${OPENMM_DIR}/lib/plugins/libOpenMMCUDA.so" CUDA::cufft CUDA::cudart)
endif()
