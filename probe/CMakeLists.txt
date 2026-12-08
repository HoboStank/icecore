# icecore-probe: links to the shared libraries of an OFFICIAL llama.cpp release (see README.md).
#
#   cmake -S probe -B probe/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
#         -DLLAMA_SRC=<llama.cpp source at the pinned tag, for the headers> \
#         -DLLAMA_LIB_DIR=<folder with llama.dll/ggml*.dll or libllama.so/libggml*.so from the release>
#   cmake --build probe/build
#
# Windows: the release zips carry DLLs but no import libraries, so this file makes them at configure time from the
# DLLs' own export tables (dumpbin /exports -> .def -> lib /def), with the MSVC tools next to the compiler.
cmake_minimum_required(VERSION 3.20)
project(icecore_probe CXX)

set(LLAMA_SRC "" CACHE PATH "llama.cpp source tree at the pinned tag (only include/ and ggml/include/ are used)")
set(LLAMA_LIB_DIR "" CACHE PATH "folder with the official release's shared libraries")
set(ICECORE_LLAMA_BUILD "b13019" CACHE STRING "llama.cpp build tag the headers and libraries come from")

if(NOT EXISTS "${LLAMA_SRC}/include/llama.h")
    message(FATAL_ERROR "LLAMA_SRC must point at a llama.cpp source tree (no include/llama.h in '${LLAMA_SRC}')")
endif()
if(NOT IS_DIRECTORY "${LLAMA_LIB_DIR}")
    message(FATAL_ERROR "LLAMA_LIB_DIR must point at the release folder with the shared libraries")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(icecore-probe icecore-probe.cpp)
target_include_directories(icecore-probe PRIVATE "${LLAMA_SRC}/include" "${LLAMA_SRC}/ggml/include")
target_compile_definitions(icecore-probe PRIVATE ICECORE_LLAMA_BUILD="${ICECORE_LLAMA_BUILD}")
# tests only, never for a release: lets the probe use llama.cpp's ggml-rpc-server on this PC as a stand-in card (README.md)
option(ICECORE_TEST_RPC "test build: connect to the stand-in card on 127.0.0.1:ICECORE_TEST_RPC_PORT" OFF)
if(ICECORE_TEST_RPC)
    target_compile_definitions(icecore-probe PRIVATE ICECORE_TEST_RPC)
endif()

# the three libraries the probe calls: llama (model, context, tokenizer), ggml (backend loader and devices),
# ggml-base (tensors, type decoders, gguf reader); the backends (CPU variants, CUDA, Vulkan) are loaded at run time
set(ICECORE_LIBS llama ggml ggml-base)

if(WIN32)
    get_filename_component(_tooldir "${CMAKE_CXX_COMPILER}" DIRECTORY)
    find_program(DUMPBIN dumpbin HINTS "${_tooldir}" REQUIRED)
    find_program(LIBEXE lib HINTS "${_tooldir}" REQUIRED)
    set(_implib_dir "${CMAKE_BINARY_DIR}/implib")
    file(MAKE_DIRECTORY "${_implib_dir}")
    foreach(_lib IN LISTS ICECORE_LIBS)
        set(_dll "${LLAMA_LIB_DIR}/${_lib}.dll")
        if(NOT EXISTS "${_dll}")
            message(FATAL_ERROR "missing ${_dll}")
        endif()
        execute_process(COMMAND "${DUMPBIN}" /nologo /exports "${_dll}" OUTPUT_VARIABLE _exp RESULT_VARIABLE _rc)
        if(NOT _rc EQUAL 0)
            message(FATAL_ERROR "dumpbin failed on ${_dll}")
        endif()
        string(REPLACE "\n" ";" _lines "${_exp}")
        set(_def "LIBRARY ${_lib}.dll\nEXPORTS\n")
        set(_n 0)
        foreach(_line IN LISTS _lines)
            # "    ordinal hint RVA      name"
            if(_line MATCHES "^ +[0-9]+ +[0-9A-Fa-f]+ +[0-9A-Fa-f]+ +([^ \r]+)")
                string(APPEND _def "    ${CMAKE_MATCH_1}\n")
                math(EXPR _n "${_n} + 1")
            endif()
        endforeach()
        if(_n EQUAL 0)
            message(FATAL_ERROR "no exports read from ${_dll}")
        endif()
        file(WRITE "${_implib_dir}/${_lib}.def" "${_def}")
        execute_process(COMMAND "${LIBEXE}" /nologo /def:${_implib_dir}/${_lib}.def /machine:x64
                                /out:${_implib_dir}/${_lib}.lib RESULT_VARIABLE _rc OUTPUT_QUIET)
        if(NOT _rc EQUAL 0)
            message(FATAL_ERROR "lib /def failed for ${_lib}")
        endif()
        message(STATUS "import library for ${_lib}.dll: ${_n} exports")
        target_link_libraries(icecore-probe PRIVATE "${_implib_dir}/${_lib}.lib")
    endforeach()
    target_link_libraries(icecore-probe PRIVATE shell32)
    # LLAMA_SHARED/GGML_SHARED: declare the API as dllimport, so a function's address is its address in the DLL
    target_compile_definitions(icecore-probe PRIVATE _CRT_SECURE_NO_WARNINGS LLAMA_SHARED GGML_SHARED)
    if(MSVC)
        target_compile_options(icecore-probe PRIVATE /utf-8 /W3)
        # same C runtime as the release DLLs (dynamic /MD)
        set_property(TARGET icecore-probe PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")
    endif()
else()
    foreach(_lib IN LISTS ICECORE_LIBS)
        set(_so "${LLAMA_LIB_DIR}/lib${_lib}.so")
        if(NOT EXISTS "${_so}")
            message(FATAL_ERROR "missing ${_so}")
        endif()
        target_link_libraries(icecore-probe PRIVATE "${_so}")
    endforeach()
    # find the release libraries next to the probe, or in ../llama (the install folder layout), and nowhere else: the
    # build folder's binary is the one that is released, and CMake's usual build rpath would add LLAMA_LIB_DIR and an
    # empty entry, which means the current folder. (To run it from the build folder, set LD_LIBRARY_PATH.)
    set_target_properties(icecore-probe PROPERTIES BUILD_WITH_INSTALL_RPATH TRUE
                          INSTALL_RPATH "\$ORIGIN;\$ORIGIN/../llama")
    target_link_options(icecore-probe PRIVATE "-Wl,--disable-new-dtags")
    target_compile_options(icecore-probe PRIVATE -Wall)
    target_compile_definitions(icecore-probe PRIVATE _GNU_SOURCE)
    target_link_libraries(icecore-probe PRIVATE ${CMAKE_DL_LIBS})
endif()

install(TARGETS icecore-probe RUNTIME DESTINATION .)
