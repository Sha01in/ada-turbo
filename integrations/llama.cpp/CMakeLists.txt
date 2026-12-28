cmake_minimum_required(VERSION 3.24)
project(ada_turbo_server LANGUAGES C CXX)

include(FetchContent)
find_package(Git REQUIRED)
if(NOT "cxx_std_20" IN_LIST CMAKE_CXX_COMPILE_FEATURES)
    message(FATAL_ERROR "The Ada Turbo prompt matcher requires a C++20 compiler.")
endif()

# Keep the installed server and any llama.cpp checkout untouched.
set(LLAMA_BUILD_NUMBER 13368)
set(LLAMA_BUILD_COMMIT "7b923e60a-ada")
# Use the version passed down by llama.cpp. Otherwise ggml reads Ada Turbo's
# parent Git history when the extracted archive lives under build/.
set(GIT_EXE "")
set(LLAMA_BUILD_COMMON ON)
set(LLAMA_BUILD_TOOLS ON)
set(LLAMA_BUILD_SERVER ON)
set(LLAMA_USE_PREBUILT_UI OFF)
set(LLAMA_OPENSSL OFF)
set(ADA_LLAMA_ARCHIVE
    "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/7b923e60af99239b876f33c192b736623ab573cf"
    CACHE STRING "URL or local path to the pinned llama.cpp archive, relative to the Ada Turbo root")
# ExternalProject treats file:// as a local path before its directory check.
string(REGEX REPLACE "^file://" "" ADA_LLAMA_ARCHIVE "${ADA_LLAMA_ARCHIVE}")
if(NOT ADA_LLAMA_ARCHIVE MATCHES "^[A-Za-z][A-Za-z0-9+.-]*://")
    get_filename_component(ADA_LLAMA_ARCHIVE "${ADA_LLAMA_ARCHIVE}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../..")
    # FetchContent copies a directory without checking URL_HASH.
    if(IS_DIRECTORY "${ADA_LLAMA_ARCHIVE}" OR NOT EXISTS "${ADA_LLAMA_ARCHIVE}")
        message(FATAL_ERROR "ADA_LLAMA_ARCHIVE must name an existing archive file. Quote the entire -D argument including the extension.")
    endif()
endif()

set(ada_patch "${CMAKE_CURRENT_SOURCE_DIR}/register.patch")
FetchContent_Declare(llama_cpp
    URL "${ADA_LLAMA_ARCHIVE}"
    URL_HASH SHA256=f9de435f3b356d0be32198a3db551c100dcf2f6a4c85afb9c0f69a986a422fc0
    PATCH_COMMAND "${GIT_EXECUTABLE}" apply --no-index "${ada_patch}")
FetchContent_MakeAvailable(llama_cpp)

# FetchContent may reuse an extraction patched by an earlier build.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${ada_patch}")
execute_process(COMMAND "${GIT_EXECUTABLE}" apply --no-index --reverse --check "${ada_patch}"
    WORKING_DIRECTORY "${llama_cpp_SOURCE_DIR}" RESULT_VARIABLE patch_status)
if(NOT patch_status EQUAL 0)
    message(FATAL_ERROR "The fetched llama.cpp source does not match register.patch. Configure a fresh build directory.")
endif()

# Only the translation unit that includes PromptIndex needs std::span.
set_property(SOURCE "${llama_cpp_SOURCE_DIR}/common/speculative.cpp" TARGET_DIRECTORY llama-common
    APPEND PROPERTY COMPILE_OPTIONS "${CMAKE_CXX20_STANDARD_COMPILE_OPTION}")
target_include_directories(llama-common PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/../../include")
