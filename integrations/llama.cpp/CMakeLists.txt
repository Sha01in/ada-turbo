cmake_minimum_required(VERSION 3.24)
project(ada_turbo_server LANGUAGES C CXX)

include(FetchContent)
find_package(Git REQUIRED)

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
    CACHE STRING "URL or local path to the pinned llama.cpp source archive")
FetchContent_Declare(llama_cpp
    URL "${ADA_LLAMA_ARCHIVE}"
    URL_HASH SHA256=f9de435f3b356d0be32198a3db551c100dcf2f6a4c85afb9c0f69a986a422fc0
    PATCH_COMMAND "${GIT_EXECUTABLE}" apply --no-index "${CMAKE_CURRENT_SOURCE_DIR}/register.patch")
FetchContent_MakeAvailable(llama_cpp)

# Only the translation unit that includes PromptIndex needs std::span.
set_property(SOURCE "${llama_cpp_SOURCE_DIR}/common/speculative.cpp" TARGET_DIRECTORY llama-common
    APPEND PROPERTY COMPILE_OPTIONS "${CMAKE_CXX20_STANDARD_COMPILE_OPTION}")
target_include_directories(llama-common PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/../../include")
