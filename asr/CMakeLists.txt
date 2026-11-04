cmake_minimum_required(VERSION 3.25)
project(minutes_asr CXX C)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# whisper.cpp, pinned. scripts/fetch-deps.sh clones it into third_party/whisper.cpp; without that
# clone CMake fetches the same tag itself. Pass -DGGML_CUDA=ON for an NVIDIA GPU.
include(FetchContent)
set(WHISPER_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(WHISPER_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LOCAL_WHISPER ${CMAKE_CURRENT_SOURCE_DIR}/../third_party/whisper.cpp)
if(EXISTS ${LOCAL_WHISPER}/CMakeLists.txt)
  set(FETCHCONTENT_SOURCE_DIR_WHISPER ${LOCAL_WHISPER})
endif()
FetchContent_Declare(whisper
  GIT_REPOSITORY https://github.com/ggml-org/whisper.cpp
  GIT_TAG d1be6fde11ac6e0407606b4e42fe72d34add8037  # v1.9.5
  GIT_SHALLOW FALSE)
FetchContent_MakeAvailable(whisper)

add_library(minutes_core STATIC src/wav.cpp src/vad.cpp src/json.cpp)
target_include_directories(minutes_core PUBLIC src)

add_executable(minutes-asr src/main.cpp)
target_link_libraries(minutes-asr PRIVATE minutes_core whisper)
target_include_directories(minutes-asr PRIVATE third)
find_package(Threads REQUIRED)
target_link_libraries(minutes-asr PRIVATE Threads::Threads)
if(UNIX AND NOT APPLE)
  target_link_libraries(minutes-asr PRIVATE dl m)
endif()

enable_testing()
add_executable(minutes_tests tests/tests.cpp)
target_link_libraries(minutes_tests PRIVATE minutes_core)
add_test(NAME minutes_tests COMMAND minutes_tests)
