cmake_minimum_required(VERSION 3.10.0)
project(SpaceSimulation VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(SDL3 REQUIRED)
find_package(glm REQUIRED)

set(IMGUI_SOURCES
    src/include/imgui/imgui.cpp
    src/include/imgui/imgui_demo.cpp
    src/include/imgui/imgui_draw.cpp
    src/include/imgui/imgui_tables.cpp
    src/include/imgui/imgui_widgets.cpp
    src/include/imgui/backends/imgui_impl_opengl3.cpp
    src/include/imgui/backends/imgui_impl_sdl3.cpp)

add_executable(SpaceSimulation
    src/main.cpp
    src/glad.c
    ${IMGUI_SOURCES})

target_include_directories(SpaceSimulation PRIVATE
    src/include
    src/include/imgui)

target_link_libraries(SpaceSimulation PRIVATE
    SDL3::SDL3
    glm::glm)