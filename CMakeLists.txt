cmake_minimum_required(VERSION 3.20)
project(forest3d LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_AUTOMOC ON)
set(CMAKE_INCLUDE_CURRENT_DIR ON)

option(FOREST3D_BUILD_VIEWER "Build standalone forest3d-viewer application" ON)
option(FOREST3D_BUILD_TESTS  "Build unit tests" ON)

find_package(Qt6 REQUIRED COMPONENTS Core Gui Widgets OpenGL OpenGLWidgets)
find_package(OpenGL REQUIRED)
find_package(glm QUIET)
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(ZSTD REQUIRED libzstd)
endif()

# -----------------------------------------------------------------------------
# Static library: libforest3d
# -----------------------------------------------------------------------------
add_library(forest3d STATIC
    include/forest3d/Types.h
    include/forest3d/PakFormat.h
    include/forest3d/PakLoader.h
    include/forest3d/SceneData.h
    include/forest3d/ForestRenderer.h
    include/forest3d/ForestWidget.h
    include/forest3d/VideoRecorder.h
    src/GlLoader.h
    src/GlLoader.cpp
    src/Shaders.h
    src/PakLoader.cpp
    src/SceneLoaders.cpp
    src/ForestRenderer.cpp
    src/ForestWidget.cpp
    src/VideoRecorder.cpp
)

target_include_directories(forest3d
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${ZSTD_INCLUDE_DIRS}
)

if(glm_FOUND)
    target_link_libraries(forest3d PUBLIC glm::glm)
endif()

target_link_libraries(forest3d
    PUBLIC
        Qt6::Core
        Qt6::Gui
        Qt6::Widgets
        Qt6::OpenGL
        Qt6::OpenGLWidgets
        OpenGL::GL
    PRIVATE
        ${ZSTD_LIBRARIES}
)

if(ZSTD_LIBRARY_DIRS)
    target_link_directories(forest3d PRIVATE ${ZSTD_LIBRARY_DIRS})
endif()

if(MSVC)
    target_compile_options(forest3d PRIVATE /W4)
    target_compile_definitions(forest3d PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
else()
    target_compile_options(forest3d PRIVATE -Wall -Wextra)
endif()

# -----------------------------------------------------------------------------
# Standalone viewer + --headless EGL CLI app
# -----------------------------------------------------------------------------
if(FOREST3D_BUILD_VIEWER)
    add_executable(forest3d-viewer
        viewer/SceneGenerators.h
        viewer/SceneGenerators.cpp
        viewer/HeadlessEgl.h
        viewer/HeadlessEgl.cpp
        viewer/MainWindow.h
        viewer/MainWindow.cpp
        viewer/main.cpp
    )

    target_include_directories(forest3d-viewer PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/viewer
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )

    target_link_libraries(forest3d-viewer PRIVATE forest3d)

    if(UNIX AND NOT APPLE)
        find_package(OpenGL COMPONENTS EGL OpenGL REQUIRED)
        target_link_libraries(forest3d-viewer PRIVATE OpenGL::EGL OpenGL::OpenGL)
        target_compile_definitions(forest3d-viewer PRIVATE FOREST3D_HAS_EGL=1)
    endif()

    if(MSVC)
        target_compile_options(forest3d-viewer PRIVATE /W4)
    else()
        target_compile_options(forest3d-viewer PRIVATE -Wall -Wextra)
    endif()
endif()

# -----------------------------------------------------------------------------
# Unit tests
# -----------------------------------------------------------------------------
if(FOREST3D_BUILD_TESTS)
    enable_testing()

    add_executable(test_pak_format tests/test_pak_format.cpp)
    target_include_directories(test_pak_format PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${ZSTD_INCLUDE_DIRS}
    )
    target_link_libraries(test_pak_format PRIVATE ${ZSTD_LIBRARIES})
    if(NOT MSVC)
        target_compile_options(test_pak_format PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME pak_format COMMAND test_pak_format ${CMAKE_CURRENT_SOURCE_DIR}/testdata/trees.pak)

    add_executable(test_landscape_loaders tests/test_landscape_loaders.cpp)
    target_include_directories(test_landscape_loaders PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(test_landscape_loaders PRIVATE forest3d)
    if(NOT MSVC)
        target_compile_options(test_landscape_loaders PRIVATE -Wall -Wextra)
    endif()
    add_test(NAME landscape_loaders COMMAND test_landscape_loaders
        ${CMAKE_CURRENT_SOURCE_DIR}/testdata/trees.pak
        ${CMAKE_CURRENT_SOURCE_DIR}/testdata/dem.elvb
        /home/werner/dev/EcoViz/data/test2/ecoviz0.pdb)
endif()
