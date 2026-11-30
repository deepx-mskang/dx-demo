cmake_minimum_required(VERSION 3.14)
project(doctr_wide_ocr_demo DESCRIPTION "DEEPX docTR wide-screen Qt5 C++ demo")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_AUTOMOC ON)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio)
find_package(Qt5 REQUIRED COMPONENTS Widgets)

if(CROSS_COMPILE OR MSVC)
    find_library(DXRT_LIB dxrt HINTS ${DXRT_INSTALLED_DIR}/lib REQUIRED)
    set(DXRT_INCLUDE_DIR ${DXRT_INSTALLED_DIR}/include)
else()
    find_package(dxrt QUIET HINTS ${DXRT_INSTALLED_DIR})
    if(dxrt_FOUND)
        set(DXRT_LIB dxrt)
    else()
        find_library(DXRT_LIB dxrt HINTS /usr/local/lib REQUIRED)
        set(DXRT_INCLUDE_DIR /usr/local/include)
    endif()
endif()

get_filename_component(DOCTR_APP_ROOT "${CMAKE_CURRENT_SOURCE_DIR}" ABSOLUTE)
get_filename_component(DOCTR_DEFAULT_MODELS
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../../workspace/models/ocr/doctr" ABSOLUTE)

add_executable(doctr_wide_ocr_demo
    main.cpp
    ocr_engine.cpp
    ocr_engine.hpp
    src/ocr_pipeline.cpp
    include/ocr_pipeline.hpp
)

target_include_directories(doctr_wide_ocr_demo PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../../assets/brand   # DEEPX brand helpers (dx_brand_qt.hpp)
    include
    ${OpenCV_INCLUDE_DIRS}
    ${DXRT_INCLUDE_DIR}
)

target_compile_definitions(doctr_wide_ocr_demo PRIVATE
    CAM_OCR_ROOT_DIR="${DOCTR_APP_ROOT}"
    DOCTR_DEFAULT_MODEL_DIR="${DOCTR_DEFAULT_MODELS}"
)

target_compile_options(doctr_wide_ocr_demo PRIVATE -Wall -Wextra -Wpedantic -O3)

target_link_libraries(doctr_wide_ocr_demo PRIVATE
    ${OpenCV_LIBS}
    Qt5::Widgets
    ${DXRT_LIB}
    pthread
)
