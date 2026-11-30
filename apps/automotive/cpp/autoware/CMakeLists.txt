cmake_minimum_required(VERSION 3.14)
project(autoware_dual_demo DESCRIPTION "EgoLanes + AutoSpeed DXNN Qt5 demo")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)
find_package(Qt5 5.14 REQUIRED COMPONENTS Widgets)

if(CROSS_COMPILE OR MSVC)
    find_library(DXRT_LIB dxrt HINTS ${DXRT_INSTALLED_DIR}/lib REQUIRED)
    include_directories(${DXRT_INSTALLED_DIR}/include)
    link_directories(${DXRT_INSTALLED_DIR}/lib)
else()
    find_package(dxrt REQUIRED HINTS ${DXRT_INSTALLED_DIR})
    set(DXRT_LIB dxrt)
endif()

add_executable(autoware_demo main.cpp)
target_compile_definitions(autoware_demo PRIVATE
    AUTOWARE_ROOT_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
)
target_include_directories(autoware_demo PRIVATE ${OpenCV_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR}/../../../../assets/brand)
target_compile_options(autoware_demo PRIVATE -Wall -Wextra -O3)
target_link_libraries(autoware_demo PRIVATE
    ${OpenCV_LIBS}
    ${DXRT_LIB}
    Qt5::Widgets
    pthread
)
