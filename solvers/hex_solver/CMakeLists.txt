cmake_minimum_required(VERSION 3.15)
project(hex_solver VERSION 0.1.0)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(pybind11 CONFIG REQUIRED)
set(Boost_USE_STATIC_LIBS OFF)
find_package(Boost COMPONENTS thread system filesystem program_options date_time)

find_path(BERKELEYDB_INCLUDE_DIR db.h PATH_SUFFIXES db5.3)
find_library(BERKELEYDB_LIBRARY NAMES db db-5.3)
if (NOT BERKELEYDB_INCLUDE_DIR OR NOT BERKELEYDB_LIBRARY)
    message(FATAL_ERROR "Berkeley DB development files are required")
endif()

set(top_srcdir "${CMAKE_CURRENT_SOURCE_DIR}")
set(pkgdatadir "${CMAKE_CURRENT_SOURCE_DIR}/share")
add_definitions(
    -DABS_TOP_SRCDIR="${top_srcdir}"
    -DDATADIR="${pkgdatadir}"
    -DNDEBUG
)

include_directories(
    "${BERKELEYDB_INCLUDE_DIR}"
    "${Boost_INCLUDE_DIRS}"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/hex"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/util"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/book"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/solver"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/smartgame"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/gtpengine"
)

add_subdirectory(src)

install(TARGETS mohex_solver_ext DESTINATION .)
install(DIRECTORY share/ DESTINATION share)
