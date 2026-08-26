add_subdirectory(smartgame)
add_subdirectory(gtpengine)
add_subdirectory(hex)
add_subdirectory(util)
add_subdirectory(book)
add_subdirectory(solver)

pybind11_add_module(mohex_solver_ext bindings.cpp)
target_link_libraries(mohex_solver_ext PRIVATE
    solver
    hex
    util
    book
    fuego_smartgame
    fuego_gtpengine
    pthread
    ${Boost_LIBRARIES}
    ${BERKELEYDB_LIBRARY}
)
target_include_directories(mohex_solver_ext PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/smartgame"
    "${CMAKE_CURRENT_SOURCE_DIR}/gtpengine"
    "${CMAKE_CURRENT_SOURCE_DIR}/hex"
    "${CMAKE_CURRENT_SOURCE_DIR}/util"
    "${CMAKE_CURRENT_SOURCE_DIR}/book"
    "${CMAKE_CURRENT_SOURCE_DIR}/solver"
)
