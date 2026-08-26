file(GLOB solver_SRC *.cpp *.hpp)
add_library(solver STATIC ${solver_SRC})
include_directories(${Boost_INCLUDE_DIRS})
include_directories(${top_srcdir}/src
        ${top_srcdir}/src/hex
        ${top_srcdir}/src/book
        ${top_srcdir}/src/util
        ${top_srcdir}/src/smartgame
        ${top_srcdir}/src/gtpengine)

target_link_libraries(solver
        hex
        util
        book
        fuego_smartgame
        fuego_gtpengine
        pthread
        ${Boost_LIBRARIES}
        #boost_system boost_filesystem boost_program_options boost_thread boost_date_time
        ${BERKELEYDB_LIBRARY})
