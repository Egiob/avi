cmake_minimum_required(VERSION 3.15)
project(c4_solver VERSION 0.1.0)

# 1. Find the pybind11 package
# scikit-build-core handles providing this if it's in your pyproject.toml
find_package(pybind11 CONFIG REQUIRED)

# 2. Define the extension module
# The first argument MUST match the name in your PYBIND11_MODULE(c4_solver, ...)
pybind11_add_module(_c4_solver 
    src/pybind_module.cpp 
    src/Solver.cpp 
    src/fix_symbols.cpp
)


target_compile_features(_c4_solver PRIVATE cxx_std_11)
target_compile_definitions(_c4_solver PRIVATE NDEBUG)
target_compile_options(_c4_solver PRIVATE -O3 -W -Wall -fPIC)

# 3. Include directories
# This tells the compiler where to find "Solver.hpp" and "Position.hpp"
# If they are in the 'src' folder, we add that to the include path.
target_include_directories(_c4_solver PRIVATE src)


# 4. Installation logic (Crucial for scikit-build-core)
# This tells CMake where to place the compiled .so or .pyd file
# so it gets bundled correctly into the wheel.
install(TARGETS _c4_solver DESTINATION .)

install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/7x6.book" DESTINATION .)