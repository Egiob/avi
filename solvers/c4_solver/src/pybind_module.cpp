#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "Solver.hpp"
#include "Position.hpp"

namespace py = pybind11;
using namespace GameSolver::Connect4;

PYBIND11_MODULE(_c4_solver, m) {
    py::class_<Position>(m, "Position")
        .def(py::init<>())
        .def(py::init<Position::position_t>(), py::arg("key")) 
        .def("key", &Position::key, "Get the unique key of the position")
        .def("play", static_cast<unsigned int (Position::*)(const std::string&)>(&Position::play), "Play a sequence of columns", py::arg("seq"));

    py::class_<Solver>(m, "Solver")
        .def(py::init<>())
        .def("solve", &Solver::solve, py::arg("position"), py::arg("weak") = false)
        .def("analyze", &Solver::analyze, py::arg("position"), py::arg("weak") = false)
        .def("loadBook", &Solver::loadBook, py::arg("book_file"));
}
