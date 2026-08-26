#include <iostream>

struct NullBuffer : public std::streambuf {
  int overflow(int c) override { return c; }
};

class StreamSilencer {
  std::streambuf *old_cout;
  std::streambuf *old_cerr;
  NullBuffer null_buffer;

public:
  StreamSilencer() {
    old_cout = std::cout.rdbuf(&null_buffer);
    old_cerr = std::cerr.rdbuf(&null_buffer);
  }
  ~StreamSilencer() {
    std::cout.rdbuf(old_cout);
    std::cerr.rdbuf(old_cerr);
  }
};

#include "DfpnSolver.hpp"
#include "HexBoard.hpp"
#include "HexEnvironment.hpp"
#include "HexState.hpp"
#include "Misc.hpp"
#include "SgInit.h"
#include "SgSystem.h"
#include "SolverDB.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
using namespace benzene;

bool sg_init_done = false;

py::tuple solve_position(py::array_t<int> board, int color_to_play) {
  StreamSilencer silencer;

  if (!sg_init_done) {
    SgInitImpl(false);
    sg_init_done = true;
  }

  py::buffer_info buf = board.request();
  if (buf.ndim != 2) {
    throw std::runtime_error("Board must be 2D array");
  }
  if (buf.shape[0] != buf.shape[1]) {
    throw std::runtime_error("Board must be square");
  }

  int size = buf.shape[0];
  auto board_acc = board.unchecked<2>();

  StoneBoard sbrd(size);
  HexEnvironment env(size, size);

  for (int y = 0; y < size; ++y) {
    for (int x = 0; x < size; ++x) {
      int val = board_acc(y, x);
      HexPoint pt = HexPointUtil::coordsToPoint(x, y);
      if (val == 1) {
        sbrd.PlayMove(benzene::BLACK, pt);
      } else if (val == 2 || val == -1) { // 2 or -1 are common for white
        sbrd.PlayMove(benzene::WHITE, pt);
      }
    }
  }

  static boost::scoped_ptr<DfpnHashTable> hashTable;
  static boost::scoped_ptr<DfpnDB> db;
  static SolverDBParameters params;
  static DfpnStates *positions = nullptr;

  if (!positions) {
    hashTable.reset(new DfpnHashTable(1 << 21)); // tt_bits 21
    positions = new DfpnStates(hashTable, db, params);
  }

  DfpnSolver solver;
  solver.SetThreads(24);

  HexBoard &brd = env.SyncBoard(sbrd);

  // Apply strict 7x7 optimal parameters from settings-optimal7x7Solve.htp
  brd.SetBackupIceInfo(true);
  brd.SetUseDecompositions(true);
  brd.SetUseICE(true);
  brd.SetUseVCs(true);

  // ICE parameters
  env.ice.SetFindAllPatternKillers(true);
  env.ice.SetFindPresimplicialPairs(true);
  env.ice.SetFindThreeSidedDeadRegions(false);
  env.ice.SetIterativeDeadRegions(false);

  // VCS parameters
  env.buildParam.and_over_edge = false;
  env.buildParam.use_patterns = true;
  env.buildParam.limit_fulls = true;

  HexColor to_play = (color_to_play == 1) ? benzene::BLACK : benzene::WHITE;
  HexState state(sbrd, to_play);
  PointSequence pv;

  HexColor winner = solver.StartSearch(state, brd, *positions, pv);

  int win_val = 0;
  if (winner == benzene::BLACK)
    win_val = 1;
  else if (winner == benzene::WHITE)
    win_val = 2;

  int r = -1, c = -1;
  if (pv.size() > 0 && win_val > 0) {
    int px, py_coord;
    HexPointUtil::pointToCoords(pv[0], px, py_coord);
    r = py_coord;
    c = px;
  }

  return py::make_tuple(win_val, r, c);
}

PYBIND11_MODULE(mohex_solver_ext, m) {
  m.doc() = "MoHex exact solver bindings via pybind11";
  m.def("_set_data_dir", &MiscUtil::SetProgramDir,
        "Set the directory containing the solver data files.");
  m.def("solve_position", &solve_position, py::arg("board"),
        py::arg("color_to_play"),
        "Exactly solves a Hex position. Returns (winner, r, c).\n"
        "Winner is 1 for Black win, 2 for White win, 0 for unknown.\n"
        "r, c are the row and col of the winning move if available.\n"
        "Board is a 2D numpy array where 0=Empty, 1=Black, 2=White.\n"
        "color_to_play is 1 for Black, 2 for White.");
}
// I'll rewrite the binding to have a persistent state inside a class!
