// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026, Marco Meyer-Conde (ARL, Tokyo City University)
//                     Oliver Partridge (Tokyo City University)
// Subject to the terms in the LICENSE file found in the top-level directory.
//
// The candidate GNN's trigger/frame context vector: the C++ twin of sro-gnn
// gnn/event_ctx.py (event_ctx_from_weights). Same names, same order, same
// scalings; truth fields are never read. A model trained with --event-ctx
// lists its names in the ONNX metadata ("event_ctx"), and CandidateGNN_factory
// refuses one whose list differs from kEventCtxNames. Change both together.
#pragma once

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace eicrecon::eb {

inline const std::vector<std::string>& eventCtxNames() {
  static const std::vector<std::string> n = {
      "t0sigma", "S", "S_TOF", "neglog10_p_tail", "cmax", "cmax_TOF", "E_calo", "n_tracklets",
      "trk_pass", "cal_pass", "mu", "k", "win_cos_theta", "S_empirical", "fano", "mu_tof", "dt",
      "tag_bit0", "tag_bit1", "tag_bit2", "tag_bit3", "tag_bit4", "tag_bit5", "tag_bit6",
      "tag_bit7", "tag_bit8", "tag_bit9",
      // frame level (CandidateFrameContext): the other candidates of the frame
      "frame_n_candidates", "frame_n_fast_hits", "dt_prev", "dt_next", "cmax_prev", "cmax_next",
      "S_prev", "S_next", "n_close", "frame_mu",
      // electron candidate (CandidateFrameContext [11..13]): E', cos(theta), Q2_e
      "ele_E", "ele_cos_theta", "ele_log_Q2"};
  return n;
}
// A model trained before the frame-level fields lists only a prefix of these
// names; it gets the first values of the vector (the list only grows at the end).

/// From one child's EventBuilderInfo, EventBuilderFrameInfo and CandidateFrameContext weights.
template <typename W1, typename W2, typename W3>
std::vector<float> eventCtx(const W1& w, const W2& f, const W3& c) {
  auto g = [](const auto& a, std::size_t i) -> double {
    return (a.size() > i && std::isfinite(double(a[i]))) ? double(a[i]) : 0.0;
  };
  auto slog       = [](double x) { return std::copysign(std::log1p(std::abs(x)), x); };
  auto l1p        = [](double x) { return std::log1p(std::max(x, 0.0)); };
  // EventBuilderInfo indices (TruthClassLabels.h, namespace w); frame indices (emitFrameInfo)
  const double tb = g(f, 6) != 0.0 ? g(f, 6) : 12.0;
  const double pt = g(w, 6);
  const auto bits = static_cast<long long>(g(w, 16));
  std::vector<float> v = {
      float(g(w, 1) / 10.0),
      float(slog(g(w, 4)) / 5.0),
      float(slog(g(w, 5)) / 5.0),
      float(pt > 0 ? std::min(-std::log10(std::max(pt, 1e-300)), 300.0) / 30.0 : 0.0),
      float(l1p(g(w, 7)) / 3.0),
      float(l1p(g(w, 8)) / 3.0),
      float(l1p(g(w, 9)) / 3.0),
      float(l1p(g(w, 10)) / 3.0),
      g(w, 13) > 0.5 ? 1.f : 0.f,
      g(w, 15) > 0.5 ? 1.f : 0.f,
      float(l1p(10.0 * g(w, 18)) / 3.0),
      float(std::min(g(w, 19), 999.0) / 10.0),
      float(1.0 - 2.0 * (g(w, 20) + 0.5) / tb),
      float(slog(g(w, 23)) / 5.0),
      float(l1p(g(w, 24)) / 3.0),
      float(l1p(10.0 * g(f, 1)) / 3.0),
      float(g(f, 3) / 50.0)};
  for (int b = 0; b < 10; ++b)
    v.push_back(float((bits >> b) & 1LL));
  const double none = std::log1p(1e4) / 8.0;
  v.push_back(float(g(c, 1) / 50.0));
  v.push_back(float(l1p(g(c, 2)) / 8.0));
  v.push_back(float(c.size() > 3 ? l1p(g(c, 3)) / 8.0 : none));
  v.push_back(float(c.size() > 4 ? l1p(g(c, 4)) / 8.0 : none));
  v.push_back(float(l1p(g(c, 5)) / 3.0));
  v.push_back(float(l1p(g(c, 6)) / 3.0));
  v.push_back(float(slog(g(c, 7)) / 5.0));
  v.push_back(float(slog(g(c, 8)) / 5.0));
  v.push_back(float(g(c, 9) / 5.0));
  v.push_back(float(l1p(10.0 * g(c, 10)) / 3.0));
  v.push_back(float(l1p(g(c, 11)) / 3.0));
  v.push_back(float(g(c, 12)));
  v.push_back(float(l1p(g(c, 13)) / 7.0));
  return v;
}

} // namespace eicrecon::eb
