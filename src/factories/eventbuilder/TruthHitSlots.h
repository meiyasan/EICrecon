// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026, Marco Meyer-Conde (ARL, Tokyo City University)
//                     Oliver Partridge (Tokyo City University)
// Subject to the terms in the LICENSE file found in the top-level directory.
//
// Per-hit truth for the candidate GNN's slot segmentation. Mirrors sro-gnn's
// load_hit_slot_labels_from_file. Each hit's truth comes from its raw hit's
// RawHitLinks (weight = (slot+1)*1e6 + generatorStatus):
//   0 reject   machine background, native/secondary, or a physics hit whose
//              collision the candidate is NOT credited with (no slot)
//   1..K-1     credited collision, by TIME RANK within the candidate
//  -1          no link, or a reserved-band status (corrupt)
// Calorimeter cells with several contributions take the majority, ties toward
// a slot, then the earliest slot.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <utility>
#include <vector>

#include "factories/eventbuilder/TruthClassLabels.h"

namespace eicrecon::eb {

class TruthHitSlots {
public:
  /// wv: the candidate's EventBuilderInfo weights. k: number of segmentation
  /// classes (reject + slots); later collisions share the last slot.
  TruthHitSlots(const std::vector<double>& wv, int k) : m_k(k) {
    if (wv.size() <= w::TRIGCLS)
      return;
    const auto n = static_cast<std::size_t>(wv[w::TRIGCLS]);
    std::vector<std::pair<double, int>> ts;
    for (std::size_t i = 0; i < n && w::TRIGCLS + 2 + 2 * i < wv.size(); ++i)
      ts.emplace_back(wv[w::TRIGCLS + 1 + 2 * i], static_cast<int>(i));
    std::stable_sort(ts.begin(), ts.end());
    for (std::size_t r = 0; r < ts.size(); ++r)
      m_rank[ts[r].second] = static_cast<int>(r);
  }

  /// A split event (CollisionInfo weights[2] >= 2) is one collision of its
  /// candidate: that collision (time = its MC_T) is slot 1, the others are
  /// not part of the event.
  void keepOnly(const std::vector<double>& wv) {
    std::map<int, int> own;
    for (const auto& [slot, r] : m_rank)
      if (std::abs(wv[w::TRIGCLS + 1 + 2 * std::size_t(slot)] - wv[w::MC_T]) < 1e-6)
        own[slot] = 0;
    m_rank = std::move(own);
  }

  /// Label of one link weight.
  int label(double wt) const {
    const long long v    = std::llround(wt);
    const int       gs   = static_cast<int>(v % 1000000);
    const int       slot = static_cast<int>(v / 1000000) - 1;
    if (gs >= 7000 && gs < 10000)
      return -1; // reserved band: corrupt status
    if (gs < 10000 || slot < 0)
      return 0;
    auto it = m_rank.find(slot);
    return it == m_rank.end() ? 0 : 1 + std::min(it->second, m_k - 2);
  }

  /// One hit's label from all its links' labels.
  static int vote(const std::vector<int>& labs) {
    int                best = -1, best_n = 0;
    std::map<int, int> c;
    for (int l : labs)
      if (l >= 0)
        ++c[l];
    for (const auto& [l, n] : c) // ascending label: ties already favour the lower one
      if (n > best_n || (n == best_n && best == 0 && l > 0)) {
        best   = l;
        best_n = n;
      }
    return best;
  }

private:
  int                m_k;
  std::map<int, int> m_rank; // slot -> time rank
};

} // namespace eicrecon::eb
