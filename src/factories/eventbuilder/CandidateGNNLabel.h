// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026, Marco Meyer-Conde (ARL, Tokyo City University)
//                     Oliver Partridge (Tokyo City University)
// Subject to the terms in the LICENSE file found in the top-level directory.
//
// The candidate GNN's verdict as a per-event label: CandidateGNNLabel, one
// EventHeader per scored child, weights indexed by gnn_label::Index. An
// analysis selects on it without knowing the model's output layout.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

namespace eicrecon::eb {

namespace gnn_label {
enum Index : std::size_t {
  CLASS = 0,    ///< most probable physics class, index into kClassNames (TruthClassLabels.h)
  P_CLASS,      ///< its probability
  P_FAKE,       ///< probability that the candidate is a fake trigger
  N_COLLISIONS, ///< collisions in the candidate: 0..3, 4 = four or more, -1 = model has no count head
  ACCEPTED,     ///< 1 when P_FAKE is below eventbuilder:candidate_gnn:threshold
  SIZE
};
} // namespace gnn_label

/// probs: [P(fake), P(class 0), P(class 1), ...]. count_logits: the model's
/// count head (0, 1, 2, 3, 4+), empty when it has none.
inline std::array<double, gnn_label::SIZE> gnnLabel(const std::vector<double>& probs,
                                                    const std::vector<double>& count_logits,
                                                    double threshold) {
  std::array<double, gnn_label::SIZE> label{-1.0, 0.0, -1.0, -1.0, 0.0};
  if (probs.size() < 2)
    return label;
  const auto best = std::max_element(probs.begin() + 1, probs.end());
  label[gnn_label::CLASS]    = static_cast<double>(best - probs.begin() - 1);
  label[gnn_label::P_CLASS]  = *best;
  label[gnn_label::P_FAKE]   = probs[0];
  label[gnn_label::ACCEPTED] = probs[0] < threshold ? 1.0 : 0.0;
  if (!count_logits.empty())
    label[gnn_label::N_COLLISIONS] = static_cast<double>(
        std::max_element(count_logits.begin(), count_logits.end()) - count_logits.begin());
  return label;
}

} // namespace eicrecon::eb
