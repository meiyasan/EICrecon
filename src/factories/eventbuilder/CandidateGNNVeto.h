// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026, Marco Meyer-Conde (ARL, Tokyo City University)
// Subject to the terms in the LICENSE file found in the top-level directory.
//
// The per-candidate GNN gate, shared by every consumer of a child event.
//
// CandidateGNN_factory scores each unfolded child: probs[0] of
// CandidateGNNScores is P(fake). The gate accepts a candidate when P(fake) is
// below eventbuilder:candidate_gnn:threshold. With eventbuilder:candidate_gnn:veto
// off (the default) the gate only scores: every candidate is reconstructed and
// written, and the benchmark reports the accepted subset next to the full one.
// With veto on, a rejected candidate is dropped by its consumers -- the PODIO
// writer does not write it and the benchmark does not reconstruct it -- so no
// tracking or clustering factory ever runs for it.
//
// JANA cannot drop one child of a parent after unfolding (JEventUnfolder has no
// "skip this child, keep the parent" result), and running the GNN inside
// Unfold() would serialise it; so the veto is applied by the consumers.
#pragma once

#include <JANA/JApplication.h>
#include <JANA/JEvent.h>
#include <edm4hep/EventHeaderCollection.h>

#include <string>

namespace eicrecon::eb {

struct CandidateGNNGate {
  float threshold = 0.5f;
  bool  veto      = false;

  /// Registers (or reads) the two parameters. Several components call this;
  /// they all register the same defaults.
  void configure(JApplication* app) {
    app->SetDefaultParameter("eventbuilder:candidate_gnn:threshold", threshold,
                             "Candidate GNN gate: a candidate is accepted when "
                             "P(fake) = CandidateGNNScores probs[0] is below this.");
    app->SetDefaultParameter("eventbuilder:candidate_gnn:veto", veto,
                             "1 = drop candidates the GNN rejects: they are neither written "
                             "nor reconstructed (saves their tracking/clustering time, "
                             "irreversibly). 0 (default) = score only.");
  }

  /// P(fake) of this child, or -1 when it carries no score (no model, or a
  /// candidate the factory left unscored).
  static double pFake(const JEvent& event) {
    try {
      const auto* sc = event.GetCollection<edm4hep::EventHeader>("CandidateGNNScores", false);
      if (sc != nullptr && sc->size() > 0) {
        const auto p = (*sc)[0].getWeights();
        if (p.size() >= 2)
          return p[0];
      }
    } catch (...) {
    }
    return -1.0;
  }

  bool accepts(const JEvent& event) const {
    const double p = pFake(event);
    return p >= 0.0 && p < threshold;
  }
  /// True when veto is on and the GNN scored this child as fake. An unscored
  /// child is never vetoed.
  bool vetoes(const JEvent& event) const {
    if (!veto)
      return false;
    const double p = pFake(event);
    return p >= threshold;
  }
};

} // namespace eicrecon::eb
