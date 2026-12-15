// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026, Marco Meyer-Conde (ARL, Tokyo City University)
//                     Oliver Partridge (Tokyo City University)
// Subject to the terms in the LICENSE file found in the top-level directory.
//
// The per-candidate GNN gate, shared by every consumer of a child event.
//
// The GNN cleans the TRIGGER's output: CandidateGNN_factory scores only the
// candidates that pass the trigger (trk_pass || cal_pass, EventBuilderInfo),
// and probs[0] of CandidateGNNScores is P(fake). The gate accepts a candidate
// when it passed the trigger AND P(fake) is below
// eventbuilder:candidate_gnn:threshold: TIME && (TRACK || CALO) && GNN. With eventbuilder:candidate_gnn:veto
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
#include <vector>

#include "factories/eventbuilder/TruthClassLabels.h"

namespace eicrecon::eb {

struct CandidateGNNGate {
  float threshold = 0.5f;
  bool  veto      = false;
  bool  veto_unscored = false;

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
    app->SetDefaultParameter("eventbuilder:candidate_gnn:veto_unscored", veto_unscored,
                             "With veto on: 1 = also drop a trigger-passing candidate the GNN "
                             "could not score (no hit the model reads). 0 (default) = keep it.");
  }

  /// The trigger's own decision for a candidate, from its EventBuilderInfo
  /// weights: trk_pass || cal_pass. True when the weights predate them.
  static bool triggerPasses(const std::vector<double>& w) {
    if (w.size() <= w::CAL_PASS)
      return true;
    return w[w::TRK_PASS] > 0.5 || w[w::CAL_PASS] > 0.5;
  }
  static bool triggerPasses(const JEvent& event) {
    try {
      const auto* info = event.GetCollection<edm4hep::EventHeader>("EventBuilderInfo", false);
      if (info != nullptr && info->size() > 0) {
        const auto wv = (*info)[0].getWeights();
        return triggerPasses(std::vector<double>(wv.begin(), wv.end()));
      }
    } catch (...) {
    }
    return true;
  }

  /// P(fake) of this child, or -1 when it carries no score (no model, a
  /// candidate the trigger rejected, or one without a candidate time).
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

  /// Passed the trigger and the GNN.
  bool accepts(const JEvent& event) const {
    if (!triggerPasses(event))
      return false;
    const double p = pFake(event);
    return p >= 0.0 && p < threshold;
  }
  /// With the veto on: the trigger rejected this child, or the GNN scored it
  /// as fake. A trigger-passing child the GNN could not score is kept, unless veto_unscored.
  bool vetoes(const JEvent& event) const {
    if (!veto)
      return false;
    if (!triggerPasses(event))
      return true;
    const double p = pFake(event);
    return p < 0.0 ? veto_unscored : p >= threshold;
  }
};

} // namespace eicrecon::eb
