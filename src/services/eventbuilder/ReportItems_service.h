// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026, Marco Meyer-Conde (ARL, Tokyo City University)
//                     Oliver Partridge (Tokyo City University)
//                     Takuya Kumaoka (QNSI, The University of Tokyo)
//
// Subject to the terms in the LICENSE file found in the top-level directory.
//
// ReportItems_service: what a factory wants shown in a report, as plain data.
//
// The contract is one-way and algorithm-agnostic. A producer (a factory)
// describes its own outputs and history with the shapes below; a consumer (a
// benchmark) draws any shape it finds, without knowing what produced it. The
// producer never sees the consumer, and the consumer never includes a
// producer's header or knows its output layout beyond what is declared here.
//
//   Curve       a named series y(x): training curves, scans, anything 1D.
//               Curves with the same `page` share a page; the same `plot`
//               share axes. Static: published once (Configure/Init).
//
//   Classifier  a per-candidate categorical output. `collection` is an
//               edm4hep::EventHeader collection whose first element's
//               weights hold one score per label, from `offset` on. A
//               consumer that knows each candidate's TRUE label builds the
//               truth-vs-prediction (migration) matrix by label NAME; the
//               argmax over the declared labels is the prediction. Truth
//               names are the consumer's: for the eventbuilder benchmark,
//               the physics class names of TruthClassLabels.h and "fake" for
//               a candidate credited with no collision, so a producer that
//               wants its labels matched uses the same names.
//               `groups` (optional, one name per label) says which labels
//               the producer considers one family: a consumer may outline
//               them in the matrix and also quote the result per family.
//               `untrained` (optional) names labels the producer never
//               learned; a consumer may flag them, since they lower the score.
//
// Producers and consumers may start in any order: declarations are read when
// the report is drawn, and generation() changes on every declaration so a
// per-event consumer can re-read the list only when it changed.

#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include <JANA/JService.h>

namespace eicrecon {

class ReportItems_service : public JService {
public:
  struct Curve {
    std::string         page;   ///< page title; curves with the same page share it
    std::string         plot;   ///< plot title; curves with the same plot share axes
    std::string         xlabel; ///< x axis title (ROOT TLatex)
    std::string         ylabel; ///< y axis title (ROOT TLatex)
    std::string         series; ///< legend entry
    std::vector<double> x, y;
    bool                logy = false;
  };

  struct Classifier {
    std::string              title;      ///< page title
    std::string              collection; ///< edm4hep::EventHeader collection holding the scores
    std::size_t              offset = 0; ///< index of the first label's score in the weights
    std::vector<std::string> labels;     ///< label names, in score order
    std::vector<std::string> groups;     ///< family of each label; empty = no families
    std::vector<std::string> untrained;  ///< labels the producer never learned (no training examples)
    std::vector<std::string> coarse;     ///< coarse group of each label; empty = none
    std::vector<std::string> order;      ///< labels in display order (families together); empty = score order
  };

  void addCurve(Curve c) {
    std::lock_guard<std::mutex> lk(m_mutex);
    m_curves.push_back(std::move(c));
    ++m_generation;
  }

  /// Declaring the same collection twice (one factory instance per in-flight
  /// frame) keeps the first declaration.
  void declareClassifier(Classifier c) {
    std::lock_guard<std::mutex> lk(m_mutex);
    for (const auto& d : m_classifiers)
      if (d.collection == c.collection)
        return;
    m_classifiers.push_back(std::move(c));
    ++m_generation;
  }

  /// Same idea for curves: true once any curve of `page` was published, so a
  /// producer with several instances publishes its history once.
  bool hasPage(const std::string& page) const {
    std::lock_guard<std::mutex> lk(m_mutex);
    for (const auto& c : m_curves)
      if (c.page == page)
        return true;
    return false;
  }

  std::vector<Curve> curves() const {
    std::lock_guard<std::mutex> lk(m_mutex);
    return m_curves;
  }
  std::vector<Classifier> classifiers() const {
    std::lock_guard<std::mutex> lk(m_mutex);
    return m_classifiers;
  }
  std::uint64_t generation() const { return m_generation.load(); }

private:
  mutable std::mutex         m_mutex;
  std::vector<Curve>         m_curves;
  std::vector<Classifier>    m_classifiers;
  std::atomic<std::uint64_t> m_generation{0};
};

} // namespace eicrecon
