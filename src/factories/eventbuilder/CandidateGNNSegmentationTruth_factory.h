// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026, Marco Meyer-Conde (ARL, Tokyo City University)
//                     Oliver Partridge (Tokyo City University)
// Subject to the terms in the LICENSE file found in the top-level directory.
//
// CandidateGNNSegmentationTruth: the true collision slot of every hit of a
// child, in CandidateGNNSegmentation's flattened hit order (the 21 hit
// collections of CandidateGNN_factory, in its order), so a display or an
// analysis compares the GNN's per-hit slot with the truth hit by hit.
// One EventHeader per child, weights = slot per hit (TruthHitSlots.h):
// 0 = not part of a credited collision, 1..3 = credited collision by time
// rank (3 = third and later, as the slot3 models), -1 = no truth.
// In a split event (CollisionInfo) its own collision is 1, every other is 0.
// Simulation only: needs the RawHitLinks.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include <edm4eic/CalorimeterHitCollection.h>
#include <edm4eic/MCRecoCalorimeterHitLinkCollection.h>
#include <edm4eic/MCRecoTrackerHitLinkCollection.h>
#include <edm4eic/TrackerHitCollection.h>
#include <edm4hep/EventHeaderCollection.h>

#include "extensions/jana/JOmniFactory.h"
#include "factories/eventbuilder/TruthHitSlots.h"

struct CandidateGNNSegmentationTruth_factory
    : public JOmniFactory<CandidateGNNSegmentationTruth_factory> {

  static constexpr int kSlotClasses = 4; // reject, slot1, slot2, slot3+

  // CandidateGNN_factory's collections and order; each list padded to 11 so
  // the four variadic inputs split the input tags evenly.
  std::vector<std::string> m_trk_names = {
      "SiBarrelVertexRecHits",     "SiBarrelTrackerRecHits",   "SiEndcapTrackerRecHits",
      "B0TrackerRecHits",          "MPGDBarrelRecHits",        "OuterMPGDBarrelRecHits",
      "BackwardMPGDEndcapRecHits", "ForwardMPGDEndcapRecHits", "TOFBarrelRecHits",
      "TOFEndcapRecHits",          "CandidateGNNPaddingDoesNotExist"};
  std::vector<std::string> m_calo_names = {
      "EcalBarrelScFiRecHits",    "EcalBarrelImagingRecHits", "EcalEndcapNRecHits",
      "EcalEndcapPRecHits",       "EcalFarForwardZDCRecHits", "B0ECalRecHits",
      "HcalBarrelRecHits",        "HcalEndcapNRecHits",       "HcalEndcapPInsertRecHits",
      "HcalFarForwardZDCRecHits", "LFHCALRecHits"};
  std::vector<std::string> m_trk_link_names = {
      "SiBarrelVertexRawHitLinks",     "SiBarrelRawHitLinks",
      "SiEndcapTrackerRawHitLinks",    "B0TrackerRawHitLinks",
      "MPGDBarrelRawHitLinks",         "OuterMPGDBarrelRawHitLinks",
      "BackwardMPGDEndcapRawHitLinks", "ForwardMPGDEndcapRawHitLinks",
      "TOFBarrelRawHitLinks",          "TOFEndcapRawHitLinks",
      "CandidateGNNPaddingLinksDoNotExist"};
  std::vector<std::string> m_calo_link_names = {
      "EcalBarrelScFiRawHitLinks",    "EcalBarrelImagingRawHitLinks", "EcalEndcapNRawHitLinks",
      "EcalEndcapPRawHitLinks",       "EcalFarForwardZDCRawHitLinks", "B0ECalRawHitLinks",
      "HcalBarrelRawHitLinks",        "HcalEndcapNRawHitLinks",       "HcalEndcapPInsertRawHitLinks",
      "HcalFarForwardZDCRawHitLinks", "LFHCALRawHitLinks"};

  PodioInput<edm4hep::EventHeader, true>                             m_info_in{this, "EventBuilderInfo"};
  PodioInput<edm4hep::EventHeader, true> m_collision_in{this, "CollisionInfo"};
  VariadicPodioInput<edm4eic::TrackerHit, true, true>                m_trk_in{this, m_trk_names};
  VariadicPodioInput<edm4eic::CalorimeterHit, true, true>            m_calo_in{this, m_calo_names};
  VariadicPodioInput<edm4eic::MCRecoTrackerHitLink, true, true>      m_trk_link_in{this, m_trk_link_names};
  VariadicPodioInput<edm4eic::MCRecoCalorimeterHitLink, true, true>  m_calo_link_in{this, m_calo_link_names};
  PodioOutput<edm4hep::EventHeader> m_truth_out{this, "CandidateGNNSegmentationTruth"};

  void Configure() {}
  void ChangeRun(int32_t) {}

  static std::uint64_t key(const podio::ObjectID& id) {
    return (static_cast<std::uint64_t>(id.collectionID) << 32) | static_cast<std::uint32_t>(id.index);
  }

  template <typename Hits, typename Links>
  static void label(const Hits* hits, const Links* links, const eicrecon::eb::TruthHitSlots& slots,
                    edm4hep::MutableEventHeader& out) {
    if (hits == nullptr)
      return;
    std::unordered_map<std::uint64_t, std::vector<int>> by_raw;
    if (links != nullptr)
      for (const auto& l : *links)
        if (l.getFrom().isAvailable())
          by_raw[key(l.getFrom().getObjectID())].push_back(slots.label(l.getWeight()));
    for (const auto& h : *hits) {
      auto it = h.getRawHit().isAvailable() ? by_raw.find(key(h.getRawHit().getObjectID()))
                                            : by_raw.end();
      out.addToWeights(it == by_raw.end() ? -1.0
                                          : double(eicrecon::eb::TruthHitSlots::vote(it->second)));
    }
  }

  void Process(int32_t, uint64_t) {
    std::vector<double> wv;
    if (const auto* info = m_info_in(); info != nullptr && info->size() > 0)
      for (const auto v : (*info)[0].getWeights())
        wv.push_back(v);
    eicrecon::eb::TruthHitSlots slots(wv, kSlotClasses);
    if (const auto* ci = m_collision_in();
        ci != nullptr && ci->size() > 0 && (*ci)[0].getWeights().size() > 2 && (*ci)[0].getWeights()[2] >= 2)
      slots.keepOnly(wv);
    edm4hep::MutableEventHeader       out;
    for (std::size_t i = 0; i + 1 < m_trk_names.size(); ++i)
      label(m_trk_in().at(i), m_trk_link_in().at(i), slots, out);
    for (std::size_t i = 0; i < m_calo_names.size(); ++i)
      label(m_calo_in().at(i), m_calo_link_in().at(i), slots, out);
    m_truth_out()->push_back(out);
  }
};
