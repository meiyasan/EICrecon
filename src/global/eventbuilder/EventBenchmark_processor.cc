// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026, Marco Meyer-Conde (ARL, Tokyo City University)
//                     Oliver Partridge (Tokyo City University)
//                     Takuya Kumaoka (QNSI, The University of Tokyo)
// Subject to the terms in the LICENSE file found in the top-level directory.

#include "EventBenchmark_processor.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <type_traits>

#include <JANA/JApplication.h>
#include <JANA/JEvent.h>
#include <JANA/JEventSource.h>
#include <edm4eic/MCRecoClusterParticleAssociationCollection.h>
#include <edm4eic/MCRecoTrackParticleAssociationCollection.h>
#include <utility>
#include <vector>
#include <edm4hep/EventHeaderCollection.h>
#include <edm4eic/TrackCollection.h>
#include <edm4eic/ClusterCollection.h>
#include <edm4eic/MCRecoTrackerHitLinkCollection.h>
#include <edm4eic/MCRecoCalorimeterHitLinkCollection.h>
#include <edm4eic/CalorimeterHitCollection.h>
#include <unordered_map>
#include <unordered_set>
#include <edm4eic/Measurement2DCollection.h>
#include <edm4eic/TrackerHitCollection.h>
#include <edm4hep/SimTrackerHitCollection.h>
#include <edm4hep/MCParticleCollection.h>

#include <string>
#include <string_view>
#include <stdexcept>
#include <spdlog/logger.h>
#include "services/log/Log_service.h"

namespace eicrecon::eb {

namespace {
/// Fetch a collection, tolerating BOTH absence and an upstream factory that
/// throws while producing it.
///
/// The eventbuilder's own consumers declare these inputs optional, so when a
/// producer like TimeAlignment_factory<edm4eic::Cluster> throws (it can, on
/// real frames) they simply see nullptr and carry on. A JEventProcessor has
/// no such shielding: an exception escaping a tap is fatal to the whole job.
/// Measuring a run must never be able to kill it, so swallow the throw and
/// report no data -- the affected counters stay at zero and the table says so.
///
/// A producer whose own INPUT is missing from the event (e.g. TOF*SharedRecHits in the
/// children, which carry no TOF*SharedRawHits) fails the same way on every event, and
/// JANA prints "Exception in JFactory::Create" each time: ~130k lines per 500 frames.
/// Such names are remembered and not asked for again. Any other throw is retried,
/// since a producer may fail on one frame only.
template <typename T>
const typename T::collection_type* tryGet(const JEvent& event, const std::string& name,
                                          bool& warned, spdlog::logger* log) {
  static std::mutex                      missing_mutex;
  static std::unordered_set<std::string> missing_input;
  {
    std::lock_guard<std::mutex> lock(missing_mutex);
    if (missing_input.contains(name))
      return nullptr;
  }
  try {
    return event.GetCollection<T>(name, false);
  } catch (const std::exception& e) {
    if (std::string_view(e.what()).find("Failed to get collection") != std::string_view::npos) {
      std::lock_guard<std::mutex> lock(missing_mutex);
      missing_input.insert(name);
    }
    if (!warned) {
      warned = true;
      if (log != nullptr)
        log->warn("benchmark: producer for '{}' threw ({}); those counters stay empty", name,
                  e.what());
    }
    return nullptr;
  }
}
} // namespace


namespace {

/// Majority match. An association with weight > 0.5 means more than half the
/// reconstructed object's hits came from that one MC particle -- the standard
/// ghost criterion. Any-shared-hit associations exist for nearly every track
/// and would fake ~100% purity.
constexpr double kMajority = 0.5;

/// Yellow Report calorimeter coverage and minimum detectable photon energy.
constexpr double kCaloEtaMax     = 4.0;
constexpr double kEFloorBarrel   = 0.050; // GeV, |eta| < 1
constexpr double kEFloorForward  = 0.030; // GeV, 1 <= |eta| < 4

/// The contributing sim hit chosen for one raw hit: the largest energy
/// deposit among the links pointing at it.
/// A stable identity for an MCParticle ACROSS the children of one frame. The
/// unfolder copies the same generated particle into every candidate whose gate
/// covers it, and podio object indices are per-collection, so kinematics is
/// the only thing two copies share. Quantised at 1 eV and 1 ps: far finer than
/// the separation between two distinct generated particles, far coarser than
/// float noise on a copy.
std::uint64_t truthKey(const edm4hep::MCParticle& p) {
  const auto    m   = p.getMomentum();
  std::uint64_t h   = 1469598103934665603ULL;
  const auto    mix = [&h](std::int64_t v) {
    h ^= static_cast<std::uint64_t>(v);
    h *= 1099511628211ULL;
  };
  mix(p.getPDG());
  mix(std::llround(static_cast<double>(m.x) * 1e9));
  mix(std::llround(static_cast<double>(m.y) * 1e9));
  mix(std::llround(static_cast<double>(m.z) * 1e9));
  mix(std::llround(static_cast<double>(p.getTime()) * 1e3));
  return h;
}

struct Truth {
  int                    cls = -1;
  edm4hep::SimTrackerHit sim;
  float                  edep = -1.0f;
};

bool isNeutrino(int pdg) {
  const int a = std::abs(pdg);
  return a == 12 || a == 14 || a == 16;
}

} // namespace

const std::vector<std::string>& EventBenchmark_processor::caloAssociationNames() {
  static const std::vector<std::string> names = {
      "B0ECalClusterAssociations",           "EcalBarrelClusterAssociations",
      "EcalEndcapNClusterAssociations",      "EcalEndcapPClusterAssociations",
      "HcalBarrelClusterAssociations",       "HcalEndcapPInsertClusterAssociations",
      "LFHCALClusterAssociations",           "EcalFarForwardZDCClusterAssociations",
      "HcalFarForwardZDCClusterAssociations"};
  return names;
}

namespace {
/// JEventProcessor::EnableOrdering() does not exist in the older JANA2 that the
/// eic-shell *-stable images still ship, so detect it rather than pinning a
/// version: the plugin then keeps ordering everywhere the API is available and
/// only loses it where there is no way to ask for it.
///
/// Losing it does not affect the totals -- those are order-free sums -- but the
/// interim "after N frames" reports would then cover a different N frames at
/// each thread count. See BENCHMARK.md.
template <typename T, typename = void> struct has_enable_ordering : std::false_type {};
template <typename T>
struct has_enable_ordering<T, std::void_t<decltype(std::declval<T&>().EnableOrdering(true))>>
    : std::true_type {};

/// The call has to sit in a template: `if constexpr` only leaves the discarded
/// branch uninstantiated inside a template, so writing it straight into the
/// constructor would still name-lookup EnableOrdering and fail to compile on the
/// JANA2 that lacks it -- which is exactly the case being guarded against.
template <typename T> void enableOrderingIfAvailable([[maybe_unused]] T* self) {
  if constexpr (has_enable_ordering<T>::value) {
    self->EnableOrdering(true);
  }
}
} // namespace

EventBenchmark_processor::EventBenchmark_processor() {
  SetTypeName(NAME_OF_THIS);
  SetLevel(JEventLevel::PhysicsEvent);
  SetCallbackStyle(CallbackStyle::ExpertMode);
  enableOrderingIfAvailable(this);
}

void EventBenchmark_processor::Init() {
  auto* app = GetApplication();
  m_log     = app->GetService<Log_service>()->logger("EventBuilderBenchmark");
  m_bench   = app->GetService<TriggerBenchmark_service>();
  m_bench->registerTap();

  // Mirror the eventbuilder's own acceptance so the STAGE 3 denominator is
  // the same population the trigger calls "findable".
  app->SetDefaultParameter("eventbuilder:findable:pt_min", m_pt_min);
  app->SetDefaultParameter("eventbuilder:findable:eta_abs", m_eta_abs);
}

void EventBenchmark_processor::processFrame(const JEvent& parent, std::uint64_t frame) {
  Totals                  d;
  std::map<int, ClassRow> per_class;
  std::vector<TriggerBenchmark_service::FoundKey> found_keys;
  std::vector<TriggerBenchmark_service::FoundKey> injected_keys;

  d.frames = 1;
  

  // The prefilter's surviving list when the GNN ran, else the raw candidates.
  // Scoring the filtered list is the point: it is what actually reaches
  // reconstruction.
  const auto* cands = tryGet<edm4hep::EventHeader>(parent, "EventCandidatesFiltered",
                                                  m_warned_fetch, m_log.get());
  if (cands == nullptr)
    cands = tryGet<edm4hep::EventHeader>(parent, "EventCandidates", m_warned_fetch, m_log.get());
  if (cands == nullptr) {
    if (!m_warned_no_cands) {
      m_warned_no_cands = true;
      m_log->warn("no EventCandidates at Timeslice level -- is the eventbuilder plugin loaded "
                  "with -Peventbuilder=true? Benchmark will report zeros.");
    }
    return;
  }

  const auto* frame_info =
      tryGet<edm4hep::EventHeader>(parent, "EventBuilderFrameInfo", m_warned_fetch, m_log.get());
  const auto* scores =
      tryGet<edm4hep::EventHeader>(parent, "PrefilterScores", m_warned_fetch, m_log.get());

  // dt: the frame's own coincidence window, the same width EventBuilder_factory
  // used to group MCParticles into collisions. Reusing it keeps the injected
  // count here identical to the factory's own n_physics_events.
  double dt = 0.0;
  if (frame_info != nullptr && frame_info->size() > 0) {
    const auto w = (*frame_info)[0].getWeights();
    if (w.size() > fw::DT)
      dt = w[fw::DT];
  }

  // -- injected collisions, per class ---------------------------------------
  // Same dedup rule as EventBuilder_factory's collision_times loop: one entry
  // per (class, time) within the frame's own dt. Counted from the FRAME's
  // MCParticles, so collisions in frames that produced no candidate still
  // reach the denominator. Built BEFORE the candidate loop because a fake is
  // attributed to the nearest of these.
  const auto* mcps = tryGet<edm4hep::MCParticle>(parent, "MCParticles", m_warned_fetch, m_log.get());
  std::map<int, std::vector<double>> times;
  if (mcps != nullptr) {
    for (const auto& p : *mcps) {
      const int gs = p.getGeneratorStatus();
      if (!isStablePhysics(gs))
        continue;
      const int ci = classIndexOfStatus(gs);
      if (ci < 0)
        continue;
      auto&        v = times[ci];
      const double t = p.getTime();
      bool         merged = false;
      for (double& e : v)
        if (std::abs(e - t) < dt) {
          e      = std::min(e, t); // the collision's time is its earliest particle (as the trigger)
          merged = true;
          break;
        }
      if (!merged)
        v.push_back(t);
    }
    std::vector<double> all_t;
    for (const auto& [ci, v] : times) {
      per_class[ci].injected += v.size();
      d.collisions_injected += v.size();
      all_t.insert(all_t.end(), v.begin(), v.end());
      for (double t : v)
        injected_keys.push_back({frame, ci, t, false, false});
    }
    // Spacing against the window, across ALL classes: two collisions of
    // different classes are still two collisions, and it is their separation
    // in TIME that decides whether the trigger can tell them apart.
    std::sort(all_t.begin(), all_t.end());
    for (std::size_t i = 1; i < all_t.size(); ++i) {
      ++d.collision_gaps;
      if (all_t[i] - all_t[i - 1] < dt)
        ++d.collisions_close;
    }
    d.dt_ns = dt;
  }

  /// The class whose injected collision sits closest in time to a candidate's
  /// window centre; -1 when the frame injected nothing at all.
  const auto nearest_class = [&](double t0) {
    int    best_ci = -1;
    double best_dt = 0.0;
    for (const auto& [ci, v] : times)
      for (double t : v)
        if (const double gap = std::abs(t - t0); best_ci < 0 || gap < best_dt) {
          best_ci = ci;
          best_dt = gap;
        }
    return best_ci;
  };

  // -- STAGE 1: per-candidate counters --------------------------------------
  std::set<int> frame_cost_classes; ///< classes to charge the frame's time to
  bool          frame_has_real = false;
  for (const auto& c : *cands) {
    const auto w = c.getWeights();
    if (w.size() <= w::CAL_PASS)
      continue; // pre-dates these weights; nothing to score

    if (w.size() > w::CAL_THRESHOLD_CFG) {
      d.trk_threshold = w[w::TRK_THRESHOLD_CFG];
      d.cal_threshold = w[w::CAL_THRESHOLD_CFG];
    }
    const bool real     = isReal(w[w::FLAG]);
    const bool trk_pass = w[w::TRK_PASS] > 0.5;
    const bool cal_pass = w[w::CAL_PASS] > 0.5;

    ++d.candidates;
    if (real) {
      ++d.real;
      frame_has_real = true;
      if (trk_pass)
        ++d.trk_ok;
      if (cal_pass)
        ++d.cal_ok;
      if (trk_pass || cal_pass)
        ++d.trig_ok;
    } else {
      ++d.fake;
      // A fake is credited with no collision, so it has no class of its own.
      // It DID fire somewhere, though, and which physics it fired next to is
      // the actionable number -- without it the fake column is a single
      // stream-wide total that says nothing about where the rate comes from.
      if (const int ci = nearest_class(w.size() > w::T0 ? w[w::T0] : 0.0); ci >= 0) {
        ++per_class[ci].fake;
        // Also a candidate of this class's row. The class bitmask is 0 on a
        // fake, so the mask loop below never counts one -- which left the
        // per-class cand. column meaning "real candidates" while the TOTAL row
        // meant "all candidates", and cand. - fake did not come out as the
        // real count on any class row.
        ++per_class[ci].candidates;
      } else {
        ++d.fake_unclassed;
      }
      if (trk_pass)
        ++d.trk_fake;
      if (cal_pass)
        ++d.cal_fake;
      if (trk_pass || cal_pass)
        ++d.trig_fake;
    }

    // Classes this candidate is credited with (bitmask), and the collisions
    // it actually recovered (the variable-length trigger_classes tail).
    if (w.size() > w::TRIGGER_CLASSES_MASK) {
      auto mask = static_cast<unsigned long long>(w[w::TRIGGER_CLASSES_MASK]);
      for (int ci = 0; mask != 0ULL && ci < kNumClasses; ++ci, mask >>= 1)
        if ((mask & 1ULL) != 0ULL)
          ++per_class[ci].candidates;
    }
    if (real && w.size() > w::TRIGCLS) {
      const auto n = static_cast<std::size_t>(w[w::TRIGCLS]);
      if (n > 1)
        ++d.multi_coll_cands; // this candidate merged collisions
      std::set<int> seen;
      for (std::size_t k = 0; k < n; ++k) {
        const std::size_t it = w::TRIGCLS + 1 + 2 * k; // (time, stream) pairs
        if (it + 1 >= w.size())
          break;
        const int ci = classIndexOfStream(static_cast<int>(w[it + 1]));
        if (ci < 0)
          continue;
        found_keys.push_back({frame, ci, static_cast<double>(w[it]), trk_pass, cal_pass});
        seen.insert(ci);
      }
      for (int ci : seen) {
        ++per_class[ci].real_cands;
        // Cost of this candidate, charged to every class it carries. A
        // multi-class candidate is counted once per class on purpose: the
        // question is "what does a class cost me", and the work was done for
        // all of them together.
        if (m_event_secs > 0.0) {
          per_class[ci].proc_seconds += m_event_secs;
          ++per_class[ci].proc_cands;
        } else {
          // Nothing was charged per child because nothing RAN per child: with
          // the eventbuilder in the topology every reconstruction factory sits
          // at Timeslice level, so the child call graph is empty and this
          // table came out blank. The frame's own time is the real cost, and
          // the classes present in the frame are what it was spent on.
          frame_cost_classes.insert(ci);
        }
        // Same pass flags the totals use, charged to each class this real
        // candidate is credited with.
        if (trk_pass)
          ++per_class[ci].trk_ok;
        if (cal_pass)
          ++per_class[ci].cal_ok;
        if (trk_pass || cal_pass)
          ++per_class[ci].trig_ok;
      }
    }
  }

  // -- STAGE 2: GNN prefilter, one decision per frame ------------------------
  // "Passed" = the best non-background class outscores background, not a fixed
  // cut on the background probability alone.
  if (scores != nullptr && scores->size() > 0) {
    const auto p = (*scores)[0].getWeights();
    if (p.size() >= 2) {
      d.saw_gnn    = true;
      d.gnn_frames = 1;
      double best_other = p[1];
      for (std::size_t i = 2; i < p.size(); ++i)
        best_other = std::max<double>(best_other, p[i]);
      const bool passed = best_other > p[0];
      if (passed)
        ++d.gnn_passed;
      // A frame with zero real candidates is what the retired bkg class used
      // to be: 100% fake by construction. Accepting one is a false accept.
      if (!frame_has_real) {
        ++d.gnn_fake_frames;
        if (passed)
          ++d.gnn_fake_accepted;
      }
    }
  }

  if (m_frame_secs > 0.0)
    for (int ci : frame_cost_classes) {
      per_class[ci].proc_seconds += m_frame_secs;
      ++per_class[ci].proc_cands;
    }

  m_bench->addFrame(d, per_class, found_keys, injected_keys);
  m_bench->maybeReport();
}


/// Accumulate one event's factory timings. The eventbuilder's own factories
/// run on the PARENT Timeslice, so reading only the child's graph (which is
/// what a PhysicsEvent-level tap sees) returns nothing at all -- the child
/// graph holds just the per-candidate reconstruction.
double EventBenchmark_processor::accumulateCallGraph(const JEvent& ev) {
  auto* cg = ev.GetJCallGraphRecorder();
  if (cg == nullptr || !cg->IsEnabled())
    return 0.0;
  // Each node is an EDGE, caller -> callee, timed over the callee's whole
  // call -- which includes everything the callee itself called. Summing those
  // durations counts every nested factory once for itself and again inside
  // each of its ancestors: EventCandidates drives the entire reconstruction
  // chain, so its inclusive time alone was most of the frame, and the column
  // summed to roughly five times the wall clock.
  //
  // Charge each factory only its SELF time: its own duration minus the direct
  // callees that ran inside it. Summed over the graph that telescopes down to
  // the real work, and the shares become comparable.
  const auto& g = cg->GetCallGraph();
  double      total = 0.0;
  for (std::size_t i = 0; i < g.size(); ++i) {
    const auto&  n    = g[i];
    double       secs = std::chrono::duration<double>(n.end_time - n.start_time).count();
    for (std::size_t j = 0; j < g.size(); ++j) {
      if (j == i)
        continue;
      const auto& m = g[j];
      // A DIRECT callee of this call: same name, and nested inside its window
      // (a factory called twice in one event has two disjoint windows).
      if (m.caller_name == n.callee_name && m.caller_tag == n.callee_tag &&
          m.start_time >= n.start_time && m.end_time <= n.end_time)
        secs -= std::chrono::duration<double>(m.end_time - m.start_time).count();
    }
    if (secs < 0.0)
      secs = 0.0; // clock granularity on a call that did nothing but delegate
    total += secs;
    std::string label = n.callee_name;
    if (!n.callee_tag.empty())
      label = label.empty() ? n.callee_tag : label + ":" + n.callee_tag;
    if (label.empty())
      label = "(unnamed)";
    m_bench->addFactoryTime(label, secs);
  }
  return total;
}

void EventBenchmark_processor::fillResolutions(const JEvent& event, double t_ref, bool is_real) {
  // The row every hit goes to regardless of its own class label.
  const int agg = is_real ? ResolutionHists::kAllReal : ResolutionHists::kFake;
  if (!m_bench->res().enabled())
    return;

  // -- trackers: time and space, class taken from the per-hit truth label ----
  for (std::size_t d = 0; d < ResolutionHists::trackerNames().size(); ++d) {
    const std::string& det = ResolutionHists::trackerNames()[d];
    const auto* hits = tryGet<edm4eic::TrackerHit>(event, det + "RecHits", m_warned_fetch,
                                                   m_log.get());
    if (hits == nullptr || hits->size() == 0)
      continue;
    // raw-hit index -> (class, sim hit). The link weight is
    // generatorStatus + slot*1e6, so the class of the collision that actually
    // produced this hit is available without chasing pointers.
    const auto* links = tryGet<edm4eic::MCRecoTrackerHitLink>(event, det + "RawHitLinks",
                                                              m_warned_fetch, m_log.get());
    // A raw hit can have SEVERAL contributing sim hits -- charge shared across
    // neighbouring strips, or two tracks through one strip. std::map::emplace
    // does not overwrite, so keeping the first link seen picked an ARBITRARY
    // contributor: when it was not the dominant one the position residual was
    // measured against the wrong sim hit, piling up at the characteristic
    // strip separation (a spurious ~1.5 mm spike on MPGDBarrel). The link
    // weight is generatorStatus + slot*1e6 -- a label, not a fraction -- so it
    // cannot rank contributors; use the largest energy deposit, the usual
    // choice for "which particle made this hit".
    std::map<std::uint32_t, Truth> truth;
    if (links != nullptr) {
      for (const auto& l : *links) {
        const auto from = l.getFrom();
        const auto to   = l.getTo();
        if (!from.isAvailable())
          continue;
        const auto  status = static_cast<int>(std::fmod(l.getWeight(), 1.0e6));
        const auto  key    = static_cast<std::uint32_t>(from.getObjectID().index);
        const float edep   = to.isAvailable() ? to.getEDep() : -1.0f;
        auto        it     = truth.find(key);
        if (it == truth.end())
          truth.emplace(key, Truth{classIndexOfStatus(status), to, edep});
        else if (edep > it->second.edep)
          it->second = Truth{classIndexOfStatus(status), to, edep};
      }
    }
    for (const auto& h : *hits) {
      const auto raw = h.getRawHit();
      int  cls = -1;
      bool has_sim = false;
      edm4hep::SimTrackerHit sim;
      if (raw.isAvailable()) {
        auto it = truth.find(static_cast<std::uint32_t>(raw.getObjectID().index));
        if (it != truth.end()) {
          cls     = it->second.cls;
          sim     = it->second.sim;
          has_sim = sim.isAvailable();
        }
      }
      // A hit with no class band is NOT unusable: it has a sim hit, so its
      // residual is as good as any. It only cannot be attributed to a physics
      // class. Send it to the aggregate row and keep the per-class rows to the
      // labelled ones -- dropping it entirely plotted ~1% of TOFBarrel's hits.
      if (has_sim) {
        // per-class row when the label exists, aggregate row always
        auto& R = m_bench->res();
        const auto fT = [&](double v) { if (cls >= 0) R.fillTrackerTime(d, cls, v); R.fillTrackerTime(d, agg, v); };
        const auto fR = [&](double v) { if (cls >= 0) R.fillTrackerSpaceRadial(d, cls, v); R.fillTrackerSpaceRadial(d, agg, v); };
        const auto fX = [&](double v) { if (cls >= 0) R.fillTrackerX(d, cls, v); R.fillTrackerX(d, agg, v); };
        const auto fY = [&](double v) { if (cls >= 0) R.fillTrackerY(d, cls, v); R.fillTrackerY(d, agg, v); };
        const auto fS = [&](double v) { if (cls >= 0) R.fillTrackerSpace(d, cls, v); R.fillTrackerSpace(d, agg, v); };
        const auto   r  = h.getPosition();
        // SENSOR time resolution. Two corrections are needed and both matter:
        //
        //  1. The rec hit is TIME-ALIGNED. TimeAlignment_factory::correct()
        //     subtracts |r|/c -- the straight-line, beta=1 propagation time --
        //     from every hit, so hits of one collision share a common time.
        //     Adding it back with the hit's own position undoes that term
        //     exactly (it is the same position the factory used).
        //  2. Compare against the SIM hit, not the collision time. The sim hit
        //     carries the true absolute arrival time, so what is left is the
        //     digitisation smear -- SiliconTrackerDigi writes
        //     t_sim + N(0, timeResolution) -- plus the factory's per-detector
        //     calibration offset, which is a constant and so shifts the peak
        //     without widening it. fitCore fits a free mean, so the width the
        //     table reports is the sensor resolution regardless of that offset.
        //
        // Measured directly from the digitiser's own debug output: the raw
        // timestamp reproduces sim_hit.getTime() to 1.6 ps median with a
        // 25 ps spread, and the child's SimHits carry those times exactly
        // (0.0000 ns). Referencing the collision time instead measures how
        // well the beta=1 straight-line alignment recovers t0 -- a real
        // quantity, but a one-sided few-ns one dominated by curvature and
        // beta<1, with no core to fit.
        constexpr double kInvC_ns_per_mm = 1.0 / 299.792458;
        const double     r_mm            = std::sqrt(static_cast<double>(r.x) * r.x +
                                                     static_cast<double>(r.y) * r.y +
                                                     static_cast<double>(r.z) * r.z);
        fT(static_cast<double>(h.getTime()) + r_mm * kInvC_ns_per_mm -
           static_cast<double>(sim.getTime()));
        // TOF: the hit against the COLLISION time instead, what the trigger's
        // t0 actually estimates (the r/c-aligned hit time is h.getTime()).
        // The collision is the generator-level ancestor of the particle that
        // made the hit; hits from machine background are left out.
        if (det.rfind("TOF", 0) == 0 && sim.getParticle().isAvailable()) {
          edm4hep::MCParticle p = sim.getParticle();
          const bool primary = (p.getGeneratorStatus() >= 10000 && p.getGeneratorStatus() % 1000 == 1);
          for (int depth = 0; depth < 64 && p.getGeneratorStatus() == 0 && !p.getParents().empty(); ++depth)
            p = p.getParents()[0];
          if (p.getGeneratorStatus() >= 10000) {
            const double dfl = static_cast<double>(h.getTime()) - static_cast<double>(p.getTime());
            auto& R = m_bench->res();
            if (cls >= 0)
              R.fillTofFlight(d, cls, primary, dfl);
            R.fillTofFlight(d, agg, primary, dfl);
          }
        }
        const auto   sp = sim.getPosition();
        // Decompose instead of taking the 3D magnitude. The barrel readout is
        // a CylindricalGridPhiZ pinned to a FIXED radius per segmentation, so
        // every rec hit is projected onto a cylinder while the sim hit sits at
        // its true radius. Folding that fixed radial offset into one |rec-sim|
        // produced a spurious sharp spike (~1.5 mm on both barrel MPGDs) on
        // top of the real in-plane resolution.
        const double r_rec = std::hypot(static_cast<double>(r.x), static_cast<double>(r.y));
        const double r_sim = std::hypot(static_cast<double>(sp.x), static_cast<double>(sp.y));
        fR(r_rec - r_sim);
        fX(static_cast<double>(r.x) - static_cast<double>(sp.x));
        fY(static_cast<double>(r.y) - static_cast<double>(sp.y));

        double dphi = std::atan2(static_cast<double>(r.y), static_cast<double>(r.x)) -
                      std::atan2(static_cast<double>(sp.y), static_cast<double>(sp.x));
        while (dphi > M_PI)
          dphi -= 2 * M_PI;
        while (dphi < -M_PI)
          dphi += 2 * M_PI;
        const double rphi = r_sim * dphi;                                  // arc length
        const double dz   = static_cast<double>(r.z) - static_cast<double>(sp.z);
        fS(std::hypot(rphi, dz));
      }
    }
  }


  // -- TOF charge-sharing chain -------------------------------------------
  // What central tracking consumes: SiliconChargeSharing splits each deposit
  // across neighbouring AC-LGAD pads, LGADHitClustering turns those into the
  // Measurement2D below. Truth therefore lives in *SharedRawHitLinks and
  // *SharedSimHits, NOT the plain *RawHitLinks used above -- tracking.cc's
  // CentralTrackingRawHitLinks collector makes the same distinction.
  {
    const std::vector<std::string> meas = {"TOFBarrelClusterHits", "TOFEndcapClusterHits"};
    const std::vector<std::string> lnk  = {"TOFBarrelSharedRawHitLinks",
                                           "TOFEndcapSharedRawHitLinks"};
    for (std::size_t i = 0; i < meas.size(); ++i) {
      const auto* ms = tryGet<edm4eic::Measurement2D>(event, meas[i], m_warned_fetch, m_log.get());
      if (ms == nullptr || ms->size() == 0)
        continue;
      const auto* links =
          tryGet<edm4eic::MCRecoTrackerHitLink>(event, lnk[i], m_warned_fetch, m_log.get());
      std::map<std::uint32_t, Truth> truth;
      if (links != nullptr) {
        for (const auto& l : *links) {
          const auto from = l.getFrom();
          if (!from.isAvailable())
            continue;
          const auto  status = static_cast<int>(std::fmod(l.getWeight(), 1.0e6));
          const auto  to     = l.getTo();
          const auto  key    = static_cast<std::uint32_t>(from.getObjectID().index);
          const float edep   = to.isAvailable() ? to.getEDep() : -1.0f;
          auto        itr    = truth.find(key);
          if (itr == truth.end())
            truth.emplace(key, Truth{classIndexOfStatus(status), to, edep});
          else if (edep > itr->second.edep)
            itr->second = Truth{classIndexOfStatus(status), to, edep};
        }
      }
      const std::size_t det = 10 + i; // TOFBarrelShared / TOFEndcapShared
      for (const auto& m : *ms) {
        // A Measurement2D is a cluster of pads; score its constituent hits so
        // the residual is per hit, comparable with the other nine trackers.
        for (const auto& h : m.getHits()) {
          if (!h.isAvailable())
            continue;
          const auto raw = h.getRawHit();
          if (!raw.isAvailable())
            continue;
          auto it = truth.find(static_cast<std::uint32_t>(raw.getObjectID().index));
          if (it == truth.end())
            continue;
          const int cls = it->second.cls; // may be -1: aggregate row only
          const auto sim = it->second.sim;
          if (sim.isAvailable()) {
            auto& R = m_bench->res();
            const auto fT = [&](double v) { if (cls >= 0) R.fillTrackerTime(det, cls, v); R.fillTrackerTime(det, agg, v); };
            const auto fR = [&](double v) { if (cls >= 0) R.fillTrackerSpaceRadial(det, cls, v); R.fillTrackerSpaceRadial(det, agg, v); };
            const auto fS = [&](double v) { if (cls >= 0) R.fillTrackerSpace(det, cls, v); R.fillTrackerSpace(det, agg, v); };
            const auto r  = h.getPosition();
            // Sensor resolution, undoing the r/c alignment as at the first
            // fill site above.
            constexpr double kInvC_ns_per_mm = 1.0 / 299.792458;
            const double     r_mm            = std::sqrt(static_cast<double>(r.x) * r.x +
                                                         static_cast<double>(r.y) * r.y +
                                                         static_cast<double>(r.z) * r.z);
            fT(static_cast<double>(h.getTime()) + r_mm * kInvC_ns_per_mm -
               static_cast<double>(sim.getTime()));
            const auto sp = sim.getPosition();
            const double r_rec = std::hypot(static_cast<double>(r.x), static_cast<double>(r.y));
            const double r_sim = std::hypot(static_cast<double>(sp.x), static_cast<double>(sp.y));
            fR(r_rec - r_sim);
            double dphi = std::atan2(static_cast<double>(r.y), static_cast<double>(r.x)) -
                          std::atan2(static_cast<double>(sp.y), static_cast<double>(sp.x));
            while (dphi > M_PI)
              dphi -= 2 * M_PI;
            while (dphi < -M_PI)
              dphi += 2 * M_PI;
            fS(std::hypot(r_sim * dphi,
                          static_cast<double>(r.z) - static_cast<double>(sp.z)));
          }
        }
      }
    }
  }

  // -- calo: time, angle and energy against the matched MC particle ----------
  for (std::size_t sysi = 0; sysi < caloAssociationNames().size(); ++sysi) {
    const auto* ca = tryGet<edm4eic::MCRecoClusterParticleAssociation>(
        event, caloAssociationNames()[sysi], m_warned_fetch, m_log.get());
    if (ca == nullptr)
      continue;
    for (const auto& a : *ca) {
      if (a.getWeight() <= kMajority)
        continue;
      const auto clu = a.getRec();
      const auto mc  = a.getSim();
      if (!clu.isAvailable() || !mc.isAvailable())
        continue;
      // As on the tracker side, an unlabelled truth particle is not unusable:
      // it just cannot be attributed to a physics class. Keeping the `continue`
      // here left the calorimeter aggregate row equal to the sum of the class
      // rows, so it measured something different from the tracker one.
      const int cls = classIndexOfStatus(mc.getGeneratorStatus());
      if (is_real) {
        const double dt = static_cast<double>(clu.getTime()) - t_ref;
        if (cls >= 0)
          m_bench->res().fillCaloTime(sysi, cls, dt);
        m_bench->res().fillCaloTime(sysi, agg, dt);
      }

      const auto mom = mc.getMomentum();
      const double pt = std::hypot(static_cast<double>(mom.x), static_cast<double>(mom.y));
      const double mc_eta = std::asinh(static_cast<double>(mom.z) / std::max(pt, 1e-9));
      const double mc_phi = std::atan2(static_cast<double>(mom.y), static_cast<double>(mom.x));
      const auto   cp     = clu.getPosition();
      const double cpt    = std::hypot(static_cast<double>(cp.x), static_cast<double>(cp.y));
      const double c_eta  = std::asinh(static_cast<double>(cp.z) / std::max(cpt, 1e-9));
      const double c_phi  = std::atan2(static_cast<double>(cp.y), static_cast<double>(cp.x));
      double dphi = std::fmod(c_phi - mc_phi + M_PI, 2 * M_PI);
      if (dphi < 0)
        dphi += 2 * M_PI;
      dphi -= M_PI;
      const double dr_ang = std::hypot(c_eta - mc_eta, dphi);
      if (cls >= 0)
        m_bench->res().fillCaloAngle(sysi, cls, dr_ang);
      m_bench->res().fillCaloAngle(sysi, agg, dr_ang);

      const double e_mc = std::hypot(pt, static_cast<double>(mom.z));
      // BRACES REQUIRED. Without them the aggregate fill ran unconditionally
      // and divided by zero whenever a truth particle had no momentum, poking
      // an inf into the very row the residual pages project.
      if (e_mc > 0.0) {
        const double de = (static_cast<double>(clu.getEnergy()) - e_mc) / e_mc;
        if (cls >= 0)
          m_bench->res().fillCaloEnergy(sysi, cls, de);
        m_bench->res().fillCaloEnergy(sysi, agg, de);
      }
    }
  }
}

namespace {
template <typename T> void warm(const JEvent& e, const std::string& name) {
  try {
    (void)e.GetCollection<T>(name);
  } catch (...) {
    // Absent or failing inputs are reported by ProcessSequential's tryGet.
  }
}
} // namespace

/// Every collection ProcessSequential reads is produced LAZILY, on first
/// request -- so requesting it from the sequential stage ran its factory
/// there, one child at a time. For the per-candidate GNN that serialized the
/// whole run: 426 candidates x 1.55 s took 786 s on 8 threads, for 10 frames.
/// Requesting the expensive ones here instead runs their factories in JANA's
/// parallel stage; ProcessSequential then finds them already computed.
/// Per-hit truth for the slot segmentation target, scored on one accepted
/// candidate. Mirrors sro-gnn's load_hit_slot_labels_from_file: the same 21
/// collections in CandidateGNN_factory's order, each hit's truth from its
/// raw hit's RawHitLinks (weight = (slot+1)*1e6 + generatorStatus):
///   0 reject   machine background, native/secondary, or a physics hit whose
///              collision the candidate is NOT credited with (no slot)
///   1..4       credited collision, by TIME RANK within the candidate
///  -1          reserved-band status (corrupt): not scored
/// Calorimeter cells with several contributions take the majority, ties
/// toward a slot, then the earliest slot. If the prediction and truth hit
/// counts disagree the candidate is skipped (warned once), never scored
/// misaligned.
void EventBenchmark_processor::scoreSegmentation(const JEvent& event, const std::vector<double>& wv) {
  constexpr int K = TriggerBenchmark_service::kSegK;
  const auto* sg =
      tryGet<edm4hep::EventHeader>(event, "CandidateGNNSegmentation", m_warned_fetch, m_log.get());
  if (sg == nullptr || sg->size() == 0)
    return;
  const auto pred = (*sg)[0].getWeights();

  // slot -> time rank
  std::map<int, int> rank;
  if (wv.size() > w::TRIGCLS) {
    const auto n = static_cast<std::size_t>(wv[w::TRIGCLS]);
    std::vector<std::pair<double, int>> ts;
    for (std::size_t k = 0; k < n && w::TRIGCLS + 2 + 2 * k < wv.size(); ++k)
      ts.emplace_back(wv[w::TRIGCLS + 1 + 2 * k], static_cast<int>(k));
    std::stable_sort(ts.begin(), ts.end());
    for (std::size_t r = 0; r < ts.size(); ++r)
      rank[ts[r].second] = static_cast<int>(r);
  }
  auto label = [&](double wt) -> int {
    const long long v    = std::llround(wt);
    const int       gs   = static_cast<int>(v % 1000000);
    const int       slot = static_cast<int>(v / 1000000) - 1;
    if (gs >= 7000 && gs < 10000)
      return -1; // reserved band: corrupt status
    if (gs < 10000 || slot < 0)
      return 0;
    auto it = rank.find(slot);
    return it == rank.end() ? 0 : 1 + std::min(it->second, K - 2);
  };
  auto vote = [](std::vector<int>& labs) -> int {
    int best = -1, best_n = 0;
    std::map<int, int> c;
    for (int l : labs)
      if (l >= 0)
        ++c[l];
    for (const auto& [l, n] : c) // ascending label: ties already favour the lower one
      if (n > best_n || (n == best_n && best == 0 && l > 0)) {
        best = l;
        best_n = n;
      }
    return best;
  };

  // CandidateGNN_factory's collection order (keep in sync), with truth links.
  static const std::pair<const char*, const char*> kTrk[] = {
      {"SiBarrelVertexRecHits", "SiBarrelVertexRawHitLinks"},
      {"SiBarrelTrackerRecHits", "SiBarrelRawHitLinks"},
      {"SiEndcapTrackerRecHits", "SiEndcapTrackerRawHitLinks"},
      {"B0TrackerRecHits", "B0TrackerRawHitLinks"},
      {"MPGDBarrelRecHits", "MPGDBarrelRawHitLinks"},
      {"OuterMPGDBarrelRecHits", "OuterMPGDBarrelRawHitLinks"},
      {"BackwardMPGDEndcapRecHits", "BackwardMPGDEndcapRawHitLinks"},
      {"ForwardMPGDEndcapRecHits", "ForwardMPGDEndcapRawHitLinks"},
      {"TOFBarrelRecHits", "TOFBarrelRawHitLinks"},
      {"TOFEndcapRecHits", "TOFEndcapRawHitLinks"}};
  static const std::pair<const char*, const char*> kCal[] = {
      {"EcalBarrelScFiRecHits", "EcalBarrelScFiRawHitLinks"},
      {"EcalBarrelImagingRecHits", "EcalBarrelImagingRawHitLinks"},
      {"EcalEndcapNRecHits", "EcalEndcapNRawHitLinks"},
      {"EcalEndcapPRecHits", "EcalEndcapPRawHitLinks"},
      {"EcalFarForwardZDCRecHits", "EcalFarForwardZDCRawHitLinks"},
      {"B0ECalRecHits", "B0ECalRawHitLinks"},
      {"HcalBarrelRecHits", "HcalBarrelRawHitLinks"},
      {"HcalEndcapNRecHits", "HcalEndcapNRawHitLinks"},
      {"HcalEndcapPInsertRecHits", "HcalEndcapPInsertRawHitLinks"},
      {"HcalFarForwardZDCRecHits", "HcalFarForwardZDCRawHitLinks"},
      {"LFHCALRecHits", "LFHCALRawHitLinks"}};

  std::vector<int> truth;
  auto key = [](const podio::ObjectID& id) {
    return (static_cast<std::uint64_t>(id.collectionID) << 32) | static_cast<std::uint32_t>(id.index);
  };
  for (const auto& [hn, ln] : kTrk) {
    const auto* hits = tryGet<edm4eic::TrackerHit>(event, hn, m_warned_fetch, m_log.get());
    if (hits == nullptr)
      continue;
    std::unordered_map<std::uint64_t, std::vector<int>> by_raw;
    if (const auto* links = tryGet<edm4eic::MCRecoTrackerHitLink>(event, ln, m_warned_fetch, m_log.get()))
      for (const auto& l : *links)
        if (l.getFrom().isAvailable())
          by_raw[key(l.getFrom().getObjectID())].push_back(label(l.getWeight()));
    for (const auto& h : *hits) {
      auto it = h.getRawHit().isAvailable() ? by_raw.find(key(h.getRawHit().getObjectID())) : by_raw.end();
      truth.push_back(it == by_raw.end() ? -1 : vote(it->second));
    }
  }
  for (const auto& [hn, ln] : kCal) {
    const auto* hits = tryGet<edm4eic::CalorimeterHit>(event, hn, m_warned_fetch, m_log.get());
    if (hits == nullptr)
      continue;
    std::unordered_map<std::uint64_t, std::vector<int>> by_raw;
    if (const auto* links = tryGet<edm4eic::MCRecoCalorimeterHitLink>(event, ln, m_warned_fetch, m_log.get()))
      for (const auto& l : *links)
        if (l.getFrom().isAvailable())
          by_raw[key(l.getFrom().getObjectID())].push_back(label(l.getWeight()));
    for (const auto& h : *hits) {
      auto it = h.getRawHit().isAvailable() ? by_raw.find(key(h.getRawHit().getObjectID())) : by_raw.end();
      truth.push_back(it == by_raw.end() ? -1 : vote(it->second));
    }
  }
  if (truth.size() != pred.size()) {
    if (!m_warned_seg_align) {
      m_warned_seg_align = true;
      m_log->warn("segmentation: {} predictions vs {} truth hits -- candidate skipped "
                  "(collection order out of sync with CandidateGNN_factory?)",
                  pred.size(), truth.size());
    }
    return;
  }

  TriggerBenchmark_service::SegStats st;
  st.cands = 1;
  std::map<int, std::map<int, int>> per_slot; // truth slot -> predicted -> count
  for (std::size_t i = 0; i < truth.size(); ++i) {
    const int t = truth[i], p = static_cast<int>(pred[i]);
    if (t < 0 || p < 0 || p >= K)
      continue;
    ++st.cm[t][p];
    if (t > 0)
      ++per_slot[t][p];
  }
  if (per_slot.size() >= 2) { // a real pile-up split to get right
    ++st.sep_n;
    bool all = true;
    for (const auto& [t, preds] : per_slot) {
      int best = -1, n = -1;
      for (const auto& [p, c] : preds)
        if (c > n) { n = c; best = p; }
      all = all && best == t;
    }
    st.sep_ok += all ? 1 : 0;
    // Clean: every collision owns a non-reject label holding >= half of its hits, and
    // >= half of that label's credited hits are its own. Unlike "majority labels
    // distinct", splitting a candidate into many small labels cannot pass it.
    std::map<int, int> label_hits; // credited hits per predicted label
    for (const auto& [t, preds] : per_slot)
      for (const auto& [p, c] : preds)
        label_hits[p] += c;
    bool clean = true;
    for (const auto& [t, preds] : per_slot) {
      int n = 0;
      for (const auto& [p, c] : preds)
        n += c;
      bool owns = false;
      for (const auto& [p, c] : preds)
        owns = owns || (p > 0 && 2 * c >= n && 2 * c >= label_hits[p]);
      clean = clean && owns;
    }
    st.sep_clean += clean ? 1 : 0;
  }
  m_bench->addSegmentation(st);
}

void EventBenchmark_processor::ProcessParallel(const JEvent& event) {
  warm<edm4hep::EventHeader>(event, "CandidateGNNScores");
  if (!m_bench->stage3())
    return;
  if (m_bench->gate().vetoes(event))
    return; // eventbuilder:candidate_gnn:veto: a rejected candidate is never reconstructed
  warm<edm4eic::Track>(event, "CentralCKFTracks");
  warm<edm4eic::MCRecoTrackParticleAssociation>(event, "CentralCKFTrackAssociations");
  for (const auto& name : caloAssociationNames()) {
    std::string cl = name;
    cl.replace(cl.find("ClusterAssociations"), std::string("ClusterAssociations").size(),
               "Clusters");
    warm<edm4eic::Cluster>(event, cl);
    warm<edm4eic::MCRecoClusterParticleAssociation>(event, name);
  }
}

void EventBenchmark_processor::ProcessSequential(const JEvent& event) {
  m_bench->tickClock();

  // Per-factory timing, straight from JANA's call graph: every node carries
  // the start/end timestamps of one factory call. Summing per callee gives the
  // "what is slow" breakdown without instrumenting any factory by hand.
  // Child graph here; the parent frame's graph is read once per frame in
  // processFrame(), so a frame's factories are not counted once per child.
  m_event_secs = m_bench->profiling() ? accumulateCallGraph(event) : 0.0;

  const bool has_parent = event.HasParent(JEventLevel::Timeslice);
  {
    // Every event, not just the first: a watch-mode run rotates through files
    // and the source changes underneath us.
    const JEvent* se = has_parent ? &event.GetParent(JEventLevel::Timeslice) : &event;
    if (se->GetJEventSource() != nullptr)
      m_bench->addInputFile(se->GetJEventSource()->GetResourceName());
  }
  if (!m_checked_parent) {
    m_checked_parent = true;
    // Name the dataset in the report rather than "(unknown)". A child
    // PhysicsEvent has NO source of its own -- the unfolder made it, and the
    // file belongs to the parent Timeslice -- so ask the parent first.
    const JEvent* src_ev = has_parent ? &event.GetParent(JEventLevel::Timeslice) : &event;
    if (src_ev->GetJEventSource() != nullptr)
      m_bench->addInputFile(src_ev->GetJEventSource()->GetResourceName());
    if (!has_parent) {
      m_bench->markStandalone();
      m_log->info("no Timeslice parent -- standalone mode: scoring written child events only.");
    }
  }

  // Which frame this child belongs to. Inline the parent supplies it; in
  // standalone mode the unfolder's numbering does, as frame*1000 + candidate.
  const std::uint64_t frame_id =
      has_parent ? event.GetParent(JEventLevel::Timeslice).GetEventNumber()
                 : static_cast<std::uint64_t>(event.GetEventNumber()) / 1000;

  // Frame-level work runs ONCE per parent frame, on its first child. Children
  // of one frame arrive together, so tracking the last frame seen is enough.
  if (has_parent) {
    const auto& parent = event.GetParent(JEventLevel::Timeslice);
    const auto  frame  = frame_id;
    // Remember every frame seen, not just the last one. Children of different
    // frames interleave across worker threads -- ordering is enforced within a
    // level, not between a frame and the children of the frame before it -- so
    // `frame != m_last_frame` both re-admitted a frame whose children arrived
    // in two bursts (processing it TWICE and double-counting its STAGE 3 hits)
    // and read every backwards step as a gap.
    //
    // That gap heuristic was where BLIND came from, and it was pure noise:
    // measured on one 40-frame sample, 20 and 26 blind frames on two
    // 4-thread runs of identical input, and 0 on two single-threaded runs.
    // Zero is the truth -- `children` equalled `candidates` in all four, so
    // every child was always processed. BLIND is now the frame tap's count
    // minus the distinct frames seen here, which is order-independent.
    if (m_seen_frames.insert(frame).second) {
      // BRACES REQUIRED. Without them the inner profiling if() consumed the
      // guard's body and processFrame ran unconditionally -- once per CHILD --
      // inflating every frame-level counter by the candidate multiplicity
      // (frames 17460 for a 400-frame job, injected 154188 for ~3532; found
      // stayed correct because its dedup key survived). The indentation made
      // it look guarded; the compiler read it the other way.
      // books each factory; the total is not a row of its own
      m_frame_secs = m_bench->profiling() ? accumulateCallGraph(parent) : 0.0;
      processFrame(parent, frame);
    }
  }
  if (!m_bench->stage3())
    return;

  const auto* mcps = tryGet<edm4hep::MCParticle>(event, "MCParticles", m_warned_fetch, m_log.get());
  if (mcps == nullptr)
    return;

  // The collisions THIS candidate is credited with, from its trigger_classes
  // tail. The child's MCParticles are gated to +-max(mc_time_window, dt), so
  // they also contain particles from neighbouring collisions the candidate was
  // never credited with -- a different physics class entirely, in general.
  // Counting those in the denominator understates the efficiency badly (a
  // factor ~2 when this filter was first added). Restrict to the credited
  // collisions so numerator and denominator describe the same population; the
  // track-matching loop below applies the same restriction, so a track built
  // from an uncredited collision's particle is dropped from BOTH sides.
  const auto* info0 =
      tryGet<edm4hep::EventHeader>(event, "EventBuilderInfo", m_warned_fetch, m_log.get());
  std::vector<std::pair<int, double>> collisions; // (class_index, time)
  bool   tail_present = false; ///< the tail FIELD exists, even if it is empty
  double match_tol = 5.0;                          // ns, fallback
  if (info0 != nullptr && info0->size() > 0) {
    const auto wv = (*info0)[0].getWeights();
    if (wv.size() > w::TRIGCLS) {
      tail_present = true;
      const auto n = static_cast<std::size_t>(wv[w::TRIGCLS]);
      for (std::size_t k = 0; k < n; ++k) {
        const std::size_t it = w::TRIGCLS + 1 + 2 * k;
        if (it + 1 >= wv.size())
          break;
        const int ci = classIndexOfStream(static_cast<int>(wv[it + 1]));
        if (ci >= 0)
          collisions.emplace_back(ci, static_cast<double>(wv[it]));
      }
    }
  }
  // Tolerance: the frame's own coincidence window, the same width the trigger
  // used to decide a particle's collision belongs to this candidate.
  if (const auto* fi =
          tryGet<edm4hep::EventHeader>(event, "EventBuilderFrameInfo", m_warned_fetch, m_log.get());
      fi != nullptr && fi->size() > 0) {
    const auto fw = (*fi)[0].getWeights();
    if (fw.size() > fw::DT && fw[fw::DT] > 0.0)
      match_tol = fw[fw::DT];
  }
  /// Does this particle belong to a collision the candidate is credited with?
  const auto belongs = [&](int ci, double t) {
    if (collisions.empty())
      // An EMPTY tail and a MISSING tail mean opposite things. Missing is a
      // file written before the tail existed: nothing is known, so fall back
      // to the whole child. Empty is a candidate the trigger credited with no
      // collision -- a fake. Falling back there charged every fake's entire
      // gated window to the ACTS denominator, and since fakes outnumber real
      // candidates nearly 3:1 that was 4610 of 8749 expected tracks, dragging
      // the efficiency down by about half for no physics reason.
      return !tail_present;
    for (const auto& [cci, ct] : collisions)
      if (cci == ci && std::abs(ct - t) <= match_tol)
        return true;
    return false;
  };

  Totals                  d;
  std::map<int, ClassRow> per_class;

  // 950 real candidates recovered 614 collisions on the reference sample: a
  // collision is claimed by 1.5 candidates on average, and every claimant used
  // to contribute its own copy of the same generated particles. That inflated
  // the denominator without inflating the numerator (only the candidate that
  // actually reconstructed the track supplied a match), so a collision found
  // by one of two claimants read as 50% efficient instead of 100%.
  if (frame_id != m_truth_frame) {
    m_truth_frame = frame_id;
    m_truth_seen.clear();
    m_truth_matched.clear();
    m_truth_matched_gnn.clear();
  }

  // -- truth populations, indexed by MCParticle index ------------------------
  std::map<std::size_t, int> charged_class; // in-acceptance stable charged -> class
  std::map<std::size_t, int> neutral_class; // in-acceptance stable neutral -> class
  std::vector<std::size_t>   neutral_idx;
  std::vector<double>        neutral_eta, neutral_phi;

  for (std::size_t i = 0; i < mcps->size(); ++i) {
    const auto p  = (*mcps)[i];
    const int  gs = p.getGeneratorStatus();
    if (!isStable(gs))
      continue;
    const auto   mom = p.getMomentum();
    const double pt  = std::hypot(static_cast<double>(mom.x), static_cast<double>(mom.y));
    const double eta = std::asinh(static_cast<double>(mom.z) / std::max(pt, 1e-9));
    const int    ci  = classIndexOfStatus(gs); // -1 for native primaries

    if (std::abs(p.getCharge()) > 0.01) {
      if (pt > m_pt_min && std::abs(eta) < m_eta_abs && belongs(ci, p.getTime()))
        charged_class[i] = ci;
    } else if (!isNeutrino(p.getPDG())) {
      // Energy taken as |p|: exact for photons, a slight underestimate for
      // massive neutrals whose rest mass alone clears these floors anyway.
      const double e     = std::hypot(pt, static_cast<double>(mom.z));
      const double floor = (std::abs(eta) < 1.0) ? kEFloorBarrel : kEFloorForward;
      if (std::abs(eta) < kCaloEtaMax && e > floor && belongs(ci, p.getTime())) {
        neutral_class[i] = ci;
        neutral_idx.push_back(i);
        neutral_eta.push_back(eta);
        neutral_phi.push_back(std::atan2(static_cast<double>(mom.y), static_cast<double>(mom.x)));
      }
    }
  }

  // -- kinematic coverage (PdfReport "Kinematic coverage" / "resolution") ---
  // Filled at the same points as the acts-trk / calo-island counters: truth
  // seen (den), matched by any candidate (num), by a GNN-accepted one (gnn).
  auto&      R_kin   = m_bench->res();
  const auto etaOf   = [](const auto& m) { // MCParticle (double) or Track (float) momentum
    const double pt = std::hypot(double(m.x), double(m.y));
    return std::asinh(double(m.z) / std::max(pt, 1e-9));
  };
  // eta regions of the resolution pages: backward, backward transition,
  // barrel, forward transition, forward
  const auto etaRegion = [](double eta) -> std::string {
    return eta < -2.0 ? "bwd" : eta < -1.0 ? "bwdtr" : eta <= 1.0 ? "barrel" : eta <= 2.0 ? "fwdtr" : "fwd";
  };
  const auto kinTrk = [&](const std::string& what, std::size_t idx, int ci) {
    const auto   m  = (*mcps)[idx].getMomentum();
    const double pt = std::hypot(double(m.x), double(m.y));
    for (int row : {ci, int(ResolutionHists::kAllReal)}) {
      if (row < 0)
        continue;
      R_kin.fillKin("trk_" + what + "_pt", "charged: " + what, "log_{10}(p_{T} / GeV)", 30, -1.0, 2.0,
                    std::log10(std::max(pt, 1e-3)), row);
      R_kin.fillKin("trk_" + what + "_eta", "charged: " + what, "#eta", 32, -4.0, 4.0, etaOf(m), row);
    }
  };
  const auto kinCal = [&](const std::string& what, const std::set<std::size_t>& members, int ci) {
    double e = 0.0, e_lead = -1.0, eta = 0.0;
    for (std::size_t mi : members) {
      const auto   m  = (*mcps)[mi].getMomentum();
      const double em = std::sqrt(double(m.x) * m.x + double(m.y) * m.y + double(m.z) * m.z);
      e += em;
      if (em > e_lead) { e_lead = em; eta = etaOf(m); }
    }
    for (int row : {ci, int(ResolutionHists::kAllReal)}) {
      if (row < 0)
        continue;
      R_kin.fillKin("cal_" + what + "_e", "neutrals: " + what, "log_{10}(E / GeV)", 32, -2.0, 2.0,
                    std::log10(std::max(e, 1e-3)), row);
      R_kin.fillKin("cal_" + what + "_eta", "neutrals: " + what, "#eta", 32, -4.0, 4.0, eta, row);
    }
  };

  for (const auto& [idx, ci] : charged_class) {
    if (!m_truth_seen.insert(truthKey((*mcps)[idx])).second)
      continue; // another candidate of this frame already counted it
    kinTrk("den", idx, ci);
    ++d.trk_expected;
    if (ci >= 0)
      ++per_class[ci].trk_expected;
  }

  // The eventbuilder also counted in-acceptance stable charged MC when it
  // built this candidate -- weights[N_EXPECTED]. It is recorded here as a
  // cross-check only; the DENOMINATOR is the loop above. See below for why
  // the two legitimately differ.
  const auto* info = tryGet<edm4hep::EventHeader>(event, "EventBuilderInfo", m_warned_fetch,
                                                  m_log.get());
  if (info != nullptr && info->size() > 0) {
    const auto w = (*info)[0].getWeights();
    if (w.size() > w::N_EXPECTED && w[w::N_EXPECTED] > 0.0) {
      // Recorded ALONGSIDE the recomputed count, never instead of it, and the
      // two are EXPECTED to differ. Both apply the same acceptance -- they
      // read the same JANA keys, eventbuilder:findable:{pt_min,eta_abs}, so
      // they cannot drift apart on cuts. What differs is how many collisions
      // each covers:
      //
      //   stored weights[N_EXPECTED]  the EARLIEST matched collision only
      //                               (EventBuilder_factory.h: nexps[i] =
      //                               earliest_nexp)
      //   recomputed trk_expected     EVERY collision this candidate is
      //                               credited with, i.e. its whole
      //                               trigger_classes tail
      //
      // So a candidate credited with two overlapping collisions contributes
      // both to the recomputed count and only the earlier one to the stored
      // count, and the recomputed value is the larger whenever pile-up is
      // credited. Measured on an 80-frame unified-mix sample: 3612 recomputed
      // against 2718 stored, a ratio of 1.33 -- pile-up, not a bug.
      //
      // The recomputed value is the one the matched-track numerator is drawn
      // from, so it is the only valid denominator here. Note what this is NOT:
      // it does not sweep in particles from UNCREDITED collisions. The
      // belongs() filter above drops those, from numerator and denominator
      // alike -- verified on a child where an upsilon collision overlapped a
      // credited dempq10to20 one and CKF reconstructed one of the upsilon
      // particles: that track was excluded from both sides, leaving 2/2.
      d.stored_nexp += static_cast<std::uint64_t>(w[w::N_EXPECTED]);
      d.used_stored_nexp = true;
    }
  }

  // Does the candidate GNN accept this candidate? The acts-trk and
  // calo-island counters are filled a second time for accepted candidates
  // only (the bracketed values), to show what the gate does to
  // reconstruction: fakes and their tracks and clusters leave the purity
  // denominator, and truth carried only by a rejected candidate is lost.
  // Accepted = passed the trigger AND the GNN (TIME && (TRACK || CALO) && GNN).
  const bool gnn_accepts = m_bench->gate().accepts(event);
  // With eventbuilder:candidate_gnn:veto on, a rejected candidate is not
  // reconstructed: none of its tracks, clusters or residuals are requested, so
  // their factories never run. Its truth stays in the efficiency denominators.
  const bool vetoed = m_bench->gate().vetoes(event);

  // -- STAGE 3 tracking ------------------------------------------------------
  const auto* trk_assoc = vetoed ? nullptr
                                 : tryGet<edm4eic::MCRecoTrackParticleAssociation>(
                                       event, "CentralCKFTrackAssociations", m_warned_fetch,
                                       m_log.get());
  const auto* trks =
      vetoed ? nullptr : tryGet<edm4eic::Track>(event, "CentralCKFTracks", m_warned_fetch, m_log.get());
  if (trks != nullptr) {
    d.trk_reco += trks->size();
    if (gnn_accepts)
      d.trk_reco_gnn += trks->size();
  }
  if (trk_assoc != nullptr) {
    d.saw_stage3 = true;
    std::set<std::size_t> matched;
    std::set<std::size_t> matched_rec; // distinct RECONSTRUCTED tracks with a
                                       // majority match -> purity numerator
    // Every reconstructed track touching this class's truth at ALL, majority
    // or not: the per-class purity denominator. The shortfall against
    // matched is share-contaminated reconstruction, which unlike a ghost IS
    // attributable to a class.
    std::map<int, std::set<std::size_t>> reco_any, reco_good;
    for (const auto& a : *trk_assoc) {
      if (a.getWeight() <= kMajority)
        continue;
      {
        // Per-class purity, in tracks: every track with a majority owner of
        // this class, and the subset whose owner is credited + in acceptance.
        const auto sim_any = a.getSim();
        const auto rec_any = a.getRec();
        if (sim_any.isAvailable() && rec_any.isAvailable()) {
          const int ci_any = classIndexOfStatus(sim_any.getGeneratorStatus());
          if (ci_any >= 0) {
            const auto ridx = static_cast<std::size_t>(rec_any.getObjectID().index);
            reco_any[ci_any].insert(ridx);
            if (charged_class.count(static_cast<std::size_t>(sim_any.getObjectID().index)) != 0)
              reco_good[ci_any].insert(ridx);
          }
        }
      }
      const auto sim = a.getSim();
      if (!sim.isAvailable())
        continue;
      const auto idx = static_cast<std::size_t>(sim.getObjectID().index);
      matched.insert(idx);
      const auto rec = a.getRec();
      if (rec.isAvailable()) {
        // PURITY numerator: the track's majority owner is truth this candidate
        // is credited with AND in acceptance. Counting merely "has a majority
        // owner" is vacuous -- every track in a gated child has one, so that
        // ratio is 100% by construction and measures nothing. The shortfall
        // here is real contamination: tracks owned by another collision, by a
        // secondary, or by a particle outside acceptance.
        if (charged_class.find(idx) != charged_class.end()) {
          matched_rec.insert(static_cast<std::size_t>(rec.getObjectID().index));
          // momentum resolution of the matched track, by truth eta region
          const auto   ms = sim.getMomentum();
          const auto   mr = rec.getMomentum();
          const double ps = std::sqrt(double(ms.x) * ms.x + double(ms.y) * ms.y + double(ms.z) * ms.z);
          const double pr = std::sqrt(double(mr.x) * mr.x + double(mr.y) * mr.y + double(mr.z) * mr.z);
          if (ps > 0.0) {
            const int ci_r = charged_class.at(idx);
            for (int row : {ci_r, int(ResolutionHists::kAllReal)})
              if (row >= 0)
                R_kin.fillKin("trk_dpp_" + etaRegion(etaOf(ms)), "track #Deltap/p, " + etaRegion(etaOf(ms)),
                              "(p_{rec} - p_{true}) / p_{true}", 200, -0.2, 0.2, (pr - ps) / ps, row);
          }
        }
      }
    }
    d.trk_reco_matched += matched_rec.size();
    for (const auto& [ci_t, set_t] : reco_any)
      per_class[ci_t].trk_reco_any += set_t.size();
    for (const auto& [ci_t, set_t] : reco_good)
      per_class[ci_t].trk_reco_good += set_t.size();
    if (gnn_accepts) {
      d.trk_reco_matched_gnn += matched_rec.size();
      for (const auto& [ci_t, set_t] : reco_any)
        per_class[ci_t].trk_reco_any_gnn += set_t.size();
      for (const auto& [ci_t, set_t] : reco_good)
        per_class[ci_t].trk_reco_good_gnn += set_t.size();
    }
    for (std::size_t idx : matched) {
      auto it = charged_class.find(idx);
      if (it == charged_class.end())
        continue; // shower secondary or out of acceptance: not a denominator entry
      if (!m_truth_matched.insert(truthKey((*mcps)[idx])).second)
        continue; // same particle, already credited from another candidate
      kinTrk("num", idx, it->second);
      ++d.trk_matched;
      if (it->second >= 0)
        ++per_class[it->second].trk_matched;
    }
    if (gnn_accepts)
      for (std::size_t idx : matched) {
        auto it = charged_class.find(idx);
        if (it == charged_class.end())
          continue;
        if (!m_truth_matched_gnn.insert(truthKey((*mcps)[idx])).second)
          continue; // already credited from another ACCEPTED candidate
        kinTrk("gnn", idx, it->second);
        ++d.trk_matched_gnn;
        if (it->second >= 0)
          ++per_class[it->second].trk_matched_gnn;
      }
  }

  // -- STAGE 3 calorimetry ---------------------------------------------------
  // Truth targets are angularly GROUPED: two photons merged into one shower
  // cannot be resolved independently by any clustering algorithm, so counting
  // them separately would cap efficiency below 100% for perfect reco.
  const double dr    = m_bench->caloDr();
  const auto   n_neu = neutral_idx.size();
  std::vector<std::size_t> parent(n_neu);
  for (std::size_t i = 0; i < n_neu; ++i)
    parent[i] = i;
  const std::function<std::size_t(std::size_t)> find = [&](std::size_t x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x         = parent[x];
    }
    return x;
  };
  for (std::size_t a = 0; a < n_neu; ++a)
    for (std::size_t b = a + 1; b < n_neu; ++b) {
      const double deta = neutral_eta[a] - neutral_eta[b];
      double       dphi = std::fmod(neutral_phi[a] - neutral_phi[b] + M_PI, 2 * M_PI);
      if (dphi < 0)
        dphi += 2 * M_PI;
      dphi -= M_PI;
      if (deta * deta + dphi * dphi < dr * dr)
        parent[find(a)] = find(b);
    }
  std::map<std::size_t, std::set<std::size_t>> groups; // root -> member indices
  for (std::size_t i = 0; i < n_neu; ++i)
    groups[find(i)].insert(neutral_idx[i]);

  std::set<std::size_t> matched_neutral;
  for (const auto& name : (vetoed ? std::vector<std::string>{} : caloAssociationNames())) {
    // Cluster collection behind this association, for the purity denominator.
    std::string cl = name;
    cl.replace(cl.find("ClusterAssociations"), std::string("ClusterAssociations").size(),
               "Clusters");
    const auto* cls = tryGet<edm4eic::Cluster>(event, cl, m_warned_fetch, m_log.get());
    if (cls != nullptr) {
      d.cal_reco += cls->size();
      if (gnn_accepts)
        d.cal_reco_gnn += cls->size();
    }
    const auto* ca = tryGet<edm4eic::MCRecoClusterParticleAssociation>(event, name,
                                                                      m_warned_fetch, m_log.get());
    if (ca == nullptr)
      continue;
    d.saw_stage3 = true;
    std::set<std::size_t> matched_rec_cl;
    std::map<int, std::set<std::size_t>> cl_any, cl_good;
    for (const auto& a : *ca) {
      if (a.getWeight() <= kMajority)
        continue;
      {
        const auto sim_any = a.getSim();
        const auto rec_any = a.getRec();
        if (sim_any.isAvailable() && rec_any.isAvailable()) {
          const int ci_any = classIndexOfStatus(sim_any.getGeneratorStatus());
          if (ci_any >= 0) {
            const auto ridx = static_cast<std::size_t>(rec_any.getObjectID().index);
            cl_any[ci_any].insert(ridx);
            if (neutral_class.count(static_cast<std::size_t>(sim_any.getObjectID().index)) != 0)
              cl_good[ci_any].insert(ridx);
          }
        }
      }
      const auto sim = a.getSim();
      if (!sim.isAvailable())
        continue;
      const auto idx_s = static_cast<std::size_t>(sim.getObjectID().index);
      matched_neutral.insert(idx_s);
      const auto rec = a.getRec();
      if (rec.isAvailable() && neutral_class.find(idx_s) != neutral_class.end()) {
        matched_rec_cl.insert(static_cast<std::size_t>(rec.getObjectID().index));
        // energy response of the matched cluster, by truth eta region
        const auto   ms = sim.getMomentum();
        const double es = std::sqrt(double(ms.x) * ms.x + double(ms.y) * ms.y + double(ms.z) * ms.z);
        if (es > 0.0) {
          const int ci_r = neutral_class.at(idx_s);
          for (int row : {ci_r, int(ResolutionHists::kAllReal)})
            if (row >= 0)
              R_kin.fillKin("cal_resp_" + etaRegion(etaOf(ms)), "cluster E / E_{true}, " + etaRegion(etaOf(ms)),
                            "E_{cluster} / E_{true}", 100, 0.0, 2.0, double(rec.getEnergy()) / es, row);
        }
      }
    }
    d.cal_reco_matched += matched_rec_cl.size();
    for (const auto& [ci_t, set_t] : cl_any)
      per_class[ci_t].cal_reco_any += set_t.size();
    for (const auto& [ci_t, set_t] : cl_good)
      per_class[ci_t].cal_reco_good += set_t.size();
    if (gnn_accepts) {
      d.cal_reco_matched_gnn += matched_rec_cl.size();
      for (const auto& [ci_t, set_t] : cl_any)
        per_class[ci_t].cal_reco_any_gnn += set_t.size();
      for (const auto& [ci_t, set_t] : cl_good)
        per_class[ci_t].cal_reco_good_gnn += set_t.size();
    }
  }
  for (const auto& [root, members] : groups) {
    // The group's class is its first member's; merged photons come from the
    // same shower and therefore the same collision.
    int ci = -1;
    for (std::size_t m : members) {
      auto it = neutral_class.find(m);
      if (it != neutral_class.end()) {
        ci = it->second;
        break;
      }
    }
    // Denominator and numerator are deduplicated SEPARATELY. Skipping the
    // whole group on a repeat would throw away a match that only the second
    // claimant of the collision managed to reconstruct.
    const std::uint64_t key = truthKey((*mcps)[*members.begin()]);
    if (m_truth_seen.insert(key).second) {
      kinCal("den", members, ci);
      ++d.cal_expected;
      if (ci >= 0)
        ++per_class[ci].cal_expected;
    }
    bool found = false;
    for (std::size_t m : members)
      if (matched_neutral.count(m) != 0) {
        found = true;
        break;
      }
    if (found && m_truth_matched.insert(key).second) {
      kinCal("num", members, ci);
      ++d.cal_matched;
      if (ci >= 0)
        ++per_class[ci].cal_matched;
    }
    if (found && gnn_accepts && m_truth_matched_gnn.insert(key).second) {
      kinCal("gnn", members, ci);
      ++d.cal_matched_gnn; // already credited from another ACCEPTED candidate otherwise
      if (ci >= 0)
        ++per_class[ci].cal_matched_gnn;
    }
  }

  // Reference every residual to the TRUE collision time (weights[MC_T]), not
  // to t0. t0 is the inverse-variance weighted mean of the very TOF/MPGD hits
  // being measured, so a t0-referenced residual is correlated with its own
  // reference and collapses toward zero whenever one precise hit dominates the
  // weighting. Fakes matched no collision and so have no truth time: they are
  // skipped rather than referenced to a meaningless mc_t of 0.
  if (info != nullptr && info->size() > 0) {
    const auto wv = (*info)[0].getWeights();
    // Fakes reach the residuals too. Their tracker residuals are referenced to
    // the SIM HIT, not to the collision time, so they are perfectly well
    // defined without a truth t0 -- only the calo cluster time needs one, and
    // that fill is gated inside. What a fake's hits look like is the whole
    // question behind the fake row.
    if (wv.size() > w::MC_T && !isReal(wv[w::FLAG]) && !vetoed)
      fillResolutions(event, 0.0, false);
    if (wv.size() > w::MC_T && isReal(wv[w::FLAG])) {
      if (!vetoed) // residuals read cluster associations, i.e. reconstruction
        fillResolutions(event, wv[w::MC_T], true);

      // Candidate-level timing: how well the trigger's own t0 recovers the
      // true collision time, and whether the uncertainty it quotes for that
      // t0 matches the spread actually observed.
      const double dt  = wv[w::T0] - wv[w::MC_T];
      // weights[T0SIGMA] is an N-sigma half-width, not a 1-sigma error (see
      // the service). Convert before using it as a pull denominator.
      const double nsig  = std::max(1.0, m_bench->nsigmaWindow());
      const double sig   = (wv.size() > w::T0SIGMA) ? wv[w::T0SIGMA] / nsig : 0.0;
      // Charged to every class the candidate is credited with, the same
      // attribution the per-class efficiency rows use.
      auto mask = (wv.size() > w::TRIGGER_CLASSES_MASK)
                      ? static_cast<unsigned long long>(wv[w::TRIGGER_CLASSES_MASK])
                      : 0ULL;
      for (int ci = 0; mask != 0ULL && ci < kNumClasses; ++ci, mask >>= 1) {
        if ((mask & 1ULL) == 0ULL)
          continue;
        m_bench->res().fillT0Residual(ci, dt);
        if (sig > 0.0) {
          m_bench->res().fillT0Sigma(ci, sig);
          m_bench->res().fillT0Pull(ci, dt / sig);
        }
      }
    }
  }

  // -- candidate GNN gate (CandidateGNN_factory) ---------------------------
  // The GNN cleans the trigger's output: a candidate is accepted when it
  // passed the trigger (trk_pass || cal_pass) AND P(fake) = probs[0] is below
  // the threshold -- TIME && (TRACK || CALO) && GNN, so this column can only
  // be at or below the trigger column. A trigger-rejected candidate is not
  // scored (eventbuilder:candidate_gnn:after_trigger) and counts as rejected.
  // Scored per child, so a rejected candidate still exists here: the
  // benchmark applies the gate, it does not depend on a veto having done so.
  if (info != nullptr && info->size() > 0) {
    const auto* sc =
        tryGet<edm4hep::EventHeader>(event, "CandidateGNNScores", m_warned_fetch, m_log.get());
    const auto wv = (*info)[0].getWeights();
    std::vector<double> p;
    if (sc != nullptr && sc->size() > 0) {
      const auto pw = (*sc)[0].getWeights();
      p.assign(pw.begin(), pw.end());
    }
    const bool trig   = CandidateGNNGate::triggerPasses(std::vector<double>(wv.begin(), wv.end()));
    const bool scored = p.size() >= 2;
    // A trigger-passing candidate the GNN could not score (no t0) is left out.
    if (sc != nullptr && wv.size() > w::MC_T && (scored || !trig)) {
      {
        if (scored)
          d.saw_cgnn = true;
        const bool real  = isReal(wv[w::FLAG]);
        const bool acc   = trig && scored && p[0] < m_bench->gnnThreshold();
        // probs[1..26] are the physics classes in class_index order.
        const int  pred  = scored ? static_cast<int>(std::max_element(p.begin() + 1, p.end()) - (p.begin() + 1))
                                  : -1;
        const auto mask  = wv.size() > w::TRIGGER_CLASSES_MASK
                               ? static_cast<unsigned long long>(wv[w::TRIGGER_CLASSES_MASK])
                               : 0ULL;
        std::vector<std::pair<int, double>> colls;
        int primary = -1;
        if (wv.size() > w::TRIGCLS) {
          const auto nc = static_cast<std::size_t>(wv[w::TRIGCLS]);
          for (std::size_t k = 0; k < nc && w::TRIGCLS + 2 + 2 * k < wv.size(); ++k) {
            const double t  = wv[w::TRIGCLS + 1 + 2 * k];
            const int    ci = classIndexOfStream(static_cast<int>(wv[w::TRIGCLS + 2 + 2 * k]));
            if (ci < 0)
              continue;
            colls.emplace_back(ci, t);
            if (std::abs(t - wv[w::MC_T]) < 1e-6)
              primary = ci; // the candidate's own, earliest collision
          }
        }
        if (real) {
          ++d.cgnn_real;
          if (acc) {
            ++d.cgnn_real_acc;
            if (primary >= 0) {
              ++d.cgnn_cls_n;
              d.cgnn_cls_ok += (pred == primary) ? 1 : 0;
            }
          }
        } else {
          ++d.cgnn_fake;
          if (acc)
            ++d.cgnn_fake_acc;
        }
        if (acc && pred >= 0 && pred < kNumClasses) {
          ++per_class[pred].cgnn_pred;
          if (((mask >> pred) & 1ULL) != 0ULL)
            ++per_class[pred].cgnn_pred_ok;
        }
        if (acc && !colls.empty())
          m_bench->addCandidateGNNFound(frame_id, colls);
        if (acc)
          scoreSegmentation(event, std::vector<double>(wv.begin(), wv.end()));
      }
    }
  }

  // -- declared classifiers (ReportItems_service.h) --------------------------
  // Truth vs prediction for every scored candidate of every classifier a
  // factory declared. The benchmark supplies only the truth label: "fake" for
  // a candidate credited with no collision, else the class of its own
  // (earliest) collision. The scores are read as declared -- a collection, an
  // offset and label names -- whoever produced them.
  if (info != nullptr && info->size() > 0) {
    auto& items = m_bench->items();
    if (items.generation() != m_items_gen) {
      m_items_gen   = items.generation();
      m_classifiers = items.classifiers();
    }
    if (!m_classifiers.empty()) {
      const auto  wv = (*info)[0].getWeights();
      std::string truth;
      if (wv.size() > w::MC_T && !isReal(wv[w::FLAG])) {
        truth = "fake";
      } else if (wv.size() > w::TRIGCLS) {
        const auto nc = static_cast<std::size_t>(wv[w::TRIGCLS]);
        for (std::size_t k = 0; k < nc && w::TRIGCLS + 2 + 2 * k < wv.size(); ++k)
          if (std::abs(wv[w::TRIGCLS + 1 + 2 * k] - wv[w::MC_T]) < 1e-6) {
            const int ci = classIndexOfStream(static_cast<int>(wv[w::TRIGCLS + 2 + 2 * k]));
            if (ci >= 0)
              truth = std::string(className(ci));
          }
      }
      for (const auto& cl : m_classifiers) {
        if (truth.empty() || cl.labels.empty())
          break;
        const auto* sc = tryGet<edm4hep::EventHeader>(event, cl.collection, m_warned_fetch, m_log.get());
        if (sc == nullptr || sc->size() == 0)
          continue;
        const auto pw = (*sc)[0].getWeights();
        if (pw.size() < cl.offset + cl.labels.size())
          continue; // not scored
        const auto b    = pw.begin() + static_cast<long>(cl.offset);
        const auto best = std::max_element(b, b + static_cast<long>(cl.labels.size())) - b;
        m_bench->addMigration(cl.collection, truth, cl.labels[static_cast<std::size_t>(best)]);
      }
    }
  }

  d.children = 1;
  m_bench->addEvent(d, per_class);
}

void EventBenchmark_processor::Finish() {
  // Report the distinct frames this tap reached. The service subtracts it
  // from the frame tap's own count to get the genuinely blind frames -- the
  // ones that produced no child at all.
  m_bench->addChildFrames(m_seen_frames.size());
  m_bench->tapFinished();
}

} // namespace eicrecon::eb
