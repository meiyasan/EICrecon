// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2024 - 2026, Marco Meyer-Conde (ARL, Tokyo City University)
//                     Oliver Partridge (Tokyo City University)
//                     Takuya Kumaoka (QNSI, The University of Tokyo)
// Subject to the terms in the LICENSE file found in the top-level directory.

#include <Evaluator/DD4hepUnits.h>
#include <algorithm>
#include <map>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <JANA/JApplication.h>
#include <JANA/JEventProcessor.h>
#include <JANA/JEventUnfolder.h>
#include <JANA/JException.h>
#include <JANA/JLogger.h>

#include <edm4hep/EventHeaderCollection.h>
#include <edm4hep/MCParticleCollection.h>
#include <edm4hep/CaloHitContribution.h>
#include <edm4hep/SimCalorimeterHit.h>
#include <edm4hep/SimTrackerHitCollection.h>
#include <edm4eic/TrackerHitCollection.h>
#include <edm4eic/RawTrackerHitCollection.h>
#include <edm4eic/CalorimeterHitCollection.h>
#include <edm4eic/MCRecoCalorimeterHitLinkCollection.h>
#include <edm4eic/ClusterCollection.h>
#include <edm4eic/Measurement2DCollection.h>
#include <edm4eic/MCRecoClusterParticleAssociationCollection.h>

#include "EventBenchmark_processor.h"
#include "TriggerBenchmark_service.h"
#include "extensions/jana/EventBuilderEnabled.h"
#include "extensions/jana/JOmniFactoryGeneratorT.h"
#include "factories/eventbuilder/TimeAlignment_factory.h"
#include "factories/eventbuilder/TimeCoincidence_factory.h"
#include "factories/eventbuilder/EventBuilder_factory.h"
#include "factories/eventbuilder/EventPrefilter_factory.h"
#include "factories/eventbuilder/CandidateGNN_factory.h"
#include "factories/eventbuilder/CandidateGNNSegmentationTruth_factory.h"
#include "factories/eventbuilder/CaloHitTimeError.h"
#include "services/eventbuilder/ReportItems_service.h"
#include "services/eventbuilder/TimesliceBuffer_service.h"
#include "services/onnx/ONNXRuntime_service.h"


// ---------------------------------------------------------------------------
// EventUnfolder: creates one PhysicsEvent per event candidate.
//
// EventBuilder_factory finds candidates and writes them to "EventCandidates"
// (an edm4hep::EventHeaderCollection with t0 and t0sigma). This class reads
// that list and creates one child PhysicsEvent for each candidate. It does
// no event-finding or coincidence logic itself: only a JEventUnfolder can
// create child events in JANA, so this class does only that step.
// ---------------------------------------------------------------------------
// Barrel ECal clusters the event builder uses (eventbuilder:barrel_clusters,
// read in InitPlugin before the EventUnfolder and CalTimeAlignment are built):
// the collection prefix of their *ClusterFrame / *ClusterAssociationFrame.
static std::string g_barrel_cluster_prefix = "EcalBarrelScFi";

struct EventUnfolder : public JEventUnfolder {
  // 1/c in ns per mm, the same constant as TimeAlignment_factory::kInvC_ns_per_mm
  static constexpr double kInvC_ns_per_mm = 1.0 / 299.792458;

  // Acceptance window for tracker and TOF hits: N sigma around t0, where
  // sigma is the hit's own edm4eic::TrackerHit::getTimeError(). Each
  // detector's own digitization sets this value, so the window always
  // matches that hit's true timing resolution.
  //
  // The window is symmetric. Measured residuals (`make rescheck`, see
  // the external resolution-check tooling) show no early/late bias for tracker
  // hits. Calo hits do show a real late-side bias; see
  // cal_late_nsigma_window_asym below for that separate, asymmetric window.
  Parameter<float> trk_nsigma_window{this, "eventbuilder:unfolder:trk_nsigma_window", 3.0,
                                 "N-sigma half-width for per-detector hit acceptance"};


  // Calo HITS use their own window (cal_nsigma_window and
  // cal_late_nsigma_window_asym), not the tracker/TOF window above. Reason:
  // calo timing (shower development plus light-collection spread) is a
  // different physical process from tracker crossing time, and it has a
  // real late-side bias that the tracker case does not.
  //
  // Calo CLUSTERS do not use these two parameters. CalTimeCoincidence gates
  // clusters upstream (its own nsigma/late_nsigma_window_asym, plus a
  // minimum cluster energy) before EventUnfolder sees them; see
  // m_clu_in_names below. These two parameters apply only to the raw
  // CalorimeterHit gate further down, which has no coincidence factory of
  // its own.
  //
  // cal_late_nsigma_window_asym's default is not yet tuned; retune with an
  // efficiency/purity scan.
  Parameter<float> cal_late_nsigma_window_asym{this, "eventbuilder:unfolder:cal_late_nsigma_window_asym", 0.5,
      "extra LATE acceptance, in units of that hit's own sigma "
      "(getTimeError()), added to the + side of the calo HIT gate only "
      "(shower-development/light-collection delay; separate from "
      "CalTimeCoincidence's cluster-level version -- the tracker gate has no "
      "late-side widening at all, see the trk_nsigma_window comment above). "
      "UNMEASURED PLACEHOLDER — retune via an efficiency/purity scan."};
  Parameter<float> cal_nsigma_window{this, "eventbuilder:unfolder:cal_nsigma_window", 5.0,
      "N-sigma half-width for the calo HIT gate (separate from trk_nsigma_window "
      "above, and from CalTimeCoincidence's cluster-level nsigma)"};
  // The calo hit gate compares the hit's time, propagated back to the IP by
  // r/c like the trigger hits in TimeAlignment, with the candidate t0 (which
  // is IP-aligned). Without the propagation the energetic crystals sit 3-8 ns
  // late and fail their own 5 sigma (0.02-0.2 ns) window: on 5 gold-coating
  // frames the children kept 0 of 793 ScFi hits per frame and the 5-50 MeV
  // fringe of the backward ECal (2026-10-18). The residual t - r/c - t_true of
  // the scattered electron's hits is within +-0.3 ns (EndcapN, E > 0.5 GeV)
  // and +-0.1 ns (ScFi); cal_sigma_floor keeps the window from closing below
  // that for the most precise hits.
  Parameter<float> cal_sigma_floor{this, "eventbuilder:unfolder:cal_sigma_floor", 0.25,
      "Floor (ns) on the per-hit sigma used by the calo HIT gate; the window is "
      "cal_nsigma_window x max(sigma_hit, floor)"};
  // Cap (ns) on the per-hit sigma of the calo HIT gate: sigma_t = a/sqrt(E)
  // reaches tens of ns for MeV hits, which admitted out-of-time hits of the
  // whole frame into a child. Same cap as the trigger's E_calo
  // (eventbuilder:trigger:cal_hit_sigma_cap).
  Parameter<float> cal_sigma_cap{this, "eventbuilder:unfolder:cal_sigma_cap", 2.0,
      "Cap (ns) on the per-hit sigma used by the calo HIT gate"};
  Parameter<std::string> split{this, "eventbuilder:split", "off",
      "off = one PhysicsEvent per trigger candidate; gnn = one PhysicsEvent per collision of "
      "the candidate GNN's per-hit segmentation (eventbuilder:candidate_gnn:onnx_model); time = "
      "one per group of the hits' measured times (fragments collisions; see Unfold)"};
  Parameter<float> split_min_hits{this, "eventbuilder:split:min_hits", 5,
      "split=time: hits a time group needs to count as a collision"};
  Parameter<std::string> cal_time_error{this, "eventbuilder:cal_time_error",
      eicrecon::eb::kCaloHitTimeErrorDefault, eicrecon::eb::kCaloHitTimeErrorHelp};
  eicrecon::eb::CaloHitTimeError m_cal_terr;
  Parameter<std::string> cal_time_offset{this, "eventbuilder:cal_time_offset",
      eicrecon::eb::kCaloHitTimeOffsetDefault, eicrecon::eb::kCaloHitTimeOffsetHelp};
  eicrecon::eb::CaloHitTimeError m_cal_toff;
  Parameter<bool> cal_propagate{this, "eventbuilder:unfolder:cal_propagate", true,
      "Subtract the straight-line flight time r/c from each calo hit's time "
      "before gating it against the IP-aligned t0 (0: raw detector time)"};

  // Simulation-only diagnostic, off by default: isolates the event builder's
  // hit selection from the reconstruction that follows. On, every child keeps
  // the hits (trackers, TOF measurements, calo hits, calo clusters) whose truth
  // provenance -- effectiveProvenance(), so secondaries count with their
  // collision -- is the candidate's own collision, instead of the hits inside
  // its time gates. The candidate's collision is the entry of its
  // trigger_classes list (eventbuilder:trigger:store_coincident_list) nearest
  // to t0; a hit belongs to it when it has the same stream and its provenance
  // time is within the frame's dt of the collision time (the trigger's own
  // collision dedup rule). A candidate with no collision gets no hits, and
  // adjacent-frame Si/B0 hits are never kept (frames are simulated
  // independently). TOF measurements need the Shared-chain links. Only
  // hits that reach the unfolder can be kept: open the coincidence windows
  // (eventbuilder:{coincidence,trkcoincidence,calcoincidence}:nsigma) for a
  // complete selection. Tracker hits and TOF measurements are members when any
  // of their truth links is; calo hits and clusters by their dominant
  // contribution, as their labels are.
  bool m_warned_oracle = false;
  // One switch for every event-builder time gate (also read by the
  // TimeCoincidence factories): compare each hit, measurement or cluster with
  // t0 using sqrt(sigma^2 + Delta t0^2), Delta t0 = the candidate's t0sigma /
  // eventbuilder:trigger:nsigma_window. Without it an imprecise t0 (MPGD-only:
  // DVCS-like events, Delta t0 ~ 7 ns) is tested against the element's own
  // sigma alone, and e.g. the DVCS photon's cluster was cut away (photon found
  // 43 % instead of 99 % with truth membership, 5 held-out files).
  // off | clusters | all. "clusters": the cluster gates (here, CalTimeCoincidence)
  // and the trigger's own calo gates; "all": also every hit gate. "all" grows
  // the hit lists of imprecise candidates (calo hit windows of ~100 ns at
  // Delta t0 ~ 20 ns: GNN input mean 148 -> 253 hits, ncdisq1000 above 2048
  // hits 2 -> 11 %), while the photon gain comes from the clusters.
  Parameter<std::string> t0_error_in_gates{this, "eventbuilder:t0_error_in_gates", "off",
      "add the candidate's Delta t0 in quadrature to the time gates: off, clusters, all"};
  Parameter<float> t0_error_early_cap{this, "eventbuilder:t0_error_early_cap", 0.0f,
      "tracker hit gates, early side only: add min(Delta t0, cap) in quadrature (ns); 0 = off; "
      "ignored when t0_error_in_gates is all"};
  float m_trig_nsw = -1.0f; // eventbuilder:trigger:nsigma_window, read once

  Parameter<bool> oracle_membership{this, "eventbuilder:unfolder:oracle_membership", false,
      "SIMULATION ONLY: keep each child's hits by truth membership in the candidate's collision "
      "instead of the time gates (event-builder isolation study)"};

  // MCParticles carried into each child. Cloning the full frame MCParticle
  // list into every candidate multiplies file size by the candidate count.
  // Default: keep only particles produced within mc_time_window of the
  // candidate's t0. This keeps the matched collision's products and any
  // real coincident background, and drops almost everything for a fake
  // candidate. Hit-to-MC truth links are unaffected: they point to the
  // original Timeslice-level collection, not to these clones. Set to -1 to
  // keep every particle, as before this parameter existed.
  Parameter<float> mc_time_window{this, "eventbuilder:truth:mc_time_window", 50.0,
      "half-width (ns) around t0 for MCParticles carried into the child; -1 = all"};

  // Scoped, temporary mitigation for a real EVGEN-cache bug (signal.sh's
  // per-class evgen directory is not beam-scoped, so a class with no evgen
  // for the requested beam silently falls back to whatever other beam's
  // files happen to be cached -- confirmed on live 10x100 production:
  // ddvcs/jpsiphoto/omega/upi0 only ever had 18x275 evgen, so their
  // contribution to "10x100" frames is actually 18x275-kinematics events
  // run through the 10x100 detector/beampipe geometry). Not a code fix for
  // that root cause (deferred) -- this only stops the exposed TRUTH LABEL
  // for these classes' hits/links from claiming a specific, wrong class.
  // Comma-separated "lo:hi" generatorStatus bands (inclusive); a leading
  // particle whose effective status falls in one is truthWeight()'d as
  // status 0 (unknown) instead of its real class band. Hits/particles
  // still simulate and reconstruct normally -- only the label is scrubbed.
  Parameter<std::string> exclude_status_ranges{
      this, "eventbuilder:truth:exclude_status_ranges", "",
      "comma-separated lo:hi generatorStatus bands scrubbed to status 0 in "
      "truth labels (mitigates cross-beam EVGEN contamination for specific "
      "classes; empty = no exclusion)"};

  // Cross-frame Si/B0 recovery. EventUnfolder fetches slow-detector hits
  // from adjacent frames through TimesliceBuffer_service and gates them per
  // candidate, the same way as current-frame hits. forward_frames adds no
  // output delay: it only waits for frames that are already in flight (see
  // the nthreads/max_inflight requirement below).
  // How SVT hits (MAPS: SiBarrelVertex, SiBarrelTracker, SiEndcapTracker) enter a
  // child. "time" (default): the per-hit time gate, like every slow detector.
  // "road": the time gate AND a geometric road -- the hit must point, from the
  // beamline, within svt_road_dtheta / svt_road_dphi of one of the child's own
  // gated TOF/MPGD hits. A real MAPS sensor only gives the readout frame
  // (~2 us; SiliconTrackerDigi integrationTime), so the time gate alone admits
  // the whole frame (~13,000 hits per child); the road keeps the SVT hits a
  // track from this candidate could have left. dphi allows for curvature in
  // the solenoid (about 0.5 rad between the SVT and the TOF at pT ~ 0.3 GeV).
  // B0 (AC-LGAD) keeps its time gate in both modes. One held-out file, ACTS
  // eff/pur in the children: today's 10 ns SVT timing, time 82.1/41.2, road
  // (0.4, 0.8) 76.9/79.7; realistic 2 us frames, time 81.5/1.5 at 16,800 SVT hits
  // per child and 2,992 s, road 76.9/8.0 at 3,330 hits and 591 s. A road from the
  // beamline helps but cannot reach both efficiency and purity with real MAPS
  // timing: that needs tracking seeded outside-in from the candidate's fast hits.
  Parameter<std::string> svt_gate{this, "eventbuilder:unfolder:svt_gate", "time",
      "SVT hits into children: time (per-hit time gate) or road (time gate and a road to the "
      "child's own TOF/MPGD hits)"};
  Parameter<float> svt_road_dtheta{this, "eventbuilder:unfolder:svt_road_dtheta", 0.40f,
      "svt_gate=road: polar-angle tolerance (rad) between an SVT hit and a fast hit"};
  Parameter<float> svt_road_dphi{this, "eventbuilder:unfolder:svt_road_dphi", 0.80f,
      "svt_gate=road: azimuth tolerance (rad), allowing for track curvature"};
  Parameter<int32_t> backward_frames{this, "eventbuilder:unfolder:backward_frames", 1,
      "Past frames whose Si/B0 hits are included when gating each candidate. 0 = off."};
  // Default is 1. Measured hit-time residuals around t0 have a late tail,
  // so hits spill more often into the NEXT frame than into the previous
  // one; forward recovery matters at least as much as backward recovery.
  // It needs a concurrent pipeline (nthreads >= 2). When that is not
  // available, checkConfig() falls back to 0 and prints a warning.
  Parameter<int32_t> forward_frames{this, "eventbuilder:unfolder:forward_frames", 1,
      "Future frames whose Si/B0 hits are included when gating each candidate. 0 = off. "
      "Requires nthreads >= 2 and jana:max_inflight_timeslices > forward_frames; "
      "degrades to 0 with a warning when unsupported."};
  Parameter<float> frame_shift_ns{this, "eventbuilder:unfolder:frame_shift_ns", 0.0f,
      "Frame length (ns): adjacent-frame Si/B0 hits are moved by -/+ this per frame before the gate "
      "and keep the moved time. 0 = off (frame-local times, as before)."};

  // Diagnostic for raw-hit truth gating: prints each detector's input,
  // kept, and output sizes per candidate for the tracker and raw/link/asso
  // chains. Use this to tell "the gate kept nothing" apart from "the gate
  // worked correctly": both look the same in the output file otherwise,
  // since an empty gated output causes no error.
  Parameter<bool> debug_gating{this, "eventbuilder:unfolder:debug_gating", false,
      "Print per-candidate input/kept/output sizes for the raw-hit truth gating."};

  std::shared_ptr<TimesliceBuffer_service> m_ts_buffer;
  bool m_warned_candidate_overflow = false;
  bool m_checked_config = false;
  std::vector<std::pair<int, int>> m_excluded_ranges; // parsed exclude_status_ranges, see checkConfig()
  bool isExcludedStatus(int status) const {
    for (const auto& [lo, hi] : m_excluded_ranges)
      if (status >= lo && status <= hi)
        return true;
    return false;
  }

  // Adjacent-frame slow-detector hits, fetched once per parent frame
  // (Unfold() runs sequentially, one parent at a time).
  uint64_t m_adjacent_parent = std::numeric_limits<uint64_t>::max();
  std::vector<TimesliceBuffer_service::FrameHits> m_adjacent;

  // -- tracker RecHits (11 detectors) ------------------------------------------
  // Fast detectors (TOF, MPGD): read from TrkTimeCoincidence output
  // (*TrkCoincRecHits, current frame). TrkTimeCoincidence runs once per frame
  // and keeps a hit that falls in ANY candidate's window, so its output is
  // the union over the frame's candidates (~40 per 2 us frame: essentially
  // every hit). Unfold() therefore gates each hit to the child's own t0 here,
  // the same N-sigma test as Si/B0.
  // Slow detectors (Si, B0): also read from TrkTimeCoincidence output
  // (*TimeCoincRecHits, current frame, tag "coincidence"). Unfold() adds
  // adjacent-frame hits from TimesliceBuffer_service (backward_frames and
  // forward_frames) and gates those inline with the same N-sigma test, since
  // no coincidence factory runs on adjacent frames. Measurement2D hits below
  // use the same plain N-sigma gate, for the same reason.
  std::vector<std::string> m_trk_in_names = {
      "TOFBarrelTrkCoincRecHits",          "TOFEndcapTrkCoincRecHits",
      "MPGDBarrelTrkCoincRecHits",         "OuterMPGDBarrelTrkCoincRecHits",
      "BackwardMPGDEndcapTrkCoincRecHits", "ForwardMPGDEndcapTrkCoincRecHits",
      "SiBarrelVertexTimeCoincRecHits",     "SiBarrelTrackerTimeCoincRecHits",
      "SiEndcapTrackerTimeCoincRecHits",    "B0TrackerTimeCoincRecHits",
      "ForwardRomanPotTimeCoincRecHits"};
  std::vector<std::string> m_trk_out_names = {
      "TOFBarrelRecHits",       "TOFEndcapRecHits",          "MPGDBarrelRecHits",
      "OuterMPGDBarrelRecHits", "BackwardMPGDEndcapRecHits", "ForwardMPGDEndcapRecHits",
      "SiBarrelVertexRecHits",  "SiBarrelTrackerRecHits",    "SiEndcapTrackerRecHits",
      "B0TrackerRecHits",       "ForwardRomanPotRecHits"};

  // -- raw hits / links / hit associations (11 detectors each) -----------------
  // Current frame only, for every detector. Cross-frame recovery for RecHits
  // happens upstream, in TrkTimeAlignment_factory. Raw hits carry no timing
  // correction, so cross-frame buffering does not apply to them.
  //
  // TOF uses the plain "RawHitFrame" chain here, not the "Shared"
  // (charge-sharing) chain that BTOF.cc/ECTOF.cc also define. The gate below
  // matches each raw hit to a kept RecHit through the getRawHit() relation,
  // and the kept TOF RecHits (TOFBarrel/EndcapTimeAlign) come from the plain
  // chain. Both sides must be the same chain, or no match succeeds and the
  // TOF truth output is silently empty.
  std::vector<std::string> m_raw_in_names = {
      "TOFBarrelRawHitFrame",          "TOFEndcapRawHitFrame",
      "MPGDBarrelRawHitFrame",         "OuterMPGDBarrelRawHitFrame",
      "BackwardMPGDEndcapRawHitFrame", "ForwardMPGDEndcapRawHitFrame",
      "SiBarrelVertexRawHitFrame",     "SiBarrelRawHitFrame",
      "SiEndcapTrackerRawHitFrame",    "B0TrackerRawHitFrame",
      "ForwardRomanPotRawHitFrame"};
  std::vector<std::string> m_raw_out_names = {
      "TOFBarrelRawHits",       "TOFEndcapRawHits",          "MPGDBarrelRawHits",
      "OuterMPGDBarrelRawHits", "BackwardMPGDEndcapRawHits", "ForwardMPGDEndcapRawHits",
      "SiBarrelVertexRawHits",  "SiBarrelRawHits",           "SiEndcapTrackerRawHits",
      "B0TrackerRawHits",       "ForwardRomanPotRawHits"};

  std::vector<std::string> m_link_in_names = {
      "TOFBarrelRawHitLinkFrame",          "TOFEndcapRawHitLinkFrame",
      "MPGDBarrelRawHitLinkFrame",         "OuterMPGDBarrelRawHitLinkFrame",
      "BackwardMPGDEndcapRawHitLinkFrame", "ForwardMPGDEndcapRawHitLinkFrame",
      "SiBarrelVertexRawHitLinkFrame",     "SiBarrelRawHitLinkFrame",
      "SiEndcapTrackerRawHitLinkFrame",    "B0TrackerRawHitLinkFrame",
      "ForwardRomanPotRawHitLinkFrame"};
  std::vector<std::string> m_link_out_names = {
      "TOFBarrelRawHitLinks",       "TOFEndcapRawHitLinks",          "MPGDBarrelRawHitLinks",
      "OuterMPGDBarrelRawHitLinks", "BackwardMPGDEndcapRawHitLinks", "ForwardMPGDEndcapRawHitLinks",
      "SiBarrelVertexRawHitLinks",  "SiBarrelRawHitLinks",           "SiEndcapTrackerRawHitLinks",
      "B0TrackerRawHitLinks",       "ForwardRomanPotRawHitLinks"};

  // RawHitAssociations are retired for both families: RawHitLink is the
  // single raw-hit truth carrier, and eicrecon's own ACTS truth-matching
  // chain (ActsToTracks -> CentralCKFTrackAssociations) consumes the links
  // directly. A link whose particle is not part of this child event gets
  // its `to` relation cleared (see the link loop), so truth matching can
  // never resolve to a particle outside the child's MCParticles.

  // -- TOF Shared-chain truth links (charge-sharing digitization) --------------
  // TOF has two digitization chains: the plain one (one raw hit per Geant4
  // deposit -- the *RawHitLinks above, the GNN's per-hit truth) and the
  // Shared one (SiliconChargeSharing splits each deposit across neighbouring
  // AC-LGAD pads; LGADHitClustering then builds the Measurement2D central
  // tracking consumes). The child's TOF measurements reference the SHARED
  // chain's raw hits, so these links are what give TOF hits ACTS truth
  // matching (CentralTrackingRawHitLinks lists them). Gated by the raw hits
  // behind this candidate's own gated Measurement2D, labelled and re-pointed
  // exactly like the tracker links. The frame inputs are optional: a
  // geometry without the charge-sharing chain simply leaves these empty and
  // the plain chain remains the only TOF truth (Shared is the default
  // whenever the frame provides it). Aligned 1:1 with m_meas_*_names
  // (index 0 = barrel, 1 = endcap).
  std::vector<std::string> m_tof_shared_link_in_names = {
      "TOFBarrelSharedRawHitLinkFrame", "TOFEndcapSharedRawHitLinkFrame"};
  std::vector<std::string> m_tof_shared_link_out_names = {
      "TOFBarrelSharedRawHitLinks", "TOFEndcapSharedRawHitLinks"};
  // Child-local copies of the Shared-chain SimTrackerHits (split deposits,
  // a different granularity than the plain *SimHits -- kept in their own
  // collections so nobody double-counts energy by summing both).
  std::vector<std::string> m_tof_shared_simhit_out_names = {
      "TOFBarrelSharedSimHits", "TOFEndcapSharedSimHits"};

  // -- calo hits + per-hit truth (11 detectors) --------------------------------
  // Same pattern as the tracker block above, one level below the clusters:
  // per-candidate, time-gated CalorimeterHits (the GNN's calo input
  // features) and their *RawHitLinks (per-hit provenance truth, below).
  // Every detector plugin provides the frame-level mirror chain
  // (…RecHitFrame / …RawHitLinkFrame, Timeslice level; see e.g. BEMC.cc).
  // EcalLumiSpec has no such mirror and is left out here.
  // Unlike the trackers, no calo *RawHitAssociations are emitted: nothing
  // consumes them in the child event (the ACTS truth chain is tracker-only,
  // and calo clusters + their particle associations pass through from the
  // frame), so cloning them was dead weight.
  std::vector<std::string> m_calhit_in_names = {
      "EcalBarrelScFiRecHitFrame",   "EcalBarrelImagingRecHitFrame",
      "EcalEndcapNRecHitFrame",      "EcalEndcapPRecHitFrame",
      "B0ECalRecHitFrame",           "HcalBarrelRecHitFrame",
      "HcalEndcapNRecHitFrame",      "HcalEndcapPInsertRecHitFrame",
      "LFHCALRecHitFrame",           "EcalFarForwardZDCRecHitFrame",
      "HcalFarForwardZDCRecHitFrame"};
  std::vector<std::string> m_calhit_out_names = {
      "EcalBarrelScFiRecHits",   "EcalBarrelImagingRecHits",
      "EcalEndcapNRecHits",      "EcalEndcapPRecHits",
      "B0ECalRecHits",           "HcalBarrelRecHits",
      "HcalEndcapNRecHits",      "HcalEndcapPInsertRecHits",
      "LFHCALRecHits",           "EcalFarForwardZDCRecHits",
      "HcalFarForwardZDCRecHits"};
  // Calo truth links, the calo counterpart of the tracker *RawHitLinks and
  // the single per-hit truth carrier for the calo family. Same
  // label-in-weight convention, same reason: the link's `to`
  // (SimCalorimeterHit) belongs to the parent frame and is not written into
  // a child, so the label is baked into the weight rather than chased.
  //
  // edm4eic::MCRecoCalorimeterHitLink is
  // podio::LinkCollection<edm4hep::RawCalorimeterHit, edm4hep::SimCalorimeterHit>,
  // produced by CalorimeterHitDigi for all 11 detectors alongside the
  // Association form. The associations stay as plain clones (weight 1.0) for
  // anything downstream that still consumes them.
  std::vector<std::string> m_calink_in_names = {
      "EcalBarrelScFiRawHitLinkFrame",   "EcalBarrelImagingRawHitLinkFrame",
      "EcalEndcapNRawHitLinkFrame",      "EcalEndcapPRawHitLinkFrame",
      "B0ECalRawHitLinkFrame",           "HcalBarrelRawHitLinkFrame",
      "HcalEndcapNRawHitLinkFrame",      "HcalEndcapPInsertRawHitLinkFrame",
      "LFHCALRawHitLinkFrame",           "EcalFarForwardZDCRawHitLinkFrame",
      "HcalFarForwardZDCRawHitLinkFrame"};
  std::vector<std::string> m_calink_out_names = {
      "EcalBarrelScFiRawHitLinks",   "EcalBarrelImagingRawHitLinks",
      "EcalEndcapNRawHitLinks",      "EcalEndcapPRawHitLinks",
      "B0ECalRawHitLinks",           "HcalBarrelRawHitLinks",
      "HcalEndcapNRawHitLinks",      "HcalEndcapPInsertRawHitLinks",
      "LFHCALRawHitLinks",           "EcalFarForwardZDCRawHitLinks",
      "HcalFarForwardZDCRawHitLinks"};

  // -- TOF Measurement2D (LGAD cluster hits): the ACTS measurement inputs ------
  // Central tracking reads TOF as Measurement2D ("TOFBarrelClusterHits" and
  // "TOFEndcapClusterHits", from LGADHitClustering), not as TrackerHit. This
  // copies the frame-level hits into each child, gated around t0, so track
  // finding on the unfolded candidate uses them directly instead of
  // re-running digitization (which aborts on missing sim inputs; see the
  // README).
  std::vector<std::string> m_meas_in_names = {
      "TOFBarrelClusterHitFrame", "TOFEndcapClusterHitFrame"};
  std::vector<std::string> m_meas_out_names = {
      "TOFBarrelClusterHits", "TOFEndcapClusterHits"};

  // -- calo clusters + cluster->particle associations (4 detectors) ------------
  // Read from CalTimeCoincidence output (*CoincClusters): gated to a minimum
  // cluster energy and to the window of ANY candidate of the frame, i.e. the
  // union over its candidates. Unfold() gates each cluster to the child's own
  // t0 with CalTimeCoincidence's own window (calWindow below). EcalLumiSpec
  // stays excluded, as before.
  std::vector<std::string> m_clu_in_names = {
      "B0ECalCoincClusters", "EcalBarrelCoincClusters",
      "EcalEndcapNCoincClusters", "EcalEndcapPCoincClusters",
      "HcalBarrelCoincClusters", "HcalEndcapPInsertCoincClusters",
      "LFHCALCoincClusters", "EcalFarForwardZDCCoincClusters",
      "HcalFarForwardZDCCoincClusters"};
  std::vector<std::string> m_clu_out_names = {
      "B0ECalClusters", "EcalBarrelClusters", "EcalEndcapNClusters", "EcalEndcapPClusters",
      "HcalBarrelClusters", "HcalEndcapPInsertClusters", "LFHCALClusters",
      "EcalFarForwardZDCClusters", "HcalFarForwardZDCClusters"};
  std::vector<std::string> m_cluasso_in_names = {
      "B0ECalClusterAssociationFrame", g_barrel_cluster_prefix + "ClusterAssociationFrame",
      "EcalEndcapNClusterAssociationFrame", "EcalEndcapPClusterAssociationFrame",
      "HcalBarrelClusterAssociationFrame", "HcalEndcapPInsertClusterAssociationFrame",
      "LFHCALClusterAssociationFrame", "EcalFarForwardZDCClusterAssociationFrame",
      "HcalFarForwardZDCClusterAssociationFrame"};
  std::vector<std::string> m_cluasso_out_names = {
      "B0ECalClusterAssociations", "EcalBarrelClusterAssociations",
      "EcalEndcapNClusterAssociations", "EcalEndcapPClusterAssociations",
      "HcalBarrelClusterAssociations", "HcalEndcapPInsertClusterAssociations",
      "LFHCALClusterAssociations", "EcalFarForwardZDCClusterAssociations",
      "HcalFarForwardZDCClusterAssociations"};

  // -- candidate list from EventBuilder_factory --------------------------------
  // Inputs live in the parent frame (Timeslice level); outputs go to the
  // child (PhysicsEvent). Every input below sets .level = Timeslice so JANA
  // reads it from the parent, not from the (empty) child.
  PodioInput<edm4hep::EventHeader> m_candidates_in{
      this, {.name = "EventCandidatesFiltered", .level = JEventLevel::Timeslice}};

  // Debug copies of both candidate-list stages (same level issue and fix as
  // the TimeAlign/TimeCoinc pass-through below). EventCandidates is the list
  // before the prefilter; EventCandidatesFiltered is the list
  // m_candidates_in reads. Both are re-exported here as PhysicsEvent-level
  // subsets, only so they appear in the output ROOT file for inspection.
  PodioInput<edm4hep::EventHeader> m_candidates_raw_in{
      this, {.name = "EventCandidates", .level = JEventLevel::Timeslice, .is_optional = true}};
  PodioOutput<edm4hep::EventHeader> m_candidates_raw_out{this, "EventCandidates"};
  PodioOutput<edm4hep::EventHeader> m_candidates_filtered_out{this, "EventCandidatesFiltered"};

  // Three headers per child:
  //   EventHeader      — the child's own header. Standard edm4hep fields
  //                      only (eventNumber, runNumber, timeStamp = t0 in ps,
  //                      weight = 1). Any standard tool can read this
  //                      header safely: its weights list carries no
  //                      eventbuilder data.
  //   TimesliceHeader  — a copy of the parent frame's EventHeader, kept for
  //                      provenance.
  //   EventBuilderInfo — the eventbuilder data (t0, t0sigma, significance,
  //                      truth labels, and more; see the layout comment
  //                      where this is filled, below). Same type as
  //                      EventHeader, but a different name, so no standard
  //                      tool mistakes its weights list for MC generator
  //                      weights.
  PodioInput<edm4hep::EventHeader> m_event_header_in{
      this, {.name = "EventHeader", .level = JEventLevel::Timeslice, .is_optional = true}};
  PodioOutput<edm4hep::EventHeader> m_timeslice_header_out{this, "TimesliceHeader"};
  PodioOutput<edm4hep::EventHeader> m_child_header_out{this, "EventHeader"};
  PodioOutput<edm4hep::EventHeader> m_info_out{this, "EventBuilderInfo"};
  // One entry per child: candidate index, collision (1..n, time order), n
  // collisions of the candidate, collision time (ns), its hits, and the time
  // of the credited collision it matches (-1e9 = none). Unsplit children:
  // collision 1 of 1, candidate t0, -1 hits.
  PodioOutput<edm4hep::EventHeader> m_collision_out{this, "CollisionInfo"};
  // Frame-constant configuration record (one entry per frame at Timeslice
  // level; see EventBuilder_factory::emitFrameInfo for the layout). Copied
  // onto each child with eventNumber = frame*1000, so offline readers join
  // it to EventBuilderInfo (frame*1000 + candidate) via eventNumber/1000.
  PodioInput<edm4hep::EventHeader> m_frame_info_in{
      this, {.name = "EventBuilderFrameInfo", .level = JEventLevel::Timeslice, .is_optional = true}};
  PodioOutput<edm4hep::EventHeader> m_frame_info_out{this, "EventBuilderFrameInfo"};
  // Why the candidate triggered (EventBuilder_factory's TriggerExplanation,
  // one entry per candidate at Timeslice level, matched to this child by
  // t0), unpacked into owning child collections a display can draw directly:
  //   TriggerFastHits     the fast hits of the coincidence that fired (the
  //                       winning cell of the fired window), det in cellID
  //   TriggerTracklets    one EventHeader; weights = n x (kind, x1, y1, z1,
  //                       t1, x2, y2, z2, t2, q): the vertex-pointing
  //                       tracklets (kind 0 barrel, q = z0 at the beamline;
  //                       1/2 backward/forward endcap, q = projective residual)
  //   TriggerCaloClusters the clusters summed into E_calo, collection index
  //                       in the cluster type field
  // Values, not references: the frame-level hits live in another podio frame.
  PodioInput<edm4hep::EventHeader> m_explain_in{
      this, {.name = "TriggerExplanation", .level = JEventLevel::Timeslice, .is_optional = true}};
  PodioOutput<edm4eic::TrackerHit> m_trig_hits_out{this, "TriggerFastHits"};
  PodioOutput<edm4hep::EventHeader> m_trig_tracklets_out{this, "TriggerTracklets"};
  PodioOutput<edm4eic::Cluster> m_trig_clusters_out{this, "TriggerCaloClusters"};
  // EventBuilder_factory's CandidateFrameContext entry for this candidate (by t0),
  // copied as the child's one-entry CandidateFrameContext (layout at m_frame_ctx_out).
  PodioInput<edm4hep::EventHeader> m_frame_ctx_in{
      this, {.name = "CandidateFrameContext", .level = JEventLevel::Timeslice, .is_optional = true}};
  PodioOutput<edm4hep::EventHeader> m_frame_ctx_out{this, "CandidateFrameContext"};
  // Frame-level GNN prefilter scores (weights[0..6]: 7-class softmax, class
  // 0 = background). EventPrefilter_factory produces these when a model
  // runs. Each child PhysicsEvent gets a copy, so the prefilter cut or
  // class tag can be applied or changed offline, with no need to reload the
  // ONNX model. Empty when the prefilter is off or has no model.
  PodioInput<edm4hep::EventHeader> m_scores_in{
      this, {.name = "PrefilterScores", .level = JEventLevel::Timeslice, .is_optional = true}};
  PodioOutput<edm4hep::EventHeader> m_scores_out{this, "PrefilterScores"};

  // Same pass-through as PrefilterScores above, for the two raw model
  // outputs EventPrefilter_factory stores only when
  // eventbuilder:prefilter:store_aux_outputs is on (see that file). Neither
  // lambda_k nor seg_logits is trained/meaningful yet; both stay empty
  // unless that parameter is set and the loaded model declares them.
  PodioInput<edm4hep::EventHeader> m_lambda_k_in{
      this, {.name = "PrefilterLambdaK", .level = JEventLevel::Timeslice, .is_optional = true}};
  PodioOutput<edm4hep::EventHeader> m_lambda_k_out{this, "PrefilterLambdaK"};
  PodioInput<edm4hep::EventHeader> m_seg_logits_in{
      this, {.name = "PrefilterSegLogits", .level = JEventLevel::Timeslice, .is_optional = true}};
  PodioOutput<edm4hep::EventHeader> m_seg_logits_out{this, "PrefilterSegLogits"};

  PodioInput<edm4hep::MCParticle> m_mcparticles_in{
      this, {.name = "MCParticles", .level = JEventLevel::Timeslice}};
  PodioOutput<edm4hep::MCParticle> m_mcparticles_out{this, "MCParticles"};

  VariadicPodioInput<edm4eic::TrackerHit> m_trk_in{
      this, {.names = m_trk_in_names, .level = JEventLevel::Timeslice, .is_optional = true}};
  VariadicPodioOutput<edm4eic::TrackerHit> m_trk_out{this, m_trk_out_names};

  // Declared BEFORE m_raw_in/m_link_in below. JANA fills a
  // component's inputs in declaration order. For an optional input, JANA
  // only checks whether the databundle already exists; it does not force
  // the upstream factory to run (see PodioInput<T>::Populate() in
  // JHasInputs.h). TOF's raw-hit truth comes from the "Shared"
  // charge-sharing chain (TOFBarrel/EndcapShared RawHit*Frame in
  // BTOF.cc/ECTOF.cc), the same chain that produces the Measurement2D input
  // below (TOFBarrel/EndcapClusterHitFrame). Declaring m_meas_in first
  // forces that chain to run, so its raw-hit outputs already exist when
  // m_raw_in/m_link_in look for them further down. With the
  // declaration order reversed, every TOF RawHit/RawHitLink
  // comes out empty, with no error.
  //
  // B0ECAL, BEMC, and EEMC are registered at Timeslice level. FEMC
  // (EcalEndcapP) has no plugin yet, so its optional inputs stay nullptr
  // (handled below).
  VariadicPodioInput<edm4eic::Measurement2D> m_meas_in{
      this, {.names = m_meas_in_names, .level = JEventLevel::Timeslice, .is_optional = true}};
  VariadicPodioOutput<edm4eic::Measurement2D> m_meas_out{this, m_meas_out_names};

  VariadicPodioInput<edm4eic::RawTrackerHit> m_raw_in{
      this, {.names = m_raw_in_names, .level = JEventLevel::Timeslice, .is_optional = true}};
  VariadicPodioOutput<edm4eic::RawTrackerHit> m_raw_out{this, m_raw_out_names};

  VariadicPodioInput<podio::Link<edm4eic::RawTrackerHit, edm4hep::SimTrackerHit>> m_link_in{
      this, {.names = m_link_in_names, .level = JEventLevel::Timeslice, .is_optional = true}};
  VariadicPodioOutput<podio::Link<edm4eic::RawTrackerHit, edm4hep::SimTrackerHit>> m_link_out{
      this, m_link_out_names};
  // TOF Shared-chain truth: see m_tof_shared_link_*_names.
  VariadicPodioInput<podio::Link<edm4eic::RawTrackerHit, edm4hep::SimTrackerHit>>
      m_tof_shared_link_in{
          this,
          {.names = m_tof_shared_link_in_names, .level = JEventLevel::Timeslice,
           .is_optional = true}};
  VariadicPodioOutput<podio::Link<edm4eic::RawTrackerHit, edm4hep::SimTrackerHit>>
      m_tof_shared_link_out{this, m_tof_shared_link_out_names};
  VariadicPodioOutput<edm4hep::SimTrackerHit> m_tof_shared_simhit_out{
      this, m_tof_shared_simhit_out_names};

  // Optional per-candidate SimTrackerHit copies (eventbuilder:truth:simhits).
  //
  // Off by default. The truth LABEL is always available without them: the
  // unfolder bakes generatorStatus(+slot) into each RawHitLink's weight
  // while the parent frame is still in memory, so a child event needs no
  // pointer chase to know what produced a hit.
  //
  // Turn this on when you need the FULL truth chain offline
  // (link -> SimTrackerHit -> MCParticle): exact particle kinematics,
  // energy deposits, or walking Geant4 secondaries back to their primary.
  // Without it the link's `to` side dangles, because the parent frame's
  // SimTrackerHit collection is never written into the child tree.
  //
  // Cost: sim hits are duplicated into every candidate whose window contains
  // them, and candidate windows overlap — expect a large output-size
  // increase on the collection type that already dominates volume.
  std::vector<std::string> m_simhit_out_names = {
      "TOFBarrelSimHits",       "TOFEndcapSimHits",          "MPGDBarrelSimHits",
      "OuterMPGDBarrelSimHits", "BackwardMPGDEndcapSimHits", "ForwardMPGDEndcapSimHits",
      "SiBarrelVertexSimHits",  "SiBarrelSimHits",           "SiEndcapTrackerSimHits",
      "B0TrackerSimHits",       "ForwardRomanPotSimHits"};
  VariadicPodioOutput<edm4hep::SimTrackerHit> m_simhit_out{this, m_simhit_out_names};

  // On by default. It used to be off because the only way to make the chain
  // resolve was mc_time_window=-1, which pulled the whole frame's particle
  // list into every candidate (1121 MB of MCParticles in a 1161 MB file).
  // Sim hits are now written only for particles that pass the gate, so the
  // chain resolves fully at the default window: 113 MB against 104 MB with
  // this off. That is cheap enough to be the default.
  bool m_simhits = true;
  Parameter<bool> simhits{
      this, "eventbuilder:truth:simhits", m_simhits,
      "1 (default) = also write each candidate's SimTrackerHits (*SimHits) and "
      "re-point the RawHitLinks at those child-local copies, so the full "
      "link -> SimTrackerHit -> MCParticle chain resolves offline. Only sim hits "
      "whose particle passes the mc_time_window gate are written, so everything "
      "written resolves. 0 = links carry the truth label in their weight only "
      "(smaller output; the per-hit label is identical either way)."};

  VariadicPodioInput<edm4eic::CalorimeterHit> m_calhit_in{
      this, {.names = m_calhit_in_names, .level = JEventLevel::Timeslice, .is_optional = true}};
  VariadicPodioOutput<edm4eic::CalorimeterHit> m_calhit_out{this, m_calhit_out_names};

  VariadicPodioInput<edm4eic::MCRecoCalorimeterHitLink> m_calink_in{
      this, {.names = m_calink_in_names, .level = JEventLevel::Timeslice, .is_optional = true}};
  VariadicPodioOutput<edm4eic::MCRecoCalorimeterHitLink> m_calink_out{
      this, m_calink_out_names};

  VariadicPodioInput<edm4eic::Cluster> m_clu_in{
      this, {.names = m_clu_in_names, .level = JEventLevel::Timeslice, .is_optional = true}};
  VariadicPodioOutput<edm4eic::Cluster> m_clu_out{this, m_clu_out_names};

  VariadicPodioInput<edm4eic::MCRecoClusterParticleAssociation> m_cluasso_in{
      this, {.names = m_cluasso_in_names, .level = JEventLevel::Timeslice, .is_optional = true}};
  VariadicPodioOutput<edm4eic::MCRecoClusterParticleAssociation> m_cluasso_out{
      this, m_cluasso_out_names};

  // -- TimeAlign/TimeCoinc debug pass-through -----------------------------------
  // m_trk_in/m_clu_in above exist only at Timeslice level. The PODIO writer
  // runs at PhysicsEvent level and cannot see them there: it lists
  // collections through event->GetAllCollectionNames(), which checks only
  // the current JEvent's own factories, not the parent's. This re-exports
  // them under their original names, as full (ungated) copies, so they
  // appear in the output ROOT file. Every PhysicsEvent child of the same
  // parent gets an identical copy. This is for debugging only, not for
  // production output.
  VariadicPodioOutput<edm4eic::TrackerHit> m_trk_align_out{this, m_trk_in_names};
  VariadicPodioOutput<edm4eic::Cluster> m_clu_align_out{this, m_clu_in_names};

  // Ungated slow-detector *TimeAlignRecHits, from before the coincidence
  // gate. TrkTimeAlignment_factory produces these; only
  // TimeCoincidence_factory normally reads them. m_trk_in above reads only
  // the gated *TimeCoincRecHits version for Si/B0 (indices 6-9). This copy
  // exists so the coincidence gate itself can be checked, by comparing
  // against *TimeCoincRecHits.
  std::vector<std::string> m_slow_align_names = {
      "SiBarrelVertexTimeAlignRecHits", "SiBarrelTrackerTimeAlignRecHits",
      "SiEndcapTrackerTimeAlignRecHits", "B0TrackerTimeAlignRecHits",
      "ForwardRomanPotTimeAlignRecHits"};
  VariadicPodioInput<edm4eic::TrackerHit> m_slow_align_in{
      this, {.names = m_slow_align_names, .level = JEventLevel::Timeslice, .is_optional = true}};
  VariadicPodioOutput<edm4eic::TrackerHit> m_slow_align_out{this, m_slow_align_names};

  EventUnfolder() {
    SetTypeName(NAME_OF_THIS);
    SetParentLevel(JEventLevel::Timeslice);
    SetChildLevel(JEventLevel::PhysicsEvent);
  }

  // Gate half-width for one tracker hit (TOF, MPGD, Si/B0), from that hit's
  // own getTimeError(). (Not const: Parameter::operator() is non-const.)
  double slowHitWindow(double hit_sigma) {
    return double(trk_nsigma_window()) * hit_sigma;
  }
  // Late edge per tracker, plain ns: a hit is kept up to
  // max(trk_nsigma_window x sigma, edge) after t0. Read once from the
  // coincidence gates that feed these hits, so the two gates cannot disagree:
  // eventbuilder:trkcoincidence:late_edge (TOF barrel, TOF endcap, 4 MPGD) and
  // eventbuilder:coincidence:late_edge (3 SVT, B0), in m_trk_in order. TOF
  // measurements and adjacent-frame Si/B0 hits use the same entries.
  std::vector<double> m_late_edge;
  bool m_late_edge_read = false;
  double lateEdge(size_t det, double w) {
    if (!m_late_edge_read) {
      m_late_edge_read = true;
      auto* pm = GetApplication()->GetJParameterManager();
      auto read = [&](const std::string& k, size_t n) {
        std::vector<float> v;
        if (pm->FindParameter(k) != nullptr)
          v = pm->GetParameterValue<std::vector<float>>(k);
        for (size_t i = 0; i < n; ++i)
          m_late_edge.push_back(i < v.size() ? double(v[i]) : 0.0);
      };
      read("eventbuilder:trkcoincidence:late_edge", kNumFastDet);
      read("eventbuilder:coincidence:late_edge", m_trk_in_names.size() - kNumFastDet);
    }
    return det < m_late_edge.size() ? std::max(w, m_late_edge[det]) : w;
  }
  // Early edge per tracker, plain ns, the mirror of lateEdge(): a hit is kept
  // from max(trk_nsigma_window x sigma, edge) before t0. Same instances.
  std::vector<double> m_early_edge;
  bool m_early_edge_read = false;
  double earlyEdge(size_t det, double w) {
    if (!m_early_edge_read) {
      m_early_edge_read = true;
      auto* pm = GetApplication()->GetJParameterManager();
      auto read = [&](const std::string& k, size_t n) {
        std::vector<float> v;
        if (pm->FindParameter(k) != nullptr)
          v = pm->GetParameterValue<std::vector<float>>(k);
        for (size_t i = 0; i < n; ++i)
          m_early_edge.push_back(i < v.size() ? double(v[i]) : 0.0);
      };
      read("eventbuilder:trkcoincidence:early_edge", kNumFastDet);
      read("eventbuilder:coincidence:early_edge", m_trk_in_names.size() - kNumFastDet);
    }
    return det < m_early_edge.size() && m_early_edge[det] > 0.0 ? std::max(w, m_early_edge[det]) : w;
  }

  // CalTimeCoincidence's window, read once from its own parameters
  // (eventbuilder:calcoincidence:nsigma / late_nsigma_window_asym) so the
  // per-child cluster gate cannot drift from the frame-level one. That
  // factory has run before the first Unfold() (its output is m_clu_in), so
  // its parameters exist by then; the factory defaults are the fallback.
  std::pair<double, double> m_cal_window{-1.0, 0.0};
  double m_cal_sigma_floor = 0.0; // eventbuilder:calcoincidence:sigma_floor, read with m_cal_window
  std::pair<double, double> calWindow() {
    if (m_cal_window.first < 0.0) {
      auto*  pm   = GetApplication()->GetJParameterManager();
      auto   read = [pm](const std::string& k, double dflt) {
        return pm->FindParameter(k) != nullptr ? double(pm->GetParameterValue<float>(k)) : dflt;
      };
      m_cal_window = {read("eventbuilder:calcoincidence:nsigma", 3.0),
                      read("eventbuilder:calcoincidence:late_nsigma_window_asym", 0.5)};
      m_cal_sigma_floor = read("eventbuilder:calcoincidence:sigma_floor", 0.0);
    }
    return m_cal_window;
  }

  // Calorimeter crossing windows (CalorimeterHitDigi integrationWindow of each
  // frame digitizer, ns; 0 = the whole frame is one signal per cell), read
  // once from the digitizers' own parameters, in m_calhit_in order. With a
  // window, one SimCalorimeterHit (all deposits of a cell over the frame)
  // backs several raw hits, one per crossing, so a raw hit's truth is the
  // dominant deposit of ITS crossing: the contributions within
  // [t_hit - margin, t_hit + window + margin], margin = m_cal_xmargin.
  // m_cal_xmargin: half the digitizer's TDC step (resolutionTDC) plus 1 ps, in ns:
  // a raw hit's time is its crossing's start rounded to that step (the frame
  // digitizers have no time smearing).
  std::vector<double> m_cal_xwin, m_cal_xmargin;
  const std::vector<double>& calCrossingWindows() {
    if (m_cal_xwin.empty()) {
      static const std::array<const char*, 11> plugin = {
          "BEMC", "BEMC", "EEMC", "FEMC", "B0ECAL", "BHCAL", "EHCAL", "FHCAL", "FHCAL", "ZDC", "ZDC"};
      auto* pm = GetApplication()->GetJParameterManager();
      for (size_t d = 0; d < m_calhit_in_names.size(); ++d) {
        std::string det   = m_calhit_in_names[d];
        const auto  where = det.find("RecHitFrame");
        if (where == std::string::npos || d >= plugin.size()) {
          m_cal_xwin.push_back(0.0);
          m_cal_xmargin.push_back(0.0);
          continue;
        }
        det.replace(where, 11, "RawHitFrame");
        const std::string pre = std::string(plugin[d]) + ":" + det + ":";
        auto read = [pm](const std::string& k, double dflt) {
          return pm->FindParameter(k) != nullptr ? pm->GetParameterValue<double>(k) : dflt;
        };
        m_cal_xwin.push_back(read(pre + "integrationWindow", 0.0));
        // resolutionTDC is stored in DD4hep units (1 ns = 1e-9); the window
        // above is a plain-ns parameter.
        m_cal_xmargin.push_back(
            0.5 * read(pre + "resolutionTDC", 2.0 * dd4hep::ns) / dd4hep::ns + 0.001);
      }
    }
    return m_cal_xwin;
  }
  // Highest-energy contribution of a sim calo hit, restricted to the crossing
  // of a raw hit at time t_hit when the detector has a crossing window (the
  // whole frame when t_hit is unknown, NaN). Empty handle when none.
  edm4hep::MCParticle calDominant(const edm4hep::SimCalorimeterHit& sim, size_t d, double t_hit) {
    const double w  = d < calCrossingWindows().size() ? calCrossingWindows()[d] : 0.0;
    const double m  = d < m_cal_xmargin.size() ? m_cal_xmargin[d] : 0.0;
    const bool   in = w > 0.0 && !std::isnan(t_hit);
    float best_e    = -1.0F;
    auto  best      = edm4hep::MCParticle::makeEmpty();
    for (const auto& c : sim.getContributions()) {
      if (in && (c.getTime() < t_hit - m || c.getTime() > t_hit + w + m))
        continue;
      if (c.getEnergy() > best_e && c.getParticle().isAvailable()) {
        best_e = c.getEnergy();
        best   = c.getParticle();
      }
    }
    return best;
  }
  // rawHitKey -> raw time of the frame's calo hits, per detector; rebuilt once
  // per parent frame, only when a crossing window is set.
  uint64_t m_calraw_time_parent = std::numeric_limits<uint64_t>::max();
  std::vector<std::unordered_map<uint64_t, double>> m_calraw_time;
  double calRawTime(size_t d, uint64_t key) {
    constexpr double kUnknown = std::numeric_limits<double>::quiet_NaN();
    if (d >= m_calraw_time.size())
      return kUnknown;
    const auto it = m_calraw_time[d].find(key);
    return it != m_calraw_time[d].end() ? it->second : kUnknown;
  }

  // Fast (trigger) detectors are indices 0-5. Slow (Si/B0) are indices 6-9.
  static constexpr size_t kNumFastDet = 6;

  // Checks the forward_frames setting once. Waiting for a future frame only
  // works if that frame can be processed while this one is still in the
  // (sequential) unfold stage. When the pipeline cannot do that
  // (single-threaded), this falls back to 0 and prints a warning instead of
  // aborting: forward recovery improves physics but is not required.
  int32_t  m_fwd_effective = 0;
  uint64_t m_nevents_limit = 0; ///< jana:nevents, 0 = unlimited
  void checkConfig() {
    if (m_checked_config)
      return;
    m_checked_config = true;
    m_cal_terr = eicrecon::eb::CaloHitTimeError::parse(cal_time_error());
    m_cal_toff = eicrecon::eb::CaloHitTimeError::parse(cal_time_offset());
    // Parse exclude_status_ranges ("lo:hi,lo:hi,...") once. Malformed
    // entries are skipped with a warning rather than aborting the job --
    // this is a scoped mitigation flag, not a hard config requirement.
    {
      std::stringstream ss(exclude_status_ranges());
      std::string tok;
      while (std::getline(ss, tok, ',')) {
        if (tok.empty())
          continue;
        const auto colon = tok.find(':');
        if (colon == std::string::npos) {
          jout << "[eventbuilder] exclude_status_ranges: skipping malformed entry '" << tok
               << "' (expected lo:hi)" << jendl;
          continue;
        }
        try {
          const int lo = std::stoi(tok.substr(0, colon));
          const int hi = std::stoi(tok.substr(colon + 1));
          m_excluded_ranges.emplace_back(lo, hi);
          jout << "[eventbuilder] truth label exclusion active: status " << lo << "-" << hi
               << jendl;
        } catch (const std::exception&) {
          jout << "[eventbuilder] exclude_status_ranges: skipping malformed entry '" << tok << "'"
               << jendl;
        }
      }
    }
    const int32_t n_fwd = forward_frames();
    m_fwd_effective = n_fwd;
    {
      auto* app0 = GetApplication();
      if (app0->GetJParameterManager()->Exists("jana:nevents"))
        m_nevents_limit = app0->GetParameterValue<uint64_t>("jana:nevents");
    }
    if (n_fwd <= 0)
      return;
    auto* app = GetApplication();
    const int nthreads = app->GetNThreads();
    // jana:max_inflight_timeslices defaults to nthreads, but JANA does not
    // register it unless the user sets it. Reading an unset parameter
    // throws, so check first and use JANA's default if it is not set.
    int inflight = nthreads;
    if (app->GetJParameterManager()->Exists("jana:max_inflight_timeslices"))
      inflight = app->GetParameterValue<int>("jana:max_inflight_timeslices");
    // >= 3, not >= 2, and that is measured, not cautious: at 2 threads the
    // next frame's factory chain does not reliably lead the unfold that
    // consumes its deposit, and one forward fetch per ~40 frames ends up
    // unresolved -- it then slips through the stream-tail exemption (nothing
    // deposited beyond the parent is exactly what a starved 2-thread
    // pipeline looks like) and the run completes with silently different
    // recovered hits (1800 vs 1801 in-acceptance charged on the reference
    // sample). At >= 3 threads the deposit always leads and results are
    // identical run to run.
    if (nthreads < 3 || inflight <= n_fwd) {
      // Refuse rather than silently degrade. This used to fall back to
      // forward_frames=0 with a warning, which meant a single-threaded run
      // computed DIFFERENT physics (no late-tail recovery) from the same
      // command at 2+ threads -- the exact reproducibility trap this
      // subsystem has been chasing. If single-threaded running is wanted,
      // say so explicitly with -Peventbuilder:unfolder:forward_frames=0.
      throw JException(
          "EventUnfolder: forward_frames=%d needs nthreads >= 3 and "
          "jana:max_inflight_timeslices > forward_frames (got nthreads=%d, "
          "max_inflight=%d). Use nthreads >= 2, or set "
          "eventbuilder:unfolder:forward_frames=0 explicitly to accept losing "
          "late-tail cross-frame recovery.",
          n_fwd, nthreads, inflight);
    }
  }

  void unpackTriggerExplanation(double t0) {
    edm4hep::MutableEventHeader trk_hdr;
    const auto* ex = m_explain_in();
    if (ex != nullptr)
      for (const auto& e : *ex) {
        const auto w = e.getWeights();
        if (w.size() < 2 || std::abs(w[0] - t0) > 1e-6)
          continue;
        std::size_t i = 1;
        const auto n_hits = static_cast<std::size_t>(w[i++]);
        for (std::size_t h = 0; h < n_hits && i + 7 <= w.size(); ++h, i += 7) {
          auto hit = m_trig_hits_out()->create();
          hit.setCellID(static_cast<std::uint64_t>(w[i])); // detector index, not a cellID
          hit.setPosition({float(w[i + 1]), float(w[i + 2]), float(w[i + 3])});
          hit.setTime(float(w[i + 4]));
          hit.setTimeError(float(w[i + 5]));
          hit.setEdep(float(w[i + 6]));
        }
        if (i < w.size()) {
          const auto n_trk = static_cast<std::size_t>(w[i++]);
          for (std::size_t k = 0; k < 10 * n_trk && i < w.size(); ++k)
            trk_hdr.addToWeights(w[i++]);
        }
        if (i < w.size()) {
          const auto n_clu = static_cast<std::size_t>(w[i++]);
          for (std::size_t c = 0; c < n_clu && i + 8 <= w.size(); ++c, i += 8) {
            auto clu = m_trig_clusters_out()->create();
            clu.setType(static_cast<std::int32_t>(w[i])); // cluster collection index
            clu.setPosition({float(w[i + 1]), float(w[i + 2]), float(w[i + 3])});
            clu.setTime(float(w[i + 4]));
            clu.setTimeError(float(w[i + 5]));
            clu.setEnergy(float(w[i + 6]));
            clu.setNhits(static_cast<std::uint32_t>(w[i + 7]));
          }
        }
        break;
      }
    m_trig_tracklets_out()->push_back(trk_hdr);

    edm4hep::MutableEventHeader fc;
    if (const auto* in = m_frame_ctx_in(); in != nullptr)
      for (const auto& e : *in) {
        const auto w = e.getWeights();
        if (w.empty() || std::abs(w[0] - t0) > 1e-6)
          continue;
        for (const auto v : w)
          fc.addToWeights(v);
        break;
      }
    m_frame_ctx_out()->push_back(fc);
  }

  // One child per candidate (eventbuilder:split=off), or, with split=time, one
  // child per collision found in the candidate's hits: the candidate is built
  // once with every hit, its tracker (TOF, MPGD, B0) and calorimeter hits are
  // grouped into collisions by their measured times
  // (CandidateGNN_factory::timeSegmentation), and each collision with at
  // least split_min_hits hits becomes its own child, rebuilt with only its
  // hits. Hits outside every collision (smaller groups) are dropped; hits that
  // take no part in the grouping (SVT, hits from neighbouring frames) go to
  // every child of the candidate. CollisionInfo records which candidate and
  // collision a child is; its EventBuilderInfo truth (flag, MC time) is that
  // collision's.
  Result Unfold(const JEvent& parent, JEvent& child, int child_idx) override {
    checkConfig();
    if (split() == "off")
      return buildChild(parent, child, child_idx, child_idx);
    const int n_cand = static_cast<int>(m_candidates_in()->size());
    if (n_cand == 0)
      return Result::KeepChildNextParent;
    if (child_idx == 0) {
      m_split_cand = 0;
      m_split_k    = 0;
    }
    const int cand = m_split_cand;
    if (m_split_k == 0) {
      m_split_cur = 0;
      buildChild(parent, child, child_idx, cand);
      planSplit(cand, parent.GetEventNumber() * 1000 + static_cast<uint64_t>(child_idx));
      m_split_k = 1;
      if (m_split_n >= 2) {
        resetOutputs();
        m_split_cur = 1;
        buildChild(parent, child, child_idx, cand);
      }
    } else {
      ++m_split_k;
      m_split_cur = m_split_k;
      resetOutputs();
      buildChild(parent, child, child_idx, cand);
    }
    writeCollisionInfo(cand);
    const bool last = m_split_k >= m_split_n;
    if (last) {
      ++m_split_cand;
      m_split_k = 0;
    }
    return last && cand == n_cand - 1 ? Result::NextChildNextParent : Result::NextChildKeepParent;
  }

  Result buildChild(const JEvent& parent, JEvent& child, int child_idx, int cand_idx) {
    const auto& cands = *m_candidates_in();
    const int n_cand  = static_cast<int>(cands.size());
    if (n_cand == 0 || cand_idx >= n_cand)
      return Result::KeepChildNextParent;

    auto cand         = cands.at(cand_idx);
    const double t0   = cand.getWeights(0); // t0, in ns
    // Delta t0 for t0_error_in_gates (0 when off); sig(s) = gate sigma.
    if (m_trig_nsw < 0.0f) {
      auto* pm   = GetApplication()->GetJParameterManager();
      m_trig_nsw = pm->FindParameter("eventbuilder:trigger:nsigma_window") != nullptr
                       ? pm->GetParameterValue<float>("eventbuilder:trigger:nsigma_window")
                       : 3.1f;
    }
    const std::string t0e_mode = t0_error_in_gates();
    if (t0e_mode != "off" && t0e_mode != "clusters" && t0e_mode != "all")
      throw JException("eventbuilder:t0_error_in_gates must be off, clusters or all, not '%s'",
                       t0e_mode.c_str());
    const double dt0_any = m_trig_nsw > 0.0f ? cand.getWeights(1) / m_trig_nsw : 0.0;
    const double dt0     = t0e_mode == "all" ? dt0_any : 0.0;      // hit gates
    const double dt0_clu = t0e_mode != "off" ? dt0_any : 0.0;      // cluster gate
    // (an element without a time error stays rejected, as upstream)
    auto sig = [dt0](double s) { return dt0 > 0.0 && s > 0.0 ? std::hypot(s, dt0) : s; };
    // Early side of the tracker hit gates: t0_error_early_cap (sigE = sig when off).
    const double cap_e = double(t0_error_early_cap());
    const double dt0_e = t0e_mode == "all" ? dt0_any : (cap_e > 0.0 ? std::min(dt0_any, cap_e) : 0.0);
    auto sigE = [dt0_e](double s) { return dt0_e > 0.0 && s > 0.0 ? std::hypot(s, dt0_e) : s; };
    [[maybe_unused]] const double t0sigma  = cand.getWeights(1); // t0 sigma, in ns
    [[maybe_unused]] const double phys = cand.getWeights(2); // flag: real-collision count; see EventBuilder_factory.h

    // -- true-pile-up collision-instance separation ---------------------------
    // eventbuilder:trigger:store_coincident_list (on by default) appends
    // the per-candidate trigger_classes list of (time, stream) pairs for
    // every real collision within dt of t0, at weights[25+]. When the
    // parameter is off, or the candidate predates this feature,
    // coincident_times stays empty and coincidentSlot() always returns -1:
    // unchanged behavior.
    //
    // EventBuilderInfo (below) copies cand.getWeights() verbatim, so this
    // list already reaches every child. A consumer can match a kept
    // MCParticle's own time against it offline. What is added below is the
    // same match, baked into each kept hit's tracker or calo RawHitLink
    // weight (weight = generatorStatus + (slot+1)*1e6), using the same
    // label-in-weight convention as the rest of that code.
    std::vector<double> coincident_times;
    std::vector<int> coincident_stream;
    {
      const auto& w = cand.getWeights();
      if (w.size() > 25) {
        const int n = static_cast<int>(w[25]);
        for (int k = 0; k < n && 27 + 2 * k < static_cast<int>(w.size()); ++k) {
          coincident_times.push_back(w[26 + 2 * k]);
          coincident_stream.push_back(static_cast<int>(w[27 + 2 * k]));
        }
      }
    }
    // Nearest-TIME slot assignment is the wrong primary signal: during
    // real pileup, distinct collisions routinely land within dt of each
    // other (that is what makes them "coincident" at all), so "closest in
    // time" frequently picks a different collision than the one that
    // actually produced this hit's particle -- confirmed empirically,
    // ~12% of labelled links in true-pileup candidates decoded to a slot
    // whose trigger_classes entry did not match the hit's own class.
    // truthWeight already has `status` in hand at the point it needs a
    // slot, and coincident_stream already carries each candidate
    // collision's class -- match on THAT first (never assign a slot whose
    // class disagrees with the hit's own), and use nearest time only to
    // break a tie between two same-class collisions genuinely coincident
    // in this candidate (e.g. two ncdisq1 collisions overlapping). No
    // stream match at all means this particle's own collision was not
    // independently recognized as coincident (e.g. carried in only via
    // the wider mc_time_window gate, past dt) -- -1 (no slot) is the
    // honest answer, not a guess.
    auto coincidentSlot = [&](double t, int status) -> int {
      if (coincident_times.empty())
        return -1;
      const int stream = (status == 1) ? 0 : status / 1000;
      int best = -1;
      double best_d = 0.0;
      for (size_t k = 0; k < coincident_stream.size(); ++k) {
        if (coincident_stream[k] != stream)
          continue;
        const double d = std::abs(t - coincident_times[k]);
        if (best < 0 || d < best_d) {
          best_d = d;
          best   = int(k);
        }
      }
      return best;
    };

    // The per-hit truth label written into every RawHitLink weight:
    //
    //   weight = (slot+1)*1e6 + (generatorStatus & 0xFFFF)
    //
    // Two fields, nested, never overlapping. The low half is the generator
    // status (class band + native code, <= 35999 by construction); the high
    // half is which coincident collision this hit belongs to, offset by one
    // so a high half of exactly 0 unambiguously means "no matching
    // collision in this candidate's trigger_classes" (coincidentSlot
    // returned -1), never "slot 0". Decode: high = floor(weight/1e6); slot
    // = high - 1 if high > 0, else "no slot".
    //
    // The mask is a guard, not a transformation: DDG4 stores the generator
    // status in an unsigned short, so it cannot exceed 65535 anyway. Stating
    // it here means the packing declares the invariant it depends on rather
    // than inheriting it by luck -- if a future scheme widens the status, the
    // label truncates visibly instead of silently colliding with the slot.
    //
    // slot stays below 16: float32 holds integers exactly only to 2^24, and
    // 16*1e6 + 65535 is the last value that fits.
    checkConfig(); // idempotent; guarantees m_excluded_ranges is parsed before use below
    auto truthWeight = [&](int status, double ptime) -> float {
      // Slot is matched against the hit's TRUE class (coincidentSlot's own
      // stream match), before any scrubbing below -- an excluded particle
      // still really did come from a specific coincident collision, and
      // zeroing status first would make it look native-primary (stream 0)
      // instead of correctly finding no match.
      const int slot = coincidentSlot(ptime, status);
      // Scrub the label for a scoped, temporary EVGEN-contamination
      // mitigation -- see exclude_status_ranges's declaration comment.
      if (isExcludedStatus(status))
        status = 0;
      float w = static_cast<float>(status & 0xFFFF);
      // Packed as slot+1, not slot: 0 must mean "no slot" unambiguously.
      // With true pileup, coincidentSlot can now legitimately return -1 for
      // ONE hit in a candidate while another hit in the SAME candidate
      // matches slot 0 -- unlike before this session's fix, when -1 only
      // ever happened candidate-wide (empty trigger_classes), so slot 0
      // and "no slot" never needed to coexist in one candidate's hits.
      // Packing slot 0 as bare 0*1e6 would make it indistinguishable from
      // "no slot" on a per-hit basis; +1 removes the collision.
      assert(slot < 16 && "coincident slot exceeds float32-exact packing range");
      if (slot >= 0)
        w += static_cast<float>(slot + 1) * 1e6f;
      return w;
    };

    // -- adjacent-frame Si/B0 hits (cross-frame boundary recovery) -------------
    // Fetched once per parent from TimesliceBuffer_service. Keyed by
    // absolute frame number, so this works regardless of the order in which
    // frames were processed upstream.
    if (!m_ts_buffer)
      m_ts_buffer = GetApplication()->GetService<TimesliceBuffer_service>();
    const uint64_t parent_nr = parent.GetEventNumber();
    if (parent_nr != m_adjacent_parent) {
      m_adjacent_parent = parent_nr;
      m_adjacent.clear();
      checkConfig();
      const int32_t n_back = std::max(0, backward_frames());
      const int32_t n_fwd  = std::max(0, m_fwd_effective);
      for (int32_t d = -n_back; d <= n_fwd; ++d) {
        if (d == 0 || (d < 0 && parent_nr < static_cast<uint64_t>(-d)))
          continue;
        // A frame at or past the jana:nevents limit will never be produced;
        // skipping it here resolves the job tail from configuration instead
        // of making the last frame ride out the fetch timeout.
        if (d > 0 && m_nevents_limit > 0 && parent_nr + d >= m_nevents_limit)
          continue;
        TimesliceBuffer_service::Why why{};
        auto frame = m_ts_buffer->fetch(parent_nr + d, why);
        if (frame) {
          m_adjacent.push_back(std::move(*frame));
        } else if (why == TimesliceBuffer_service::Why::Timeout) {
          // An unresolved neighbour is only tolerable at the provable stream
          // tail, where the successor genuinely does not exist. Anywhere
          // else, proceeding without it would silently change this
          // candidate's recovered hits depending on machine load -- the
          // nondeterminism this subsystem exists to prevent -- so fail the
          // job loudly instead. Measured at the old silent 2 s timeout: the
          // MCParticle content of 109 of 391 child events changed between a
          // 1-thread and a 4-thread run of identical input.
          if (d > 0 && m_ts_buffer->nothingBeyond(parent_nr))
            continue; // stream tail: no successor was ever produced
          throw JException(
              "EventUnfolder: cross-frame fetch for frame %llu (parent %llu%+d) "
              "timed out while the pipeline was still producing frames. The "
              "recovered hits would depend on scheduling; refusing to emit "
              "nondeterministic physics. If this machine is genuinely this "
              "slow, raise the TimesliceBuffer fetch timeout.",
              static_cast<unsigned long long>(parent_nr + d),
              static_cast<unsigned long long>(parent_nr), d);
        }
      }
    }

    // -- calo raw-hit times, for the per-crossing truth (calDominant) ---------
    {
      const auto& xw = calCrossingWindows();
      if (std::any_of(xw.begin(), xw.end(), [](double w) { return w > 0.0; }) &&
          parent_nr != m_calraw_time_parent) {
        m_calraw_time_parent = parent_nr;
        m_calraw_time.assign(m_calhit_in().size(), {});
        for (size_t d = 0; d < m_calhit_in().size(); ++d)
          if (m_calhit_in().at(d) != nullptr && d < xw.size() && xw[d] > 0.0)
            for (const auto& h : *m_calhit_in().at(d))
              if (h.getRawHit().isAvailable())
                m_calraw_time[d][rawHitKey(h.getRawHit())] = h.getTime();
      }
    }

    // -- oracle membership (simulation only; see oracle_membership) -----------
    // Raw-hit keys, per detector, whose truth belongs to this candidate's
    // collision. Built only when the switch is on.
    const bool oracle = oracle_membership();
    int    o_stream = -1;
    double o_time   = 0.0;
    double o_dt     = 44.0;
    if (oracle) {
      for (size_t k = 0; k < coincident_times.size(); ++k)
        if (o_stream < 0 || std::abs(coincident_times[k] - t0) < std::abs(o_time - t0)) {
          o_time   = coincident_times[k];
          o_stream = coincident_stream[k];
        }
      if (m_frame_info_in() != nullptr && m_frame_info_in()->size() > 0) {
        const auto& fi = m_frame_info_in()->at(0).getWeights();
        if (fi.size() > 3 && fi[3] > 0.0)
          o_dt = fi[3];
      }
      if (cand.getWeights().size() <= 25 && !m_warned_oracle) {
        m_warned_oracle = true;
        jerr << "EventUnfolder: oracle_membership needs eventbuilder:trigger:store_coincident_list=1;"
                " without the collision list every child is empty" << jendl;
      }
    }
    auto isMember = [&](int status, double ptime) {
      if (o_stream < 0)
        return false;
      const int stream = (status == 1) ? 0 : status / 1000;
      return stream == o_stream && std::abs(ptime - o_time) < o_dt;
    };
    auto particleMember = [&](const edm4hep::MCParticle& p) {
      if (!p.isAvailable())
        return false;
      const auto [st, pt] = effectiveProvenance(p);
      return isMember(st, pt);
    };
    // Dominant contribution of the raw hit's crossing (calDominant), as its label.
    auto calSimMember = [&](const edm4hep::SimCalorimeterHit& sim, size_t d, uint64_t key) {
      return sim.isAvailable() && particleMember(calDominant(sim, d, calRawTime(d, key)));
    };
    std::vector<std::unordered_set<uint64_t>> o_trk(oracle ? m_link_in().size() : 0);
    for (size_t i = 0; i < o_trk.size(); ++i)
      if (m_link_in().at(i) != nullptr)
        for (const auto& l : *m_link_in().at(i))
          if (l.getTo().isAvailable() && particleMember(l.getTo().getParticle()))
            o_trk[i].insert(rawHitKey(l.getFrom()));
    std::vector<std::unordered_set<uint64_t>> o_shared(oracle ? m_tof_shared_link_in().size() : 0);
    for (size_t i = 0; i < o_shared.size(); ++i)
      if (m_tof_shared_link_in().at(i) != nullptr)
        for (const auto& l : *m_tof_shared_link_in().at(i))
          if (l.getTo().isAvailable() && particleMember(l.getTo().getParticle()))
            o_shared[i].insert(rawHitKey(l.getFrom()));
    std::vector<std::unordered_set<uint64_t>> o_cal(oracle ? m_calink_in().size() : 0);
    for (size_t i = 0; i < o_cal.size(); ++i)
      if (m_calink_in().at(i) != nullptr)
        for (const auto& l : *m_calink_in().at(i))
          if (calSimMember(l.getTo(), i, rawHitKey(l.getFrom())))
            o_cal[i].insert(rawHitKey(l.getFrom()));
    auto trkMember = [&](size_t det, const edm4eic::TrackerHit& h) {
      return det < o_trk.size() && h.getRawHit().isAvailable() &&
             o_trk[det].count(rawHitKey(h.getRawHit())) > 0;
    };

    // -- tracker RecHits: per-detector resolution-matched window ---------------
    // Fast detectors: a subset of the parent's current-frame collections,
    // windowed per-hit by that hit's own getTimeError(). Slow detectors:
    // owned clones, merging the current frame with the adjacent frames
    // above (hits from other frames cannot be subset references), windowed
    // the same way.
    //
    // Per-detector set of the RawTrackerHits behind this candidate's own
    // gated RecHits below. Used to gate the raw hits/links/associations
    // further down to just this candidate, instead of the whole frame; see
    // copyGatedByRawHit's comment.
    std::vector<std::unordered_set<uint64_t>> kept_raw(m_trk_in().size());

    // Adjacent-frame hits kept by this candidate, per detector, paired with
    // their buffered source. Their raw hit and truth link are rebuilt from
    // the buffer after the current-frame copies below, because their
    // originals died with the frame that produced them.
    std::vector<std::vector<std::pair<edm4eic::MutableTrackerHit,
                                      const TimesliceBuffer_service::SlowHit*>>>
        adj_rebuild(m_trk_in().size());

    std::vector<std::pair<double, double>> road_dirs; // (theta, phi) of this child's fast hits
    for (size_t det = 0; det < m_trk_in().size(); ++det) {
      auto& out = m_trk_out().at(det);
      const auto* in = m_trk_in().at(det);

      if (det < kNumFastDet) {
        // Owned clones, not a subset: fast-detector inputs are Timeslice-level
        // collections that are never written to the child tree. A subset
        // output would only store an unreadable <name>_objIdx reference to
        // them.
        if (in == nullptr)
          continue;
        // in holds the hits coincident with ANY candidate of the frame (see
        // m_trk_in_names); keep the ones in this candidate's own window.
        for (const auto& hit : *in) {
          const double w  = slowHitWindow(sig(double(hit.getTimeError())));
          const double we = earlyEdge(det, slowHitWindow(sigE(double(hit.getTimeError()))));
          const double dt = hit.getTime() - t0;
          if (oracle ? !trkMember(det, hit) : (dt < -we || dt > lateEdge(det, w)))
            continue;
          if (!inCollision(hit.getRawHit()))
            continue;
          out->push_back(hit.clone(true));
          kept_raw[det].insert(rawHitKey(hit.getRawHit()));
        }
        continue;
      }

      // svt_gate=road: directions of this child's own fast hits (filled above,
      // det < kNumFastDet), and the road test for SVT detectors (det 6-8).
      const bool is_svt = det < kNumFastDet + 3;
      if (is_svt && svt_gate() == "road" && road_dirs.empty())
        for (size_t f = 0; f < kNumFastDet; ++f)
          for (const auto& fh : *m_trk_out().at(f)) {
            const auto& q = fh.getPosition();
            road_dirs.emplace_back(std::atan2(std::hypot(q.x, q.y), q.z), std::atan2(q.y, q.x));
          }
      const bool road = is_svt && svt_gate() == "road";
      const double rdt = double(svt_road_dtheta()), rdp = double(svt_road_dphi());
      auto on_road = [&](const edm4eic::TrackerHit& h) {
        if (!road)
          return true;
        const auto& q = h.getPosition();
        const double th = std::atan2(std::hypot(q.x, q.y), q.z), ph = std::atan2(q.y, q.x);
        for (const auto& [ft, fp] : road_dirs) {
          double d = std::abs(ph - fp);
          if (d > M_PI)
            d = 2.0 * M_PI - d;
          if (std::abs(th - ft) < rdt && d < rdp)
            return true;
        }
        return false;
      };

      // (hit, source) pairs: source is null for current-frame hits, whose
      // raw hit / link / association copies are handled by the gated
      // whole-collection copies below. Adjacent-frame hits carry a pointer
      // to their buffered SlowHit instead, and get their own raw hit and
      // link rebuilt from it further down -- see adj_rebuild.
      std::vector<std::pair<edm4eic::MutableTrackerHit,
                            const TimesliceBuffer_service::SlowHit*>> merged;
      if (in != nullptr)
        for (const auto& hit : *in) {
          const double sigma = double(hit.getTimeError());
          const double w = slowHitWindow(sig(sigma));
          const double we = earlyEdge(det, slowHitWindow(sigE(sigma)));
          const double dt = hit.getTime() - t0;
          if ((oracle ? trkMember(det, hit) : (dt >= -we && dt <= lateEdge(det, w) && on_road(hit))) &&
              inCollision(hit.getRawHit())) {
            merged.emplace_back(hit.clone(), nullptr);
            kept_raw[det].insert(rawHitKey(hit.getRawHit()));
          }
        }
      // Adjacent-frame hits are cloned WITHOUT their relations
      // (cloneRelations=false), unlike the current-frame clone above. A
      // default hit.clone() keeps the relation pointing at the original
      // RawTrackerHit, which here lives in one of the m_adjacent frames.
      // m_adjacent is cleared and replaced (see above) as soon as the
      // unfolder moves to the next parent timeslice. If this child's
      // TrackerHit is still unwritten at that point, prepareForWrite()
      // later dereferences an already-destroyed RawTrackerHit and crashes.
      // The current-frame clone above does not have this problem: its
      // source collection (m_trk_in(), owned by the parent event) always
      // outlives this child.
      const size_t si = det - kNumFastDet;
      for (const auto& frame : m_adjacent)
        if (si < frame.size())
          for (const auto& sh : frame[si]) {
            const double sigma = double(sh.hit.getTimeError());
            const double w = slowHitWindow(sig(sigma));
            const double we = earlyEdge(det, slowHitWindow(sigE(sigma)));
            const double shift =
                double(int64_t(sh.frame) - int64_t(parent_nr)) * double(frame_shift_ns());
            const double dt = sh.hit.getTime() + shift - t0;
            // oracle_membership: frames are simulated independently, so a
            // neighbour frame's hit never belongs to this frame's collision.
            if (!oracle && dt >= -we && dt <= lateEdge(det, w) && on_road(sh.hit)) {
              auto h = sh.hit.clone(false);
              if (shift != 0.0)
                h.setTime(float(h.getTime() + shift));
              merged.emplace_back(h, &sh);
            }
          }
      std::sort(merged.begin(), merged.end(),
                [](const auto& a, const auto& b) {
                  return a.first.getTime() < b.first.getTime();
                });
      for (auto& [hit, src] : merged) {
        out->push_back(hit);
        if (src != nullptr)
          adj_rebuild[det].emplace_back(hit, src);
      }
    }

    // -- TOF Measurement2D (LGAD cluster hits): gated like the fast hits -------
    // Per-measurement time error is sqrt(covariance.zz) (loc0/loc1/time
    // ordering). Falls back to the 25 ps LGAD resolution when unset.
    // kept_shared collects the Shared-chain RawTrackerHits behind each kept
    // measurement's own hits; it gates the TOF Shared truth links below the
    // same way kept_raw gates the tracker links.
    std::vector<std::unordered_set<uint64_t>> kept_shared(m_meas_in().size());
    for (size_t d = 0; d < m_meas_in().size(); ++d) {
      auto& out = m_meas_out().at(d);
      const auto* in = m_meas_in().at(d);
      if (in == nullptr)
        continue;
      for (const auto& m : *in) {
        const double terr  = std::sqrt(std::max(0.0f, m.getCovariance().zz));
        const double sigma = terr > 0.0 ? terr : 0.025;
        const double win   = double(trk_nsigma_window()) * sig(sigma);
        const double wine  = earlyEdge(d, double(trk_nsigma_window()) * sigE(sigma));
        // The measurement time is the raw LGAD time; t0 is IP-aligned. Subtract
        // the straight-line flight r/c of the measurement's own hits (a
        // Measurement2D carries only local coordinates), as TimeAlignment does
        // for the fast hits: without it the 75 ps window missed the 2-6 ns
        // flight time and almost no TOF measurement reached a child.
        double r = 0.0;
        if (!m.getHits().empty()) {
          const auto& p = m.getHits()[0].getPosition();
          r = std::sqrt(double(p.x) * p.x + double(p.y) * p.y + double(p.z) * p.z);
        }
        const double dt    = m.getTime() - r * kInvC_ns_per_mm - t0;
        bool member = false;
        if (oracle)
          for (const auto& h : m.getHits())
            member = member || (d < o_shared.size() && h.getRawHit().isAvailable() &&
                                o_shared[d].count(rawHitKey(h.getRawHit())) > 0);
        // Clone, not a subset: same reason as the fast detectors above.
        bool in_coll = m.getHits().empty();
        for (const auto& h : m.getHits())
          in_coll = in_coll || inCollision(h.getRawHit());
        if ((oracle ? member : (dt >= -wine && dt <= lateEdge(d, win))) && in_coll) {
          out->push_back(m.clone(true));
          for (const auto& h : m.getHits())
            if (h.getRawHit().isAvailable())
              kept_shared[d].insert(rawHitKey(h.getRawHit()));
        }
      }
    }

    // The MCParticle gate, computed here because the sim-hit copies below
    // have to obey it too. Same value the MCParticle clone loop uses further
    // down; see its comment for why dt is a floor.
    float mc_win = mc_time_window();
    if (mc_win >= 0.0f && m_frame_info_in() != nullptr && m_frame_info_in()->size() > 0) {
      const auto& fi = m_frame_info_in()->at(0).getWeights();
      if (fi.size() > 3 && static_cast<float>(fi[3]) > mc_win)
        mc_win = static_cast<float>(fi[3]);
    }
    // True when a particle belongs to THIS candidate, by the same rule the
    // MCParticle clone loop applies.
    auto particleInGate = [&](double ptime) {
      return mc_win < 0.0f || std::abs(ptime - t0) <= mc_win;
    };

    // Child-local SimTrackerHit copies (eventbuilder:truth:simhits).
    // Keyed by the parent hit's (collectionID, index) so one sim hit backing
    // several kept raw hits is written once. The sim -> MCParticle relation
    // cannot be set here: the MCParticle clones (mcp_map) are made further
    // below, so each new hit records the parent particle index and is fixed
    // up right after that loop.
    //
    // A sim hit is written only when its MCParticle passes the gate, so the
    // child stays self-consistent: everything written belongs to this
    // candidate, and every sim hit resolves to a particle that is also
    // present. The alternative -- writing every sim hit and letting the gated
    // ones keep an unset relation -- produced collections that were mostly
    // unresolvable (about 90% for TOF/MPGD, whose particles are typically
    // produced hundreds of ns from t0), and widening the gate to fix that
    // pulled the whole frame's particle list into every candidate: 1.1 GB of
    // MCParticles per file to make 2.4% of them reachable.
    //
    // Ground truth does not depend on any of this. The per-hit label lives in
    // the RawHitLink weight and is written for every kept hit whether or not
    // its particle belongs to this candidate.
    std::unordered_map<uint64_t, edm4hep::MutableSimTrackerHit> simhit_map;
    std::vector<std::pair<edm4hep::MutableSimTrackerHit, uint32_t>> simhit_fixups;

    // -- raw hits / links / hit associations: gated to THIS candidate ----------
    // Gated per candidate, not copied whole-frame: see copyGatedByRawHit's
    // comment for why an ungated copy is wrong for a per-candidate consumer
    // (for example, GNN segmentation truth).
    copyGatedByRawHit(m_raw_in(), m_raw_out(), kept_raw,
                       [](const auto& h) -> const edm4eic::RawTrackerHit& { return h; });
    // Tracker RawHitAssociations are cloned in their own loop AFTER the
    // links loop below (they need its simhit_map) — see that loop's comment.
    // Links use an explicit loop instead of copyGatedByRawHit, because the
    // clone's weight is overwritten with the sim particle's
    // generatorStatus. Reason: the link's `to` (SimTrackerHit) relation
    // points into the parent frame's SimTrackerHit collection, which is
    // never written to the child tree. The link->simHit->MCParticle chain
    // that turns a hit into a signal/background label cannot be resolved
    // offline, so the label is baked into the weight here instead, while
    // the whole chain is still in memory. (Formerly this lived on the
    // tracker RawHitAssociations, now retired — RawHitLink is the single
    // truth-label carrier for the tracker family.)
    //
    // generatorStatus encodes provenance (assigned at generation time):
    //   < 10000   machine background / native (bkg sub-bands at 2000-6999)
    //   >= 10000  physics classes, one 1000-wide band per class (base =
    //             10000 + class_index*1000, max 35999). A wider,
    //             10000-wide-per-class layout with 1000-wide same-class
    //             pile-up instance sub-bands is designed (rewrite_status.py
    //             in the production repo) but not live: SBM's merged output
    //             format blocks that rewrite today, so every real status is
    //             instance 1 of the 1000-wide layout above.
    // The original weight is always 1.0 (from SiliconTrackerDigi), so
    // nothing is lost by overwriting it. Offline, join a link to a RecHit
    // by rawHit (`from`) ObjectID (collectionID, index) equality; the
    // clone keeps that relation.
    for (size_t i = 0; i < m_link_out().size(); ++i) {
      if (i >= m_link_in().size() || m_link_in().at(i) == nullptr || i >= kept_raw.size())
        continue;
      const auto& keep = kept_raw[i];
      for (const auto& l : *m_link_in().at(i)) {
        if (keep.count(rawHitKey(l.getFrom())) == 0)
          continue;
        auto clone = l.clone(true);
        const auto sim = l.getTo();
        // Give this child its own SimTrackerHit copy and re-point the link
        // at it, so the truth chain resolves offline AND ActsToTracks (which
        // walks link -> simHit -> particle) lands on the child's own
        // MCParticles. Deduplicated per detector — one sim hit can back
        // several kept raw hits. When no child-local copy exists (simhits
        // off, or the particle is outside the mc_time_window gate), the `to`
        // relation is CLEARED instead of left pointing at the parent frame:
        // a frame-level ref serializes as (name-hash, frame index) and would
        // silently mis-resolve against the child's same-named collections —
        // the exact corruption that once made 37.6% of CKF association
        // targets decode as neutral particles. The weight below carries the
        // per-hit label either way.
        bool repointed = false;
        if (simhits() && sim.isAvailable() && i < m_simhit_out().size() &&
            sim.getParticle().isAvailable() &&
            particleInGate(double(sim.getParticle().getTime()))) {
          const uint64_t skey = (static_cast<uint64_t>(sim.getObjectID().collectionID) << 32) |
                                static_cast<uint32_t>(sim.getObjectID().index);
          auto it = simhit_map.find(skey);
          if (it == simhit_map.end()) {
            auto newSim = sim.clone(false); // relations re-set below, not carried
            if (sim.getParticle().isAvailable())
              simhit_fixups.emplace_back(
                  newSim, static_cast<uint32_t>(sim.getParticle().getObjectID().index));
            m_simhit_out().at(i)->push_back(newSim);
            it = simhit_map.emplace(skey, newSim).first;
          }
          clone.setTo(it->second);
          repointed = true;
        }
        if (!repointed)
          clone.setTo(edm4hep::SimTrackerHit::makeEmpty());
        if (sim.isAvailable() && sim.getParticle().isAvailable()) {
          // Secondaries inherit their first labelled ancestor's
          // (status, time) -- see effectiveProvenance(). The weight is the
          // provenance label; the sim -> particle chain written above still
          // points at the actual (possibly status-0) particle.
          const auto [est, etime] = effectiveProvenance(sim.getParticle());
          clone.setWeight(truthWeight(est, etime));
        }
        m_link_out().at(i)->push_back(clone);
      }
    }

    // -- TOF Shared-chain truth links: gated to THIS candidate ------------------
    // Same treatment as the tracker links above, but gated by kept_shared
    // (the raw hits behind this candidate's own gated Measurement2D) and
    // deduplicating sim copies into the *SharedSimHits collections. These
    // links are what let ActsToTracks truth-match TOF measurements; the
    // plain-chain TOF links above stay the GNN's per-hit truth. See
    // m_tof_shared_link_in_names for the two-chain picture.
    std::unordered_map<uint64_t, edm4hep::MutableSimTrackerHit> shared_simhit_map;
    for (size_t i = 0; i < m_tof_shared_link_out().size(); ++i) {
      if (i >= m_tof_shared_link_in().size() || m_tof_shared_link_in().at(i) == nullptr ||
          i >= kept_shared.size())
        continue;
      const auto& keep = kept_shared[i];
      for (const auto& l : *m_tof_shared_link_in().at(i)) {
        if (keep.count(rawHitKey(l.getFrom())) == 0)
          continue;
        auto clone = l.clone(true);
        const auto sim = l.getTo();
        bool repointed = false;
        if (simhits() && sim.isAvailable() && i < m_tof_shared_simhit_out().size() &&
            sim.getParticle().isAvailable() &&
            particleInGate(double(sim.getParticle().getTime()))) {
          const uint64_t skey = (static_cast<uint64_t>(sim.getObjectID().collectionID) << 32) |
                                static_cast<uint32_t>(sim.getObjectID().index);
          auto it = shared_simhit_map.find(skey);
          if (it == shared_simhit_map.end()) {
            auto newSim = sim.clone(false); // relations re-set below, not carried
            if (sim.getParticle().isAvailable())
              simhit_fixups.emplace_back(
                  newSim, static_cast<uint32_t>(sim.getParticle().getObjectID().index));
            m_tof_shared_simhit_out().at(i)->push_back(newSim);
            it = shared_simhit_map.emplace(skey, newSim).first;
          }
          clone.setTo(it->second);
          repointed = true;
        }
        if (!repointed)
          clone.setTo(edm4hep::SimTrackerHit::makeEmpty());
        if (sim.isAvailable() && sim.getParticle().isAvailable()) {
          const auto [est, etime] = effectiveProvenance(sim.getParticle());
          clone.setWeight(truthWeight(est, etime));
        }
        m_tof_shared_link_out().at(i)->push_back(clone);
      }
    }

    // -- adjacent-frame hits: rebuild raw hit + truth link from the buffer ----
    // Cross-frame recovery hands the unfolder a bare RecHit: its rawHit
    // relation, and the link chain behind it, belong to a frame that is
    // already gone (see the cloneRelations=false comment above). Left alone,
    // these hits reach the child event with rawHit index -1 and no link, so
    // they carry no class label at all -- 20-30% of silicon hits at low
    // background, ~50-67% at high background, and the fraction moves with
    // forward_frames, which made it look like a background-correlated
    // detector dropout. TimesliceBuffer_service resolves the truth at
    // deposit time instead and carries it here, so the child gets a real
    // RawTrackerHit to point at plus a link with the usual
    // generatorStatus(+slot) weight. Offline decoding is then identical for
    // current-frame and adjacent-frame hits.
    //
    // With eventbuilder:truth:simhits on, the sim hit and its MCParticle
    // are buffered too, so the full link -> SimTrackerHit -> MCParticle chain
    // resolves for adjacent-frame hits as well. Both objects belong to a frame
    // that no longer exists, so the child gets its own copies: the sim hit
    // joins this detector's *SimHits collection and the particle is appended
    // to the child's MCParticles. Appending is safe because a neighbouring
    // frame's MCParticles are disjoint from this frame's, so they cannot
    // collide with the gated clones made further below.
    //
    // The particle is cloned without relations: its parents and daughters
    // live in the dead frame. Kinematics, PDG and generatorStatus survive;
    // lineage does not.
    // Keyed by (source frame, object index): podio indices restart every
    // frame, so keying on the index alone silently attaches a backward
    // neighbour's particle to a forward neighbour's hit.
    std::map<std::pair<uint64_t, uint64_t>, edm4hep::MutableSimTrackerHit> adj_sim;
    std::map<std::pair<uint64_t, uint32_t>, edm4hep::MutableMCParticle>    adj_mcp;
    for (size_t det = 0; det < adj_rebuild.size(); ++det) {
      if (det >= m_raw_out().size() || det >= m_link_out().size())
        continue;
      for (auto& [hit, src] : adj_rebuild[det]) {
        if (!src->has_raw)
          continue;
        auto raw = src->raw.clone(false);
        m_raw_out().at(det)->push_back(raw);
        hit.setRawHit(raw);
        if (!src->has_truth)
          continue;
        auto link = m_link_out().at(det)->create();
        link.setFrom(raw);
        // frame_shift_ns: the particle time moves with its hit (see the gate above).
        const double ptime =
            double(src->ptime) + double(int64_t(src->frame) - int64_t(parent_nr)) * double(frame_shift_ns());
        link.setWeight(truthWeight(static_cast<int>(src->status), ptime));

        // Same gate as the current-frame path: only particles belonging to
        // this candidate are written, so the child stays self-consistent.
        // The link weight above already carries this hit's label either way.
        if (!simhits() || !src->has_sim || det >= m_simhit_out().size() ||
            !src->has_particle || !particleInGate(ptime))
          continue;
        const auto skey = std::make_pair(src->frame, src->sim_key);
        auto sit = adj_sim.find(skey);
        if (sit == adj_sim.end()) {
          auto newSim = src->sim.clone(false);
          if (src->has_particle) {
            const auto pkey = std::make_pair(src->frame, src->mcp_key);
            auto pit = adj_mcp.find(pkey);
            if (pit == adj_mcp.end()) {
              auto newMcp = src->particle.clone(false);
              m_mcparticles_out()->push_back(newMcp);
              pit = adj_mcp.emplace(pkey, newMcp).first;
            }
            newSim.setParticle(pit->second);
          }
          m_simhit_out().at(det)->push_back(newSim);
          sit = adj_sim.emplace(skey, newSim).first;
        }
        link.setTo(sit->second);
      }
    }

    // -- calo hits + per-hit truth: gated to THIS candidate --------------------
    // Mirrors the tracker block above, at the hit level. Hits are time-gated
    // inline, with cal_nsigma_window/cal_late_nsigma_window_asym, since no
    // coincidence factory exists for raw CalorimeterHit. Clusters (further
    // down) are a different channel, gated upstream by CalTimeCoincidence
    // instead; see cal_nsigma_window's comment above. Associations are keyed
    // on the gated hits' rawHit ObjectIDs and cloned with the same
    // label-in-weight convention as the tracker links.
    //
    // One calo-specific case: a SimCalorimeterHit can mix energy deposits
    // from several particles in one cell (contributions). The label is
    // taken from the highest-energy contribution's particle, since that
    // particle dominates the cell.
    std::vector<std::unordered_set<uint64_t>> kept_calraw(m_calhit_in().size());
    for (size_t d = 0; d < m_calhit_in().size(); ++d) {
      auto& out = m_calhit_out().at(d);
      const auto* in = m_calhit_in().at(d);
      if (in == nullptr)
        continue;
      for (const auto& hit : *in) {
        const double terr  = m_cal_terr.sigma(m_calhit_in_names[d], hit.getTimeError(), hit.getEnergy());
        // Guard sigma <= 0: fall back to 1 ns, a calo-scale width, instead
        // of gating the whole family away.
        const double sigma = std::clamp(terr > 0.0 ? terr : 1.0, double(cal_sigma_floor()),
                                        double(cal_sigma_cap()));
        const double win   = double(cal_nsigma_window()) * sig(sigma);
        const auto&  pos   = hit.getPosition();
        const double r     = std::sqrt(double(pos.x) * pos.x + double(pos.y) * pos.y + double(pos.z) * pos.z);
        const double dt    = hit.getTime() - (cal_propagate() ? r * kInvC_ns_per_mm : 0.0) -
                             m_cal_toff.offset(m_calhit_in_names[d], hit.getEnergy()) - t0;
        const bool keep =
            oracle ? (d < o_cal.size() && hit.getRawHit().isAvailable() &&
                      o_cal[d].count(rawHitKey(hit.getRawHit())) > 0)
                   : (dt >= -win && dt <= win + double(cal_late_nsigma_window_asym()) * sigma);
        if (keep && inCollision(hit.getRawHit())) {
          out->push_back(hit.clone(true));
          if (hit.getRawHit().isAvailable())
            kept_calraw[d].insert(rawHitKey(hit.getRawHit()));
        }
      }
    }
    // Calo truth links: THE per-hit calo label, same convention as the
    // tracker *RawHitLinks. A SimCalorimeterHit can mix deposits from several
    // particles in one cell, so the label is taken from the highest-energy
    // contribution's particle, which dominates the cell.
    for (size_t i = 0; i < m_calink_out().size(); ++i) {
      if (i >= m_calink_in().size() || m_calink_in().at(i) == nullptr || i >= kept_calraw.size())
        continue;
      const auto& keep = kept_calraw[i];
      for (const auto& l : *m_calink_in().at(i)) {
        if (keep.count(rawHitKey(l.getFrom())) == 0)
          continue;
        auto clone = l.clone(true);
        const auto sim = l.getTo();
        if (sim.isAvailable()) {
          // Dominant contribution of this raw hit's crossing (whole frame
          // without a crossing window). Secondaries inherit their first
          // labelled ancestor's (status, time) -- see effectiveProvenance().
          // Status and time always describe the same particle, so slot and
          // label agree.
          const auto best = calDominant(sim, i, calRawTime(i, rawHitKey(l.getFrom())));
          if (best.isAvailable()) {
            const auto [status, leading_t] = effectiveProvenance(best);
            clone.setWeight(truthWeight(status, leading_t));
          }
        }
        m_calink_out().at(i)->push_back(clone);
      }
    }

    if (debug_gating()) {
      for (size_t d = 0; d < m_trk_in_names.size(); ++d) {
        const auto* tin = d < m_trk_in().size() ? m_trk_in().at(d) : nullptr;
        const auto* rin = d < m_raw_in().size() ? m_raw_in().at(d) : nullptr;
        const auto* lin = d < m_link_in().size() ? m_link_in().at(d) : nullptr;
        // kept_raw[d].size() is omitted: it always equals raw_out below,
        // so printing both would be redundant.
        jout << "[eb:gating] cand=" << child_idx << " det=" << m_trk_in_names[d]
             << " trk_in=" << (tin ? std::to_string(tin->size()) : "null")
             << " trk_out=" << m_trk_out().at(d)->size()
             << " raw_in=" << (rin ? std::to_string(rin->size()) : "null")
             << " raw_out=" << m_raw_out().at(d)->size()
             << " link_in=" << (lin ? std::to_string(lin->size()) : "null")
             << " link_out=" << m_link_out().at(d)->size() << jendl;
      }
      for (size_t d = 0; d < m_calhit_in_names.size(); ++d) {
        const auto* hin = d < m_calhit_in().size() ? m_calhit_in().at(d) : nullptr;
        const auto* lin = d < m_calink_in().size() ? m_calink_in().at(d) : nullptr;
        // kept_calraw[d].size() is omitted: it always equals hit_out, so
        // printing both would be redundant.
        jout << "[eb:gating] cand=" << child_idx << " det=" << m_calhit_in_names[d]
             << " hit_in=" << (hin ? std::to_string(hin->size()) : "null")
             << " hit_out=" << m_calhit_out().at(d)->size()
             << " link_in=" << (lin ? std::to_string(lin->size()) : "null")
             << " link_out=" << m_calink_out().at(d)->size() << jendl;
      }
    }

    // -- TimeAlign/TimeCoinc debug pass-through (full, ungated) ----------------
    copyAll(m_trk_in(), m_trk_align_out());
    copyAll(m_clu_in(), m_clu_align_out());
    copyAll(m_slow_align_in(), m_slow_align_out());

    // -- candidate-list debug pass-through -------------------------------------
    m_candidates_filtered_out()->setSubsetCollection(true);
    for (const auto& c : *m_candidates_in())
      m_candidates_filtered_out()->push_back(c);

    m_candidates_raw_out()->setSubsetCollection(true);
    if (m_candidates_raw_in() != nullptr)
      for (const auto& c : *m_candidates_raw_in())
        m_candidates_raw_out()->push_back(c);

    // -- MC particles: truth bookkeeping, gated around t0 (see mc_time_window) -
    // Runs before the calo block below, which needs this loop's
    // old-index-to-local-clone map to remap MCRecoClusterParticleAssociation.sim.
    // Floor the gate at this frame's own coincidence window dt
    // (EventBuilderFrameInfo weights[3]). flag/trigger_classes count every
    // real collision within +-dt of t0, so a narrower particle gate would
    // drop the products of a collision the candidate is credited with. dt is
    // derived per frame from the measured hit resolution, while
    // mc_time_window is a fixed number — without this floor the invariant
    // holds only by coincidence for the current detector mix.
    // mc_win / particleInGate are computed once, further up, because the
    // sim-hit copies obey the same gate.
    std::unordered_map<uint32_t, edm4hep::MutableMCParticle> mcp_map;
    for (const auto& mcp : *m_mcparticles_in()) {
      if (!particleInGate(double(mcp.getTime())))
        continue;
      // clone WITHOUT relations: clone(true) kept parents/daughters
      // ObjectIDs pointing at the PARENT frame's MCParticles. Serialized,
      // such a ref is (name-hash, parent-frame index); the child's own
      // "MCParticles" wins the name-hash lookup and the parent-sized index
      // then lands OUT OF RANGE in the gated (smaller) collection —
      // podio's setReferences crashes on it, which made every child tree
      // unreadable through podio (podio-dump segfaulted on entry 0; only
      // raw-branch uproot access ever worked). Same trap as the CKF
      // association fix above; relations are re-linked child-locally below.
      auto newMcp = mcp.clone(false);
      m_mcparticles_out()->push_back(newMcp);
      mcp_map.emplace(static_cast<uint32_t>(mcp.getObjectID().index), newMcp);
    }
    // Second pass: re-link parents/daughters AMONG THE KEPT clones, so the
    // in-gate genealogy survives. A relation to a gated-out (or foreign-
    // collection) particle is dropped — unset, not dangling — the same
    // policy the sim-hit particle relation uses below.
    const auto mcp_src_coll_id = m_mcparticles_in()->getID();
    for (const auto& mcp : *m_mcparticles_in()) {
      const auto it = mcp_map.find(static_cast<uint32_t>(mcp.getObjectID().index));
      if (it == mcp_map.end())
        continue;
      for (const auto& par : mcp.getParents()) {
        if (!par.isAvailable() || par.getObjectID().collectionID != mcp_src_coll_id)
          continue;
        const auto pit = mcp_map.find(static_cast<uint32_t>(par.getObjectID().index));
        if (pit != mcp_map.end())
          it->second.addToParents(pit->second);
      }
      for (const auto& dau : mcp.getDaughters()) {
        if (!dau.isAvailable() || dau.getObjectID().collectionID != mcp_src_coll_id)
          continue;
        const auto dit = mcp_map.find(static_cast<uint32_t>(dau.getObjectID().index));
        if (dit != mcp_map.end())
          it->second.addToDaughters(dit->second);
      }
    }

    // Now that this child's MCParticles exist, complete the sim-hit chain
    // (simhits only). A hit whose particle fell outside the
    // mc_time_window gate keeps an unset relation rather than a dangling one.
    for (auto& [newSim, parent_idx] : simhit_fixups) {
      auto mit = mcp_map.find(parent_idx);
      if (mit != mcp_map.end())
        newSim.setParticle(mit->second);
    }

    // -- calo clusters + matched cluster->particle associations ----------------
    // Owned clones, not subset references. Unlike tracks, which are
    // recomputed per candidate by the ACTS chain, calo clusters are computed
    // once at the Timeslice/frame level. A subset output would store only
    // an ObjectID reference into that frame-level collection, so
    // .energy/.position/.time and so on would never appear in the child
    // PhysicsEvent tree, and downstream calo efficiency/purity checks (which
    // read the child tree alone) would see nothing. This clones instead,
    // the same way as MCParticles above. cin holds the clusters coincident
    // with ANY candidate of the frame (and above the energy floor); keep the
    // ones in this candidate's own window, as CalTimeCoincidence defines it:
    // -n sigma .. +(n + late) sigma around t0.
    const auto [clu_n, clu_late] = calWindow();
    for (size_t cd = 0; cd < m_clu_in().size(); ++cd) {
      auto& cout = m_clu_out().at(cd);
      auto& aout = m_cluasso_out().at(cd);
      const auto* cin = m_clu_in().at(cd);
      if (cin == nullptr) continue; // optional input; e.g. FEMC has no plugin yet
      // Keyed by (energy, position), not by ObjectID index: cin holds the
      // time-aligned CLONES of the frame clusters, re-sorted by time in
      // TimeAlignment, while each association points into the original
      // *ClusterFrame collection, so indices do not correspond. A clone keeps
      // energy and position exactly.
      const auto ckey = [](const auto& c) {
        return std::array<float, 4>{c.getEnergy(), c.getPosition().x, c.getPosition().y,
                                    c.getPosition().z};
      };
      std::map<std::array<float, 4>, edm4eic::MutableCluster> included;
      const auto* ain = (cd < m_cluasso_in().size()) ? m_cluasso_in().at(cd) : nullptr;
      // oracle_membership: (largest association weight, member) per cluster.
      std::map<std::array<float, 4>, std::pair<float, bool>> o_clu;
      if (oracle && ain != nullptr)
        for (const auto& as : *ain) {
          if (!as.getRec().isAvailable())
            continue;
          auto& [bw, mem] = o_clu.try_emplace(ckey(as.getRec()), -1.0F, false).first->second;
          if (as.getWeight() > bw) {
            bw  = as.getWeight();
            mem = particleMember(as.getSim());
          }
        }
      for (const auto& clu : *cin) {
        // sigma floor in quadrature, as in CalTimeCoincidence (sigma_floor)
        const double sigma_raw = double(clu.getTimeError());
        const double s_el  = sigma_raw > 0.0 ? std::hypot(sigma_raw, m_cal_sigma_floor) : 0.0;
        // t0 error (t0_error_in_gates clusters or all) on the symmetric part only
        const double sigma = dt0_clu > 0.0 && s_el > 0.0 ? std::hypot(s_el, dt0_clu) : s_el;
        const double dt    = double(clu.getTime()) - t0;
        if (oracle) {
          const auto it = o_clu.find(ckey(clu));
          if (it == o_clu.end() || !it->second.second)
            continue;
        } else if (!(sigma > 0.0) || dt < -clu_n * sigma || dt > clu_n * sigma + clu_late * s_el)
          continue;
        if (!clusterInCollision(clu))
          continue;
        auto newClu = clu.clone(false);
        cout->push_back(newClu);
        included.emplace(ckey(clu), newClu);
      }
      if (ain == nullptr) continue;
      for (const auto& as : *ain) {
        if (!as.getRec().isAvailable()) continue;
        const auto cit = included.find(ckey(as.getRec()));
        if (cit == included.end()) continue; // cluster gated out above
        const auto mit = mcp_map.find(static_cast<uint32_t>(as.getSim().getObjectID().index));
        if (mit == mcp_map.end()) continue; // truth particle gated out (mc_time_window)
        auto newAs = as.clone(false);
        newAs.setRec(cit->second);
        newAs.setSim(mit->second);
        aout->push_back(newAs);
      }
    }

    // -- child headers (EventHeader / TimesliceHeader / EventBuilderInfo) ------
    // Deterministic numbering: with nthreads > 1, parent frames can reach the
    // unfolder out of order, so a running counter would not be reproducible
    // between runs. This encodes (frame, candidate) instead, and assumes
    // fewer than 1000 candidates per frame. Warn loudly if that assumption
    // ever breaks, since a 1000th candidate would collide with the next
    // frame's numbering with no other sign of error.
    if (child_idx >= 1000 && !m_warned_candidate_overflow) {
      m_warned_candidate_overflow = true;
      jerr << "EventUnfolder: frame " << parent_nr << " has >= 1000 candidates — "
           << "child eventNumber encoding (frame*1000+idx) is no longer unique; "
           << "tighten the trigger (eventbuilder:topology:threshold / "
              "eventbuilder:trigger:p_fake)" << jendl;
    }
    const uint64_t child_event_nr = parent_nr * 1000 + static_cast<uint64_t>(child_idx);
    child.SetEventNumber(child_event_nr);
    child.SetRunNumber(parent.GetRunNumber());

    // EventHeader: the child's own header, STANDARD edm4hep semantics only.
    edm4hep::MutableEventHeader hdr;
    hdr.setRunNumber(parent.GetRunNumber());
    hdr.setEventNumber(child_event_nr);
    hdr.setTimeStamp(static_cast<uint64_t>(std::llround(t0 * 1000.0))); // t0 in ps
    hdr.setWeight(1.0); // standard event weight; eventbuilder data is in EventBuilderInfo instead
    m_child_header_out()->push_back(hdr);

    // EventBuilderInfo: copies the candidate's full weights list verbatim
    // (see the layout comment above EventBuilder_factory::emitCandidate).
    // Nothing is appended: the old trailing candidate-count entry was
    // retired (redundant with the eventNumber = frame*1000 + candidate
    // encoding every consumer already derives it from).
    edm4hep::MutableEventHeader info;
    info.setRunNumber(parent.GetRunNumber());
    info.setEventNumber(child_event_nr);
    info.setTimeStamp(static_cast<uint64_t>(std::llround(t0 * 1000.0))); // t0 in ps
    std::vector<double> info_w(cand.getWeights().begin(), cand.getWeights().end());
    if (m_split_cur > 0 && info_w.size() > 3) {
      // this collision's truth: real when it matches a credited collision
      const double tm = m_split_truth.at(size_t(m_split_cur - 1));
      info_w[2]       = tm > -1e8 ? 1.0 : 0.0; // FLAG
      info_w[3]       = tm;                    // MC_T
    }
    for (const auto w : info_w)
      info.addToWeights(w);
    m_info_out()->push_back(info);
    unpackTriggerExplanation(t0);

    // EventBuilderFrameInfo: the parent frame's frame-constant record (see
    // EventBuilder_factory::emitFrameInfo for the layout), copied onto this
    // child with eventNumber = frame*1000 so offline readers recover the
    // join key as eventNumber/1000 on both sides.
    if (m_frame_info_in() != nullptr && m_frame_info_in()->size() > 0) {
      edm4hep::MutableEventHeader fi;
      fi.setRunNumber(parent.GetRunNumber());
      fi.setEventNumber(parent_nr * 1000);
      for (const auto w : m_frame_info_in()->at(0).getWeights())
        fi.addToWeights(w);
      m_frame_info_out()->push_back(fi);
    }

    // Copy the frame-level GNN prefilter scores onto this child (owned clone,
    // cross-level). One frame → one score vector, replicated per child so it
    // is trivially usable in flat per-event offline cuts. Empty when the
    // prefilter did not run (no model) — the collection is still created.
    if (m_scores_in() != nullptr && m_scores_in()->size() > 0) {
      edm4hep::MutableEventHeader sc;
      sc.setRunNumber(parent.GetRunNumber());
      sc.setEventNumber(child_event_nr);
      for (const auto w : m_scores_in()->at(0).getWeights())
        sc.addToWeights(w);
      m_scores_out()->push_back(sc);
    }

    // Same copy, for the two raw aux outputs (see m_lambda_k_in's comment
    // above); empty unless eventbuilder:prefilter:store_aux_outputs is on.
    if (m_lambda_k_in() != nullptr && m_lambda_k_in()->size() > 0) {
      edm4hep::MutableEventHeader lk;
      lk.setRunNumber(parent.GetRunNumber());
      lk.setEventNumber(child_event_nr);
      for (const auto w : m_lambda_k_in()->at(0).getWeights())
        lk.addToWeights(w);
      m_lambda_k_out()->push_back(lk);
    }
    if (m_seg_logits_in() != nullptr && m_seg_logits_in()->size() > 0) {
      edm4hep::MutableEventHeader sl;
      sl.setRunNumber(parent.GetRunNumber());
      sl.setEventNumber(child_event_nr);
      for (const auto w : m_seg_logits_in()->at(0).getWeights())
        sl.addToWeights(w);
      m_seg_logits_out()->push_back(sl);
    }

    // TimesliceHeader: the parent time-frame's header, for provenance.
    if (m_event_header_in() != nullptr && m_event_header_in()->size() > 0) {
      m_timeslice_header_out()->setSubsetCollection(true);
      m_timeslice_header_out()->push_back(m_event_header_in()->at(0));
    }

    if (child_idx == n_cand - 1)
      return Result::NextChildNextParent;
    return Result::NextChildKeepParent;
  }

  // Copy every element of each input collection into the matching output subset
  // collection (guarding against missing optional inputs).
  template <typename InVec, typename OutVec>
  void copyAll(const InVec& in, OutVec& out) {
    for (size_t i = 0; i < out.size(); ++i) {
      out.at(i)->setSubsetCollection(true);
      if (i >= in.size() || in.at(i) == nullptr)
        continue;
      for (const auto& elem : *in.at(i))
        out.at(i)->push_back(elem);
    }
  }

  // Identity key for a raw hit (collectionID plus index), for the kept-hit

  // -- split=time state and helpers (see Unfold) -------------------------------
  int m_split_cand = 0, m_split_k = 0, m_split_n = 1;
  int m_split_cur  = 0; // collision being built, 0 = every hit
  std::unordered_map<uint64_t, int> m_split_slot; // raw hit key -> collision (0 = none)
  std::vector<double> m_split_time, m_split_truth;
  std::vector<int>    m_split_nhits;
  std::vector<std::array<double, 5>> m_split_comp; // per collision: TOF, MPGD, B0, calo hits, calo energy

  template <typename RawT> bool inCollision(const RawT& raw) const {
    if (m_split_cur == 0 || !raw.isAvailable())
      return true;
    const auto it = m_split_slot.find(rawHitKey(raw));
    return it == m_split_slot.end() || it->second == m_split_cur;
  }
  bool clusterInCollision(const edm4eic::Cluster& clu) const {
    if (m_split_cur == 0)
      return true;
    std::map<int, int> votes;
    for (const auto& h : clu.getHits())
      if (h.getRawHit().isAvailable())
        if (const auto it = m_split_slot.find(rawHitKey(h.getRawHit())); it != m_split_slot.end())
          ++votes[it->second];
    if (votes.empty())
      return true;
    const auto best = std::max_element(votes.begin(), votes.end(),
                                       [](const auto& a, const auto& b) { return a.second < b.second; });
    return best->first == m_split_cur;
  }

  // Group the built child's TOF/MPGD/B0 and calorimeter hits into collisions.
  std::unique_ptr<CandidateGNN_factory> m_split_gnn; // split=gnn: the model, run on candidates

  void planSplit(int cand_idx, uint64_t event_nr) {
    m_split_slot.clear();
    m_split_time.clear();
    m_split_truth.clear();
    m_split_nhits.clear();
    m_split_n = 1;
    const auto cw = m_candidates_in()->at(cand_idx).getWeights();
    const double t0 = cw[0];
    std::vector<double> t, sg, en;
    std::vector<uint64_t> key;
    std::vector<int> sys; // 0 TOF, 1 MPGD, 2 B0, 3 calo
    m_split_comp.clear();
    if (!eicrecon::eb::CandidateGNNGate::triggerPasses(std::vector<double>(cw.begin(), cw.end())))
      return; // the trigger rejected it: dropped downstream, not worth splitting
    // the candidate's hits in the GNN's flattened order (CandidateGNN_factory)
    static CandidateGNN_factory names; // only its collection lists
    std::vector<const edm4eic::TrackerHitCollection*>     trk;
    std::vector<const edm4eic::CalorimeterHitCollection*> calo;
    std::vector<char> timed; // usable by split=time (not SVT)
    for (size_t c = 0; c < CandidateGNN_factory::kNumTrk; ++c) {
      const auto it = std::find(m_trk_out_names.begin(), m_trk_out_names.end(), names.m_trk_names[c]);
      const size_t det = size_t(it - m_trk_out_names.begin());
      trk.push_back(it == m_trk_out_names.end() ? nullptr : m_trk_out().at(det).get());
      if (trk.back() == nullptr)
        continue;
      for (const auto& h : *trk.back()) {
        t.push_back(double(h.getTime()) - t0);
        sg.push_back(h.getTimeError() > 0 ? double(h.getTimeError()) : 1.0);
        key.push_back(h.getRawHit().isAvailable() ? rawHitKey(h.getRawHit()) : 0);
        sys.push_back(det < 2 ? 0 : det < kNumFastDet ? 1 : 2);
        en.push_back(0.0);
        timed.push_back(det < kNumFastDet || det >= kNumFastDet + 3);
      }
    }
    for (const auto& name : names.m_calo_names) {
      const auto it = std::find(m_calhit_out_names.begin(), m_calhit_out_names.end(), name);
      const size_t d = size_t(it - m_calhit_out_names.begin());
      calo.push_back(it == m_calhit_out_names.end() ? nullptr : m_calhit_out().at(d).get());
      if (calo.back() == nullptr)
        continue;
      for (const auto& h : *calo.back()) {
        const auto& p  = h.getPosition();
        const double r = std::sqrt(double(p.x) * p.x + double(p.y) * p.y + double(p.z) * p.z);
        const double te = m_cal_terr.sigma(m_calhit_in_names[d], h.getTimeError(), h.getEnergy());
        t.push_back(double(h.getTime()) - (cal_propagate() ? r * kInvC_ns_per_mm : 0.0) -
                    m_cal_toff.offset(m_calhit_in_names[d], h.getEnergy()) - t0);
        sg.push_back(std::clamp(te > 0.0 ? te : 1.0, 0.25, 2.0));
        key.push_back(h.getRawHit().isAvailable() ? rawHitKey(h.getRawHit()) : 0);
        sys.push_back(3);
        en.push_back(double(h.getEnergy()));
        timed.push_back(1);
      }
    }
    // per-hit collision label: 0 = none, 1..N in time order, -1 = not grouped
    std::vector<int> lab(t.size(), -1);
    if (split() == "gnn") {
      if (!m_split_gnn) {
        auto* pm    = GetApplication()->GetJParameterManager();
        auto  param = [pm](const char* k) {
          const auto* q = pm->FindParameter(k);
          return q != nullptr ? q->GetValue() : std::string();
        };
        if (param("eventbuilder:candidate_gnn:onnx_model").empty())
          throw JException("eventbuilder:split=gnn needs eventbuilder:candidate_gnn:onnx_model");
        m_split_gnn = std::make_unique<CandidateGNN_factory>();
        if (!param("eventbuilder:candidate_gnn:max_hits").empty())
          m_split_gnn->m_max_hits_val = std::stoi(param("eventbuilder:candidate_gnn:max_hits"));
        m_split_gnn->loadModel(GetApplication(), param("eventbuilder:candidate_gnn:onnx_model"));
      }
      std::vector<double> iw(cw.begin(), cw.end()), fw, fcw;
      if (m_frame_info_in() != nullptr && m_frame_info_in()->size() > 0)
        for (const auto v : m_frame_info_in()->at(0).getWeights())
          fw.push_back(v);
      if (const auto* in = m_frame_ctx_in(); in != nullptr)
        for (const auto& e : *in) {
          const auto w = e.getWeights();
          if (!w.empty() && std::abs(w[0] - t0) <= 1e-6) {
            fcw.assign(w.begin(), w.end());
            break;
          }
        }
      const auto r = m_split_gnn->score(trk, calo, iw, fw, fcw, t0, event_nr);
      for (size_t i = 0; i < lab.size() && i < r.seg.size(); ++i)
        lab[i] = int(r.seg[i]);
    } else {
      std::vector<double> tt, ss;
      std::vector<size_t> idx;
      for (size_t i = 0; i < t.size(); ++i)
        if (timed[i] && key[i] != 0) {
          idx.push_back(i);
          tt.push_back(t[i]);
          ss.push_back(sg[i]);
        }
      const auto tl = CandidateGNN_factory::timeSegmentation(tt, ss);
      for (size_t j = 0; j < idx.size(); ++j)
        lab[idx[j]] = tl[j];
    }
    std::map<int, std::pair<int, double>> groups; // label (time order) -> hits, sum of times
    std::map<int, std::array<double, 5>> comp;
    for (size_t i = 0; i < lab.size(); ++i) {
      if (lab[i] <= 0)
        continue; // not grouped, or (GNN) not part of a collision
      groups[lab[i]].first++;
      groups[lab[i]].second += t[i];
      comp[lab[i]][size_t(sys[i])] += 1.0;
      comp[lab[i]][4] += en[i];
    }
    std::map<int, int> slot_of;
    for (const auto& [l, g] : groups)
      if (g.first >= int(split_min_hits())) {
        slot_of[l] = int(m_split_time.size()) + 1;
        m_split_time.push_back(t0 + g.second / g.first);
        m_split_nhits.push_back(g.first);
        m_split_comp.push_back(comp[l]);
      }
    if (m_split_time.size() < 2) {
      m_split_time.clear();
      m_split_nhits.clear();
      m_split_comp.clear();
      return;
    }
    m_split_n = int(m_split_time.size());
    for (size_t i = 0; i < lab.size(); ++i) {
      if (lab[i] < 0 || key[i] == 0)
        continue; // not grouped: kept in every collision
      const auto it        = slot_of.find(lab[i]);
      m_split_slot[key[i]] = it == slot_of.end() ? 0 : it->second;
    }
    // Truth (simulation): the credited collision most of the collision's hits
    // come from, read from their truth links (weight = (slot+1)*1e6 +
    // generatorStatus, slot = index into the candidate's credited list,
    // weights[26 + 2 slot]); none when no credited collision has a majority.
    std::unordered_map<uint64_t, std::map<int, int>> link_slot; // raw hit key -> slot votes
    auto vote = [&](uint64_t k, double wt) {
      const long long v  = std::llround(wt);
      const int       gs = int(v % 1000000), sl = int(v / 1000000) - 1;
      if (gs >= 10000 && sl >= 0)
        ++link_slot[k][sl];
    };
    for (const auto& lc : m_link_out())
      for (const auto& l : *lc)
        if (l.getFrom().isAvailable())
          vote(rawHitKey(l.getFrom()), l.getWeight());
    for (const auto& lc : m_calink_out())
      for (const auto& l : *lc)
        if (l.getFrom().isAvailable())
          vote(rawHitKey(l.getFrom()), l.getWeight());
    std::vector<std::map<int, int>> coll_votes(m_split_time.size());
    std::vector<int>                coll_hits(m_split_time.size(), 0);
    for (size_t i = 0; i < lab.size(); ++i) {
      const auto it = slot_of.find(lab[i]);
      if (lab[i] <= 0 || it == slot_of.end())
        continue;
      ++coll_hits[size_t(it->second - 1)];
      if (const auto lv = link_slot.find(key[i]); lv != link_slot.end()) {
        const auto best = std::max_element(lv->second.begin(), lv->second.end(),
                                           [](const auto& a, const auto& b) { return a.second < b.second; });
        ++coll_votes[size_t(it->second - 1)][best->first];
      }
    }
    for (size_t c = 0; c < m_split_time.size(); ++c) {
      double tm = -1.0e9;
      if (!coll_votes[c].empty()) {
        const auto best = std::max_element(coll_votes[c].begin(), coll_votes[c].end(),
                                           [](const auto& a, const auto& b) { return a.second < b.second; });
        const size_t at = 26 + 2 * size_t(best->first);
        if (2 * best->second > coll_hits[c] && at < cw.size())
          tm = cw[at];
      }
      m_split_truth.push_back(tm);
    }
  }

  void writeCollisionInfo(int cand_idx) {
    edm4hep::MutableEventHeader ci;
    const bool split_child = m_split_cur > 0;
    const size_t k = size_t(std::max(m_split_cur, 1) - 1);
    for (double v : {double(cand_idx), double(std::max(m_split_cur, 1)), double(m_split_n),
                     split_child ? m_split_time[k] : m_candidates_in()->at(cand_idx).getWeights(0),
                     split_child ? double(m_split_nhits[k]) : -1.0,
                     split_child ? m_split_truth[k] : -1.0e9})
      ci.addToWeights(v);
    for (size_t j = 0; j < 5; ++j) // [6..10] TOF, MPGD, B0, calo hits, calo energy (GeV)
      ci.addToWeights(split_child ? m_split_comp[k][j] : -1.0);
    // [11] the candidate's own credited-collision count (its weights[2])
    ci.addToWeights(m_candidates_in()->at(cand_idx).getWeights(2));
    m_collision_out()->push_back(ci);
  }

  // Fresh, empty child collections before a child is rebuilt.
  template <typename O> static void resetOne(O& o) {
    auto& c = o();
    using C = std::decay_t<decltype(c)>;
    if constexpr (requires { c.begin(); c.size(); typename C::value_type::element_type; })
      for (auto& e : c)
        e = std::make_unique<typename C::value_type::element_type>();
    else
      c = std::make_unique<typename C::element_type>();
  }
  void resetOutputs() {
    resetOne(m_candidates_raw_out);
    resetOne(m_candidates_filtered_out);
    resetOne(m_timeslice_header_out);
    resetOne(m_child_header_out);
    resetOne(m_info_out);
    resetOne(m_collision_out);
    resetOne(m_frame_info_out);
    resetOne(m_trig_hits_out);
    resetOne(m_trig_tracklets_out);
    resetOne(m_trig_clusters_out);
    resetOne(m_frame_ctx_out);
    resetOne(m_scores_out);
    resetOne(m_lambda_k_out);
    resetOne(m_seg_logits_out);
    resetOne(m_mcparticles_out);
    resetOne(m_trk_out);
    resetOne(m_meas_out);
    resetOne(m_raw_out);
    resetOne(m_link_out);
    resetOne(m_tof_shared_link_out);
    resetOne(m_tof_shared_simhit_out);
    resetOne(m_simhit_out);
    resetOne(m_calhit_out);
    resetOne(m_calink_out);
    resetOne(m_clu_out);
    resetOne(m_cluasso_out);
    resetOne(m_trk_align_out);
    resetOne(m_clu_align_out);
    resetOne(m_slow_align_out);
  }
  // lookup below. Raw hits carry no calibrated time, so they cannot be
  // gated against t0 directly, the way RecHits are. This keys off which raw
  // hit each surviving, already-gated RecHit points back to instead. Works
  // for any podio object with getObjectID: tracker uses
  // edm4eic::RawTrackerHit, calo uses edm4hep::RawCalorimeterHit.
  template <typename ObjT>
  static uint64_t rawHitKey(const ObjT& h) {
    const auto id = h.getObjectID();
    return (static_cast<uint64_t>(static_cast<uint32_t>(id.collectionID)) << 32) |
           static_cast<uint32_t>(id.index);
  }

  // Like copyAll, but keeps only elements whose raw hit (found through
  // rawHitOf) is one of this candidate's own gated RecHits (kept.at(i)).
  // Without this gate, every candidate unfolded from one frame would get
  // the frame's full raw-hit/truth population, regardless of its own t0.
  // This matters for any per-candidate consumer, for example GNN
  // segmentation truth. Raw hits, links, and associations carry no timing
  // correction of their own, so this rawHit match is the only gate
  // available at this level.
  //
  // Owned clones, not a subset: a subset output of a Timeslice-level
  // collection would only store a bare <name>_objIdx reference, since the
  // referenced frame-level collection is never written to the child tree.
  //
  // clone(true) DELIBERATELY keeps the relations (rawHit/simHit/from/to)
  // pointing at parent-frame collections. In memory the parent outlives the
  // child, and on disk these refs are what makes the offline join work at
  // all: both sides of it (link.from and rechit.rawHit) carry the SAME
  // parent-frame index, so joining index-on-index is consistent even though
  // neither resolves to an object. Do not "fix" this by clearing the refs —
  // that would break the GNN per-hit truth join, which is exactly this
  // index join.
  //
  // The invariant that keeps it SAFE is that the referenced collections
  // (<det>RawHits, <det>SimHits) are NOT written to the child tree: podio
  // then reports each leg as unavailable (ObjectID -1) rather than
  // resolving it, which is what a full podio read of a child frame shows
  // today (verified 2026-09-02 with podio-dump --detailed on output
  // carrying RawHitLinks + SharedSimHits).
  //
  // It stops being safe the moment a SAME-NAMED collection is added to the
  // child's podio:output_collections: a ref serializes as (name-hash, index)
  // and would then silently resolve against the child's own, smaller,
  // re-indexed collection — mis-pointing, or landing out of range and
  // crashing podio the way the child MCParticles clones did before their
  // parents/daughters were remapped (see the MCParticle loop above).
  // If those collections ever need writing, re-point these relations at
  // child-local clones first, the way the truth links below already do.
  template <typename InVec, typename OutVec, typename RawHitOf>
  void copyGatedByRawHit(const InVec& in, OutVec& out,
                         const std::vector<std::unordered_set<uint64_t>>& kept,
                         RawHitOf&& rawHitOf) {
    for (size_t i = 0; i < out.size(); ++i) {
      if (i >= in.size() || in.at(i) == nullptr || i >= kept.size())
        continue;
      const auto& keep = kept[i];
      for (const auto& elem : *in.at(i))
        if (keep.count(rawHitKey(rawHitOf(elem))) > 0)
          out.at(i)->push_back(elem.clone(true));
    }
  }
};


extern "C" {
void InitPlugin(JApplication* app) {

  // Barrel ECal clusters for the trigger's E_calo/tags and the children:
  // "scfi" (default) = ScFi-only island clusters; "merged" = the standard
  // ScFi x Imaging EnergyPositionClusterMerger clusters (EcalBarrelClusterFrame),
  // whose positions and separation come from the imaging layers.
  std::string barrel_clusters = "scfi";
  app->SetDefaultParameter("eventbuilder:barrel_clusters", barrel_clusters,
                           "barrel ECal clusters used by the event builder: scfi or merged");
  if (barrel_clusters != "scfi" && barrel_clusters != "merged")
    throw JException("eventbuilder:barrel_clusters must be scfi or merged, not '%s'",
                     barrel_clusters.c_str());
  g_barrel_cluster_prefix = (barrel_clusters == "merged") ? "EcalBarrel" : "EcalBarrelScFi";

  std::vector<std::string> m_simtrackerhit_collection_names_aligned = {
      "TOFBarrelTimeAlignRecHits",
      "TOFEndcapTimeAlignRecHits",
      "MPGDBarrelTimeAlignRecHits",
      "OuterMPGDBarrelTimeAlignRecHits",
      "BackwardMPGDEndcapTimeAlignRecHits",
      "ForwardMPGDEndcapTimeAlignRecHits",
      "SiBarrelVertexTimeAlignRecHits",
      "SiBarrelTrackerTimeAlignRecHits",
      "SiEndcapTrackerTimeAlignRecHits",
      "B0TrackerTimeAlignRecHits",
      "ForwardRomanPotTimeAlignRecHits"
  };
  // "TaggerTrackerTimeAlignRecHits",
  // "DIRCBarTimeAlignRecHits",
  // "DRICHTimeAlignRecHits",
  // "ForwardOffMTrackerTimeAlignRecHits",
  // "LumiSpecTrackerTimeAlignRecHits",
  // "RICHEndcapNTimeAlignRecHits"

  std::vector<std::string> m_simtrackerhit_collection_names = {
      "TOFBarrelRecHitFrame",
      "TOFEndcapRecHitFrame",
      "MPGDBarrelRecHitFrame",
      "OuterMPGDBarrelRecHitFrame",
      "BackwardMPGDEndcapRecHitFrame",
      "ForwardMPGDEndcapRecHitFrame",
      "SiBarrelVertexRecHitFrame",
      "SiBarrelTrackerRecHitFrame",
      "SiEndcapTrackerRecHitFrame",
      "B0TrackerRecHitFrame",
      "ForwardRomanPotRecHitFrame",
      // Trailing, non-variadic inputs of TrkTimeAlignment_factory: the truth
      // links of the five slow detectors, in slow-index order. They let the
      // factory resolve each buffered Si/B0 hit's generatorStatus while its
      // producing frame is still alive, so cross-frame-recovered hits reach
      // the child event with a real label instead of a dangling rawHit.
      // Must stay last and stay exactly kNumSlowLink long.
      "SiBarrelVertexRawHitLinkFrame",
      "SiBarrelRawHitLinkFrame",
      "SiEndcapTrackerRawHitLinkFrame",
      "B0TrackerRawHitLinkFrame",
      "ForwardRomanPotRawHitLinkFrame"
  };
  // "TaggerTrackerRecHitFrame",
  // "DIRCBarRecHitFrame",
  // "DRICHRecHitFrame",
  // "ForwardOffMTrackerRecHitFrame",
  // "LumiSpecRecHitFrame",
  // "RICHEndcapNRecHitFrame"

  std::vector<std::string> m_simcalocluster_collection_names_aligned = {
      "B0ECalTimeAlignClusters",
      "EcalBarrelTimeAlignClusters",
      "EcalEndcapNTimeAlignClusters",
      "EcalEndcapPTimeAlignClusters",
      "HcalBarrelTimeAlignClusters",
      "HcalEndcapPInsertTimeAlignClusters",
      "LFHCALTimeAlignClusters",
      "EcalFarForwardZDCTimeAlignClusters",
      "HcalFarForwardZDCTimeAlignClusters"
  };
  // "EcalFarForwardZDCTimeAlignClusters",
  // "EcalLumiSpecTimeAlignClusters",
  // "HcalBarrelTimeAlignClusters",
  // "HcalEndcapNTimeAlignClusters",
  // "HcalEndcapPInsertTimeAlignClusters",
  // "HcalFarForwardZDCTimeAlignClusters",
  // "LFHCALTimeAlignClusters"

  std::vector<std::string> m_simcalocluster_collection_names = {
      "B0ECalClusterFrame",
      // Use the ScFi clusters, not the merged "EcalBarrelClusterFrame": the
      // merger (EnergyPositionClusterMerger, ScFi x Imaging pair matching)
      // produces very few clusters at Timeslice level, so barrel events
      // would lose their E_calo tag. The ScFi side carries the EM energy
      // and clusters reliably. The TimeAlign output name
      // (EcalBarrelTimeAlignClusters) does not change, so every consumer
      // (E_calo weights[24], the tag bitmask, the unfolder) reads this as
      // before.
      g_barrel_cluster_prefix + "ClusterFrame", // eventbuilder:barrel_clusters
      "EcalEndcapNClusterFrame",
      "EcalEndcapPClusterFrame",
      "HcalBarrelClusterFrame",
      "HcalEndcapPInsertClusterFrame",
      "LFHCALClusterFrame",
      "EcalFarForwardZDCClusterFrame",
      "HcalFarForwardZDCClusterFrame",
      // Placeholders for the five slow-detector link inputs the shared
      // template declares. The calo instantiation deposits nothing, so
      // these stay empty; the inputs are optional and read back as nullptr.
      "", "", "", "", ""
  };
  // "EcalLumiSpecClusterFrame",
  // "HcalEndcapNClusterFrame",
  // "EcalBarrelImagingClusterFrame",
  // "EcalBarrelScFiClusterFrame",
  // "EcalEndcapNImagingClusterFrame",
  // "EcalEndcapPImagingClusterFrame",
  // "EcalFarForwardZDCImagingClusterFrame",
  // "EcalLumiSpecImagingClusterFrame"

  InitJANAPlugin(app);

  // What factories want shown in a report (training curves, classifier
  // outputs), as plain data; the Benchmark Factory draws it. Provided before
  // the bail-out below so a benchmark replay of a written file finds it.
  app->ProvideService(std::make_shared<eicrecon::ReportItems_service>());

  // Benchmark Factory: PhysicsEvent-level tap scoring the builder against
  // truth (BENCHMARK.md). Registered before the bail-out below so it also
  // replays an already-written file.
  bool benchmark = false;
  app->SetDefaultParameter("eventbuilder:benchmark", benchmark,
                           "Run the Benchmark Factory (trigger performance report)");
  if (benchmark) {
    // RECORD_CALL_STACK has to be set HERE, at plugin load. Setting it from the
    // service's acquire_services() is too late: JANA has already built its event
    // pool by then and each JEvent's call-graph recorder is already stamped
    // disabled, so the graph comes back empty and the profile page is blank.
    bool profile = false;
    app->SetDefaultParameter(
        "eventbuilder:benchmark:profile", profile,
        "Per-factory timing breakdown, read from JANA's call graph. Implies "
        "RECORD_CALL_STACK=1, which costs throughput -- leave off for production runs.");
    if (profile)
      app->SetParameterValue("RECORD_CALL_STACK", true);
    app->ProvideService(std::make_shared<eicrecon::eb::TriggerBenchmark_service>(app));
    app->Add(new eicrecon::eb::EventBenchmark_processor());
  }

  // Everything below is Timeslice-level: the factories that build physics
  // events out of time-frames, and the services they need. None of it has any
  // meaning when the EventBuilder workflow is off -- and registering it anyway
  // makes JANA build a Timeslice topology for ordinary PhysicsEvent jobs, which
  // then die on the non-optional Timeslice "MCParticles" input above. Bail out
  // and leave the plugin registered but empty. See
  // extensions/jana/EventBuilderEnabled.h.
  if (!eicrecon::eventbuilderEnabled(app)) {
    return;
  }

  // Process-wide services: a thread-safe, frame-numbered cross-frame Si/B0
  // hit buffer, and the shared ONNX runtime used by the prefilter.
  app->ProvideService(std::make_shared<TimesliceBuffer_service>());
  app->ProvideService(std::make_shared<ONNXRuntime_service>(app));

  app->Add(new JOmniFactoryGeneratorT<TrkTimeAlignment_factory>(
      JOmniFactoryGeneratorT<TrkTimeAlignment_factory>::TypedWiring{
          .m_tag                 = "align",
          .m_default_input_tags  = m_simtrackerhit_collection_names,
          .m_default_output_tags = m_simtrackerhit_collection_names_aligned,
          .m_default_cfg         = {},
          .level                 = JEventLevel::Timeslice,
      },
      app));

  app->Add(new JOmniFactoryGeneratorT<CalTimeAlignment_factory>(
      JOmniFactoryGeneratorT<CalTimeAlignment_factory>::TypedWiring{
          .m_tag                 = "CalTimeAlignment",
          .m_default_input_tags  = m_simcalocluster_collection_names,
          .m_default_output_tags = m_simcalocluster_collection_names_aligned,
          .m_default_cfg         = {},
          .level                 = JEventLevel::Timeslice,
      },
      app));

  // EventBuilder_factory: finds candidate physics events in a time frame and
  // assigns each a (t0, t0sigma). Runs at the Timeslice (time-frame) level.
  // Only fast detectors (TOF, MPGD, indices 0-5) take part in event finding
  // (kNumTriggerDet=6 in EventBuilder_factory.h). Si/B0 are wired as optional
  // inputs but are never read there. Cross-frame recovery of slow RecHits
  // happens downstream, in EventUnfolder. Raw hits use the current frame
  // only.
  //
  // This flat tag list is matched POSITIONALLY to the factory's declared
  // inputs: the 10-slot tracker variadic, then MCParticles, then the 9-slot
  // calo-cluster variadic (feeds the E_calo score, weights[24]). Adding an
  // input to EventBuilder_factory.h without extending this list shifts every
  // later binding, and any input past the shift silently becomes nullptr.
  std::vector<std::string> m_eventbuilder_input_tags = {
      "TOFBarrelTimeAlignRecHits",
      "TOFEndcapTimeAlignRecHits",
      "MPGDBarrelTimeAlignRecHits",
      "OuterMPGDBarrelTimeAlignRecHits",
      "BackwardMPGDEndcapTimeAlignRecHits",
      "ForwardMPGDEndcapTimeAlignRecHits",
      "SiBarrelVertexTimeAlignRecHits",
      "SiBarrelTrackerTimeAlignRecHits",
      "SiEndcapTrackerTimeAlignRecHits",
      "B0TrackerTimeAlignRecHits",
      "ForwardRomanPotTimeAlignRecHits",
      "MCParticles",
      "B0ECalTimeAlignClusters",
      "EcalBarrelTimeAlignClusters",
      "EcalEndcapNTimeAlignClusters",
      "EcalEndcapPTimeAlignClusters",
      "HcalBarrelTimeAlignClusters",
      "HcalEndcapPInsertTimeAlignClusters",
      "LFHCALTimeAlignClusters",
      "EcalFarForwardZDCTimeAlignClusters",
      "HcalFarForwardZDCTimeAlignClusters",
      // placeholder, not yet wired (optional -> nullptr); present so the
      // variadic inputs stay the SAME SIZE — JOmniFactory splits this flat
      // list evenly across variadics and throws otherwise.
      "EcalLumiSpecTimeAlignClusters",
      "EventBuilderPaddingClusters",
      // calo rec hits for E_calo (cal_source = hits), ten like the two above
      "EcalBarrelScFiRecHitFrame", "EcalBarrelImagingRecHitFrame", "EcalEndcapNRecHitFrame",
      "EcalEndcapPRecHitFrame", "B0ECalRecHitFrame", "HcalBarrelRecHitFrame",
      "HcalEndcapNRecHitFrame", "HcalEndcapPInsertRecHitFrame", "LFHCALRecHitFrame",
      "EcalFarForwardZDCRecHitFrame", "EventBuilderPaddingRecHits"
  };
  app->Add(new JOmniFactoryGeneratorT<EventBuilder_factory>(
      JOmniFactoryGeneratorT<EventBuilder_factory>::TypedWiring{
          .m_tag                 = "trigger",
          .m_default_input_tags  = m_eventbuilder_input_tags,
          .m_default_output_tags = {"EventCandidates", "EventBuilderFrameInfo", "TriggerExplanation",
                                    "CandidateFrameContext"},
          .m_default_cfg         = {},
          .level                 = JEventLevel::Timeslice,
      },
      app));

  // TrkTimeCoincidence (TimeCoincidence_factory<edm4eic::TrackerHit>): gates
  // slow (Si/B0) RecHits to candidate t0. Gates the current frame's
  // *TimeAlignRecHits against each candidate's t0 window (N sigma times the
  // hit's own getTimeError()) and produces a subset collection for
  // EventUnfolder. Cross-frame recovery happens downstream: EventUnfolder
  // merges in adjacent frames' slow hits from TimesliceBuffer_service.
  //
  // Input: EventCandidates plus 5 slow *TimeAlignRecHits (current frame,
  // Si/B0/Roman pots). Output: 5 *TimeCoincRecHits (subset), read by EventUnfolder's
  // slow RecHit inputs.
  const std::vector<std::string> coinc_inputs = {
      "EventCandidates",
      "SiBarrelVertexTimeAlignRecHits", "SiBarrelTrackerTimeAlignRecHits",
      "SiEndcapTrackerTimeAlignRecHits", "B0TrackerTimeAlignRecHits",
      "ForwardRomanPotTimeAlignRecHits"
  };
  const std::vector<std::string> coinc_outputs = {
      "SiBarrelVertexTimeCoincRecHits", "SiBarrelTrackerTimeCoincRecHits",
      "SiEndcapTrackerTimeCoincRecHits", "B0TrackerTimeCoincRecHits",
      "ForwardRomanPotTimeCoincRecHits"
  };
  app->Add(new JOmniFactoryGeneratorT<TrkTimeCoincidence>(
      JOmniFactoryGeneratorT<TrkTimeCoincidence>::TypedWiring{
          .m_tag                 = "coincidence",
          .m_default_input_tags  = coinc_inputs,
          .m_default_output_tags = coinc_outputs,
          .m_default_cfg         = {},
          .level                 = JEventLevel::Timeslice,
      },
      app));

  // TrkTimeCoincidence again: a second, separate instance of the same gate,
  // applied to the fast (TOF+MPGD) hits instead of slow (Si/B0). Keeps only
  // the fast hits that fall inside some candidate's window. Feeds
  // EventUnfolder's fast-detector inputs directly (m_trk_in indices 0-5,
  // *TrkCoincRecHits).
  const std::vector<std::string> trkcoinc_inputs = {
      "EventCandidates",
      "TOFBarrelTimeAlignRecHits",          "TOFEndcapTimeAlignRecHits",
      "MPGDBarrelTimeAlignRecHits",         "OuterMPGDBarrelTimeAlignRecHits",
      "BackwardMPGDEndcapTimeAlignRecHits", "ForwardMPGDEndcapTimeAlignRecHits"
  };
  const std::vector<std::string> trkcoinc_outputs = {
      "TOFBarrelTrkCoincRecHits",          "TOFEndcapTrkCoincRecHits",
      "MPGDBarrelTrkCoincRecHits",         "OuterMPGDBarrelTrkCoincRecHits",
      "BackwardMPGDEndcapTrkCoincRecHits", "ForwardMPGDEndcapTrkCoincRecHits"
  };
  app->Add(new JOmniFactoryGeneratorT<TrkTimeCoincidence>(
      JOmniFactoryGeneratorT<TrkTimeCoincidence>::TypedWiring{
          .m_tag                 = "trkcoincidence",
          .m_default_input_tags  = trkcoinc_inputs,
          .m_default_output_tags = trkcoinc_outputs,
          .m_default_cfg         = {},
          .level                 = JEventLevel::Timeslice,
      },
      app));

  // CalTimeCoincidence (TimeCoincidence_factory<edm4eic::Cluster>): the same
  // candidate-t0 gate, applied to calo clusters, plus an energy floor (off
  // by default). Feeds EventUnfolder's m_clu_in directly (*CoincClusters),
  // gated to a minimum energy and to the union of the frame's candidate
  // windows; EventUnfolder narrows it to each child's own t0. 10 names, matching
  // EventBuilder_factory's own m_calo_collection_names. EcalLumiSpec has no
  // plugin yet and resolves to nullptr.
  const std::vector<std::string> calcoinc_inputs = {
      "EventCandidates",
      "B0ECalTimeAlignClusters",            "EcalBarrelTimeAlignClusters",
      "EcalEndcapNTimeAlignClusters",       "EcalEndcapPTimeAlignClusters",
      "HcalBarrelTimeAlignClusters",        "HcalEndcapPInsertTimeAlignClusters",
      "LFHCALTimeAlignClusters",            "EcalFarForwardZDCTimeAlignClusters",
      "HcalFarForwardZDCTimeAlignClusters", "EcalLumiSpecTimeAlignClusters"
  };
  const std::vector<std::string> calcoinc_outputs = {
      "B0ECalCoincClusters",           "EcalBarrelCoincClusters",
      "EcalEndcapNCoincClusters",      "EcalEndcapPCoincClusters",
      "HcalBarrelCoincClusters",       "HcalEndcapPInsertCoincClusters",
      "LFHCALCoincClusters",           "EcalFarForwardZDCCoincClusters",
      "HcalFarForwardZDCCoincClusters", "EcalLumiSpecCoincClusters"
  };
  app->Add(new JOmniFactoryGeneratorT<CalTimeCoincidence>(
      JOmniFactoryGeneratorT<CalTimeCoincidence>::TypedWiring{
          .m_tag                 = "calcoincidence",
          .m_default_input_tags  = calcoinc_inputs,
          .m_default_output_tags = calcoinc_outputs,
          .m_default_cfg         = {},
          .level                 = JEventLevel::Timeslice,
      },
      app));

  // EventPrefilter_factory: optional GNN background rejection between
  // EventBuilder and EventUnfolder. When eventbuilder:onnx_model is empty
  // (the default), every EventCandidate is forwarded unchanged and no ONNX
  // session is created. When a model path is set, only candidates with
  // probs[BKG=0] < eventbuilder:score_threshold survive.
  //
  // Hit/cluster features per candidate frame: [x/4000, y/4000, z/5000, t/50,
  // eDep-or-energy/10, det_id/6]. This list must stay in sync with
  // EventPrefilter_factory.h's own m_trk_hit_names/m_calo_cluster_names.
  //
  // All hit/cluster inputs are the coincidence-gated collections
  // (Trk/Time/CalCoincidence output), not the raw frame-wide *TimeAlign*
  // mirrors: the prefilter should see as little as possible, after
  // coincidence cleaning, not the whole frame.
  const std::vector<std::string> prefilter_inputs = {
      "EventCandidates",
      "TOFBarrelTrkCoincRecHits",          "TOFEndcapTrkCoincRecHits",
      "MPGDBarrelTrkCoincRecHits",         "OuterMPGDBarrelTrkCoincRecHits",
      "BackwardMPGDEndcapTrkCoincRecHits", "ForwardMPGDEndcapTrkCoincRecHits",
      "SiBarrelVertexTimeCoincRecHits",    "SiBarrelTrackerTimeCoincRecHits",
      "SiEndcapTrackerTimeCoincRecHits",   "B0TrackerTimeCoincRecHits",
      "B0ECalCoincClusters",               "EcalBarrelCoincClusters",
      "EcalEndcapNCoincClusters",          "EcalEndcapPCoincClusters",
      "HcalBarrelCoincClusters",           "HcalEndcapPInsertCoincClusters",
      "LFHCALCoincClusters",               "EcalFarForwardZDCCoincClusters",
      "HcalFarForwardZDCCoincClusters",    "EcalLumiSpecCoincClusters"
  };
  app->Add(new JOmniFactoryGeneratorT<EventPrefilter_factory>(
      JOmniFactoryGeneratorT<EventPrefilter_factory>::TypedWiring{
          .m_tag                 = "prefilter",
          .m_default_input_tags  = prefilter_inputs,
          .m_default_output_tags = {"EventCandidatesFiltered", "PrefilterScores",
                                     "PrefilterLambdaK", "PrefilterSegLogits"},
          .m_default_cfg         = {},
          .level                 = JEventLevel::Timeslice,
      },
      app));

  // Unfolder: materialises each surviving candidate as a PhysicsEvent.
  app->Add(new EventUnfolder());

  // Per-candidate GNN (sro-gnn, self-contained ONNX) on each unfolded child's
  // own hits -- the collections the model is trained on. Off unless
  // eventbuilder:candidate_gnn:onnx_model is set; see CandidateGNN_factory.h
  // for why this runs per child rather than per frame. Input order and the
  // one padding name must match the factory's own lists.
  {
    // The model's reconstruction settings, before any factory reads them
    // (CandidateGNNSettings.h).
    const auto param = [app](const char* key) {
      const auto* p = app->GetJParameterManager()->FindParameter(key);
      return p != nullptr ? p->GetValue() : std::string();
    };
    const auto settings = eicrecon::eb::applyModelSettings(
        app, param("eventbuilder:candidate_gnn:onnx_model"), param("eventbuilder:candidate_gnn:settings"));
    if (!settings.empty())
      fprintf(stderr, "[eventbuilder] applied %zu reconstruction settings of the candidate GNN\n",
              settings.size());
    CandidateGNN_factory names_only;
    // the candidate's t0 and trigger record, and its frame's record (context)
    std::vector<std::string> gnn_inputs = {"EventBuilderInfo", "EventBuilderFrameInfo",
                                           "CandidateFrameContext"};
    gnn_inputs.insert(gnn_inputs.end(), names_only.m_trk_names.begin(),
                      names_only.m_trk_names.end());
    gnn_inputs.insert(gnn_inputs.end(), names_only.m_calo_names.begin(),
                      names_only.m_calo_names.end());
    app->Add(new JOmniFactoryGeneratorT<CandidateGNN_factory>(
        JOmniFactoryGeneratorT<CandidateGNN_factory>::TypedWiring{
            .m_tag                 = "candidate_gnn",
            .m_default_input_tags  = gnn_inputs,
            .m_default_output_tags = {"CandidateGNNScores", "CandidateGNNLambdaK",
                                      "CandidateGNNSegmentation", "CandidateGNNLabel"},
            .m_default_cfg         = {},
            .level                 = JEventLevel::PhysicsEvent,
        },
        app));
    // the true slot of every hit, in CandidateGNNSegmentation's order (simulation)
    CandidateGNNSegmentationTruth_factory truth_names;
    std::vector<std::string>              truth_inputs = {"EventBuilderInfo", "CollisionInfo"};
    for (const auto* v : {&truth_names.m_trk_names, &truth_names.m_calo_names,
                          &truth_names.m_trk_link_names, &truth_names.m_calo_link_names})
      truth_inputs.insert(truth_inputs.end(), v->begin(), v->end());
    app->Add(new JOmniFactoryGeneratorT<CandidateGNNSegmentationTruth_factory>(
        JOmniFactoryGeneratorT<CandidateGNNSegmentationTruth_factory>::TypedWiring{
            .m_tag                 = "candidate_gnn_truth",
            .m_default_input_tags  = truth_inputs,
            .m_default_output_tags = {"CandidateGNNSegmentationTruth"},
            .m_default_cfg         = {},
            .level                 = JEventLevel::PhysicsEvent,
        },
        app));
  }

  // Detector plugins (BTOF, MPGD, calorimeters, and so on) are not loaded
  // here. eventbuilder depends on their digitization output, including a
  // Timeslice-level, "Frame"-suffixed mirror of each detector's chain (see
  // e.g. src/detectors/BTOF/BTOF.cc) that TimeAlignment_factory reads. Each
  // detector's own InitPlugin already registers that mirror, alongside its
  // normal PhysicsEvent-level output. The standard eicrecon executable
  // already loads every default plugin, so calling a detector's InitPlugin
  // again here would only initialize it twice.
}
} // extern "C"
