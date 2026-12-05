// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2024 - 2026, Marco Meyer-Conde (ARL, Tokyo City University)
//                     Oliver Partridge (Tokyo City University)
//                     Takuya Kumaoka (QNSI, The University of Tokyo)
// Subject to the terms in the LICENSE file found in the top-level directory.
//
// EventBuilder_factory
// -------------------
// Streaming "event building" stage. Runs once per time frame (JANA Timeslice
// level) over the time-aligned tracker hits and finds candidate physics
// events. For each candidate it computes a precise event time t0 and its
// half-width t0sigma.
//
//   t0      = inverse-variance weighted mean of the coincident
//             trigger-detector hit times: t0 = Sum(t_i/sigma_i^2) / Sum(1/sigma_i^2)
//   t0sigma = nsigma_window * sigma_t0, where sigma_t0 = 1/sqrt(Sum 1/sigma_i^2)
//
// nsigma_window also sets the coincidence windows (dt, dt_tof; see Process())
// that find a candidate in the first place. Each window is nsigma_window *
// sqrt(2) times the worst per-hit resolution present in that frame's pool,
// not a fixed constant.
//
// Per-hit sigma_i is edm4eic::TrackerHit::getTimeError(). Each detector's own
// TrackerHitReconstruction_factory (or equivalent) fills this from its
// digitization config. This factory reads that value directly and keeps no
// copy of its own, so it always matches what the detector plugin configured.
//
// TOF (about 30 ps resolution) dominates the weighting, so t0 is effectively
// set by the fastest detector. Silicon (about 2 microseconds resolution) is
// carried by the detector but does not help find events: only TOF and MPGD
// drive the coincidence.
//
// This factory finds and times candidates (event building). It also records
// the trigger decision of each candidate (trk_pass, cal_pass), which event
// filtering uses later; it only drops failing candidates itself when
// eventbuilder:trigger:veto=1 (default 0). It does no
// reconstruction and creates no child events; the downstream EventUnfolder
// turns each candidate into a JANA PhysicsEvent. See README.md for the
// difference between event building, event filtering and event
// identification.
//
// Output: an edm4hep::EventHeaderCollection named "EventCandidates", one
// entry per candidate, ordered in time, plus one "EventBuilderFrameInfo"
// entry per frame carrying the frame-constant configuration (see the
// layout comments above emitCandidate() below). In short:
//   timeStamp  = round(t0_ns * 1000), t0 in ps, as an integer.
//   weight     = t0sigma_ns.
//   weights[0] = t0, in ns.
//   weights[1] = t0sigma, in ns.
//   weights[2] = flag: the number of real MC collisions inside this
//                candidate's own dt window. 0 = fake/accidental, 1 = one
//                real collision (normal), 2+ = true pile-up. Real means
//                flag > 0.

#pragma once

#include <algorithm>
#include <array>
#include <numeric>
#include <cmath>
#include <deque>
#include <limits>
#include <string>
#include <vector>

#include "TMath.h"
#include "factories/eventbuilder/CaloHitTimeError.h"

#include <extensions/jana/JOmniFactory.h>

#include <edm4hep/EventHeaderCollection.h>
#include <edm4hep/MCParticleCollection.h>
#include <edm4eic/TrackerHitCollection.h>
#include <edm4eic/ClusterCollection.h>
#include <edm4eic/CalorimeterHitCollection.h>

struct EventBuilder_factory : public JOmniFactory<EventBuilder_factory> {

  // One confidence-level knob for the whole trigger side. This is a
  // separate parameter from EventUnfolder's own
  // "eventbuilder:unfolder:nsigma_window", which gates PhysicsEvent content
  // against an already-fixed t0, a different statistical step from anything
  // below.
  //
  // nsigma_window does two jobs:
  //   1. t0sigma = nsigma_window * sigma_t0: the reported candidate precision.
  //   2. The finding-stage coincidence windows dt and dt_tof, derived per
  //      frame in Process() from this value and each pool's own measured
  //      resolution. Raising nsigma_window widens both windows together, in
  //      proportion; the topology:threshold floor still protects the
  //      combined path regardless of window width.
  // 3.1, not 3.0: at 3.0 the window was 42.43 ns and a urho collision in the
  // 10x100 gold-coating sample (frame 256, t = 704.034 ns) formed no candidate
  // of its own and sat 43.21 ns from the nearest one -- missed by 0.78 ns.
  // 3.1 gives 43.84 ns. Folding t0sigma into the credit window (below) could
  // not recover it: t0 is TOF-anchored, so t0sigma is ~0.02 ns on almost every
  // candidate. This also scales t0sigma itself, which the benchmark divides
  // back out by reading this same parameter.
  float m_nsigma_window = 3.1f;
  ParameterRef<float> nsigma_window{this, "nsigma_window", m_nsigma_window,
                                    "N-sigma confidence level for t0sigma AND for deriving "
                                    "the finding-stage coincidence windows (dt = nsigma_window * "
                                    "sqrt(2) * max per-hit resolution in the pool)"};

  // Truth credit (flag, mc_t, class mask, collision tail): an injected
  // collision is credited to a candidate when |t_mc - t0| <=
  // max(nsigma * Delta t0, credit_floor), Delta t0 being the
  // candidate's own t0 error (t0_error). The floor covers a t0 from one or
  // two hits, where chi2 cannot measure the spread: the collision's own TOF
  // hits sit at t - r/c - t_mc = +0.2 ns (median). nsigma <= 0 gives
  // the legacy window hypot(dt, t0sigma), dt = 3.1 * sqrt(2) * 10 ns MPGD.
  // One held-out gold-coating file (fired-cell densest-group t0): collisions
  // caught / trigger-passing candidates credited real = 96.8 / 74.7 % with
  // the legacy window, 62.6 / 40.4 % at 5 Delta t0, 73.8 / 49.6 % at
  // 5 Delta t0 with the 0.3 ns floor.
  float m_nsigma        = 5.0f;
  float m_credit_floor  = 0.3f;
  // nsigma: MC truth matching only (never the trigger decision). A candidate is
  // real when an injected collision lies within nsigma x Delta t0 of its t0.
  ParameterRef<float> nsigma{this, "nsigma", m_nsigma,
                                    "truth matching: a collision within nsigma x Delta t0 of t0 makes "
                                    "the candidate real (<= 0: legacy dt window)"};
  ParameterRef<float> credit_floor{this, "credit_floor", m_credit_floor,
                                   "truth credit half-width floor (ns)"};

  // Topology trigger: minimum coincident hits in one staggered (theta,phi)
  // bin needed to fire. Raise it to cut accidental (fake) candidates from
  // dense machine background: the Poisson probability of N random hits
  // sharing one bin falls steeply as N grows.
  //
  // Registered by hand below, in Configure(), as "eventbuilder:topology:*",
  // instead of through ParameterRef. ParameterRef would prefix this
  // factory's own tag ("eventbuilder:trigger:*"), giving a 4-segment name
  // like "eventbuilder:trigger:topology:threshold". "topology" is its own
  // component of the eventbuilder:<component>:<parameter> namespace, at the
  // same level as trigger/coincidence/unfolder/prefilter, even though it is
  // implemented inside this factory.
  //
  // Tracklet windows and tag thresholds (see Configure() for parameter names
  // and meanings) are score-side only; they never affect the trigger
  // decision. They are runtime parameters, not derived from geometry, for
  // these reasons:
  //   dr_min/dz_min    lever-arm floors that exclude same-layer pairs. The
  //                    true values are the layer spacings (MPGD barrel r
  //                    about 550/745 mm, TOF about 640 mm; endcap planes dz
  //                    about 125 mm). A future geometry service could derive
  //                    these.
  //   dphi_*           curvature windows: dphi ~ 0.3*B*dr / (2*pT_min), plus
  //                    multiple scattering. Derivable from the field map and
  //                    layer radii, but only given a choice of pT_min, which
  //                    is a physics choice, not a geometric one.
  //   z0_max           vertex-region half-length: a machine/optics
  //                    parameter (bunch length, IR design), not detector
  //                    geometry.
  //   r_tol            projective tolerance, dominated by multiple
  //                    scattering: depends on material budget and pT
  //                    spectrum, so it is tuned, not derived.
  //   zone_nhits/b0/zdc detector-response thresholds (shower sizes), from
  //                    the trigger-study reference. Retune per campaign.
  double m_trk_dphi_barrel = 0.05;
  double m_trk_dphi_endcap = 0.10;
  double m_trk_dr_min      = 50.0;
  double m_trk_dz_min      = 50.0;
  double m_trk_z0_max      = 100.0;
  double m_trk_r_tol       = 20.0;
  int m_tag_zone_nhits  = 10;
  int m_tag_b0_min_hits = 4;
  int m_tag_zdc_min_hits = 50;

  // STAGE 1 TRIGGER: offline TIME && (TRK || CAL) thresholds on the already
  // stored n_tracklets/e_calo (weights[10]/[9]). Score only, like
  // tags:*/tracklet:* above: not applied to phys_flag or to candidate
  // emission. These exist so the threshold a run was configured with
  // travels with the data (weights[12]/[14]), instead of being hardcoded a
  // second time in offline analysis.
  int    m_trig_min_tracklets  = 1;
  // GeV. Set to the YR near-barrel single-photon minimum (50 MeV). With
  // cal_source = clusters (legacy) every cluster in the e_calo sum has
  // already cleared 50/30 MeV, so this means "at least one detectable
  // cluster". With cal_source = hits (default) it is the in-time calorimeter
  // energy (ScFi barrel, endcap ECals, B0, ZDC ECal, calibrated HCals) above
  // 50 MeV.
  //
  // It was 0 = off, and 0 is degenerate, not neutral: cal_pass is then true
  // for EVERY candidate, so the calo term contributes nothing and
  // trigger = trk_pass||cal_pass is always true. Both columns then report the
  // time column's numbers back, three times over.
  //
  // Measured on 20 frames of 10x100 gold-coating mixed (the background scan
  // this comment used to ask for):
  //   threshold   calo eff/pur    trigger eff/pur
  //   0.000       100.0/36.6      100.0/36.6   <- degenerate
  //   0.050        59.5/76.7       95.3/77.5
  //   0.500        36.8/88.7       94.0/87.4
  //   2.000        19.9/100.0      92.1/92.5
  // 50 MeV costs 4.7% trigger efficiency for +41 points of purity. Higher
  // thresholds keep trading efficiency for purity; 50 MeV is chosen because
  // it is the detector's own detectability limit rather than a tuned number.
  // 30 MeV since 2026-10-19: the EIC requirement is a minimum detection
  // energy above 50 MeV (backward ECal, ePIC/YR requirement list), and the
  // threshold now applies to a summed in-time hit energy (cal_source = hits)
  // that carries calibration and sampling-fraction uncertainty and can be
  // split across detectors: 30 MeV keeps a ~40 % margin below the detection
  // limit. The trigger must keep ~100 % efficiency; the GNN recovers purity.
  double m_trig_min_cal_energy = 0.030;

  // Per-cluster calo gate feeding e_calo (see the calo_te loop in
  // Process()): the same formula as CalTimeCoincidence (N sigma times
  // cluster.getTimeError(), plus a late-side asymmetric allowance, plus a
  // per-cluster minimum energy). Applied inline here, instead of consuming
  // CalTimeCoincidence's output, because that factory depends on
  // EventCandidates, which this factory is still producing; see the
  // eventbuilder README for that ordering constraint.
  double m_cal_nsigma            = 3.0;   // mirrors CalTimeCoincidence::nsigma
  double m_cal_late_nsigma_asym  = 0.5;   // mirrors CalTimeCoincidence::late_nsigma_window_asym; not yet tuned
  double m_cal_min_energy_barrel = 0.050; // GeV; near-barrel (|eta|<1) minimum detectable-photon energy
  double m_cal_min_energy_forward = 0.030; // GeV; forward/backward (1<=|eta|<4) minimum detectable-photon energy
  // Off by default. When on, this actually applies TIME && (TRK || CAL): a
  // candidate failing both thresholds above is dropped before it becomes an
  // EventCandidates row, so EventUnfolder never unfolds it. This is
  // destructive for any candidate that would have matched a real collision
  // (flags[i]==1 in Process()): a vetoed real candidate is lost and is not
  // recoverable without reprocessing with veto off.
  bool m_trig_veto = false;

  int m_threshold  = 2;
  // Counting unit of the topology trigger (eventbuilder:topology:count):
  // "hits" (default) or "clusters". One background particle leaves several
  // correlated fast hits (a TOF hit pair, MPGD strips of one crossing), so hit
  // counts are compound Poisson with a Fano factor ~11 on the gold-coating
  // background, and the Poisson threshold, mu, S and p_tail are optimistic.
  // "clusters" counts a hit only when no earlier COUNTED hit of the same
  // family (TOF / MPGD) lies within merge_*_ns in time and merge_*_mm in
  // space: the background is Poisson again (F ~ 1) and S is a calibrated
  // significance. Every hit stays in the window (t0, tracklets, display);
  // only the counts change. Offline emulation on mixed frames: k = 3 with
  // clusters finds as many collisions as k = 2 with hits at a quarter of the
  // fakes (eic-shell var/gnn_eval_scripts/mixed_emulate.py).
  std::string m_count_mode    = "hits";
  // Coincidence rule for a cell to fire (topology:coincidence):
  //   "window": >= k counted hits of the cell inside the dt scan window
  //             (44 ns = 3.1 sqrt2 x 10 ns MPGD), whatever their resolution.
  //             Two TOF hits 20 ns apart count as coincident although two TOF
  //             hits of one collision agree within 0.1 ns.
  //   "pair":   >= k counted hits of the cell mutually compatible within
  //             nsigma_window x sqrt(sigma_a^2 + sigma_b^2) of each other
  //             (TOF-TOF ~0.1 ns, TOF-MPGD ~31 ns, MPGD-MPGD 44 ns; the flight
  //             spread added to each sigma). dt stays the scan window.
  std::string m_coincidence = "window";
  // pair mode: one-sided late allowance (ns). A collision's hits can only be
  // LATE relative to its earliest hit (beta < 1, curvature, secondaries
  // produced on the way: primaries 84 % within +2.3 ns, secondaries median
  // +4.8 ns), never early. A hit b is compatible with the anchor a when
  // -w <= t_b - t_a <= w + pair_late_ns, w = nsigma_window x sqrt(sa^2 + sb^2).
  float m_pair_late_ns = 3.0f;
  // compound_cell null (eventbuilder:statistics:null): background hits come
  // in clusters (one particle, several fast hits) arriving as Poisson; the
  // count in a cell is compound Poisson, X = sum_{j<N} M_j, N ~ Poisson(lambda),
  // M ~ q(m) the hits-per-cluster law. q is measured per frame by merging the
  // frame's fast hits (same family, within cp_merge_*_ns and cp_merge_*_mm);
  // lambda = mu / E[M] keeps the per-cell leave-one-out mean mu. Tail by the
  // Panjer recursion. On 300 background-only frames, estimated per frame:
  // predicted/observed tile tail 0.96-1.22 for k = 1..10, against 0.06 at
  // k = 4 for poisson_cell (eic-shell var/gnn_eval_scripts/null_models.py).
  float m_cp_merge_tof_ns = 0.15f, m_cp_merge_tof_mm = 160.0f;
  float m_cp_merge_mpgd_ns = 43.0f, m_cp_merge_mpgd_mm = 240.0f;
  float       m_merge_tof_ns  = 0.15f, m_merge_tof_mm  = 20.0f;
  float       m_merge_mpgd_ns = 43.0f, m_merge_mpgd_mm = 30.0f;
  int m_theta_bins = 12;
  int m_phi_bins   = 8;

  // Per-cell background model: equal solid angle does not mean equal
  // expected background, so each cell gets its own mu_i, following a
  // cell -> band -> global statistics ladder gated by mu_min_hits (the
  // minimum frame hits before an estimate is trusted). See Process() step 3.
  //
  // t0 estimator ("mean" or "leading"):
  //   mean    — inverse-variance weighted mean of all window hits (default).
  //             Biased slightly late (about +1 ns) by the one-sided late
  //             tail, but has the smallest breakdown tail.
  //   leading — coincidence-confirmed leading edge: anchors on the earliest
  //             precise hit pair and averages only hits compatible with it.
  //             A close-to-bias-free median, with a larger breakdown tail.
  //   mode    — densest group: anchors on the precise hit with the most
  //             compatible precise neighbours, then averages those (default).
  // One held-out gold-coating file (4,270 candidates), t0 against the time of
  // the physics collision whose hits fired the trigger (traced through the
  // sim hits), within 0.1 ns / 1 ns / median: window+mean 0.1 % / 6 % /
  // 9.0 ns; cell+mean 20 % / 44 % / 1.75 ns; cell+leading 29 % / 51 % /
  // 0.76 ns; cell+mode 29 % / 54 % / 0.51 ns.
  std::string m_t0_estimator = "mode";
  // Which hits t0 is computed from. "cell": the hits of the cell (grid,
  // theta, phi) that fired -- the coincidence itself, the hits
  // TriggerExplanation records. "window": every fast hit of the whole
  // detector inside the dt window (before 2026-10-18). On gold-coating
  // frames the window holds ~26 synchrotron-photon TOF hits besides the
  // collision's own; their 25 ps weights dominate the mean, which landed a
  // median 9.0 ns from the collision whose hits fired the trigger (0.1 %
  // within 0.1 ns), with a reported t0sigma of 0.02 ns.
  std::string m_t0_hits = "cell";
  // What a fired candidate removes from the scan. "window" (before
  // 2026-10-18): every hit of the dt window, then the scan jumps past it, so
  // one window gives one candidate. "used" (default): only the hits that
  // formed this candidate's t0 (its fired cell's hits compatible with t0);
  // the same window is evaluated again, so another cell over threshold, or a
  // second time group in the same cell, fires its own candidate. One held-out
  // file, with "window": 12.3 % of the collisions had a candidate within 44 ns
  // but their hits in another cell, 8.7 % had their hits in the fired cell
  // while t0 took another group. Purity drops; the candidate GNN cleans it.
  std::string m_consume = "used";
  // Merge candidates that measure the same time: after the scan, candidates
  // whose t0 agree within merge_nsigma x hypot(Delta t0_a, Delta t0_b) become
  // one, the most precise (smallest Delta t0) kept. With consume=used one
  // collision fires in each cell its tracks cross (~10 candidates per
  // collision on the held-out file); one collision must give one event.
  // 0 = off. Only candidates of similar precision merge (Delta t0 within a
  // factor merge_ratio): an MPGD-only candidate (Delta t0 ~5 ns) is
  // "compatible" with anything within ~15 ns, so letting a precise candidate
  // absorb it lost real collisions. Held-out file, collisions found /
  // trigger-passing candidates per collision: no merge 98.4 % / 15.6, any
  // compatible pair 85.5 % / 4.4, ratio 2 97.2 % / 6.9, ratio 3 96.6 % / 6.1.
  // merge_nsigma 3 -> 2 (same file, trigger TIME only): collisions found
  // 99.7 -> 99.9 %, candidates +12 %.
  float m_merge_nsigma = 2.0f;
  float m_merge_ratio  = 2.0f;
  // E_calo (weights[9], the CALO trigger term): "hits" = calorimeter rec-hit
  // energy within cal_hit_nsigma x max(sigma_hit, cal_hit_sigma_floor) of t0
  // after r/c (default); "clusters" = time-aligned clusters (before
  // 2026-10-19). The frame-level clusters miss most showers: on the held-out
  // file every candidate failing TRACK || CALO had E_calo = 0 from clusters,
  // while several carried 1.2-7.8 GeV in their calorimeter hits (dvcs, dvmp,
  // ddis); real children held 12 barrel-ECal clusters above 50 MeV per 100 frames.
  std::string m_cal_source = "hits";
  float m_cal_hit_nsigma = 5.0f;
  float m_cal_hit_sigma_floor = 0.25f;
  // Cap (ns) on the hit time error in the E_calo gate: sigma_t = a/sqrt(E)
  // reaches tens of ns for MeV hits (EcalEndcapP a = 4.06: 41 ns at 10 MeV),
  // which opened +-200 ns windows and summed out-of-time hits of the frame.
  float m_cal_hit_sigma_cap = 2.0f;
  float m_ele_cone          = 0.15f; // rad, electron candidate cone (CandidateFrameContext [11..13])
  float m_ele_beam_energy   = 10.0f; // GeV, for Q2_e
  std::string                    m_cal_time_error_spec = eicrecon::eb::kCaloHitTimeErrorDefault;
  eicrecon::eb::CaloHitTimeError m_cal_terr;
  std::string                    m_cal_time_offset_spec = eicrecon::eb::kCaloHitTimeOffsetDefault;
  eicrecon::eb::CaloHitTimeError m_cal_toff;
  // CALO term with cal_source = hits: passes when ANY calorimeter's in-time
  // energy reaches cal_margin x its minimum detectable energy: from the EIC
  // Yellow Report (arXiv:2103.05419) where it gives one, otherwise from the
  // detector's own reconstruction threshold. Order = m_calhit_collection_names;
  // GeV; 0 = not used.
  //   ScFi barrel ECal   0.050  Table 3.1 "Min E photon": 50 MeV for -2<eta<-1,
  //                             100 MeV for |eta|<1; the barrel ECal reaches
  //                             eta -1.7, so the stricter 50 MeV
  //   Imaging barrel     0      same showers as ScFi (not summed)
  //   EcalEndcapN        0.020  Table 3.1: 20 MeV for -3.5<eta<-2 (PbWO4)
  //   EcalEndcapP        0.050  Table 3.1: 50 MeV for 1<eta<3.5
  //   B0ECal             0.020  no YR number; crystal (PbWO4) lowest detectable
  //                             energy, 20 MeV (YR calorimetry, "Lowest
  //                             detectable energy")
  //   HcalBarrel         0.0306 the YR gives no detection minimum for HCals (the
  //                             jets WG's 500 MeV is a jet-energy cut, not a
  //                             detection limit). The detector's own floor: two
  //                             hits at the reconstruction threshold, 33 ADC of
  //                             65536 over 1 GeV / sampFrac 0.033 = 15.3 MeV each
  //   HcalEndcapN        0.0394 two hits at 0.1875 MeV / sampFrac 0.0095 = 19.7 MeV
  //   HcalEndcapPInsert  0      hits not calibrated (sampling fraction at cluster
  //                             level only; not summed)
  //   LFHCAL             0.0164 two hits at 20 ADC of 65536 over 1 GeV / sampFrac
  //                             0.037 = 8.2 MeV (soft forward pions of exclusive
  //                             channels, e.g. u-channel rho, leave only this)
  //   EcalFarForwardZDC  0.020  no YR number; crystal lowest detectable energy
  //                             (the YR asks for "low-energy photons"; its Pb
  //                             nuclear-decay photons start at 455 MeV)
  // cal_margin 0.75: a 25 % margin for containment, sampling-fraction
  // calibration and the time gate, so a photon at the YR minimum passes.
  std::vector<double> m_cal_yr_min = {0.050, 0.0, 0.020, 0.050, 0.020, 0.0306, 0.0394, 0.0, 0.0164, 0.020};
  double m_cal_margin = 0.75;
  // Delta t0 (stored as weights[1] = nsigma_window * Delta t0): "chi2" =
  // statistical error scaled by sqrt(chi2/ndf) of the averaged hits
  // (default), "stat" = 1/sqrt(sum w) alone (before 2026-10-18).
  std::string m_t0_error = "chi2";
  // flight_spread (ns): how much a particle's real flight time from the
  // collision to the hit can differ from the straight-line r/c that
  // TimeAlignment subtracts. Added in quadrature to each hit's own time error
  // in the t0 estimate only (not in the coincidence windows). The collision's own
  // primary TOF hits sit a median 0.1 ns after t_collision + r/c (beta < 1,
  // helix longer than the chord), 0.15-0.2 ns below 1 GeV/c; with the 25 ps
  // sensor sigma alone the t0 pull had a median of +3.9 (one held-out file).
  // Scan on that file, pull = (t0 - t_collision of the hits that fired) /
  // Delta t0 for TOF-anchored candidates, 16 % / median: 0 ns -1.8 / 3.9,
  // 0.1 ns -0.5 / 1.7, 0.15 ns -0.3 / 1.3, 0.2 ns -0.24 / 1.06, 0.3 ns
  // -0.17 / 0.78. 0.2 ns centres the core (the 84 % point stays at ~30: a
  // tail of secondaries and background in the cell, not a resolution).
  // Negligible against the MPGD's 10 ns.
  float m_flight_spread = 0.2f;

  // In-acceptance definition for the expected-track count stored in
  // weights[11]: stable charged signal MC with pT > pt_min and |eta| <
  // eta_abs. Defaults follow the EIC Yellow Report tracking requirements
  // (|eta| <= 3.5, minimum pT "100 MeV pi"; arXiv:2103.05419). Truth-side
  // bookkeeping only; never a trigger cut.
  double m_acc_pt_min  = 0.1; // GeV/c
  double m_acc_eta_abs = 3.5;

  // eventbuilder:statistics:null: which null model the stored significance
  // (weights[3]) and tail probability (weights[23]) are evaluated against.
  // Named as <law>_<granularity>. The trigger decision itself (count
  // thresholds, always the cell -> band -> global mu ladder) is the same in
  // every mode.
  //   "poisson_cell"   (default) exact Poisson tail on the per-cell,
  //                    leave-one-out mu ladder. Assumes independent hit
  //                    arrivals, which measured overdispersion (Fano > 1,
  //                    from conversion/shower hit families) contradicts, so
  //                    its p-values run too small.
  //   "nbinom_band"    negative-binomial tail, moment-fitted to the frame's
  //                    sideband windowed counts (per-band mean and
  //                    variance): the count law of Poisson-arriving hit
  //                    families. Honest dispersion, band-level conditioning.
  //   "nbinom_cell"    hybrid: negative-binomial tail at the per-cell
  //                    leave-one-out mean, with the band-measured
  //                    dispersion. Cell conditioning and honest dispersion
  //                    together; falls back to poisson_cell wherever
  //                    Fano <= 1.
  //   "empirical_band" rank of cmax against the frame's own sideband
  //                    windowed-count distribution (disjoint dt-wide
  //                    windows, including empty ones; add-one
  //                    p = (#{count >= c} + 1)/(N + 1)). Makes no
  //                    distributional assumption and is self-calibrating;
  //                    its smallest possible p per frame is about
  //                    1/(nphi*nwindows + 1), so pool frames for smaller p.
  // Bare aliases: "poisson" = poisson_cell, "nbinom" = nbinom_band,
  // "empirical" = empirical_band.
  //
  // weights[23] (empirical S) and weights[24] (band Fano factor) are always
  // stored, regardless of mode, so every run carries enough data to compare
  // modes offline.
  std::string m_stat_null = "poisson_cell";

  // The trigger's background ladder granularity is fixed: cell -> band ->
  // global, falling back automatically through mu_min_hits.
  static constexpr int m_mu_mode = 2;
  int m_mu_min_hits = 50;
  // Leave-one-out scoring null (see Process()): the stored S and p_tail are
  // evaluated against mu recomputed without the tested window's own hits.
  // 1 = on (removes self-masking, so a window is never scored against a
  // background estimate it contributed to); 0 = legacy frame-wide null.
  int m_mu_loo = 1;

  // Optional soft-hit rejection before event finding: synchrotron and
  // beam-gas hits are mostly low-eDep. 0 (default) = off.
  bool m_debug_calo = false;
  ParameterRef<bool> debug_calo{
      this, "debug_calo", m_debug_calo,
      "1 = dump each frame's time-aligned calo clusters (>0.1 GeV) to the log — "
      "diagnostic for cluster-time pathologies; score/trigger behavior unchanged"};

  float m_min_edep = 0.0f;
  ParameterRef<float> min_edep{
      this, "min_edep", m_min_edep,
      "minimum hit eDep (GeV) for a hit to participate in event finding; 0 = off"};

  // Simulation-only diagnostic, off by default: isolates the event builder's
  // hit selection from the trigger. On, the trigger's own candidates are
  // replaced by one candidate per injected collision of the frame, at the
  // collision's true time (the earliest stable particle, as in the truth
  // matching), with Delta t0 = 25 ps, marked TRACK and CALO passing and with
  // trigger bit 1 (combined group fired) set; cmax, S and the cell fields are
  // 0. Collisions come from the trigger's own (stream, time) dedup, so two
  // same-class collisions within dt give one candidate. The
  // unfolder then builds each collision's child around its true time;
  // with eventbuilder:unfolder:oracle_membership it also keeps the hits by
  // truth instead of the time gates.
  bool  m_gate_cfg_read   = false; // t0_error_in_gates / cluster sigma_floor, read once
  bool  m_t0_err_gates    = false;
  float m_clu_sigma_floor = 0.0f;
  bool m_oracle_t0 = false;
  bool m_warned_oracle = false;
  ParameterRef<bool> oracle_t0{
      this, "oracle_t0", m_oracle_t0,
      "SIMULATION ONLY: one candidate per injected collision at its true time, replacing the "
      "trigger's candidates (event-builder isolation study)"};

  // True-pile-up truth separation (trigger_classes, weights[25+]). flag
  // (weights[2]) counts the real collisions in a candidate's window and
  // trigger_classes_mask (weights[17]) says which classes they were, but
  // both discard the per-collision (time, stream) pairs. This stores that
  // list: count at weights[25], (time, stream) pairs after. On by default
  // (cheap: a few floats per candidate) since the .trigger_meta.txt
  // sidecar and per-collision hit attribution both need it.
  bool m_store_coincident_list = true;
  ParameterRef<bool> store_coincident_list{
      this, "store_coincident_list", m_store_coincident_list,
      "1 (default) = append the per-candidate coincident-collision "
      "(time, stream) list as trigger_classes, weights[25+] (count at "
      "[25], pairs at [26+2k]/[27+2k]). stream = generatorStatus/1000 of "
      "the collision's base status: 0 = native/tagged primary, >= 10 = a "
      "physics class (class_index = stream-10). 0 = off, weights end "
      "at [24]."};

  // Adaptive-threshold trigger mode: instead of the fixed topology:threshold
  // count, derives the count threshold per frame from that frame's own
  // background density. The expected background count per (bin x window) is
  //   mu = (hits.size() x dt / frame_span) / ncells
  // where dt is the derived combined-group coincidence window (see
  // Process()) and ncells = theta_bins x phi_bins. The trigger fires when a
  // bin's count is statistically incompatible with Poisson(mu): c >= the
  // smallest k with P(X >= k | Poisson(mu)) < p_fake.
  //
  // p_fake is the target accidental probability per (bin x window
  // position). Holding it fixed keeps the fake rate constant across
  // changing background conditions, where a fixed hit count would be too
  // loose in dense frames and too tight in quiet ones. The threshold is
  // floored at topology:threshold, so quiet frames never trigger on a bare
  // hit pair.
  //
  // The candidate's significance, S = -10*log10(p_tail) with
  // p_tail = P(X >= cmax | Poisson(mu)), is a dB-scale rarity score built
  // from the exact Poisson tail (see poissonSurvival). It is not a Gaussian
  // sigma/z-score: the operating mu is routinely below 1, well outside the
  // range where a z-score is meaningful. It is computed in both modes and
  // stored in the candidate (weights[3]), so the operating point can also
  // be chosen offline by cutting on S.
  //
  // p_fake alone selects the mode: a value in (0,1) enables the adaptive
  // per-frame threshold targeting that accidental probability; 0 (the
  // default) or 1 or more means fixed topology:threshold.
  int m_adaptive_threshold = 0;
  ParameterRef<int> adaptive_threshold{
      this, "adaptive_threshold", m_adaptive_threshold,
      "DEPRECATED, ignored — adaptive mode is enabled by p_fake in (0,1); "
      "kept registered only so old command lines don't fail parameter strictness"};
  float m_p_fake = 0.0f;
  ParameterRef<float> p_fake{
      this, "p_fake", m_p_fake,
      "in (0,1): adaptive per-frame Poisson threshold targeting this accidental probability "
      "per (bin x window), smaller = tighter; 0 (default) or >=1: fixed topology:threshold"};

  // The single source of truth for the trigger mode (see p_fake above).
  bool adaptiveMode() {
    const double p = double(p_fake());
    return p > 0.0 && p < 1.0;
  }

  // Resolution-group refinement of the adaptive-threshold mode. The combined
  // window dt is sized for MPGD (sigma about 10 ns; see the derivation in
  // Process()), which wastes TOF's much better timing resolution: a TOF
  // pair inside its own tight dt_tof is far more significant than the same
  // pair judged against dt. In adaptive mode the trigger therefore fires on
  // either group: the combined group (all fast hits within dt), or the TOF
  // group (TOF hits only, within dt_tof), each tested against its own
  // Poisson background with the same p_fake. Silicon has no trigger group:
  // it cannot time-resolve events. Both group significances are stored per
  // candidate regardless of mode. Neither dt nor dt_tof is a separate
  // parameter: both derive per frame from nsigma_window (see Process()).
  //
  // Floor on the TOF-group count threshold, the TOF-group counterpart of
  // topology:threshold. Registered next to it in Configure(), as
  // "eventbuilder:topology:threshold_tof".
  int m_threshold_tof = 2;
  bool m_far_forward = false;
  std::vector<double> m_cal_seed_min;
  bool m_mpgd = true;

  // Trigger detectors: TOF (0,1) plus MPGD (2..5). Silicon (6..9) is
  // carried by the unfolder but excluded from event finding.
  static constexpr size_t kNumTriggerDet = 6;
  static constexpr int kCalSeedDet = 16; // FastHit::det of calorimeter seed hits = 16 + calo hit collection index

  std::vector<std::string> m_trk_collection_names = {
      "TOFBarrelTimeAlignRecHits",          "TOFEndcapTimeAlignRecHits",
      "MPGDBarrelTimeAlignRecHits",         "OuterMPGDBarrelTimeAlignRecHits",
      "BackwardMPGDEndcapTimeAlignRecHits", "ForwardMPGDEndcapTimeAlignRecHits",
      "SiBarrelVertexTimeAlignRecHits",     "SiBarrelTrackerTimeAlignRecHits",
      "SiEndcapTrackerTimeAlignRecHits",    "B0TrackerTimeAlignRecHits",
      "ForwardRomanPotTimeAlignRecHits"};

  VariadicPodioInput<edm4eic::TrackerHit, true, true> m_trk_in{this, m_trk_collection_names};
  PodioInput<edm4hep::MCParticle, true> m_mc_in{this, "MCParticles"};

  // Calorimeter clusters (time-aligned, frame level). Used only to compute
  // the stored calorimeter-coincidence energy (weights[9]): the summed
  // cluster energy within the candidate's own combined window dt of t0.
  // Never part of the trigger decision, so efficiency is unaffected. A real
  // collision deposits GeV-scale synchronous calo energy, while a
  // background splash deposits only about an MeV, so this energy sum
  // separates real from fake candidates better than any count-based
  // statistic; see the eventbuilder README, "Outlook / TODO".
  //
  // 11 entries, deliberately (the last is padding): JOmniFactory distributes
  // a flat wiring-tag list evenly across variadic inputs, and m_trk_in above
  // also has 11.
  // EcalLumiSpec has no plugin yet; as an optional input it resolves to
  // nullptr until one is wired, at which point it starts contributing
  // automatically.
  std::vector<std::string> m_calo_collection_names = {
      "B0ECalTimeAlignClusters", "EcalBarrelTimeAlignClusters",
      "EcalEndcapNTimeAlignClusters", "EcalEndcapPTimeAlignClusters",
      "HcalBarrelTimeAlignClusters", "HcalEndcapPInsertTimeAlignClusters",
      "LFHCALTimeAlignClusters", "EcalFarForwardZDCTimeAlignClusters",
      "HcalFarForwardZDCTimeAlignClusters", "EcalLumiSpecTimeAlignClusters",
      "EventBuilderPaddingClusters"};
  VariadicPodioInput<edm4eic::Cluster, true, true> m_clu_in{this, m_calo_collection_names};

  // Calorimeter rec hits (frame level) for E_calo with cal_source = hits:
  // the energy within the candidate's time, hit by hit, r/c-aligned like the
  // child's calo gate. Eleven collections (the last is padding), so the three variadic inputs stay the
  // same size (JOmniFactory splits the flat input list evenly).
  std::vector<std::string> m_calhit_collection_names = {
      "EcalBarrelScFiRecHitFrame", "EcalBarrelImagingRecHitFrame", "EcalEndcapNRecHitFrame",
      "EcalEndcapPRecHitFrame",    "B0ECalRecHitFrame",            "HcalBarrelRecHitFrame",
      "HcalEndcapNRecHitFrame",    "HcalEndcapPInsertRecHitFrame", "LFHCALRecHitFrame",
      "EcalFarForwardZDCRecHitFrame", "EventBuilderPaddingRecHits"};
  VariadicPodioInput<edm4eic::CalorimeterHit, true, true> m_calhit_in{this, m_calhit_collection_names};

  PodioOutput<edm4hep::EventHeader> m_candidates_out{this, "EventCandidates"};
  // One entry per frame (not per candidate): the frame-constant
  // configuration hoisted out of the per-candidate weights[]. Layout is
  // documented above emitFrameInfo() below. EventUnfolder copies this
  // record into every child event with eventNumber = frame*1000, so
  // offline readers join it to candidates via eventNumber / 1000.
  PodioOutput<edm4hep::EventHeader> m_frame_info_out{this, "EventBuilderFrameInfo"};
  // Why each candidate triggered: one entry per EventCandidates row, same
  // order, weights =
  //   [0] t0 (ns; the unfolder matches children by it)
  //   [1] n_hits, then n_hits x (det, x, y, z, t, sigma, edep): the fast hits
  //       of the fired window in the winning (theta, phi) cell -- the
  //       coincidence that made cmax (det = m_trk_in index: 0/1 TOF barrel/
  //       endcap, 2-5 MPGD)
  //   then n_trk, n_trk x (kind, x1, y1, z1, t1, x2, y2, z2, t2, q): the
  //       vertex-pointing tracklets counted in n_tracklets; kind 0 = barrel
  //       (q = z0 at the beamline, mm), 1/2 = backward/forward endcap
  //       (q = projective residual r2 - r1*z2/z1, mm); point 1 is the inner
  //   then n_clu, n_clu x (coll, x, y, z, t, sigma, e, nhits): the clusters
  //       summed into E_calo (coll = m_clu_in index)
  // Positions in mm, times in ns (time-aligned), energies in GeV.
  PodioOutput<edm4hep::EventHeader> m_explain_out{this, "TriggerExplanation"};
  // What only the frame knows about a candidate, for the candidate GNN: one
  // entry per EventCandidates row, same order, weights =
  //   [0] t0 (ns; the unfolder matches children by it)
  //   [1] candidates in the frame          [2] fast hits in the frame
  //   [3] t0 - previous candidate's t0     [4] next candidate's t0 - t0  (ns; 1e4 if none)
  //   [5] previous candidate's cmax        [6] next candidate's cmax     (0 if none)
  //   [7] previous candidate's S           [8] next candidate's S        (0 if none)
  //   [9] other candidates within dt of t0 [10] frame-wide mu (fast hits per cell per window)
  // Truth-free: computed from the emitted candidates and the frame's hits.
  PodioOutput<edm4hep::EventHeader> m_frame_ctx_out{this, "CandidateFrameContext"};

  void Configure() {
    auto* pm = GetApplication()->GetJParameterManager();
    pm->SetDefaultParameter("eventbuilder:statistics:cp_merge_tof_ns", m_cp_merge_tof_ns,
        "compound_cell null: TOF hits within this time (ns) ...");
    pm->SetDefaultParameter("eventbuilder:statistics:cp_merge_tof_mm", m_cp_merge_tof_mm,
        "... and this distance (mm) are one cluster when measuring hits per cluster");
    pm->SetDefaultParameter("eventbuilder:statistics:cp_merge_mpgd_ns", m_cp_merge_mpgd_ns,
        "compound_cell null: MPGD hits within this time (ns) ...");
    pm->SetDefaultParameter("eventbuilder:statistics:cp_merge_mpgd_mm", m_cp_merge_mpgd_mm,
        "... and this distance (mm) are one cluster when measuring hits per cluster");
    pm->SetDefaultParameter("eventbuilder:topology:coincidence", m_coincidence,
        "'window' = >= k hits of a cell within the dt window; 'pair' = >= k hits of a cell "
        "mutually compatible within nsigma_window x sqrt(sigma_a^2 + sigma_b^2)");
    pm->SetDefaultParameter("eventbuilder:topology:pair_late_ns", m_pair_late_ns,
        "pair mode: extra LATE acceptance (ns) of a hit relative to the anchor hit");
    pm->SetDefaultParameter("eventbuilder:topology:count", m_count_mode,
        "counting unit of the topology trigger: hits (default) or clusters (a hit counts only "
        "without an earlier counted same-family hit within merge_*_ns and merge_*_mm)");
    pm->SetDefaultParameter("eventbuilder:topology:merge_tof_ns", m_merge_tof_ns,
        "count=clusters: TOF hits closer than this in time (ns) ...");
    pm->SetDefaultParameter("eventbuilder:topology:merge_tof_mm", m_merge_tof_mm,
        "... and this in space (mm) are one cluster");
    pm->SetDefaultParameter("eventbuilder:topology:merge_mpgd_ns", m_merge_mpgd_ns,
        "count=clusters: MPGD hits closer than this in time (ns) ...");
    pm->SetDefaultParameter("eventbuilder:topology:merge_mpgd_mm", m_merge_mpgd_mm,
        "... and this in space (mm) are one cluster");
    pm->SetDefaultParameter("eventbuilder:topology:threshold", m_threshold,
        "minimum time-coincident hits in one (theta,phi) bin to fire the trigger; "
        "0 or 1 = 'no topology tightening' and clamp to the physical minimum (2), "
        "since a coincidence and a weighted t0 need at least a pair of hits");
    pm->SetDefaultParameter("eventbuilder:topology:theta_bins", m_theta_bins,
        "topology grid: number of polar-angle bins over [0, pi]");
    pm->SetDefaultParameter("eventbuilder:topology:phi_bins", m_phi_bins,
        "topology grid: number of azimuth bins over [0, 2pi)");
    pm->SetDefaultParameter("eventbuilder:topology:threshold_tof", m_threshold_tof,
        "minimum time-coincident TOF-group hits (within dt_tof, see Process()) in one "
        "(theta,phi) bin; same semantics and clamp-to-2 as topology:threshold");
    pm->SetDefaultParameter("eventbuilder:trigger:far_forward", m_far_forward,
        "1 = B0 tracker and Roman pot hits take part in event finding, in the TOF group");
    pm->SetDefaultParameter("eventbuilder:trigger:cal_seed_min", m_cal_seed_min,
        "calorimeter hits at or above this energy (GeV) take part in event finding like fast tracker "
        "hits; one value per calorimeter hit collection, same order as cal_yr_min; 0 or missing = off");
    pm->SetDefaultParameter("eventbuilder:trigger:mpgd", m_mpgd,
        "0 = MPGD hits do not create candidates: only the TOF group fires, at topology:threshold_tof");
    pm->SetDefaultParameter("eventbuilder:trigger:flight_spread", m_flight_spread,
        "spread (ns) of the real flight time around r/c (beta < 1, curved tracks), added in "
        "quadrature to each hit's time error in the t0 estimate");
    pm->SetDefaultParameter("eventbuilder:trigger:t0_error", m_t0_error,
        "Delta t0: 'chi2' = 1/sqrt(sum w) scaled by sqrt(chi2/ndf) of the averaged hits "
        "(default); 'stat' = 1/sqrt(sum w) alone (legacy)");
    pm->SetDefaultParameter("eventbuilder:trigger:merge_nsigma", m_merge_nsigma,
        "merge candidates whose t0 agree within merge_nsigma x hypot(Delta t0_a, Delta t0_b), "
        "keeping the most precise; 0 = off");
    pm->SetDefaultParameter("eventbuilder:trigger:cal_source", m_cal_source,
        "E_calo from 'hits' (calo rec hits within cal_hit_nsigma of t0 after r/c, default) "
        "or 'clusters' (time-aligned clusters, legacy)");
    pm->SetDefaultParameter("eventbuilder:trigger:cal_hit_nsigma", m_cal_hit_nsigma,
        "cal_source=hits: half-width in units of max(hit time error, cal_hit_sigma_floor)");
    pm->SetDefaultParameter("eventbuilder:trigger:cal_hit_sigma_floor", m_cal_hit_sigma_floor,
        "cal_source=hits: floor (ns) on the hit time error");
    pm->SetDefaultParameter("eventbuilder:trigger:cal_yr_min", m_cal_yr_min,
        "cal_source=hits: per-calorimeter minimum energy (GeV) from the EIC Yellow Report, in the "
        "order of the calo hit inputs (ScFi, Imaging, EcalEndcapN, EcalEndcapP, B0ECal, HcalBarrel, "
        "HcalEndcapN, HcalEndcapPInsert, LFHCAL, EcalFarForwardZDC); 0 = not used");
    pm->SetDefaultParameter("eventbuilder:trigger:cal_margin", m_cal_margin,
        "cal_source=hits: the CALO term passes when any calorimeter's in-time energy reaches "
        "cal_margin x cal_yr_min");
    pm->SetDefaultParameter("eventbuilder:electron:cone", m_ele_cone,
                            "Electron candidate (GNN context): cone (rad) around the most energetic "
                            "in-time hit of the ScFi barrel and backward ECal");
    pm->SetDefaultParameter("eventbuilder:electron:beam_energy", m_ele_beam_energy,
                            "Electron beam energy (GeV) for the electron-method Q2 of the GNN context");
    pm->SetDefaultParameter("eventbuilder:cal_time_error", m_cal_time_error_spec,
                            eicrecon::eb::kCaloHitTimeErrorHelp);
    m_cal_terr = eicrecon::eb::CaloHitTimeError::parse(m_cal_time_error_spec);
    pm->SetDefaultParameter("eventbuilder:cal_time_offset", m_cal_time_offset_spec,
                            eicrecon::eb::kCaloHitTimeOffsetHelp);
    m_cal_toff = eicrecon::eb::CaloHitTimeError::parse(m_cal_time_offset_spec);
    pm->SetDefaultParameter("eventbuilder:trigger:cal_hit_sigma_cap", m_cal_hit_sigma_cap,
        "cal_source=hits: cap (ns) on the hit time error (time error 0: 1 ns)");
    pm->SetDefaultParameter("eventbuilder:trigger:merge_ratio", m_merge_ratio,
        "merge only candidates whose Delta t0 differ by less than this factor; 0 = any");
    pm->SetDefaultParameter("eventbuilder:trigger:consume", m_consume,
        "what a fired candidate removes from the scan: 'used' = the hits that formed its t0, "
        "then the same window is evaluated again (default); 'window' = the whole dt window (legacy)");
    pm->SetDefaultParameter("eventbuilder:trigger:t0_hits", m_t0_hits,
        "hits t0 is computed from: 'cell' = the fired cell's hits (default); "
        "'window' = every fast hit in the dt window (legacy)");
    pm->SetDefaultParameter("eventbuilder:trigger:t0_estimator", m_t0_estimator,
        "t0 estimator: 'mean' = weighted mean of the t0 hits ("
        "late-tail biased ~+1 ns, smallest breakdown tail); 'leading' = "
        "coincidence-confirmed leading-edge anchored mean (bias-free median); "
        "'mode' = densest-group anchored mean (default)");
    pm->SetDefaultParameter("eventbuilder:findable:pt_min", m_acc_pt_min,
        "in-acceptance expected-track count (weights[11]): minimum MC pT (GeV/c). "
        "Default 0.1 = EIC Yellow Report tracking requirement ('100 MeV pi'). "
        "Truth bookkeeping only — never a trigger cut");
    pm->SetDefaultParameter("eventbuilder:findable:eta_abs", m_acc_eta_abs,
        "in-acceptance expected-track count (weights[11]): maximum MC |eta|. "
        "Default 3.5 = EIC Yellow Report tracking coverage. Truth bookkeeping only");
    pm->SetDefaultParameter("eventbuilder:statistics:null", m_stat_null,
        "null model for the STORED significance weights[3]/[23] (trigger decision "
        "unchanged; granularity is part of the name, <law>_<granularity>): "
        "'poisson_cell' = exact Poisson tail, per-cell LOO mu ladder (legacy; assumes "
        "independent arrivals); 'nbinom_band' = negative-binomial tail moment-fitted "
        "to the frame's per-band sidebands (honest dispersion); 'nbinom_cell' = NB at "
        "the per-cell LOO mean with band-measured Fano dispersion (hybrid); "
        "'empirical_band' = rank against the per-band sideband windowed-count "
        "distribution (assumption-free, self-calibrating). Bare 'poisson'/'nbinom'/"
        "'empirical' alias to poisson_cell/nbinom_band/empirical_band. "
        "'compound_cell' = compound Poisson (Poisson clusters x the frame's measured "
        "hits-per-cluster law), per-cell LOO mean; also sets the adaptive thresholds. "
        "'compound_nb_cell' = the same with NB clusters (band cluster Fano); "
        "'compound_mix_cell' = two-Poisson mixture of clusters (bursty/quiet, per-band EM). "
        "weights[23] (empirical S) and weights[24] (band Fano) are stored in every mode");
    pm->SetDefaultParameter("eventbuilder:topology:mu_min_hits", m_mu_min_hits,
        "minimum frame hits in a cell (or band) for its own mu estimate to be used; "
        "below this the ladder falls back to the band (then global) estimate");
    pm->SetDefaultParameter("eventbuilder:topology:mu_loo", m_mu_loo,
        "1 = leave-one-out scoring null (stored S/p_tail evaluated against mu computed "
        "without the tested window's own hits, removing self-masking circularity); "
        "0 = legacy frame-wide null. Trigger thresholds are frame-wide either way");
    // Tracklet-pointing windows (weights[10], score-only). Sized to absorb
    // solenoid curvature + multiple scattering, NOT detector resolution;
    // defaults tuned offline on sim quantities (barrel AUC 0.864, +endcap
    // 0.911) — retune on reco quantities pending.
    pm->SetDefaultParameter("eventbuilder:tracklet:dphi_barrel", m_trk_dphi_barrel,
        "tracklet: max |dphi| (rad) for a barrel fast-hit pair");
    pm->SetDefaultParameter("eventbuilder:tracklet:dphi_endcap", m_trk_dphi_endcap,
        "tracklet: max |dphi| (rad) for a same-side endcap fast-hit pair");
    pm->SetDefaultParameter("eventbuilder:tracklet:dr_min", m_trk_dr_min,
        "tracklet: min radial lever arm (mm) between barrel layers");
    pm->SetDefaultParameter("eventbuilder:tracklet:dz_min", m_trk_dz_min,
        "tracklet: min |dz| lever arm (mm) between endcap planes");
    pm->SetDefaultParameter("eventbuilder:tracklet:z0_max", m_trk_z0_max,
        "tracklet: max |z0| (mm) of the barrel pair's beamline extrapolation");
    pm->SetDefaultParameter("eventbuilder:tracklet:r_tol", m_trk_r_tol,
        "tracklet: projective r tolerance (mm) for endcap pairs, |r2 - r1*z2/z1|");
    // Trigger-tag bitmask thresholds (weights[16], inclusion tags, score-only).
    pm->SetDefaultParameter("eventbuilder:tags:zone_nhits", m_tag_zone_nhits,
        "tag bits 0/2/4: min cluster nhits for an ECal zone region tag");
    pm->SetDefaultParameter("eventbuilder:tags:b0_min_hits", m_tag_b0_min_hits,
        "tag bit 6: min in-window B0 hits for the far-forward tag");
    pm->SetDefaultParameter("eventbuilder:tags:zdc_min_hits", m_tag_zdc_min_hits,
        "tag bit 7: min summed in-window ZDC-ECal cluster hits");
    // STAGE 1 trigger TRK/CAL thresholds (weights[12]/[14], score-only —
    // see the member declarations above for why these exist unapplied).
    pm->SetDefaultParameter("eventbuilder:trigger:min_tracklets", m_trig_min_tracklets,
        "TRK term of offline TIME && (TRK || CAL): min n_tracklets (weights[10]) "
        "to count as tracker content. Not applied to phys_flag/emission.");
    pm->SetDefaultParameter("eventbuilder:trigger:min_cal_energy", m_trig_min_cal_energy,
        "CAL term with cal_source=clusters (legacy): min summed cluster E_calo (GeV). With "
        "cal_source=hits (default) the CAL term is per calorimeter: cal_margin x cal_yr_min");
    pm->SetDefaultParameter("eventbuilder:trigger:cal_nsigma", m_cal_nsigma,
        "N-sigma half-width for the per-cluster gate feeding e_calo (weights[9]): "
        "gate = N x cluster.getTimeError(). Mirrors CalTimeCoincidence::nsigma.");
    pm->SetDefaultParameter("eventbuilder:trigger:cal_late_nsigma_asym", m_cal_late_nsigma_asym,
        "extra LATE acceptance for the e_calo per-cluster gate, in units of "
        "that cluster's own sigma, added to the + side only. Mirrors "
        "CalTimeCoincidence::late_nsigma_window_asym. UNMEASURED PLACEHOLDER "
        "-- retune via an efficiency/purity scan.");
    pm->SetDefaultParameter("eventbuilder:trigger:cal_min_energy_barrel", m_cal_min_energy_barrel,
        "per-cluster energy floor (GeV) for e_calo, EcalBarrel/HcalBarrel clusters "
        "-- YR near-barrel (|eta|<1) minimum detectable-photon energy.");
    pm->SetDefaultParameter("eventbuilder:trigger:cal_min_energy_forward", m_cal_min_energy_forward,
        "per-cluster energy floor (GeV) for e_calo, every other calo collection "
        "-- YR forward/backward (1<=|eta|<4) minimum detectable-photon energy.");
    pm->SetDefaultParameter("eventbuilder:trigger:veto", m_trig_veto,
        "1 = ACTUALLY apply TIME && (TRK || CAL): a candidate failing both "
        "min_tracklets and min_cal_energy is dropped before emission (ACTS/"
        "CaloIsland never run on it). DESTRUCTIVE for real candidates -- not "
        "reversible without reprocessing at veto=0. 0 (default) = score-only, "
        "matches weights[13]/[15] without affecting output.");
    // A coincidence needs at least 2 hits: fewer cannot form a cluster, and
    // t0 over 0 hits is undefined. Treat a threshold of 0 or 1 as "no
    // topology cut" and clamp it to 2, the minimum pair, so behavior and
    // the stored value (EventBuilderFrameInfo weights[5]) stay consistent.
    if (m_threshold < 2)
      m_threshold = 2;
    if (m_threshold_tof < 2)
      m_threshold_tof = 2;
  }

  void ChangeRun(int32_t /*run_nr*/) {}

  // One time-aligned trigger hit, flattened across detectors.
  struct FastHit {
    double time;
    float sigma;
    bool is_tof; // detector index 0/1 (TOF barrel/endcap) vs MPGD (2-5)
    Int_t theta1, phi1, theta2, phi2;
    // Cylindrical position and barrel/endcap split. Used only by the
    // tracklet-pointing score at emit time (weights[10]), never by the
    // trigger. Barrel layers: TOFBarrel(0), MPGDBarrel(2),
    // OuterMPGDBarrel(3). Endcap disks: TOFEndcap(1), Backward(4)/Forward(5)
    // MPGDEndcap.
    float r_cyl, z_pos, phi_raw;
    bool is_barrel;
    // For TriggerExplanation only: which input collection (m_trk_in index),
    // Cartesian x/y (z is z_pos) and the deposited energy.
    int   det  = -1;
    float x = 0.f, y = 0.f, edep = 0.f;
    // Counted by the topology trigger (always true for count=hits).
    bool counts = true;
  };

  // Incremental per-cell windowed-count tracker: one instance per (grid,
  // cell); see tof1/tof2 in Process(). It tracks the best hit count
  // achievable in any `window`-wide span, among the hits currently active
  // in this cell (within the outer scan's [lo, hi) range), and updates that
  // count on Insert()/EvictFront() as hits enter or leave. Reading `best` is
  // O(1). A caller's combined max across all cells (for example, cmax_tof
  // in Process()) then costs O(ncells) per query. This class is generic in
  // the hit pool it tracks (today, the TOF-only pool); a future second
  // detector group with its own window width can reuse it unchanged.
  //
  // Correctness argument:
  //  - Insert(idx) treats idx as a candidate window END, looking backward:
  //    it advances back_lo (the earliest active hit still within `window`
  //    of idx) forward as needed. The window ending at idx then has count
  //    active.size() - back_lo. Recording the max of this over every
  //    insertion covers the same candidate windows as a forward scan (try
  //    every start, grow forward), just walked in the opposite direction,
  //    so both give the same true max.
  //  - EvictFront() removes the earliest active hit in this cell, mirroring
  //    the outer scan's lo advancing. If that hit was not part of the
  //    window achieving `best` (best_pos > 0), `best` is unaffected and its
  //    index only shifts down by one. If it was part of that window
  //    (best_pos == 0), `best` may no longer be achievable, so Recompute()
  //    reruns a two-pointer scan, now bounded by this cell's own active
  //    size instead of the whole window's hit count.
  //
  //  Amortized cost over one frame: O(n) for Insert, plus the sum of every
  //  Recompute()'s cost. When background spreads roughly evenly across
  //  cells, that sum stays small, since each cell's active size is a
  //  fraction of n. If nearly all hits land in one cell, Recompute() can
  //  fire often and this degrades toward O(n) per query; it is a real
  //  improvement in the typical case, not a guarantee independent of how
  //  background is distributed.
  struct CellTracker {
    std::deque<size_t> active;   // global hit indices in this cell, time-ordered
    size_t back_lo   = 0;        // position in `active`: earliest hit still
                                  // within `window` of the most recent insertion
    int best         = 0;        // best count-in-window among all insertions so far
    size_t best_pos  = 0;        // position in `active` where that window starts

    void Insert(size_t idx, const std::vector<FastHit>& hits, float window) {
      active.push_back(idx);
      while (hits[idx].time - hits[active[back_lo]].time > double(window))
        ++back_lo;
      const int count = int(active.size() - back_lo);
      if (count > best) {
        best     = count;
        best_pos = back_lo;
      }
    }

    void EvictFront(const std::vector<FastHit>& hits, float window) {
      active.pop_front();
      if (back_lo > 0)
        --back_lo;
      if (best_pos == 0)
        Recompute(hits, window);
      else
        --best_pos;
    }

    // Remove one hit from anywhere in the cell (consume=used): erase and recount.
    void Remove(size_t idx, const std::vector<FastHit>& hits, float window) {
      for (auto it = active.begin(); it != active.end(); ++it)
        if (*it == idx) {
          active.erase(it);
          Recompute(hits, window);
          return;
        }
    }

    void Recompute(const std::vector<FastHit>& hits, float window) {
      best = 0;
      back_lo = 0;
      best_pos = 0;
      if (active.empty())
        return;
      size_t i = 0, j = 0;
      while (i < active.size()) {
        while (j < active.size() &&
               hits[active[j]].time - hits[active[i]].time <= double(window))
          ++j;
        const int count = int(j - i);
        if (count > best) {
          best     = count;
          best_pos = i;
        }
        ++i;
        if (j < i)
          j = i;
      }
    }
  };

  void Process(int32_t run_number, uint64_t event_number) {
    // t0sigma = nsigma_window x Delta t0 is divided back out by the merge and
    // the truth matching: 0 would give NaN windows (every collision credited).
    if (!(nsigma_window() > 0.0f))
      throw JException("eventbuilder:trigger:nsigma_window must be > 0 (got %f)", double(nsigma_window()));
    // Topology grid dimensions (runtime; two staggered grids of ntheta x nphi).
    const int ntheta = std::max(1, m_theta_bins);
    const int nphi   = std::max(1, m_phi_bins);
    const int ncells = ntheta * nphi;

    // -- 1. Flatten the fast (TOF+MPGD) hits, with their (theta,phi) bins ------
    std::vector<FastHit> hits;
    for (size_t det = 0; det < m_trk_in().size(); ++det) {
      if (det >= kNumTriggerDet && !(m_far_forward && det >= 9))
        continue;
      const auto* coll = m_trk_in().at(det);
      if (coll == nullptr)
        continue;
      for (const auto& hit : *coll) {
        const float sigma = hit.getTimeError();
        if (!(sigma > 0.0f))
          continue; // unusable resolution (unset or zero); would blow up the 1/sigma^2 weight
        if (min_edep() > 0.0f && hit.getEdep() < min_edep())
          continue; // soft background hit; excluded from event finding only
        const double hx = hit.getPosition()[0], hy = hit.getPosition()[1],
                     hz = hit.getPosition()[2];
        FastHit fh{hit.getTime(), sigma, det < 2 || det >= 9, 999, 999, 999, 999,
                   float(std::sqrt(hx * hx + hy * hy)), float(hz),
                   float(std::atan2(hy, hx)),
                   det == 0 || det == 2 || det == 3};
        thetaPhiBinCalc(hx, hy, hz, ntheta, nphi, fh.theta1, fh.phi1, fh.theta2, fh.phi2);
        fh.det  = int(det);
        fh.x    = float(hx);
        fh.y    = float(hy);
        fh.edep = float(hit.getEdep());
        hits.push_back(fh);
      }
    }
    for (size_t cd = 0; cd < m_calhit_in().size() && cd < m_cal_seed_min.size(); ++cd) {
      const auto* hin = m_calhit_in().at(cd);
      if (hin == nullptr || !(m_cal_seed_min[cd] > 0.0))
        continue;
      const auto& name = m_calhit_collection_names[cd];
      for (const auto& h : *hin) {
        if (h.getEnergy() < m_cal_seed_min[cd])
          continue;
        const auto& p = h.getPosition();
        const double r = std::sqrt(double(p.x) * p.x + double(p.y) * p.y + double(p.z) * p.z);
        const double te = m_cal_terr.sigma(name, h.getTimeError(), h.getEnergy());
        FastHit fh{double(h.getTime()) - r / 299.792458 - m_cal_toff.offset(name, h.getEnergy()),
                   float(std::clamp(te > 0.0 ? te : 1.0, double(m_cal_hit_sigma_floor),
                                    double(m_cal_hit_sigma_cap))),
                   false, 999, 999, 999, 999, float(std::hypot(p.x, p.y)), float(p.z),
                   float(std::atan2(p.y, p.x)), false};
        thetaPhiBinCalc(p.x, p.y, p.z, ntheta, nphi, fh.theta1, fh.phi1, fh.theta2, fh.phi2);
        fh.det  = kCalSeedDet + int(cd);
        fh.x    = p.x;
        fh.y    = p.y;
        fh.edep = h.getEnergy();
        hits.push_back(fh);
      }
    }
    std::sort(hits.begin(), hits.end(),
              [](const FastHit& a, const FastHit& b) { return a.time < b.time; });
    if (m_count_mode == "clusters") {
      // A hit counts unless an earlier COUNTED hit of the same family sits
      // within the merge distance in time and space (see m_count_mode).
      const double tmax = std::max(m_merge_tof_ns, m_merge_mpgd_ns);
      std::vector<size_t> kept;
      size_t first = 0; // first kept index still within tmax of the current hit
      for (size_t j = 0; j < hits.size(); ++j) {
        FastHit& h = hits[j];
        while (first < kept.size() && h.time - hits[kept[first]].time > tmax)
          ++first;
        const double tau = h.is_tof ? m_merge_tof_ns : m_merge_mpgd_ns;
        const double rho = h.is_tof ? m_merge_tof_mm : m_merge_mpgd_mm;
        for (size_t q = kept.size(); q-- > first;) {
          const FastHit& o = hits[kept[q]];
          if (h.time - o.time > tau)
            continue;
          if (o.is_tof != h.is_tof)
            continue;
          const double dx = h.x - o.x, dy = h.y - o.y, dz = h.z_pos - o.z_pos;
          if (dx * dx + dy * dy + dz * dz <= rho * rho) {
            h.counts = false;
            break;
          }
        }
        if (h.counts)
          kept.push_back(j);
      }
    }
    size_t n_count = 0; // counted hits (all of them for count=hits)
    for (const auto& h : hits)
      n_count += h.counts ? 1 : 0;
    // compound_cell: the frame's hits-per-cluster law q[m-1] = P(M = m)
    // compound_nb_cell / compound_mix_cell: the cluster count itself is not
    // Poisson (measured on gold-coating frames: cluster Fano 3.0 in the theta
    // row nearest the electron beam, 1.85 in the next, 1.07-1.18 elsewhere;
    // synchrotron photons arrive in bunch-locked bursts). NB: a gamma-mixed
    // Poisson with the band's measured cluster dispersion. mix: a two-Poisson
    // mixture (bursty vs quiet windows) fitted per band and frame by EM on the
    // per-window cluster counts. Both keep the frame's hits-per-cluster law.
    const bool compound = (m_stat_null == "compound_cell" || m_stat_null == "compound_nb_cell" ||
                           m_stat_null == "compound_mix_cell") && m_count_mode != "clusters";
    std::vector<double> cp_q;
    double cp_mean_m = 1.0;
    std::vector<size_t> leaders; // cluster leaders (first hit of each cluster)
    if (compound && !hits.empty()) {
      std::vector<int> size_of(hits.size(), 0);
      const double tmax = std::max(m_cp_merge_tof_ns, m_cp_merge_mpgd_ns);
      size_t first = 0;
      for (size_t j = 0; j < hits.size(); ++j) {
        const FastHit& h = hits[j];
        while (first < leaders.size() && h.time - hits[leaders[first]].time > tmax)
          ++first;
        const double tau = h.is_tof ? m_cp_merge_tof_ns : m_cp_merge_mpgd_ns;
        const double rho = h.is_tof ? m_cp_merge_tof_mm : m_cp_merge_mpgd_mm;
        size_t best = hits.size();
        double best_d2 = rho * rho;
        for (size_t q = first; q < leaders.size(); ++q) {
          const FastHit& o = hits[leaders[q]];
          if (o.is_tof != h.is_tof || h.time - o.time > tau)
            continue;
          const double dx = h.x - o.x, dy = h.y - o.y, dz = h.z_pos - o.z_pos;
          const double d2 = dx * dx + dy * dy + dz * dz;
          if (d2 <= best_d2) {
            best_d2 = d2;
            best    = leaders[q];
          }
        }
        if (best == hits.size()) {
          leaders.push_back(j);
          size_of[j] = 1;
        } else {
          ++size_of[best];
        }
      }
      constexpr int kMaxM = 64; // sizes above are lumped into the last bin
      cp_q.assign(kMaxM, 0.0);
      for (size_t l : leaders)
        cp_q[std::min(size_of[l], kMaxM) - 1] += 1.0;
      for (auto& v : cp_q)
        v /= double(leaders.size());
      cp_mean_m = double(hits.size()) / double(leaders.size());
    }

    // -- 2. Per-frame resolution-derived coincidence windows --------------------
    // dt and dt_tof are not fixed constants. Each is the widest pairwise
    // time gap that two hits of this frame's own measured resolution could
    // genuinely differ by, at nsigma_window confidence. For a pair with
    // resolutions sigma_a and sigma_b, the matched width is
    // sqrt(sigma_a^2 + sigma_b^2), which is largest when both hits sit at
    // the pool's own worst resolution. So max(sigma) times sqrt(2) is the
    // exact worst-case pairwise width, not an approximation. max_sigma_all
    // is dominated by MPGD (about 10 ns) whenever any MPGD hit is present,
    // which background alone guarantees in practice. max_sigma_tof is the
    // TOF-only subset's own resolution (about 30 ps). Both are measured
    // directly from this frame's hits, so this adds no parameter beyond
    // nsigma_window itself.
    float max_sigma_all = 0.0f, max_sigma_tof = 0.0f;
    size_t n_tof = 0;
    for (const auto& h : hits) {
      max_sigma_all = std::max(max_sigma_all, h.sigma);
      if (h.is_tof && h.counts) {
        ++n_tof;
        max_sigma_tof = std::max(max_sigma_tof, h.sigma);
      }
    }
    const float dt     = float(m_nsigma_window) * std::sqrt(2.0f) * max_sigma_all;
    const float dt_tof = float(m_nsigma_window) * std::sqrt(2.0f) * max_sigma_tof;

    // -- MC collision times (for the flag count and mc_t) -----------------------
    // One unified loop over every real-collision final-state particle.
    // Every physics class sits in its own 1000-wide band at
    // 10000 + class_index*1000, so a stable primary of class k is
    // 10000 + k*1000 + 1 and the top class ends at 35999 -- inside the
    // 16-bit ceiling DDG4 imposes on generatorStatus (see status_bands.py).
    // Native status 1 (a tagged primary from a legacy single-class run) is
    // still accepted and carries stream 0. `stream` is status/1000 of the
    // particle's own status: 0 = native primary, >= 10 = a physics class
    // (class_index = stream - 10). It is only ever used as a per-class
    // grouping key here, so it works unchanged for the legacy 10000-wide
    // layout too. Machine background (status < 10000, bands 2000-6999)
    // never enters this list. Every stable primary of one
    // collision carries that collision's frame time, so this dedupes by
    // (stream, time) within the frame-derived coincidence window to get one
    // entry per injected collision; two different classes' collisions
    // landing close in time must not merge into one entry.
    std::vector<double> collision_times;
    std::vector<int> collision_nexp; // per-collision in-acceptance stable charged
                                     // (the n_expected count, weights[11])
    std::vector<int> collision_stream;
    if (m_mc_in() != nullptr) {
      const double dedup = double(dt);
      for (const auto& mcp : *m_mc_in()) {
        const int status = mcp.getGeneratorStatus();
        const bool native_primary = (status == 1);
        const bool physics_stable = (status >= 10000 && status % 1000 == 1);
        if (!native_primary && !physics_stable)
          continue; // not a real-collision final-state particle
        const int stream = native_primary ? 0 : status / 1000;
        const double t = mcp.getTime();
        int ci = -1;
        // One collision's stable particles span up to ~40 ns (decays in
        // flight; 99 % within 20 ns on gold-coating frames), hence the dt
        // merge. Its time is the EARLIEST of them, the collision itself, not
        // whichever particle comes first in the list: the truth matching
        // window around t0 is now ~1 ns, not dt.
        for (size_t j = 0; j < collision_times.size(); ++j)
          if (collision_stream[j] == stream && std::abs(collision_times[j] - t) < dedup) {
            ci = int(j);
            collision_times[j] = std::min(collision_times[j], t);
            break;
          }
        if (ci < 0) {
          collision_times.push_back(t);
          collision_nexp.push_back(0);
          collision_stream.push_back(stream);
          ci = int(collision_times.size()) - 1;
        }
        if (std::abs(mcp.getCharge()) > 0.01) {
          const auto p    = mcp.getMomentum();
          const double pt = std::hypot(double(p.x), double(p.y));
          if (pt > m_acc_pt_min &&
              std::abs(std::asinh(double(p.z) / pt)) < m_acc_eta_abs)
            ++collision_nexp[ci];
        }
      }
    }

    // Calorimeter clusters of this frame, sorted by time. Used only at
    // emit time, for the windowed energy sum (weights[24]) and the
    // trigger-tag bitmask (weights[16]). `coll` indexes
    // m_calo_collection_names (1 = barrel ECal, 2 = backward ECal, 3 =
    // forward ECal, 7 = ZDC ECal: the zones the bitmask reads). nhits is
    // the cluster hit count, the regional hit multiplicity the bitmask
    // thresholds on.
    struct CaloCl {
      double t, e;
      float sigma; // clu.getTimeError(): the calo-specific per-cluster
                   // resolution that e_calo's gate uses below, not dt
                   // (which is TOF/MPGD hit resolution; see max_sigma_all).
      int coll, nhits;
      float x = 0.f, y = 0.f, z = 0.f; // for TriggerExplanation only
      bool operator<(const CaloCl& o) const { return t < o.t; }
    };
    std::vector<CaloCl> calo_te;
    for (size_t cd = 0; cd < m_clu_in().size(); ++cd) {
      const auto* cin = m_clu_in().at(cd);
      if (cin == nullptr)
        continue; // optional input: detector variant without this calo
      for (const auto& clu : *cin) {
        CaloCl cc{double(clu.getTime()), double(clu.getEnergy()), clu.getTimeError(), int(cd),
                  int(clu.getNhits())};
        cc.x = clu.getPosition().x;
        cc.y = clu.getPosition().y;
        cc.z = clu.getPosition().z;
        calo_te.push_back(cc);
      }
    }
    std::sort(calo_te.begin(), calo_te.end()); // kept sorted for the debug_calo dump only
    // Calo rec hits, r/c-aligned, for cal_source = hits
    struct CaloHitT { double t, e, win; int det; double x, y, z; };
    std::vector<CaloHitT> calhits;
    if (m_cal_source == "hits") {
      for (size_t cd = 0; cd < m_calhit_in().size(); ++cd) {
        // Not summed: EcalBarrelImaging (index 1) measures the same barrel
        // showers as EcalBarrelScFi (both scaled to the full shower energy,
        // BEMC.cc), and HcalEndcapPInsert (index 7) applies its sampling
        // fraction only at cluster level, so its hits are ~39x low. Both
        // stay in the input list so the three variadic inputs keep ten each.
        if (cd == 1 || cd == 7 || cd >= m_cal_yr_min.size() || !(m_cal_yr_min[cd] > 0.0))
          continue;
        const auto* hin = m_calhit_in().at(cd);
        if (hin == nullptr)
          continue;
        for (const auto& h : *hin) {
          const auto& p = h.getPosition();
          const double r = std::sqrt(double(p.x) * p.x + double(p.y) * p.y + double(p.z) * p.z);
          const double te =
              m_cal_terr.sigma(m_calhit_collection_names[cd], h.getTimeError(), h.getEnergy());
          // same per-hit sigma as the child's calo gate (EventUnfolder): 1 ns
          // when unset (HcalEndcapN, B0ECal, ZDC carry no time error), then
          // floored and capped
          const double s = std::clamp(te > 0.0 ? te : 1.0, double(m_cal_hit_sigma_floor),
                                      double(m_cal_hit_sigma_cap));
          calhits.push_back({double(h.getTime()) - r / 299.792458 -
                                 m_cal_toff.offset(m_calhit_collection_names[cd], h.getEnergy()),
                             double(h.getEnergy()),
                             double(m_cal_hit_nsigma) * s, int(cd), double(p.x), double(p.y),
                             double(p.z)});
        }
      }
    }
    if (debug_calo()) {
      // Opt-in diagnostic (eventbuilder:trigger:debug_calo=1): dumps the
      // frame's time-aligned clusters, so cluster-time problems (for
      // example, a cluster whose time is unset and lands at -r/c after
      // alignment) are visible without persisting Timeslice-level
      // collections.
      jout << "EB debug_calo frame=" << event_number << " nclusters=" << calo_te.size() << jendl;
      for (const auto& c : calo_te)
        if (c.e > 0.1)
          jout << "  coll=" << c.coll << " t=" << c.t << " E=" << c.e
               << " nhits=" << c.nhits << jendl;
    }

    // B0 hit times (sorted). Tracker input index 9. Not part of event
    // finding; used only by the bitmask's far-forward tag (bit 6).
    std::vector<double> b0_times;
    if (m_trk_in().size() > 9 && m_trk_in().at(9) != nullptr)
      for (const auto& hit : *m_trk_in().at(9))
        b0_times.push_back(double(hit.getTime()));
    std::sort(b0_times.begin(), b0_times.end());

    // -- 3. O(N) sliding-window coincidence + (theta,phi) topology trigger -----
    // Per-frame background density estimate, used by the adaptive threshold
    // and by the stored per-candidate significance in both modes. Signal
    // contaminates mu by only a few percent (one cluster among roughly
    // dT/dt window positions), so this is ignored.
    double mu = 0.0, mu_tof = 0.0;
    double dT = double(dt);
    if (hits.size() >= 2) {
      dT     = std::max(double(hits.back().time - hits.front().time), double(dt));
      mu     = (double(n_count) * double(dt) / dT) / double(ncells);
      mu_tof = (double(n_tof) * double(dt_tof) / dT) / double(ncells);
    }

    // Inhomogeneous Poisson background model. The grid keeps equal solid
    // angle, but equal solid angle does not mean equal expected background:
    // measured background is peaked toward the beam axis, varying about
    // 19x across theta rows. So the Poisson mean is allowed to vary with
    // detector position. Each cell of each staggered grid carries its own
    // local null,
    //   H_{0,i}: X_i ~ Poisson(mu_i),   mu_i = N_i * dt / dT,
    // where N_i is this frame's hit count in cell i, normalized to the
    // coincidence window, and, in adaptive mode, its own threshold k_i.
    //
    // These frame-wide mu_i values drive the trigger thresholds only, where
    // the tested window's self-contamination is small (about 2%) and does
    // not affect the firing decision. The stored significance of each
    // candidate is evaluated against a separate, leave-one-out estimate
    // instead: the same ladder recomputed with the candidate's own window
    // excluded, so no candidate is ever scored against a background
    // estimate it contributed to. A cross-frame running background, using
    // TimesliceBuffer_service, is the natural upgrade if per-frame
    // statistics ever become limiting; see the README Outlook.
    //
    // Statistics ladder (topology:mu_min_hits):
    //   N_i           >= mu_min_hits  -> per-cell mu_i
    //   N_band(theta) >= mu_min_hits  -> cos-theta-band mu/nphi
    //   otherwise                     -> global mu
    // At a 1x1 grid, every path reduces to the global mu.
    std::vector<double> mu1(ncells, mu), mu2(ncells, mu);
    std::vector<int> ncell1(ncells, 0), ncell2(ncells, 0);
    std::vector<int> nband1(ntheta, 0), nband2(ntheta, 0);
    const double mu_norm = (dT > 0) ? double(dt) / dT : 0.0;
    if (m_mu_mode > 0 && ncells > 1 && hits.size() >= 2) {
      for (const auto& h : hits) {
        if (!h.counts)
          continue;
        ++ncell1[h.theta1 * nphi + h.phi1];
        ++ncell2[h.theta2 * nphi + h.phi2];
        ++nband1[h.theta1];
        ++nband2[h.theta2];
      }
      for (int i = 0; i < ncells; ++i) {
        const int th = i / nphi;
        auto pick = [&](int ni, int nband) -> double {
          if (m_mu_mode >= 2 && ni >= m_mu_min_hits)
            return double(ni) * mu_norm;                       // per-cell
          if (nband >= m_mu_min_hits)
            return double(nband) * mu_norm / double(nphi);     // cos-theta band
          return mu;                                           // global fallback
        };
        mu1[i] = pick(ncell1[i], nband1[th]);
        mu2[i] = pick(ncell2[i], nband2[th]);
      }
    }

    // Sideband/dispersion statistics (eventbuilder:statistics), computed
    // here so the adaptive k-thresholds just below can reuse the same
    // per-band dispersion that weights[23]/[24] are stored from later,
    // instead of computing it twice. This is the windowed-count
    // distribution of the frame itself: disjoint dt-wide windows tiling
    // [t_first, t_last], counted per grid-1 cell, histogrammed per
    // cos-theta band, including empty windows (they carry most of the
    // probability mass when mu is much less than 1). Correlated hit
    // families (conversions, showers) land in the sideband tail exactly as
    // they land in candidate windows, so this prices them correctly where a
    // plain Poisson tail cannot. A candidate's own hits occupy only a
    // handful of the nphi x nwin windows of its band, so no leave-one-out
    // correction is needed at this sample size. This is always computed,
    // not only in adaptive mode, since weights[23]/[24] are stored every
    // frame regardless.
    //
    // dt can be 0 when the frame has fewer than 2 fast hits (max_sigma_all
    // stays at its default of 0; see step 2 above), which would make dT/dt
    // a 0/0 division. This is guarded explicitly, rather than relying on
    // std::max(1, ...) to mask a NaN cast to int, which is undefined
    // behavior.
    const int nwin = (dt > 0.0) ? std::max(1, int(std::ceil(dT / double(dt)))) : 1;
    std::vector<std::vector<long long>> band_hist(ntheta, std::vector<long long>(1, 0));
    std::vector<double> band_mean(ntheta, 0.0), band_var(ntheta, 0.0), band_fano(ntheta, 0.0);
    const long long band_N = (long long)(nphi) * nwin;
    if (!hits.empty()) {
      const double t_lo = double(hits.front().time);
      std::vector<uint32_t> wc(size_t(ncells) * size_t(nwin), 0);
      for (const auto& h : hits) {
        if (!h.counts)
          continue;
        int wj = int((double(h.time) - t_lo) / double(dt));
        wj     = std::min(std::max(wj, 0), nwin - 1);
        ++wc[size_t(h.theta1 * nphi + h.phi1) * size_t(nwin) + size_t(wj)];
      }
      for (int th = 0; th < ntheta; ++th) {
        auto& H = band_hist[th];
        double s1 = 0.0, s2 = 0.0;
        for (int ph = 0; ph < nphi; ++ph)
          for (int j = 0; j < nwin; ++j) {
            const uint32_t c = wc[size_t(th * nphi + ph) * size_t(nwin) + size_t(j)];
            if (H.size() <= size_t(c))
              H.resize(size_t(c) + 1, 0);
            ++H[c];
            s1 += c;
            s2 += double(c) * double(c);
          }
        band_mean[th] = s1 / double(band_N);
        band_var[th]  = s2 / double(band_N) - band_mean[th] * band_mean[th];
        band_fano[th] = (band_mean[th] > 0.0) ? band_var[th] / band_mean[th] : 0.0;
      }
    }
    // Cluster counts per (cell, window) for the compound_nb/mix nulls: the
    // band's cluster Fano (NB) and a two-Poisson mixture (w, a, b) fitted by
    // EM with each cell's own mean as the scale.
    std::vector<double> cl_fano(ntheta, 1.0), mix_w(ntheta, 0.0), mix_a(ntheta, 1.0), mix_b(ntheta, 1.0);
    if (compound && !leaders.empty()) {
      const double t_lo = double(hits.front().time);
      std::vector<uint32_t> wcl(size_t(ncells) * size_t(nwin), 0);
      for (size_t l : leaders) {
        int wj = int((double(hits[l].time) - t_lo) / double(dt));
        wj     = std::min(std::max(wj, 0), nwin - 1);
        ++wcl[size_t(hits[l].theta1 * nphi + hits[l].phi1) * size_t(nwin) + size_t(wj)];
      }
      for (int th = 0; th < ntheta; ++th) {
        std::vector<double> cell_mu(nphi, 0.0);
        double s1 = 0.0, s2 = 0.0;
        for (int ph = 0; ph < nphi; ++ph) {
          for (int j = 0; j < nwin; ++j) {
            const double c = wcl[size_t(th * nphi + ph) * size_t(nwin) + size_t(j)];
            cell_mu[ph] += c;
            s1 += c;
            s2 += c * c;
          }
          cell_mu[ph] /= double(nwin);
        }
        const double m = s1 / double(band_N), v = s2 / double(band_N) - m * m;
        cl_fano[th] = (m > 0.0) ? std::max(v / m, 1.0) : 1.0;
        if (m_stat_null == "compound_mix_cell" && m > 0.0) {
          // EM, 40 iterations: component means a*mu_cell (bursty) and b*mu_cell (quiet)
          double w = 0.1, a = 4.0, b = (1.0 - w * a) / (1.0 - w);
          for (int it = 0; it < 40; ++it) {
            double sw = 0.0, sna = 0.0, sma = 0.0, snb = 0.0, smb = 0.0;
            for (int ph = 0; ph < nphi; ++ph) {
              const double mu = cell_mu[ph];
              if (!(mu > 0.0))
                continue;
              for (int j = 0; j < nwin; ++j) {
                const double n  = wcl[size_t(th * nphi + ph) * size_t(nwin) + size_t(j)];
                const double la = n * std::log(a * mu) - a * mu, lb = n * std::log(b * mu) - b * mu;
                const double ra = 1.0 / (1.0 + (1.0 - w) / w * std::exp(lb - la));
                sw += ra; sna += ra * n; sma += ra * mu; snb += (1.0 - ra) * n; smb += (1.0 - ra) * mu;
              }
            }
            const double N = double(band_N);
            w = std::min(std::max(sw / N, 1e-3), 0.5);
            a = (sma > 0.0) ? std::max(sna / sma, 1.0) : a;
            b = (smb > 0.0) ? std::max(snb / smb, 1e-3) : b;
          }
          mix_w[th] = w; mix_a[th] = a; mix_b[th] = b;
        }
      }
    }
    // Empirical add-one upper-tail p of a count c in a band.
    auto empiricalTail = [&](int c, int band) -> double {
      if (band < 0 || band >= ntheta || c <= 0)
        return 1.0;
      const auto& H = band_hist[band];
      long long ge = 0;
      for (size_t k = std::min(size_t(c), H.size()); k < H.size(); ++k)
        ge += H[k];
      return double(ge + 1) / double(band_N + 1);
    };

    // Per-cell applied thresholds k_i: in adaptive mode, each cell's own
    // P(X_i >= k_i) < p_fake, floored at topology:threshold; in fixed mode,
    // every cell uses the configured floor. k1/k2 (combined-group; these are
    // the ones that actually gate firing, in the scan below) use a
    // negative-binomial tail: mean is the cell/band/global mu ladder
    // (mu1[i]/mu2[i], unchanged), and variance is band_fano[band] * mean.
    // The mean keeps the ladder's resolution, but the width is corrected by
    // the separately measured local overdispersion (Fano; see weights[24]).
    // A plain Poisson k understates the true accidental rate wherever
    // background is bursty (Fano > 1, from conversion/shower hit families).
    // nbinomMinK reduces exactly to poissonMinK wherever the local Fano is
    // 1 or less, so this only ever widens the threshold, never narrows it.
    //
    // k_tof (the global scalar) stays on plain Poisson: its pool is
    // comparatively sparse, and its own dispersion has not been separately
    // measured. The applied per-cell k1[i]/k2[i] gate the combined-group
    // firing; the winning cell's k_i is stored per candidate (weights[19]).
    const bool adaptive = adaptiveMode();
    int k_tof = std::numeric_limits<int>::max(); // TOF group fires only in adaptive mode
    if (!m_mpgd)
      k_tof = m_threshold_tof;
    std::vector<int> k1(ncells, m_threshold), k2(ncells, m_threshold);
    if (adaptive) {
      k_tof = std::max(m_threshold_tof, poissonMinK(mu_tof, double(p_fake())));
      for (int i = 0; i < ncells; ++i) {
        const int th1 = i / nphi;
        k1[i] = std::max(m_threshold,
                         compound ? compoundMinK(mu1[i] / cp_mean_m, cp_q, double(p_fake()))
                                  : nbinomMinK(mu1[i], band_fano[th1] * mu1[i], double(p_fake())));
        // mu2/k2 index the SAME (theta,phi) cell id space as mu1/k1 (see
        // Process() step 3's mu1/mu2 loop, both sized ncells and indexed by
        // i = theta*nphi+phi) even though they're accumulated from grid-2
        // (staggered) hit assignments — band_fano is grid-1-only (no
        // separate grid-2 sideband measurement exists), so grid-2 cells
        // reuse grid-1's band Fano as a proxy. Same simplification already
        // implicit in the stored "nbinom_cell" significance at emission.
        k2[i] = std::max(m_threshold,
                         compound ? compoundMinK(mu2[i] / cp_mean_m, cp_q, double(p_fake()))
                                  : nbinomMinK(mu2[i], band_fano[th1] * mu2[i], double(p_fake())));
      }
    }

    // -- Frame-constant record (EventBuilderFrameInfo) --------------------------
    // One entry per frame, emitted once dt/dt_tof, mu_tof/k_tof and the
    // injected-collision list are all known. Layout documented above
    // emitFrameInfo() below.
    emitFrameInfo(run_number, int(collision_times.size()), mu_tof, k_tof, dt, dt_tof);

    // Candidates found by the scan, buffered so MC matching can be done
    // globally (nearest candidate per collision) once every candidate of the
    // frame is known — see the matching pass after the scan loop.
    struct Pending {
      double t0, t0sigma, S, S_tof;
      int cmax, cmax_tof, win_theta, win_phi, win_grid;
      double e_calo;
      int n_tracklets, tagbits;
      double mu_win;  // winning cell's LEAVE-ONE-OUT scoring null (weights[18]) —
                      // the mu that S/p_tail were computed against
      int k_win;      // winning cell's applied trigger threshold (weights[19])
      std::vector<double> expl; // TriggerExplanation weights; layout at m_explain_out
      bool cal_ok = false;      // CALO term (weights[15])
      double e_ele = 0.0;       // electron candidate energy (GeV), CandidateFrameContext
      double cos_ele = 0.0;     // its cos(theta)
    };
    std::vector<Pending> pending;

    std::vector<Int_t> occupancy1(ncells, 0);
    std::vector<Int_t> occupancy2(ncells, 0);
    // Per-cell incremental windowed-count trackers (see CellTracker above),
    // instantiated here for the TOF-only pool -- one per cell, per grid.
    // Kept in lockstep with occupancy1/occupancy2 below: Insert() when a TOF
    // hit enters via hi, EvictFront() when one leaves via lo.
    std::vector<CellTracker> tof1(ncells), tof2(ncells);
    const auto cell = [nphi](Int_t theta, Int_t phi) { return theta * nphi + phi; };
    size_t lo = 0, hi = 0;
    const bool consume_used = (m_consume != "window");
    std::vector<char> used(hits.size(), 0); // consume=used: hits already forming a candidate's t0
    while (lo < hits.size()) {
      while (hi < hits.size() && (hits[hi].time - hits[lo].time) <= dt) {
        if (!hits[hi].counts) {
          ++hi;
          continue; // in the window, not counted (count=clusters)
        }
        ++occupancy1[cell(hits[hi].theta1, hits[hi].phi1)];
        ++occupancy2[cell(hits[hi].theta2, hits[hi].phi2)];
        if (hits[hi].is_tof) {
          tof1[cell(hits[hi].theta1, hits[hi].phi1)].Insert(hi, hits, dt_tof);
          tof2[cell(hits[hi].theta2, hits[hi].phi2)].Insert(hi, hits, dt_tof);
        }
        ++hi;
      }

      // Also track the winning cell (grid, theta bin, phi bin), stored per
      // candidate so offline diagnostics can build the empirical occupancy
      // map of where triggers actually fire (see weights[20..22]). The
      // winning cell is the most significant one under its own local null
      // H_{0,i} (the smallest P(X >= occ_i | mu_i)), not the cell with the
      // highest raw count: with non-uniform mu_i, a hot beam-axis cell
      // needs more hits than a quiet one to be equally surprising. The
      // trigger fires when any cell exceeds its own k_i. With mu_mode=0 (or
      // a 1x1 grid), mu_i is the same everywhere and this reduces to the
      // simple max-count behavior.
      int cmax = 0, win_cell = 0, win_grid = 1;
      bool fired = false;
      double best_logp = 1.0; // log10 p is <= 0; 1.0 = "nothing yet"
      const bool pair_mode = (m_coincidence == "pair");
      // pair mode: the largest group of this cell's counted, unused hits in
      // [lo, hi) that are mutually compatible with one anchor hit within
      // nsigma_window x sqrt(sigma_a^2 + sigma_b^2); 0 when below k.
      const auto pairGroup = [&](int cell_i, int grid, int k) -> int {
        std::vector<size_t> idx;
        for (size_t j = lo; j < hi; ++j) {
          if (!hits[j].counts || used[j])
            continue;
          const auto& h = hits[j];
          if ((grid == 1 ? cell(h.theta1, h.phi1) : cell(h.theta2, h.phi2)) == cell_i)
            idx.push_back(j);
        }
        if (int(idx.size()) < k)
          return 0;
        const double ns = double(nsigma_window()), fs = double(m_flight_spread);
        const double late = double(m_pair_late_ns);
        int best = 0;
        for (size_t a : idx) {
          const double sa = std::hypot(double(hits[a].sigma), fs);
          int n = 0;
          for (size_t b : idx) {
            const double sb = std::hypot(double(hits[b].sigma), fs);
            const double w  = ns * std::hypot(sa, sb);
            const double d  = double(hits[b].time) - double(hits[a].time);
            if (d >= -w && d <= w + late)
              ++n;
          }
          best = std::max(best, n);
        }
        return best >= k ? best : 0;
      };
      for (int i = 0; i < ncells; ++i) {
        int c1 = occupancy1[i], c2 = occupancy2[i];
        if (pair_mode) {
          if (c1 >= k1[i])
            c1 = pairGroup(i, 1, k1[i]);
          if (c2 >= k2[i])
            c2 = pairGroup(i, 2, k2[i]);
        }
        if (c1 >= k1[i]) {
          const double lp = poissonLogSurvival10(c1, mu1[i]);
          if (!fired || lp < best_logp) { best_logp = lp; cmax = c1; win_cell = i; win_grid = 1; }
          fired = true;
        }
        if (c2 >= k2[i]) {
          const double lp = poissonLogSurvival10(c2, mu2[i]);
          if (!fired || lp < best_logp) { best_logp = lp; cmax = c2; win_cell = i; win_grid = 2; }
          fired = true;
        }
      }
      if (!m_mpgd)
        fired = false;
      if (!fired) {
        // No cell over threshold: keep the max-count cell as the diagnostic
        // "winning" record (same as legacy) without firing.
        for (int i = 0; i < ncells; ++i) {
          if (int(occupancy1[i]) > cmax) { cmax = occupancy1[i]; win_cell = i; win_grid = 1; }
          if (int(occupancy2[i]) > cmax) { cmax = occupancy2[i]; win_cell = i; win_grid = 2; }
        }
      }
      // cmax_tof: the max over every cell's already-maintained `best`
      // (O(1) each), not a fresh rescan; see CellTracker.
      int cmax_tof = 0;
      for (int i = 0; i < ncells; ++i) {
        cmax_tof = std::max(cmax_tof, tof1[i].best);
        cmax_tof = std::max(cmax_tof, tof2[i].best);
      }
      const bool trigger = fired || (cmax_tof >= k_tof);
      if (!fired && trigger) {
        // Only the TOF-only group fired (adaptive mode): the winning cell is
        // the TOF cell whose pool reached k_tof, not the max-count cell, so t0
        // and the consumed hits come from the coincidence that fired.
        int best_tof = -1;
        for (int i = 0; i < ncells; ++i) {
          if (tof1[i].best > best_tof) { best_tof = tof1[i].best; win_cell = i; win_grid = 1; }
          if (tof2[i].best > best_tof) { best_tof = tof2[i].best; win_cell = i; win_grid = 2; }
        }
        cmax = (win_grid == 1) ? occupancy1[win_cell] : occupancy2[win_cell];
      }
      const int win_theta = win_cell / nphi, win_phi = win_cell % nphi;
      const int k_win     = (win_grid == 1) ? k1[win_cell] : k2[win_cell];

      if (trigger) {
        double sumw = 0.0, sumwt = 0.0, sumwtt = 0.0;
        int nsel = 0;
        const bool t0_cell = (m_t0_hits != "window");
        const double flight_spread = double(m_flight_spread);
        const auto hsig = [&](size_t j) { return std::hypot(double(hits[j].sigma), flight_spread); };
        const auto in_t0 = [&](size_t j) {
          if (used[j])
            return false;
          if (!t0_cell)
            return true;
          const auto& h = hits[j];
          return (win_grid == 1 ? cell(h.theta1, h.phi1) : cell(h.theta2, h.phi2)) == win_cell;
        };
        if (m_t0_estimator == "leading") {
          // Leading edge: sigma_min identifies the most precise detector
          // class in the window. The anchor is the earliest hit of that
          // class, since the fast population arrives first and the late
          // tail is one-sided. Only hits whose time is compatible with the
          // anchor, within their own resolution, are averaged; stragglers
          // (slow hadrons, curlers) are excluded instead of dragging t0
          // late at full weight.
          double sigma_min = std::numeric_limits<double>::infinity();
          for (size_t j = lo; j < hi; ++j)
            if (in_t0(j))
              sigma_min = std::min(sigma_min, hsig(j));
          // Coincidence-confirmed anchor: the earliest precise hit that has
          // at least one other precise hit within 3*(sigma_i+sigma_j). This
          // stops a lone early accidental hit from hijacking the anchor.
          double t_lead = std::numeric_limits<double>::infinity();
          for (size_t j = lo; j < hi; ++j) {
            const double sj = hsig(j);
            if (!in_t0(j) || sj > 3.0 * sigma_min || double(hits[j].time) >= t_lead)
              continue;
            for (size_t k = lo; k < hi; ++k) {
              if (k == j || !in_t0(k))
                continue;
              const double sk = hsig(k);
              if (sk > 3.0 * sigma_min)
                continue;
              if (std::abs(double(hits[k].time) - double(hits[j].time))
                  <= 3.0 * (sj + sk)) {
                t_lead = double(hits[j].time);
                break;
              }
            }
          }
          if (std::isfinite(t_lead)) {
            for (size_t j = lo; j < hi; ++j) {
              const double sig = hsig(j);
              if (!in_t0(j) || double(hits[j].time) - t_lead > 3.0 * (sig + sigma_min))
                continue;
              const double w = 1.0 / (sig * sig);
              sumw  += w;
              sumwt += w * hits[j].time;
              sumwtt += w * double(hits[j].time) * double(hits[j].time);
              ++nsel;
            }
          }  // no confirmed anchor: sums stay 0, so the mean fallback below runs
        }
        if (m_t0_estimator == "mode") {
          // Densest group: the anchor is the precise hit with the most precise
          // neighbours within 3*(sigma_i+sigma_j) (earliest on ties), so one
          // early accidental pair cannot capture t0 the way it can capture the
          // leading edge; then the hits compatible with the anchor are averaged.
          double sigma_min = std::numeric_limits<double>::infinity();
          for (size_t j = lo; j < hi; ++j)
            if (in_t0(j))
              sigma_min = std::min(sigma_min, hsig(j));
          int best_n = 0;
          double t_anchor = 0.0;
          for (size_t j = lo; j < hi; ++j) {
            const double sj = hsig(j);
            if (!in_t0(j) || sj > 3.0 * sigma_min)
              continue;
            int n = 0;
            for (size_t k = lo; k < hi; ++k) {
              const double sk = hsig(k);
              if (in_t0(k) && sk <= 3.0 * sigma_min &&
                  std::abs(double(hits[k].time) - double(hits[j].time)) <= 3.0 * (sj + sk))
                ++n;
            }
            if (n > best_n || (n == best_n && double(hits[j].time) < t_anchor)) {
              best_n   = n;
              t_anchor = double(hits[j].time);
            }
          }
          if (best_n >= 2)
            for (size_t j = lo; j < hi; ++j) {
              const double sig = hsig(j);
              if (!in_t0(j) || std::abs(double(hits[j].time) - t_anchor) > 3.0 * (sig + sigma_min))
                continue;
              const double w = 1.0 / (sig * sig);
              sumw  += w;
              sumwt += w * hits[j].time;
              sumwtt += w * double(hits[j].time) * double(hits[j].time);
              ++nsel;
            }
        }
        if (sumw <= 0.0) {  // t0_mode 0, or degenerate leading-edge selection
          for (size_t j = lo; j < hi; ++j) {
            if (!in_t0(j))
              continue;
            const double w = 1.0 / (hsig(j) * hsig(j));
            sumw  += w;
            sumwt += w * hits[j].time;
            sumwtt += w * double(hits[j].time) * double(hits[j].time);
            ++nsel;
          }
        }
        const double t0      = sumwt / sumw;
        // Delta t0: the statistical error 1/sqrt(sum w), scaled by
        // sqrt(chi2/ndf) of the averaged hits when they scatter more than
        // their own errors (t0_error = chi2, default). The statistical error
        // alone (~0.02 ns on a TOF-anchored t0) ignores the spread of a
        // collision's hits around its time (curved tracks, beta < 1,
        // secondaries) and of hits from other sources in the cell.
        const double chi2    = std::max(0.0, sumwtt - sumwt * sumwt / sumw);
        const double scale   = (m_t0_error != "stat" && nsel > 1)
                                   ? std::sqrt(std::max(1.0, chi2 / double(nsel - 1)))
                                   : 1.0;
        const double sigmat0 = std::sqrt(1.0 / sumw) * scale;
        const double t0sigma     = double(nsigma_window()) * sigmat0;
        // eventbuilder:t0_error_in_gates (clusters or all): the trigger's own calo gates below
        // use the same sqrt(sigma^2 + Delta t0^2) as the child gates
        // (EventUnfolder, CalTimeCoincidence), so E_calo / CALO see what the
        // child keeps; the cluster gate also takes calcoincidence:sigma_floor.
        if (!m_gate_cfg_read) {
          m_gate_cfg_read = true;
          auto* pmg = GetApplication()->GetJParameterManager();
          if (pmg->FindParameter("eventbuilder:t0_error_in_gates") != nullptr)
            m_t0_err_gates = pmg->GetParameterValue<std::string>("eventbuilder:t0_error_in_gates") != "off";
          if (pmg->FindParameter("eventbuilder:calcoincidence:sigma_floor") != nullptr)
            m_clu_sigma_floor = pmg->GetParameterValue<float>("eventbuilder:calcoincidence:sigma_floor");
        }
        const double gate_dt0 = m_t0_err_gates ? sigmat0 : 0.0;

        // S/S_tof: -10*log10(p_tail), a dB-scale significance built
        // directly from the exact one-sided Poisson tail, valid at any mu.
        // Deliberately not a z-score/sigma count: it is a monotone
        // rarity score on a log scale, well-defined even at the routinely
        // sub-1 mu this pipeline operates at, where a Gaussian z-score does
        // not apply. Computed with poissonLogSurvival10 (log-space upper
        // tail), not -log10(poissonSurvival(...)): the 1-cdf form saturates
        // at double precision (p floors around 2e-16, so S caps at about
        // 157, and exact zeros clamp to a 1e-300 floor, piling S up at
        // 3000), which would destroy the ranking of every strong candidate.
        //
        // Local null, leave-one-out: the stored significance is evaluated
        // against the winning cell's mu_i, recomputed without this window's
        // own hits (counts minus the window's contribution, off-window time
        // span dT - dt), so the tested window never contributes to the null
        // it is tested against. The frame-wide mu_win/k_win (trigger side)
        // remain whatever fired; only the scoring null is decontaminated.
        int w_hits = 0; // counted hits of the window
        for (size_t j = lo; j < hi; ++j)
          w_hits += hits[j].counts ? 1 : 0;
        const double dT_loo = std::max(dT - double(dt), double(dt));
        const double norm_loo = double(dt) / dT_loo;
        double mu_loo;
        if (m_mu_loo == 0) {
          // legacy: score against the frame-wide winning-cell null
          mu_loo = (win_grid == 1) ? mu1[win_cell] : mu2[win_cell];
        } else {
          const int N_loo = std::max(int(n_count) - w_hits, 0);
          const double mu_glob_loo = double(N_loo) * norm_loo / double(ncells);
          if (m_mu_mode > 0 && ncells > 1) {
            // Window contribution to the winning cell is exactly cmax; its
            // contribution to the band is bounded by w_hits (subtracting
            // w_hits is conservative for the band estimate).
            const auto& nc = (win_grid == 1) ? ncell1 : ncell2;
            const auto& nb = (win_grid == 1) ? nband1 : nband2;
            // every counted hit of this window in the winning cell, including
            // those already used by an earlier candidate (consume=used)
            int w_cell = 0;
            for (size_t j = lo; j < hi; ++j)
              if (hits[j].counts &&
                  (win_grid == 1 ? cell(hits[j].theta1, hits[j].phi1) : cell(hits[j].theta2, hits[j].phi2)) == win_cell)
                ++w_cell;
            const int ni_loo = std::max(nc[win_cell] - w_cell, 0);
            const int nb_loo = std::max(nb[win_theta] - w_hits, 0);
            if (m_mu_mode >= 2 && nc[win_cell] >= m_mu_min_hits)
              mu_loo = double(ni_loo) * norm_loo;
            else if (nb[win_theta] >= m_mu_min_hits)
              mu_loo = double(nb_loo) * norm_loo / double(nphi);
            else
              mu_loo = mu_glob_loo;
          } else {
            mu_loo = mu_glob_loo;
          }
          if (!(mu_loo > 0.0))
            mu_loo = mu_glob_loo; // empty off-window cell: fall back to global LOO
        }
        const double S = -10.0 * poissonLogSurvival10(cmax, mu_loo);
        const double S_tof = -10.0 * poissonLogSurvival10(cmax_tof, mu_tof);
        // Calorimeter-coincidence energy (weights[9]) and the per-zone
        // cluster tags feeding the bitmask, over the time-sorted cluster
        // list. A zone tag is set when any in-window cluster of that zone's
        // ECal has nhits >= m_tag_zone_nhits: a cluster with that many hits
        // is a shower. The ZDC tag instead thresholds the summed in-window
        // ZDC-ECal cluster hit count, since ZDC showers fragment across
        // clusters.
        double e_calo = 0.0;
        std::vector<double> expl_clu, expl_trk; // TriggerExplanation pieces
        bool zone_bwd = false, zone_bar = false, zone_fwd = false;
        int zdc_nhits = 0;
        // Per-cluster gate: N sigma times this cluster's own
        // getTimeError(), plus a late-side asymmetric allowance, the same
        // formula as CalTimeCoincidence (see m_cal_nsigma's declaration
        // comment for why this is applied inline instead). The energy
        // floor is split barrel (coll==1 EcalBarrel, coll==4 HcalBarrel)
        // versus forward/backward, the same indices the zone tags below use.
        for (const auto& c : calo_te) {
          if (!(c.sigma > 0.0f))
            continue; // unusable resolution (unset or zero)
          const double e_min = (c.coll == 1 || c.coll == 4) ? m_cal_min_energy_barrel
                                                              : m_cal_min_energy_forward;
          if (c.e < e_min)
            continue;
          // sigma floor and t0 error in quadrature on the symmetric part; the
          // late allowance stays the cluster's own (shower delay, not t0)
          const double s_el     = m_clu_sigma_floor > 0.0f ? std::hypot(double(c.sigma), double(m_clu_sigma_floor))
                                                           : double(c.sigma);
          const double half_win = m_cal_nsigma * (gate_dt0 > 0.0 ? std::hypot(s_el, gate_dt0) : s_el);
          const double dtc = c.t - t0;
          if (dtc < -half_win || dtc > half_win + m_cal_late_nsigma_asym * s_el)
            continue;
          e_calo += c.e;
          expl_clu.insert(expl_clu.end(), {double(c.coll), double(c.x), double(c.y), double(c.z), c.t,
                                           double(c.sigma), c.e, double(c.nhits)});
          if (c.nhits >= m_tag_zone_nhits) {
            zone_bar |= (c.coll == 1);
            zone_bwd |= (c.coll == 2);
            zone_fwd |= (c.coll == 3);
          }
          if (c.coll == 7)
            zdc_nhits += c.nhits;
        }
        bool cal_ok = false;
        double ele_e = 0.0, ele_cos = 0.0;
        if (m_cal_source == "hits") {
          // E_calo from the calorimeter hits in time with t0 (the cluster loop
          // above still fills the zone tags and the explanation); the CALO
          // term per calorimeter against its YR minimum (cal_yr_min).
          e_calo = 0.0;
          std::array<double, 16> e_det{};
          std::vector<const CaloHitT*> intime_em; // ScFi barrel and backward ECal
          for (const auto& h : calhits) {
            const double hw = gate_dt0 > 0.0
                                  ? std::hypot(h.win, double(m_cal_hit_nsigma) * gate_dt0)
                                  : h.win;
            if (std::abs(h.t - t0) <= hw) {
              e_calo += h.e;
              e_det[size_t(h.det)] += h.e;
              if (h.det == 0 || h.det == 2)
                intime_em.push_back(&h);
            }
          }
          // Electron candidate, before any tracking: the in-time EM energy
          // within ele_cone (rad) of the most energetic in-time hit of the
          // ScFi barrel and backward ECal; energy-weighted direction.
          if (!intime_em.empty()) {
            const auto* seed = *std::max_element(
                intime_em.begin(), intime_em.end(),
                [](const CaloHitT* a, const CaloHitT* b) { return a->e < b->e; });
            const double rs = std::sqrt(seed->x * seed->x + seed->y * seed->y + seed->z * seed->z);
            double ex = 0.0, ey = 0.0, ez = 0.0;
            for (const auto* h : intime_em) {
              const double rh = std::sqrt(h->x * h->x + h->y * h->y + h->z * h->z);
              const double c  = (h->x * seed->x + h->y * seed->y + h->z * seed->z) / (rh * rs);
              if (c >= std::cos(double(m_ele_cone))) {
                ele_e += h->e;
                ex += h->e * h->x / rh;
                ey += h->e * h->y / rh;
                ez += h->e * h->z / rh;
              }
            }
            const double n = std::sqrt(ex * ex + ey * ey + ez * ez);
            ele_cos = n > 0.0 ? ez / n : 0.0;
          }
          for (size_t d = 0; d < m_cal_yr_min.size() && d < e_det.size(); ++d)
            if (m_cal_yr_min[d] > 0.0 && e_det[d] >= m_cal_margin * m_cal_yr_min[d])
              cal_ok = true;
        } else {
          cal_ok = e_calo >= m_trig_min_cal_energy;
        }
        // Vertex-pointing tracklets (weights[10]) from the gated fast hits
        // of this window [lo,hi). Score only; never part of the trigger
        // decision. Barrel pairs use straight-line z0 extrapolation to the
        // beamline. Endcap pairs (same side) use projective consistency,
        // r2 ~ r1*z2/z1, since the short two-plane lever arm makes z0
        // itself ill-conditioned there. Window sizes absorb solenoid
        // curvature (about 0.05-0.1 rad at 0.5 GeV), not detector
        // resolution.
        int trk_barrel = 0, trk_bwd = 0, trk_fwd = 0;
        for (size_t a = lo; a < hi; ++a) {
          for (size_t b = a + 1; b < hi; ++b) {
            const FastHit &h1 = hits[a], &h2 = hits[b];
            if (h1.det >= kCalSeedDet || h2.det >= kCalSeedDet)
              continue;
            double dphi = std::abs(h1.phi_raw - h2.phi_raw);
            if (dphi > M_PI)
              dphi = 2.0 * M_PI - dphi;
            if (h1.is_barrel && h2.is_barrel) {
              const double dr = double(h2.r_cyl) - double(h1.r_cyl);
              if (std::abs(dr) < m_trk_dr_min || dphi >= m_trk_dphi_barrel)
                continue;
              const FastHit& in = (dr > 0) ? h1 : h2;
              const FastHit& out = (dr > 0) ? h2 : h1;
              const double z0 = double(in.z_pos) -
                                double(in.r_cyl) * (double(out.z_pos) - double(in.z_pos)) /
                                    std::abs(dr);
              if (std::abs(z0) < m_trk_z0_max) {
                ++trk_barrel;
                expl_trk.insert(expl_trk.end(), {0.0, double(in.x), double(in.y), double(in.z_pos), in.time,
                                                 double(out.x), double(out.y), double(out.z_pos), out.time, z0});
              }
            } else if (!h1.is_barrel && !h2.is_barrel &&
                       (h1.z_pos > 0) == (h2.z_pos > 0)) {
              if (std::abs(double(h2.z_pos) - double(h1.z_pos)) < m_trk_dz_min ||
                  dphi >= m_trk_dphi_endcap)
                continue;
              const FastHit& near_ = (std::abs(h1.z_pos) < std::abs(h2.z_pos)) ? h1 : h2;
              const FastHit& far_ = (std::abs(h1.z_pos) < std::abs(h2.z_pos)) ? h2 : h1;
              const double r_exp =
                  double(near_.r_cyl) * std::abs(double(far_.z_pos) / double(near_.z_pos));
              if (std::abs(double(far_.r_cyl) - r_exp) < m_trk_r_tol) {
                ((far_.z_pos < 0) ? trk_bwd : trk_fwd)++;
                expl_trk.insert(expl_trk.end(), {(far_.z_pos < 0) ? 1.0 : 2.0, double(near_.x), double(near_.y),
                                                 double(near_.z_pos), near_.time, double(far_.x), double(far_.y),
                                                 double(far_.z_pos), far_.time, double(far_.r_cyl) - r_exp});
              }
            }
          }
        }
        const int n_tracklets = trk_barrel + trk_bwd + trk_fwd;
        // In-window B0 hit count (bit 6's ingredient).
        const auto b0_lo = std::lower_bound(b0_times.begin(), b0_times.end(), t0 - double(dt));
        const auto b0_hi = std::upper_bound(b0_times.begin(), b0_times.end(), t0 + double(dt));
        const int n_b0 = int(b0_hi - b0_lo);
        // Trigger bitmask (`trigger`, weights[16]): inclusion tags, each an
        // independent positive excess. This stored field is never read by
        // the trigger decision that produced the candidate. Bits 0/1 are
        // the trigger-origin bits (which hit group fired); bits 2-9 are
        // the detector-zone tags (formerly bits 0-7).
        //   bit 0: TOF-only group fired: cmax_tof >= k_tof
        //   bit 1: combined (TOF+MPGD) group fired: cmax >= k_win
        //   bit 2: backward-ECal region tag: in-window backward-ECal cluster, nhits >= 10
        //   bit 3: bit 2, plus >= 1 backward endcap tracklet
        //   bit 4: barrel-ECal region tag
        //   bit 5: bit 4, plus a barrel tracklet
        //   bit 6: forward-ECal region tag
        //   bit 7: bit 6, plus a forward endcap tracklet
        //   bit 8: far-forward B0 tag: >= 4 in-window B0 hits
        //   bit 9: ZDC tag: in-window ZDC-ECal cluster hits sum >= 50
        // Combined tags are computed offline from these bits; none are stored:
        //   cTag1 = (#set{2,4,6} >= 2) && bit8      cTag2 = (#set{3,5,7} >= 2) && bit8
        //   cTag3 = (#set{2,4,6} >= 2) && bit9      cTag4 = (#set{3,5,7} >= 2) && bit9
        //   cTag5 = (#set{2,4,6} == 3)              cTag6 = (#set{3,5,7} >= 2)
        int tagbits = 0;
        if (cmax_tof >= k_tof)         tagbits |= 1 << 0;
        if (cmax >= k_win)             tagbits |= 1 << 1;
        if (zone_bwd)                  tagbits |= 1 << 2;
        if (zone_bwd && trk_bwd > 0)   tagbits |= 1 << 3;
        if (zone_bar)                  tagbits |= 1 << 4;
        if (zone_bar && trk_barrel > 0) tagbits |= 1 << 5;
        if (zone_fwd)                  tagbits |= 1 << 6;
        if (zone_fwd && trk_fwd > 0)   tagbits |= 1 << 7;
        if (n_b0 >= m_tag_b0_min_hits)        tagbits |= 1 << 8;
        if (zdc_nhits >= m_tag_zdc_min_hits)  tagbits |= 1 << 9;

        // Defer emission: MC matching happens globally after the scan
        // (each collision goes to its nearest candidate), so no flag is
        // decided here. Matching greedily during the scan would mislabel
        // real events whenever an earlier background window also sat
        // within dt of the collision.
        // The fast hits of the fired window that sit in the winning cell:
        // the coincidence that made cmax.
        std::vector<double> expl = {t0, 0.0};
        for (size_t j = lo; j < hi; ++j) {
          const FastHit& h = hits[j];
          const int cell   = (win_grid == 1) ? h.theta1 * nphi + h.phi1 : h.theta2 * nphi + h.phi2;
          if (cell != win_cell || !h.counts || used[j])
            continue;
          expl.insert(expl.end(), {double(h.det), double(h.x), double(h.y), double(h.z_pos), h.time,
                                   double(h.sigma), double(h.edep)});
          expl[1] += 1.0;
        }
        expl.push_back(double(expl_trk.size() / 10));
        expl.insert(expl.end(), expl_trk.begin(), expl_trk.end());
        expl.push_back(double(expl_clu.size() / 8));
        expl.insert(expl.end(), expl_clu.begin(), expl_clu.end());
        pending.push_back({t0, t0sigma, S, S_tof,
                           cmax, cmax_tof, win_theta, win_phi, win_grid,
                           e_calo, n_tracklets, tagbits, mu_loo, k_win, std::move(expl), cal_ok,
                           ele_e, ele_cos});

        if (consume_used) {
          // Mark the hits that formed t0 (fired cell, compatible with t0 within
          // their own sigma) as used and evaluate the same window again. At
          // least one counted hit must go, or the window would fire forever:
          // fall back to the whole fired cell, then to the legacy jump.
          const auto mark = [&](auto&& pick) {
            int n = 0;
            for (size_t j = lo; j < hi; ++j) {
              if (used[j] || !pick(j))
                continue;
              used[j] = 1;
              if (!hits[j].counts)
                continue; // count=clusters duplicate: out of t0, never in the occupancies
              ++n;
              --occupancy1[cell(hits[j].theta1, hits[j].phi1)];
              --occupancy2[cell(hits[j].theta2, hits[j].phi2)];
              if (hits[j].is_tof) {
                tof1[cell(hits[j].theta1, hits[j].phi1)].Remove(j, hits, dt_tof);
                tof2[cell(hits[j].theta2, hits[j].phi2)].Remove(j, hits, dt_tof);
              }
            }
            return n;
          };
          const bool cell_only = t0_cell;
          const auto in_cell = [&](size_t j) {
            const auto& h = hits[j];
            return !cell_only || (win_grid == 1 ? cell(h.theta1, h.phi1) : cell(h.theta2, h.phi2)) == win_cell;
          };
          int n_used = mark([&](size_t j) {
            return in_cell(j) && std::abs(double(hits[j].time) - t0) <= 3.0 * (hsig(j) + sigmat0);
          });
          if (n_used == 0)
            n_used = mark(in_cell);
          if (n_used > 0)
            continue; // same window again
        }
        // consume the cluster: clear counts and jump past it
        for (size_t j = lo; j < hi; ++j) {
          if (!hits[j].counts || used[j])
            continue;
          --occupancy1[cell(hits[j].theta1, hits[j].phi1)];
          --occupancy2[cell(hits[j].theta2, hits[j].phi2)];
          if (hits[j].is_tof) {
            tof1[cell(hits[j].theta1, hits[j].phi1)].EvictFront(hits, dt_tof);
            tof2[cell(hits[j].theta2, hits[j].phi2)].EvictFront(hits, dt_tof);
          }
        }
        lo = hi;
      } else {
        // slide: drop the earliest hit and advance (a used hit is already out)
        if (hits[lo].counts && !used[lo]) {
          --occupancy1[cell(hits[lo].theta1, hits[lo].phi1)];
          --occupancy2[cell(hits[lo].theta2, hits[lo].phi2)];
        }
        if (hits[lo].is_tof && hits[lo].counts && !used[lo]) {
          tof1[cell(hits[lo].theta1, hits[lo].phi1)].EvictFront(hits, dt_tof);
          tof2[cell(hits[lo].theta2, hits[lo].phi2)].EvictFront(hits, dt_tof);
        }
        ++lo;
        if (hi < lo)
          hi = lo;
      }
    }

    // Sideband/dispersion statistics (band_hist, band_mean, band_var,
    // band_fano, empiricalTail) were computed earlier, in step 3's "Per-cell
    // applied thresholds", so the adaptive-mode k-thresholds there could
    // reuse the same per-band dispersion that weights[23]/[24] are stored
    // from, instead of computing it twice.

    // -- 3b. Merge candidates that measure the same time (merge_nsigma) ---------
    // Most precise first: each kept candidate absorbs every remaining one
    // whose t0 is compatible with its own. Delta t0 = t0sigma / nsigma_window.
    if (m_merge_nsigma > 0.0f && pending.size() > 1) {
      std::vector<size_t> order(pending.size());
      std::iota(order.begin(), order.end(), size_t(0));
      std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return pending[a].t0sigma < pending[b].t0sigma;
      });
      std::vector<char> gone(pending.size(), 0);
      const double nsw = double(nsigma_window());
      for (size_t a : order) {
        if (gone[a])
          continue;
        for (size_t b : order) {
          if (b == a || gone[b])
            continue;
          const double sa = pending[a].t0sigma, sb = pending[b].t0sigma;
          if (m_merge_ratio > 0.0f && std::max(sa, sb) > double(m_merge_ratio) * std::min(sa, sb))
            continue; // different precision: an imprecise t0 cannot tell them apart
          const double s = std::hypot(sa, sb) / nsw;
          if (std::abs(pending[a].t0 - pending[b].t0) <= double(m_merge_nsigma) * s) {
            gone[b] = 1;
            // Same collision measured twice: the kept candidate inherits the
            // strongest trigger evidence, or a merged-away duplicate that
            // passed TRACK || CALO would take the collision with it.
            pending[a].e_calo      = std::max(pending[a].e_calo, pending[b].e_calo);
            pending[a].n_tracklets = std::max(pending[a].n_tracklets, pending[b].n_tracklets);
            pending[a].tagbits    |= pending[b].tagbits;
            pending[a].cal_ok      = pending[a].cal_ok || pending[b].cal_ok;
          }
        }
      }
      std::vector<Pending> kept;
      kept.reserve(pending.size());
      for (size_t i = 0; i < pending.size(); ++i)
        if (!gone[i])
          kept.push_back(std::move(pending[i]));
      std::sort(kept.begin(), kept.end(), [](const Pending& a, const Pending& b) { return a.t0 < b.t0; });
      pending = std::move(kept);
    }

    // -- 3c. oracle_t0 (simulation only): one candidate per injected collision --
    if (oracle_t0()) {
      if (m_mc_in() == nullptr && !m_warned_oracle) {
        m_warned_oracle = true;
        jerr << "EventBuilder: oracle_t0 needs MCParticles; frames get no candidates" << jendl;
      }
      pending.clear();
      for (size_t m = 0; m < collision_times.size(); ++m) {
        const double tc = collision_times[m];
        double e_calo = 0.0;
        for (const auto& h : calhits)
          if (std::abs(h.t - tc) <= h.win)
            e_calo += h.e;
        // The true time: Delta t0 = 0 (t0sigma = nsigma_window x Delta t0); the
        // truth-matching window falls back to its credit_floor.
        pending.push_back({tc, 0.0, 0.0, 0.0,
                           0, 0, 0, 0, 0,
                           e_calo, std::max(int(m_trig_min_tracklets), 1), 1 << 1, 0.0, 0,
                           {tc, 0.0, 0.0, 0.0}, true});
      }
      std::sort(pending.begin(), pending.end(),
                [](const Pending& a, const Pending& b) { return a.t0 < b.t0; });
    }

    // -- 4. Global MC matching (inclusive per-candidate count), then emission --
    // flag (weights[2]) = the number of real collisions within dt of this
    // candidate's own t0: 0 = fake/accidental, 1 = normal, 2+ = true
    // pile-up. mc_t (weights[3]) = the EARLIEST matched collision's time
    // (deterministic when several overlap); n_expected (weights[11]) is
    // that earliest collision's in-acceptance track count. This replaces
    // the old exclusive nearest-match 1/2/3 scheme, which could only name
    // one collision per candidate and whose "tagged primary" branch never
    // fired under unified mixing.
    std::vector<int> flags(pending.size(), 0);
    std::vector<double> mcts(pending.size(), kNoMCTime);
    std::vector<int> nexps(pending.size(), 0);
    // Which class(es) coincided (trigger_classes_mask, weights[17]): bit N
    // = class_index N (0-25), where class_index = stream - 10 for
    // physics streams. A native primary (stream 0) sets no bit. Decode a
    // bit to a class name with the class table in TruthClassLabels.h.
    std::vector<uint32_t> classes_mask(pending.size(), 0);
    // Full (time, stream) pair list (trigger_classes, weights[25+]); see
    // store_coincident_list. Read through the ParameterRef accessor, not
    // the bound m_ member directly (matching min_edep()/debug_calo()
    // elsewhere in this file), since JANA's parameter-strictness check
    // needs the accessor call to register this parameter as read.
    const bool store_list = store_coincident_list();
    std::vector<std::vector<std::pair<double, int>>> coincident_list(pending.size());
    for (size_t i = 0; i < pending.size(); ++i) {
      const double t0i = pending[i].t0;
      // Credit window: nsigma * Delta t0 with a floor (see
      // nsigma above); the legacy dt (+) t0sigma window when
      // nsigma <= 0.
      const double win =
          nsigma() > 0.0f
              ? std::max(double(nsigma()) * pending[i].t0sigma / double(nsigma_window()),
                         double(credit_floor()))
              : std::hypot(double(dt), pending[i].t0sigma);
      int cnt = 0;
      uint32_t smask = 0;
      double earliest = kNoMCTime;
      int earliest_nexp = 0;
      for (size_t m = 0; m < collision_times.size(); ++m) {
        if (std::abs(t0i - collision_times[m]) > win)
          continue;
        ++cnt;
        const int stream = collision_stream[m];
        if (stream >= 10) {
          // stream = status / 1000 = 10 + class_index (base 10000, 1000-wide
          // bands, see status_bands.py's stream_to_class_index) -- NOT the
          // abandoned 10000-wide layout, so no extra /10 here. That stray
          // /10 collapsed classes 0-9/10-19/20-25 into three buckets
          // (0/1/2), the same class of bug already fixed on the Python side
          // this session (data_stats.py's cls_inj and cls_hits //10000
          // bugs) -- this was the matching bug on the C++ emit side.
          const int cls = stream - 10;
          if (cls >= 0 && cls < 26)
            smask |= (1u << cls);
        }
        if (earliest == kNoMCTime || collision_times[m] < earliest) {
          earliest      = collision_times[m];
          earliest_nexp = collision_nexp[m];
        }
        if (store_list)
          coincident_list[i].emplace_back(collision_times[m], stream);
      }
      flags[i]        = cnt;
      mcts[i]         = earliest;
      nexps[i]        = earliest_nexp;
      classes_mask[i] = smask;
    }
    struct Emitted { double t0, cmax, S, e_ele, cos_ele; };
    std::vector<Emitted> emitted; // for CandidateFrameContext, in emission (time) order
    for (size_t i = 0; i < pending.size(); ++i) {
      const Pending& c = pending[i];
      const int band     = std::min(std::max(c.win_theta, 0), ntheta - 1);
      const double p_emp = empiricalTail(c.cmax, band);
      const double s_emp = -10.0 * std::log10(p_emp);
      const double fano  = band_fano[band];
      // Mode-selected stored significance/tail. The trigger decision is
      // already made by this point; this only picks what gets stored.
      // Bare names alias to their canonical granularity: poisson->cell,
      // nbinom->band, empirical->band.
      double s_stored = c.S;
      // c.S was computed with poissonLogSurvival10 (log-space,
      // non-saturating) against the same (cmax, mu_win) pair used here.
      // Deriving p_stored from it (p = 10^(-S/10)) keeps the two fields
      // consistent; calling poissonSurvival(c.cmax, c.mu_win) directly
      // would saturate around 2e-16 and disagree with c.S for any candidate
      // significant beyond that floor.
      double p_stored = std::pow(10.0, -s_stored / 10.0);
      if (m_stat_null == "empirical" || m_stat_null == "empirical_band") {
        s_stored = s_emp;
        p_stored = p_emp;
      } else if (m_stat_null == "nbinom" || m_stat_null == "nbinom_band") {
        p_stored = nbinomSurvival(c.cmax, band_mean[band], band_var[band]);
        s_stored = -10.0 * std::log10(std::max(p_stored, 1e-300));
      } else if (compound) {
        // Compound law at the per-cell leave-one-out mean: the same mean
        // mu_win as poisson_cell, with the frame's measured cluster sizes;
        // the cluster count Poisson, NB (band cluster Fano) or a two-Poisson
        // mixture (band EM fit).
        const double lam = c.mu_win / cp_mean_m;
        if (m_stat_null == "compound_nb_cell")
          p_stored = compoundSurvivalNB(c.cmax, lam, cl_fano[band], cp_q);
        else if (m_stat_null == "compound_mix_cell" && mix_w[band] > 0.0)
          p_stored = mix_w[band] * compoundSurvival(c.cmax, mix_a[band] * lam, cp_q) +
                     (1.0 - mix_w[band]) * compoundSurvival(c.cmax, mix_b[band] * lam, cp_q);
        else
          p_stored = compoundSurvival(c.cmax, lam, cp_q);
        s_stored = -10.0 * std::log10(std::max(p_stored, 1e-300));
      } else if (m_stat_null == "nbinom_cell") {
        // Hybrid: per-cell leave-one-out mean, band-measured dispersion.
        // Falls back to the Poisson tail automatically wherever
        // Fano_band <= 1.
        p_stored = nbinomSurvival(c.cmax, c.mu_win, fano * c.mu_win);
        s_stored = -10.0 * std::log10(std::max(p_stored, 1e-300));
      }
      // Early veto (eventbuilder:trigger:veto, off by default; see the
      // member declaration above). TIME already kept this window (it is in
      // `pending`), but if neither TRK nor CAL clears its threshold, this
      // drops it before emitCandidate() creates the EventCandidates row.
      // flags[i]/mcts[i]/nexps[i], already assigned by the MC-matching pass
      // above, are simply discarded for this i. A flags[i] > 0 candidate
      // vetoed here is a real collision that is genuinely lost, not
      // recoverable offline.
      if (m_trig_veto && c.n_tracklets < m_trig_min_tracklets &&
          !c.cal_ok) {
        continue;
      }
      {
        edm4hep::MutableEventHeader ex;
        for (double v : c.expl)
          ex.addToWeights(v);
        m_explain_out()->push_back(ex);
      }
      emitCandidate(run_number, c.t0, c.t0sigma, flags[i], mcts[i], s_stored,
                    c.S_tof, p_stored, c.cmax, c.cmax_tof, c.e_calo,
                    c.n_tracklets, nexps[i], c.tagbits, classes_mask[i],
                    c.mu_win, c.k_win, c.win_theta, c.win_phi, c.win_grid,
                    s_emp, fano, coincident_list[i], c.cal_ok);
      emitted.push_back({c.t0, double(c.cmax), s_stored, c.e_ele, c.cos_ele});
    }
    // CandidateFrameContext: neighbours in time among the emitted candidates.
    std::vector<size_t> order(emitted.size());
    for (size_t j = 0; j < order.size(); ++j)
      order[j] = j;
    std::sort(order.begin(), order.end(),
              [&](size_t a, size_t b) { return emitted[a].t0 < emitted[b].t0; });
    std::vector<size_t> rank(emitted.size());
    for (size_t r = 0; r < order.size(); ++r)
      rank[order[r]] = r;
    for (size_t j = 0; j < emitted.size(); ++j) {
      const size_t r = rank[j];
      const Emitted* prev = r > 0 ? &emitted[order[r - 1]] : nullptr;
      const Emitted* next = r + 1 < order.size() ? &emitted[order[r + 1]] : nullptr;
      int close = 0;
      for (const auto& o : emitted)
        close += (std::abs(o.t0 - emitted[j].t0) <= double(dt)) ? 1 : 0;
      edm4hep::MutableEventHeader fc;
      for (double v : {emitted[j].t0, double(emitted.size()), double(n_count),
                       prev ? emitted[j].t0 - prev->t0 : 1e4, next ? next->t0 - emitted[j].t0 : 1e4,
                       prev ? prev->cmax : 0.0, next ? next->cmax : 0.0, prev ? prev->S : 0.0,
                       next ? next->S : 0.0, double(close - 1), mu,
                       // [11..13] electron candidate: E', cos(theta), Q2_e = 2 E_e E' (1 + cos theta)
                       emitted[j].e_ele, emitted[j].cos_ele,
                       2.0 * double(m_ele_beam_energy) * emitted[j].e_ele * (1.0 + emitted[j].cos_ele)})
        fc.addToWeights(v);
      m_frame_ctx_out()->push_back(fc);
    }
  }

  // ---------------------------------------------------------------------------
  // Sentinel for "no matched MC collision" in the candidate encoding (ns).
  static constexpr double kNoMCTime = -1.0e9;

  // Tracklet-pointing windows (weights[10]) and trigger-tag thresholds
  // (weights[16]) are runtime parameters; see Configure():
  //   eventbuilder:tracklet:{dphi_barrel,dphi_endcap,dr_min,dz_min,z0_max,r_tol}
  //   eventbuilder:tags:{zone_nhits,b0_min_hits,zdc_min_hits}
  // Defaults were tuned offline on simulated quantities; retuning on
  // reconstructed quantities is pending. All score-side; never the trigger.

  // MC matching happens globally in Process() step 4: nearest candidate per
  // collision.

  // Smallest k with P(X >= k | Poisson(mu)) < p: the adaptive-mode count threshold.
  // Compound Poisson pmf of X = sum of N ~ Poisson(lam) cluster sizes M ~ q
  // (q[m-1] = P(M = m)), up to X = kmax, by the Panjer recursion:
  //   p0 = exp(-lam),  pk = lam/k * sum_{m=1..k} m q(m) p_{k-m}.
  static std::vector<double> compoundPmf(double lam, const std::vector<double>& q, int kmax) {
    std::vector<double> p(std::size_t(std::max(kmax, 0) + 1), 0.0);
    p[0] = std::exp(-lam);
    for (int k = 1; k <= kmax; ++k) {
      double acc = 0.0;
      for (int m = 1; m <= k && m <= int(q.size()); ++m)
        acc += double(m) * q[std::size_t(m - 1)] * p[std::size_t(k - m)];
      p[std::size_t(k)] = lam / double(k) * acc;
    }
    return p;
  }
  // Compound negative binomial: N ~ NB(mean lam, Fano F), X = sum of M over N.
  // Panjer (a, b, 0) class with a = 1 - p, b = (r - 1)(1 - p), p = 1/F,
  // r = lam / (F - 1); g_0 = p^r (every cluster has >= 1 hit, q_0 = 0).
  static std::vector<double> compoundPmfNB(double lam, double F, const std::vector<double>& q, int kmax) {
    if (!(F > 1.0 + 1e-6))
      return compoundPmf(lam, q, kmax);
    const double p = 1.0 / F, r = lam / (F - 1.0), a = 1.0 - p, b = (r - 1.0) * (1.0 - p);
    std::vector<double> g(std::size_t(std::max(kmax, 0) + 1), 0.0);
    g[0] = std::pow(p, r);
    for (int k = 1; k <= kmax; ++k) {
      double acc = 0.0;
      for (int m = 1; m <= k && m <= int(q.size()); ++m)
        acc += (a + b * double(m) / double(k)) * q[std::size_t(m - 1)] * g[std::size_t(k - m)];
      g[std::size_t(k)] = acc;
    }
    return g;
  }
  static double compoundSurvivalNB(int c, double lam, double F, const std::vector<double>& q) {
    if (c <= 0)
      return 1.0;
    if (!(lam > 0.0) || q.empty())
      return 1e-300;
    const auto p = compoundPmfNB(lam, F, q, c + 400);
    double tail = 0.0;
    for (int k = c; k <= c + 400; ++k)
      tail += p[std::size_t(k)];
    if (tail <= 0.0) {
      double cdf = 0.0;
      for (int k = 0; k < c; ++k)
        cdf += p[std::size_t(k)];
      tail = 1.0 - cdf;
    }
    return std::max(tail, 1e-300);
  }
  // Upper tail P(X >= c). Summed over the tail (c .. c+400) rather than as
  // 1 - CDF, so that small tails keep their precision.
  static double compoundSurvival(int c, double lam, const std::vector<double>& q) {
    if (c <= 0)
      return 1.0;
    if (!(lam > 0.0) || q.empty())
      return 1e-300;
    const auto p = compoundPmf(lam, q, c + 400);
    double tail = 0.0;
    for (int k = c; k <= c + 400; ++k)
      tail += p[std::size_t(k)];
    if (tail <= 0.0) { // underflow in the direct sum: fall back to 1 - CDF
      double cdf = 0.0;
      for (int k = 0; k < c; ++k)
        cdf += p[std::size_t(k)];
      tail = 1.0 - cdf;
    }
    return std::max(tail, 1e-300);
  }
  // Smallest k with P(X >= k) < p under the compound Poisson law.
  static int compoundMinK(double lam, const std::vector<double>& q, double p) {
    if (!(lam > 0.0) || q.empty())
      return 2;
    const auto pmf = compoundPmf(lam, q, 100);
    double cdf = 0.0;
    for (int k = 0; k < 100; ++k) {
      cdf += pmf[std::size_t(k)];
      if (1.0 - cdf < p)
        return k + 1;
    }
    return 100;
  }

  static int poissonMinK(double mu, double p) {
    if (!(mu > 0.0))
      return 2;
    double pmf = std::exp(-mu), cdf = pmf;
    for (int k = 0; k < 100; ++k) {
      if (1.0 - cdf < p)
        return k + 1;
      pmf *= mu / double(k + 1);
      cdf += pmf;
    }
    return 100;
  }

  // Negative-binomial upper tail P(X >= c), moment-fitted to a mean m and
  // variance v: the count law of Poisson-arriving hit families
  // (overdispersed, Fano = v/m > 1). Reduces to the Poisson tail when the
  // measured dispersion is consistent with independence (v <= m).
  static double nbinomSurvival(int c, double m, double v) {
    if (c <= 0)
      return 1.0;
    if (!(m > 0.0))
      return 0.0;
    if (v <= m * (1.0 + 1e-9))
      return poissonSurvival(c, m);
    const double q = 1.0 - m / v;     // NB 'success' parameter, in (0,1)
    const double r = m * m / (v - m); // dispersion (smaller = clumpier)
    double pmf = std::pow(1.0 - q, r), cdf = pmf; // P(X=0)
    for (int k = 0; k + 1 < c && k < 100000; ++k) {
      pmf *= q * (double(k) + r) / double(k + 1);
      cdf += pmf; // after the loop: cdf = P(X <= c-1)
    }
    return std::max(1.0 - cdf, 1e-300);
  }

  // Smallest k with P(X >= k | NegBinom(mean, var)) < p: the honest analog
  // of poissonMinK once background is measurably overdispersed
  // (Fano = var/mean > 1). Reduces to poissonMinK exactly wherever the
  // local dispersion is consistent with independence, so this only ever
  // widens the threshold, never gives a lower k than plain Poisson would at
  // the same (mean, p).
  static int nbinomMinK(double mean, double var, double p) {
    if (!(mean > 0.0))
      return 2;
    if (var <= mean * (1.0 + 1e-9))
      return poissonMinK(mean, p);
    const double q = 1.0 - mean / var;
    const double r = mean * mean / (var - mean);
    double pmf = std::pow(1.0 - q, r), cdf = pmf;
    for (int k = 0; k < 100; ++k) {
      if (1.0 - cdf < p)
        return k + 1;
      pmf *= q * (double(k) + r) / double(k + 1);
      cdf += pmf;
    }
    return 100;
  }

  // Exact upper-tail probability P(X >= c | Poisson(mu)): the honest
  // rarity of a c-hit clump under background, valid at any mu. Stored raw
  // as weights[23], so offline cuts have the untransformed tail
  // probability. The trigger's own firing decision already uses this tail,
  // through poissonMinK. Returns 1.0 for c <= 0, and clamps to a tiny floor
  // so log10(p) downstream never hits negative infinity.
  //
  // As a probability, this saturates at double precision: 1-cdf
  // cancellation floors p around 2e-16. The stored significance S
  // therefore uses poissonLogSurvival10 below instead, which stays exact
  // far past that floor.
  static double poissonSurvival(int c, double mu) {
    if (c <= 0)
      return 1.0;
    if (!(mu > 0.0))
      return (c > 0) ? 0.0 : 1.0; // empty-background frame: any hit is "impossible" under H0
    double pmf = std::exp(-mu), cdf = pmf; // P(X=0)
    for (int k = 1; k < c; ++k) {
      pmf *= mu / double(k);
      cdf += pmf;
    }
    return std::max(1.0 - cdf, 1e-300);
  }

  // log10 P(X >= c | Poisson(mu)), computed entirely in log space: the
  // basis of the stored significance S = -10*log10(p_tail). Unlike
  // poissonSurvival's 1-cdf, which cancels once the tail drops below about
  // 2e-16 (capping S around 157), this sums the upper-tail series directly
  // from k=c:
  //   P(X>=c) = pmf(c) * [1 + mu/(c+1) + mu^2/((c+1)(c+2)) + ...]
  // with log pmf(c) = -mu + c*ln(mu) - lgamma(c+1). The bracket converges
  // geometrically, and the result stays exact to double precision at any
  // c. c <= 0 returns 0.0 (p=1). mu <= 0 with c > 0 returns -300, the same
  // floor poissonSurvival uses for an empty background.
  static double poissonLogSurvival10(int c, double mu) {
    if (c <= 0)
      return 0.0;
    if (!(mu > 0.0))
      return -300.0;
    // For mu >= c the tail is O(1): the direct 1-cdf has no cancellation
    // risk there, and the series below would converge slowly.
    if (mu >= double(c))
      return std::log10(poissonSurvival(c, mu));
    const double logpmf = -mu + double(c) * std::log(mu) - std::lgamma(double(c) + 1.0);
    double term = 1.0, series = 1.0;
    for (int k = 1; k < 1000; ++k) {
      term *= mu / double(c + k);
      series += term;
      if (term < 1e-17 * series)
        break;
    }
    return (logpmf + std::log(series)) / std::log(10.0);
  }

  // Candidate encoding, in EventCandidates. EventUnfolder copies every entry
  // verbatim into each child's EventBuilderInfo. Keep external readers in
  // sync with this list. Frame-constant configuration lives in
  // EventBuilderFrameInfo (see emitFrameInfo() below), not here.
  //
  //   timeStamp   = round(t0_ns * 1000), t0 in ps, as an integer.
  //   weights[0]  = t0, in ns.
  //   weights[1]  = t0sigma, in ns.
  //   weights[2]  = flag (MC only): the number of real collisions within dt
  //                 of this candidate's own t0. 0 = fake/accidental,
  //                 1 = one real collision (normal), 2+ = true pile-up.
  //                 Real means flag > 0.
  //   weights[3]  = mc_t: the EARLIEST matched collision's time, in ns
  //                 (MC only; kNoMCTime if none). When flag >= 2 the other
  //                 collisions' times are in trigger_classes (weights[25+]).
  //   weights[4]  = S: combined-group (dt) significance, S = -10*log10(p_tail).
  //                 A dB-scale rarity score, not a Gaussian sigma count.
  //   weights[5]  = S_tof: TOF-group (dt_tof) significance.
  //   weights[6]  = p_tail = P(X >= cmax | Poisson(mu)): the exact upper-tail
  //                 background probability behind weights[4]'s S.
  //   weights[7]  = cmax: the combined-group coincidence count that fired.
  //   weights[8]  = cmax_tof: the TOF-group coincidence count.
  //   weights[9]  = E_calo, in GeV: summed time-aligned cluster energy with
  //                 |t_cluster - t0| <= dt. Score only.
  //   weights[10] = n_tracklets: vertex-pointing fast-hit pairs in the fired
  //                 window. Score only.
  //   weights[11] = n_expected: in-acceptance stable charged MC particles of
  //                 the earliest matched collision. The tracking-efficiency
  //                 denominator. 0 for fakes and MC-less runs.
  //   weights[12] = trk_threshold_cfg (eventbuilder:trigger:min_tracklets).
  //   weights[13] = trk_pass (1.0/0.0): n_tracklets >= weights[12].
  //   weights[14] = cal_threshold_cfg (eventbuilder:trigger:min_cal_energy, GeV).
  //   weights[15] = cal_pass (1.0/0.0): E_calo >= weights[14].
  //   weights[16] = trigger: bitmask, bits 0-9 (see Process()): bit 0 = TOF
  //                 group fired, bit 1 = combined group fired, bits 2-9 =
  //                 detector-zone tags. Inclusion tags only.
  //   weights[17] = trigger_classes_mask: bitmask, bit N = class_index N
  //                 (0-25) had a collision within dt of this candidate.
  //                 0 = none (fake, or a native-primary-only match).
  //   weights[18] = mu: winning cell's leave-one-out background
  //                 (hits per cell per window). Per candidate.
  //   weights[19] = k: winning cell's applied count threshold. Per candidate.
  //   weights[20] = winning cell's theta bin.
  //   weights[21] = winning cell's phi bin.
  //   weights[22] = winning grid: 1 = plain, 2 = half-cell staggered.
  //   weights[23] = S_empirical: significance of cmax against this frame's
  //                 own sideband windowed-count distribution. Always stored.
  //   weights[24] = Fano factor (variance/mean of sideband windowed counts)
  //                 of the winning cell's cos-theta band. 1 = Poisson-like.
  //   weights[25+] = trigger_classes (on by default through
  //                 store_coincident_list; the vector ends at [24] when
  //                 off). weights[25] = N, the number of coincident
  //                 collisions (same value as flag). N (time, stream) pairs
  //                 follow, at weights[26+2k] and weights[27+2k] for k in
  //                 [0, N). stream = status/1000 of the collision's base
  //                 status: 0 = native primary, >= 10 = a physics class
  //                 (class_index = stream-10). This lets a consumer
  //                 attribute individual hits or MCParticles to the correct
  //                 collision when two or more genuinely overlap one
  //                 candidate; see eventbuilder.cc's MCParticle/hit gating.
  //
  // weights[4] and weights[6] always carry the significance and tail
  // probability of the active eventbuilder:statistics:null mode. The
  // default mode is "poisson".
  void emitCandidate(int64_t run_number, double t0, double t0sigma, int flag,
                     double mc_t, double signif, double signif_tof, double p_stored,
                     int cmax, int cmax_tof, double e_calo, int n_tracklets,
                     int n_expected, int tagbits, uint32_t classes_mask,
                     double mu, int k, int win_theta, int win_phi, int win_grid,
                     double s_emp, double fano,
                     const std::vector<std::pair<double, int>>& coincident_list, bool cal_ok) {
    auto cand = m_candidates_out()->create();
    cand.setRunNumber(static_cast<uint32_t>(run_number));
    cand.setEventNumber(m_candidates_out()->size() - 1);
    cand.setTimeStamp(static_cast<uint64_t>(std::llround(t0 * 1000.0))); // t0 in ps
    cand.setWeight(t0sigma);                                             // ns (legacy)
    cand.addToWeights(t0);                                               // [0]
    cand.addToWeights(t0sigma);                                          // [1]
    cand.addToWeights(static_cast<double>(flag));                        // [2]
    cand.addToWeights(mc_t);                                             // [3]
    cand.addToWeights(signif);                                           // [4]
    cand.addToWeights(signif_tof);                                       // [5]
    cand.addToWeights(p_stored);                                         // [6]
    cand.addToWeights(double(cmax));                                     // [7]
    cand.addToWeights(double(cmax_tof));                                 // [8]
    cand.addToWeights(e_calo);                                           // [9]
    cand.addToWeights(double(n_tracklets));                              // [10]
    cand.addToWeights(double(n_expected));                               // [11]
    cand.addToWeights(double(m_trig_min_tracklets));                     // [12]
    // Precomputed pass/fail, not just the raw threshold above: a future
    // online early-veto can read this boolean directly, instead of
    // re-deriving the comparison from weights[9]/[10] vs [12]/[14].
    cand.addToWeights(n_tracklets >= m_trig_min_tracklets ? 1.0 : 0.0);  // [13]
    // [14]: the single threshold with cal_source = clusters; with hits the
    // smallest per-calorimeter threshold (cal_margin x min cal_yr_min)
    double cal_thr = m_trig_min_cal_energy;
    if (m_cal_source == "hits") {
      cal_thr = 1e9;
      for (double v : m_cal_yr_min)
        if (v > 0.0)
          cal_thr = std::min(cal_thr, m_cal_margin * v);
    }
    cand.addToWeights(cal_thr);                                          // [14]
    cand.addToWeights(cal_ok ? 1.0 : 0.0);                               // [15]
    cand.addToWeights(double(tagbits));                                  // [16]
    cand.addToWeights(double(classes_mask));                             // [17]
    cand.addToWeights(mu);                                               // [18]
    cand.addToWeights(double(k));                                        // [19]
    cand.addToWeights(double(win_theta));                                // [20]
    cand.addToWeights(double(win_phi));                                  // [21]
    cand.addToWeights(double(win_grid));                                 // [22]
    cand.addToWeights(s_emp);                                            // [23]
    cand.addToWeights(fano);                                             // [24]
    // [25+] trigger_classes, on by default through store_coincident_list;
    // see that parameter's own comment and the layout block above.
    if (store_coincident_list()) {
      cand.addToWeights(double(coincident_list.size()));                 // [25]
      for (const auto& [ctime, cstream] : coincident_list) {
        cand.addToWeights(ctime);                                        // [26+2k]
        cand.addToWeights(double(cstream));                              // [27+2k]
      }
    }
  }

  // Frame-constant configuration, in EventBuilderFrameInfo: one entry per
  // frame, holding the values that are identical for every candidate of the
  // frame (formerly duplicated into each candidate's weights). EventUnfolder
  // copies this record into each child event with eventNumber = frame*1000
  // (candidates carry frame*1000 + candidate), so frame = eventNumber/1000
  // is the join key on both sides.
  //
  //   weights[0] = n_physics_events: physics events injected into this frame.
  //                Denominator for pileup efficiency; the flag > 0 candidate
  //                count is the numerator.
  //   weights[1] = mu_tof: measured TOF-group background (hits per cell per window).
  //   weights[2] = k_tof: TOF-group count threshold applied (capped at 999
  //                when the TOF group is disabled).
  //   weights[3] = dt, in ns: combined-group coincidence window this frame.
  //   weights[4] = dt_tof, in ns: TOF-group coincidence window this frame.
  //   weights[5] = topology:threshold.
  //   weights[6] = topology:theta_bins.
  //   weights[7] = topology:phi_bins.
  //   weights[8] = adaptive-mode flag: 1 if p_fake is in (0,1).
  //   weights[9] = p_fake.
  void emitFrameInfo(int64_t run_number, int n_physics_events, double mu_tof,
                     int k_tof, float dt, float dt_tof) {
    auto rec = m_frame_info_out()->create();
    rec.setRunNumber(static_cast<uint32_t>(run_number));
    rec.setEventNumber(0); // EventUnfolder rewrites this to frame*1000
    rec.addToWeights(double(n_physics_events));                          // [0]
    rec.addToWeights(mu_tof);                                            // [1]
    rec.addToWeights(double(std::min(k_tof, 999)));                      // [2]
    rec.addToWeights(double(dt));                                        // [3]
    rec.addToWeights(double(dt_tof));                                    // [4]
    rec.addToWeights(double(m_threshold));                               // [5]
    rec.addToWeights(double(m_theta_bins));                              // [6]
    rec.addToWeights(double(m_phi_bins));                                // [7]
    rec.addToWeights(adaptiveMode() ? 1.0 : 0.0);                        // [8]
    rec.addToWeights(double(p_fake()));                                  // [9]
  }

  inline void thetaPhiBinCalc(Double_t hitX, Double_t hitY, Double_t hitZ, int ntheta, int nphi,
                              Int_t& thetaID1, Int_t& phiID1,
                              Int_t& thetaID2, Int_t& phiID2) {
    Double_t hitR = TMath::Sqrt(hitX * hitX + hitY * hitY + hitZ * hitZ);
    Double_t hitTheta = (hitR > 0.) ? TMath::ACos(hitZ / hitR) : 0.;
    if (hitTheta > TMath::Pi())
      hitTheta = TMath::Pi();
    if (hitTheta < 0.)
      hitTheta = 0.;

    Double_t hitPhi = TMath::ATan2(hitY, hitX);
    if (hitPhi < 0)
      hitPhi += 2 * TMath::Pi();

    // Grid 1: plain binning. Grid 2: shifted by half a cell in both angles
    // (the stagger), so a cluster on a grid-1 edge is central in grid 2.
    //
    // theta is binned in cos(theta), not raw theta: equal-width cos(theta)
    // bins subtend equal solid angle, but equal-width theta bins do not,
    // since the poles subtend far less solid angle than the equator. With
    // raw-theta bins, an isotropic background would pile up in the
    // equatorial rows, and the flat mu = N/ncells share would underestimate
    // the local rate there, inflating those cells' S. Binning in cos(theta)
    // restores the equal-share assumption for an isotropic background. u
    // runs 0..ntheta over cos(theta) in [+1,-1] (theta 0..pi), so u
    // increases with theta and the bin ordering is preserved.
    const Double_t u    = (1.0 - TMath::Cos(hitTheta)) * 0.5 * double(ntheta); // [0,ntheta]
    const Double_t dphi = 2. * TMath::Pi() / double(nphi);
    thetaID1 = int(u);
    thetaID2 = int(u + 0.5);
    phiID1   = hitPhi / dphi;
    phiID2   = (hitPhi + dphi / 2.) / dphi;

    // clamp/wrap into the grid (staggered bins can overflow by one; theta
    // clamps at the poles, phi wraps around)
    thetaID1 = std::min(std::max(thetaID1, 0), ntheta - 1);
    thetaID2 = std::min(std::max(thetaID2, 0), ntheta - 1);
    phiID1   = std::min(std::max(phiID1, 0), nphi - 1);
    phiID2   = std::min(std::max(phiID2 % nphi, 0), nphi - 1);
  }
};
