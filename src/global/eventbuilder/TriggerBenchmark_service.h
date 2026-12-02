// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026, Marco Meyer-Conde (ARL, Tokyo City University)
//                     Oliver Partridge (Tokyo City University)
//                     Takuya Kumaoka (QNSI, The University of Tokyo)
// Subject to the terms in the LICENSE file found in the top-level directory.
//
// TriggerBenchmark_service
// ------------------------
// Process-wide accumulator behind the Benchmark Factory. Both
// taps (FrameBenchmark_processor at Timeslice level, EventBenchmark_processor
// at PhysicsEvent level) fold their counts in here; this service owns the
// table rendering, the periodic progress report, and the CSV sidecar.
//
// Why a service and not one processor: the two levels see different things.
// Only the Timeslice tap sees frames that produced ZERO candidates, and those
// frames carry injected collisions the trigger missed entirely -- exactly the
// events that belong in an efficiency denominator. Only the PhysicsEvent tap
// can pull the per-candidate ACTS/calo reconstruction. Neither level can
// reach the other, so they meet here.
//
// Ordering: both taps call add*() from their ProcessSequential callback with
// ordering enabled, so JANA serializes them and no lock is needed for
// correctness of the counts themselves. The mutex guards only the case of the
// two taps (different levels, different arrows) touching the store at once.

#pragma once

#include <chrono>
#include <array>
#include <cstdint>
#include <map>
#include <mutex>
#include <set>
#include <string>

#include <utility>
#include <tuple>
#include <vector>

#include <JANA/JApplicationFwd.h>
#include <JANA/JService.h>
#include <spdlog/fwd.h>

#include "PdfReport.h"
#include "services/eventbuilder/ReportItems_service.h"
#include "ResolutionHists.h"
#include "factories/eventbuilder/CandidateGNNVeto.h"
#include "factories/eventbuilder/TruthClassLabels.h"

namespace eicrecon::eb {

/// Per-physics-class counters. Efficiency is per class; PURITY IS NOT -- a
/// fake is credited with no collision (mask 0, empty trigger_classes tail), so
/// it has no class of its own to divide by. Purity lives on the totals only.
///
/// A fake is still ATTRIBUTABLE, which is a different question: the trigger
/// fired somewhere, and the nearest injected collision in the frame says which
/// physics it fired next to. That attribution is what `fake` below counts, and
/// it is what makes the fake rate readable per class -- it is NOT a claim that
/// the fake belongs to the class.
struct ClassRow {
  std::uint64_t injected     = 0; ///< collisions injected into the stream
  std::uint64_t found        = 0; ///< distinct injected collisions a real candidate recovered
  std::uint64_t fake         = 0; ///< fakes whose nearest injected collision is this class
  /// Candidate GNN (CandidateGNN_factory). found_cgnn: distinct injected
  /// collisions of this class recovered by a candidate the GNN ACCEPTS
  /// (P(fake) < gnn_threshold) -- the unfolding gate's efficiency. cgnn_pred:
  /// accepted candidates the GNN labels as this class; cgnn_pred_ok: those
  /// whose window really holds a collision of it -- the gate's per-class purity.
  std::uint64_t found_cgnn   = 0;
  std::uint64_t cgnn_pred = 0, cgnn_pred_ok = 0;
  /// Candidates attributed to this class: real ones whose trigger_classes_mask
  /// carries it, plus fakes attributed to it by proximity. candidates - fake is
  /// therefore the real count, and found <= that -- several real candidates can
  /// claim one collision.
  std::uint64_t candidates   = 0;
  std::uint64_t real_cands   = 0; ///< real candidates carrying it (real_cands - found = duplicates)
  std::uint64_t trk_matched  = 0; ///< STAGE 3: majority-matched in-acceptance charged MC
  std::uint64_t trk_expected = 0;
  std::uint64_t cal_matched  = 0; ///< STAGE 3: matched neutral truth groups
  std::uint64_t cal_expected = 0;
  std::uint64_t labeled_hits = 0;
  /// STAGE 1 per class: of the REAL candidates carrying this class, how many
  /// passed each fast-primitive term. x_ok / real_cands is that stage's OWN
  /// acceptance -- deliberately conditional on a candidate existing, because
  /// the primitives are per-candidate quantities: a collision the clustering
  /// never recovered has no n_tracklets and no E_calo, so it cannot be said to
  /// have failed the calo term. This is what a threshold is tuned against.
  /// It does mean the row is NOT a left-to-right chain; the composed figure is
  /// the "chain" footer line, from found_trig below.
  std::uint64_t trk_ok = 0, cal_ok = 0, trig_ok = 0;
  /// Distinct injected collisions recovered by a candidate that ALSO passed
  /// each term. A collision counts for a term if ANY candidate that recovered
  /// it passed that term (see addFrame): the terms are OR-ed across duplicate
  /// claimants, not read off whichever candidate happened to be seen first.
  ///
  /// found_x / x_ok is the per-class purity: the shortfall is duplicate
  /// candidates claiming the same collision, which IS class-attributable
  /// (unlike a fake, which carries no class at all). found_trig / injected is
  /// the trigger column: TIME && (TRACK || CALO), end to end.
  std::uint64_t found_trk = 0, found_cal = 0, found_trig = 0;
  /// Per-class purity, counted in RECONSTRUCTED OBJECTS on both sides (the
  /// efficiency columns count MC particles -- mixing the two would divide
  /// tracks by particles). *_any counts objects whose majority owner is this
  /// class at all; *_good the subset whose owner is also credited to the
  /// candidate and in acceptance. The shortfall is contamination within the
  /// class: secondaries, out-of-acceptance, or another collision of the same
  /// class inside the gate.
  /// Wall time spent in factories for candidates of this class, and how many
  /// candidates that covers. Only filled when profiling is on.
  double        proc_seconds = 0.0;
  std::uint64_t proc_cands   = 0;
  std::uint64_t trk_reco_any = 0, trk_reco_good = 0;
  /// The acts-trk and calo-island counters again, restricted to candidates the
  /// candidate GNN ACCEPTS (P(fake) < threshold): what reconstruction keeps
  /// after the gate, printed in brackets next to the ungated value. The
  /// efficiencies keep trk_expected / cal_expected as their denominators, so
  /// truth lost with a rejected candidate counts against them.
  std::uint64_t trk_matched_gnn = 0, trk_reco_any_gnn = 0, trk_reco_good_gnn = 0;
  std::uint64_t cal_reco_any = 0, cal_reco_good = 0; ///< tracker RawHitLink hits carrying this class band
  std::uint64_t cal_matched_gnn = 0, cal_reco_any_gnn = 0, cal_reco_good_gnn = 0;
};

/// Stream-wide counters that are not per class.
struct Totals {
  std::uint64_t frames     = 0;
  std::uint64_t candidates = 0;
  std::uint64_t real       = 0; ///< weights[FLAG] > 0
  std::uint64_t fake       = 0; ///< weights[FLAG] == 0
  /// Fakes in a frame with no injected collision at all: nothing to attribute
  /// them to, so they appear on TOTAL but in no class row.
  std::uint64_t fake_unclassed = 0;

  // STAGE 1 -- the fast primitives the trigger definition actually specifies
  // (n_tracklets / E_calo thresholded), NOT ACTS or CaloIsland output.
  std::uint64_t trk_ok = 0, trk_fake = 0;
  std::uint64_t cal_ok = 0, cal_fake = 0;
  std::uint64_t trig_ok = 0, trig_fake = 0; ///< TRK || CAL

  // STAGE 2 -- GNN prefilter, one decision per frame.
  std::uint64_t gnn_frames = 0, gnn_passed = 0;
  /// Frames with a GNN score and ZERO real candidates: the false-accept
  /// baseline that stands in for the retired dedicated bkg class.
  std::uint64_t gnn_fake_frames = 0, gnn_fake_accepted = 0;

  // STAGE 3 -- ACTS tracks and calo clusters, aggregate.
  // *_matched / *_expected is EFFICIENCY (truth found).
  // *_reco_matched / *_reco is PURITY (reconstructed objects that are real):
  // the denominator counts every reconstructed object, the numerator only
  // those carrying a majority match, so the shortfall is the ghost rate.
  std::uint64_t trk_matched = 0, trk_expected = 0;
  std::uint64_t cal_matched = 0, cal_expected = 0;
  std::uint64_t trk_reco = 0, trk_reco_matched = 0;
  /// acts-trk and calo-island after the GNN gate; see ClassRow::trk_matched_gnn.
  std::uint64_t trk_matched_gnn = 0, trk_reco_gnn = 0, trk_reco_matched_gnn = 0;
  std::uint64_t cal_reco = 0, cal_reco_matched = 0;
  std::uint64_t cal_matched_gnn = 0, cal_reco_gnn = 0, cal_reco_matched_gnn = 0;

  /// Pileup. A candidate credited with more than one collision has MERGED
  /// them: the trigger could not separate collisions closer together than the
  /// coincidence window. collisions_close counts injected collisions whose
  /// nearest neighbour in the frame is inside that window -- the population at
  /// risk -- out of collision_gaps considered.
  std::uint64_t multi_coll_cands = 0;
  std::uint64_t collisions_close = 0, collision_gaps = 0;
  double        dt_ns            = 0.0;

  // Collision recovery.
  std::uint64_t collisions_injected = 0;
  std::uint64_t collisions_found    = 0;
  /// Stream-wide counterparts of ClassRow::found_x: distinct collisions
  /// recovered by a candidate that also passed each term. found_trig over
  /// collisions_injected is the end-to-end TIME && (TRACK || CALO) figure the
  /// "chain" footer line reports -- the one number the stage columns, being
  /// per-stage, cannot be multiplied out to give.
  std::uint64_t found_trk = 0, found_cal = 0, found_trig = 0;

  /// true once any candidate's stored weights[N_EXPECTED] was used as the
  /// tracking denominator, so the table can say the number is the file's own
  /// acceptance rather than the benchmark's recomputation.
  bool used_stored_nexp = false;
  std::uint64_t stored_nexp = 0;
  /// Child PhysicsEvents the STAGE 3 tap actually saw. The frame tap sees
  /// every frame and every candidate, so `candidates` is deterministic; this
  /// counts what reached the other level. The two should agree -- one child
  /// per candidate -- and a shortfall means the run ended before the child
  /// stream drained, which is exactly what makes BLIND and the STAGE 3
  /// columns wobble between otherwise identical runs.
  std::uint64_t children = 0;
  /// The trigger thresholds the file was produced with (weights[12]/[14]).
  /// A calo threshold of 0 means the calo term is DISABLED: cal_pass is then
  /// true for every candidate, so the calo and trigger columns collapse onto
  /// the time column and report the same measurement three times.
  double trk_threshold = -1.0;
  double cal_threshold = -1.0;
  bool saw_stage3 = false; ///< false => STAGE 3 columns render "--", not 0
  bool saw_gnn    = false;
  /// Candidate GNN, per scored child: real/fake scored and accepted, distinct
  /// collisions recovered by accepted candidates, and class-ID accuracy of
  /// accepted real candidates (predicted class vs the primary collision's).
  std::uint64_t cgnn_real = 0, cgnn_real_acc = 0, cgnn_fake = 0, cgnn_fake_acc = 0;
  std::uint64_t cgnn_cls_n = 0, cgnn_cls_ok = 0, collisions_found_cgnn = 0;
  bool          saw_cgnn  = false;
};

class TriggerBenchmark_service : public JService {
public:
  explicit TriggerBenchmark_service(JApplication* app) : m_app(app) {}

  void acquire_services(JServiceLocator* locator) override;

  // -- configuration (read once, in acquire_services) ------------------------
  int    reportEvery() const { return m_report_every; }
  bool   stage3()      const { return m_stage3; }
  double frameNs()     const { return m_frame_ns; }
  double caloDr()      const { return m_calo_dr; }
  /// N-sigma multiplier the trigger folded into weights[T0SIGMA].
  double nsigmaWindow() const { return m_nsigma_window; }

  /// Residual histograms, shared: the tap fills them, the report plots them.
  ResolutionHists& res() { return m_res; }
  /// Records EVERY source read, not just the first: a run over many files
  /// otherwise reports one of them as if it were the whole input.
  void addInputFile(const std::string& f);

  /// Each tap registers at construction; the final table is printed when the
  /// last of them finishes, so Finish() ordering between taps does not matter.
  void registerTap();
  void tapFinished();

  // -- accumulation ----------------------------------------------------------
  /// One recovered collision, with the stage flags of the candidate that
  /// recovered it, so distinct-vs-duplicate can be resolved per stage.
  struct FoundKey {
    std::uint64_t frame = 0;
    int           cls   = -1;
    double        time  = 0.0;
    bool          trk = false, cal = false;
  };

  void addFrame(const Totals& delta, const std::map<int, ClassRow>& per_class,
                const std::vector<FoundKey>& found_keys,
                const std::vector<FoundKey>& injected_keys);

  /// Injected collisions that no candidate ever recovered, as
  /// (frame, class, time). The efficiency column says HOW MANY were missed;
  /// this says WHICH, which is the only form of the number that can be chased
  /// back into the input.
  std::vector<FoundKey> missedCollisions() const;
  void addEvent(const Totals& delta, const std::map<int, ClassRow>& per_class);
  /// Collisions (class_index, time) recovered by a GNN-accepted candidate of
  /// `frame`; deduplicated like the found set, so two accepted claimants of
  /// one collision count it once.
  void addCandidateGNNFound(std::uint64_t frame, const std::vector<std::pair<int, double>>& colls);

  /// Per-hit segmentation of accepted candidates, slot target: rows = truth,
  /// cols = prediction, index 0 = reject, 1..4 = credited collision by time
  /// rank. sep_* : pile-up candidates (2+ credited collisions) where every
  /// collision's hits are mostly given its own slot. sep_clean : every collision
  /// owns a label with >= half of its hits that is >= half its own (any order).
  static constexpr int kSegK = 5;
  struct SegStats {
    std::uint64_t cm[kSegK][kSegK] = {};
    std::uint64_t sep_n = 0, sep_ok = 0, sep_clean = 0, cands = 0;
  };
  void addSegmentation(const SegStats& s);

  /// Factory-declared report items (ReportItems_service.h). The tap fills one
  /// truth-vs-prediction count per scored candidate and declared classifier;
  /// the report draws them with the factories' curves.
  eicrecon::ReportItems_service& items() { return *m_items; }
  void addMigration(const std::string& collection, const std::string& truth,
                    const std::string& pred);
  /// Real candidates only: `pred` = the best non-fake label; `single` = one true collision.
  void addMigrationPhys(const std::string& collection, const std::string& truth,
                        const std::string& pred, bool single);
  double gnnThreshold() const { return m_gate.threshold; }
  /// eventbuilder:candidate_gnn:threshold / :veto, shared with the PODIO writer.
  const CandidateGNNGate& gate() const { return m_gate; }

  /// Frames that produced no child event and so never reached the tap. Their
  /// injected collisions cannot be counted; reporting the count keeps the
  /// efficiency figure honest about what it could not see.
  void addBlindFrames(std::uint64_t n);

  /// Wall-clock timing of the run, so the table can report throughput per
  /// frame and per candidate alongside the physics numbers. Started on the
  /// first event seen and advanced on every one after it, so it measures the
  /// processing window rather than including JANA start-up and geometry load.
  void tickClock();

  /// Per-factory wall time, accumulated from JANA's OWN call graph
  /// (JCallGraphRecorder timestamps every factory call). Off unless
  /// eventbuilder:benchmark:profile=1, because recording the call stack costs
  /// throughput -- JANA's own parameter description says so.
  bool profiling() const { return m_profile; }
  void addFactoryTime(const std::string& factory, double seconds);
  /// Slowest factories first: {factory, total seconds, call count}.
  std::vector<std::tuple<std::string, double, std::uint64_t>> factoryProfile() const;
  /// Same, but per physics class: {class, total seconds, candidates}.
  std::vector<std::tuple<std::string, double, std::uint64_t>> classProfile() const;

  /// Distinct parent frames the PhysicsEvent tap reached, reported once at
  /// its Finish(). Blind frames are the frame tap's count minus this.
  void addChildFrames(std::uint64_t n);

  /// Standalone mode = replaying a written *.eicrecon.root, where no Timeslice
  /// parent exists. Denominators degrade (zero-candidate frames are invisible);
  /// the header says so rather than quietly reporting a different number.
  void markStandalone() { m_standalone = true; }

  /// Called by the frame tap; emits a progress table every reportEvery frames.
  void maybeReport();

  void report(bool final_report);

  /// The statistical table as CELLS rather than pre-formatted lines, so the
  /// PDF can align and colour it instead of dumping monospace text.
  /// Returns {header, rows}; an empty row is a spacer.
  std::pair<std::vector<std::string>, std::vector<std::vector<std::string>>> tableCells() const;

  /// Footer facts (FAR, recovery, blind frames) as ready-to-print lines.
  /// Stream-wide facts as {metric, value, detail} rows, so the report can set
  /// them as a table instead of a block of prose whose numbers do not line up
  /// and whose long lines had to be ellipsised.
  std::vector<std::array<std::string, 3>> tableFooter() const;

private:
  std::string renderTable(bool final_report) const;
  void        writeCsv() const;

  JApplication*                   m_app{};
  std::shared_ptr<spdlog::logger> m_log;

  mutable std::mutex      m_mutex;
  Totals                  m_totals;
  std::map<int, ClassRow> m_classes;
  /// Bits in m_found's value: the stage terms a collision has already been
  /// credited with, so a second candidate claiming it cannot double-count.
  static constexpr unsigned kCreditedTrk = 1U, kCreditedCal = 2U, kCreditedTrig = 4U;
  /// (frame, class_index, quantised time) of every recovered collision ->
  /// the stage terms already credited to it, as a bitmask of kCredited*. A
  /// collision seen by two overlapping candidates counts once, but each term
  /// counts if ANY of those candidates passed it, so the value has to be
  /// carried rather than decided at first insert.
  std::map<std::tuple<std::uint64_t, int, long>, unsigned> m_found;
  /// Every injected collision, keyed as m_found is. The set difference at the
  /// end is exactly the collisions the trigger missed.
  std::map<std::tuple<std::uint64_t, int, long>, double> m_injected_keys;
  std::set<std::tuple<std::uint64_t, int, long>> m_found_cgnn;
  SegStats m_seg;
  std::shared_ptr<eicrecon::ReportItems_service> m_items;
  /// collection -> (truth, prediction) -> candidates
  std::map<std::string, std::map<std::pair<std::string, std::string>, std::uint64_t>> m_migration;
  /// the same for real candidates with the best non-fake label: all, and one-collision ones
  std::map<std::string, std::map<std::pair<std::string, std::string>, std::uint64_t>> m_migration_phys,
      m_migration_phys1;
  CandidateGNNGate m_gate;

  int  m_taps_registered = 0;
  int  m_taps_finished   = 0;
  bool m_standalone      = false;
  std::uint64_t m_last_report_frames = 0;
  std::uint64_t m_blind_frames      = 0;
  bool                                  m_clock_started = false;
  std::chrono::steady_clock::time_point m_t_first{};
  std::chrono::steady_clock::time_point m_t_last{};
  std::uint64_t m_child_frames      = 0;
  bool          m_have_child_frames = false;

  int         m_report_every = 250;
  bool        m_stage3       = true;
  double      m_frame_ns     = 2000.0;
  double      m_calo_dr      = 0.05;
  double      m_nsigma_window = 3.1; ///< fallback; read from the factory parameter
  std::string m_csv_path;
  bool        m_profile = false;
  std::map<std::string, std::pair<double, std::uint64_t>> m_factory_time;
  std::string m_pdf_path;
  std::string m_evgen_files; ///< eventbuilder:benchmark:evgen_files, comma-separated
  std::vector<std::string> m_input_files;
  ResolutionHists m_res;
};

} // namespace eicrecon::eb
