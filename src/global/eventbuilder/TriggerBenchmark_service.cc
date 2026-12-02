// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026, Marco Meyer-Conde (ARL, Tokyo City University)
//                     Oliver Partridge (Tokyo City University)
//                     Takuya Kumaoka (QNSI, The University of Tokyo)
// Subject to the terms in the LICENSE file found in the top-level directory.

#include "TriggerBenchmark_service.h"

#include <algorithm>
#include <utility>
#include <climits>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>

#include <JANA/JApplication.h>
#include <JANA/Services/JParameterManager.h>

#include "services/log/Log_service.h"

namespace eicrecon::eb {

namespace {

/// Percentage cell. Renders "--" for an empty denominator rather than 0.0,
/// so "nothing to find" never reads as "found nothing".
[[maybe_unused]] std::string pct(std::uint64_t num, std::uint64_t den, int width = 7) {
  std::ostringstream os;
  if (den == 0)
    os << std::setw(width) << "--";
  else
    os << std::setw(width) << std::fixed << std::setprecision(1)
       << (100.0 * static_cast<double>(num) / static_cast<double>(den));
  return os.str();
}

std::string num(std::uint64_t v, int width = 7) {
  std::ostringstream os;
  os << std::setw(width) << v;
  return os.str();
}

/// "eff/pur" in one fixed-width cell. Either half renders "--" on an empty
/// denominator, so "nothing to find" and "nothing to be wrong about" stay
/// visually distinct from a genuine 0.0%.
std::string pair_cell(std::uint64_t en, std::uint64_t ed, std::uint64_t pn, std::uint64_t pd,
                      int width = 13) {
  auto half = [](std::uint64_t n, std::uint64_t d) {
    std::ostringstream h;
    if (d == 0)
      h << "--";
    else
      h << std::fixed << std::setprecision(1) << (100.0 * static_cast<double>(n) /
                                                  static_cast<double>(d));
    return h.str();
  };
  std::ostringstream os;
  os << std::setw(width) << (half(en, ed) + "/" + half(pn, pd));
  return os.str();
}

/// "XX(YY)/ZZ(WW)": eff/pur over every candidate, and in brackets over the
/// candidates the candidate GNN accepts -- what reconstruction keeps after the
/// gate. Both efficiencies share the denominator ed. Without a per-candidate
/// model (gated = false) it is a plain pair.
std::string pct1(std::uint64_t n, std::uint64_t d) {
  std::ostringstream h;
  if (d == 0)
    h << "--";
  else
    h << std::fixed << std::setprecision(1) << (100.0 * static_cast<double>(n) / static_cast<double>(d));
  return h.str();
}
std::string dual_text(bool gated, std::uint64_t en, std::uint64_t ed, std::uint64_t pn,
                      std::uint64_t pd, std::uint64_t egn, std::uint64_t pgn, std::uint64_t pgd) {
  if (!gated)
    return pct1(en, ed) + "/" + pct1(pn, pd);
  return pct1(en, ed) + "(" + pct1(egn, ed) + ")/" + pct1(pn, pd) + "(" + pct1(pgn, pgd) + ")";
}
std::string dual_cell(bool gated, std::uint64_t en, std::uint64_t ed, std::uint64_t pn,
                      std::uint64_t pd, std::uint64_t egn, std::uint64_t pgn, std::uint64_t pgd,
                      int width = 26) {
  std::ostringstream os;
  os << std::setw(width) << dual_text(gated, en, ed, pn, pd, egn, pgn, pgd);
  return os.str();
}

std::string dash_pair(int width = 13) {
  std::ostringstream os;
  os << std::setw(width) << "--/--";
  return os.str();
}

std::string dash(int width = 7) {
  std::ostringstream os;
  os << std::setw(width) << "--";
  return os.str();
}

} // namespace

void TriggerBenchmark_service::acquire_services(JServiceLocator* /*locator*/) {
  m_log = m_app->GetService<Log_service>()->logger("BenchmarkFactory");
  m_items = m_app->GetService<eicrecon::ReportItems_service>();

  m_app->SetDefaultParameter(
      "eventbuilder:benchmark:report_every", m_report_every,
      "Emit an interim benchmark table every N frames (timeslices). 0 = final table only.");
  m_app->SetDefaultParameter(
      "eventbuilder:benchmark:stage3", m_stage3,
      "Score ACTS tracks and calo clusters per class (STAGE 3). Off = STAGE 1 + GNN only.");
  m_app->SetDefaultParameter(
      "eventbuilder:benchmark:frame_ns", m_frame_ns,
      "Time-frame length in ns, used to turn fakes/frame into a false-alarm rate.");
  m_gate.configure(m_app); // eventbuilder:candidate_gnn:threshold and :veto
  m_app->SetDefaultParameter(
      "eventbuilder:benchmark:calo_dr", m_calo_dr,
      "eta-phi radius within which neutral truth particles merge into one calo target.");
  m_app->SetDefaultParameter(
      "eventbuilder:benchmark:csv", m_csv_path,
      "Write the final table as CSV to this path. Empty = no CSV.");
  m_app->SetDefaultParameter(
      "eventbuilder:benchmark:profile", m_profile,
      "Per-factory timing breakdown, read from JANA's call graph. Implies "
      "record_call_stack=1, which costs throughput -- leave off for production runs.");
  if (m_profile) {
    // JANA only timestamps factory calls when the call-stack recorder is on.
    // JANA spells this RECORD_CALL_STACK; the lowercase form is silently ignored.
    m_app->SetParameterValue("RECORD_CALL_STACK", true);
    if (m_log)
      m_log->info("benchmark: per-factory profiling on (record_call_stack=1); "
                  "throughput numbers in this run are not representative");
  }
  m_app->SetDefaultParameter(
      "eventbuilder:benchmark:evgen_files", m_evgen_files,
      "Generator files (comma-separated HepMC3 ROOT files) for the data-size page's "
      "generation row. Empty = no generation row.");
  m_app->SetDefaultParameter(
      "eventbuilder:benchmark:pdf", m_pdf_path,
      "Write a multi-page PDF report (title, software provenance, table, plots) to this "
      "path. Empty = no PDF.");

  // weights[T0SIGMA] is NOT a 1-sigma uncertainty: EventBuilder_factory stores
  //   t0sigma = nsigma_window * sqrt(1 / sum(1/sigma_i^2))
  // i.e. the N-sigma HALF-WIDTH of the confidence interval, the same
  // nsigma_window that sets the coincidence windows. Dividing a residual by it
  // therefore under-states the pull by exactly that factor. Recover the true
  // 1-sigma by dividing it back out; the parameter is read from whichever name
  // the factory registered so this cannot silently drift from the trigger.
  for (const char* name : {"eventbuilder:nsigma_window", "trigger:nsigma_window",
                           "eventbuilder:trigger:nsigma_window"}) {
    try {
      const auto v = m_app->GetParameterValue<double>(name);
      if (v > 0.0) {
        m_nsigma_window = v;
        break;
      }
    } catch (...) {
      // not this name; fall through to the documented default of 3
    }
  }

  // A PDF needs the residual plots even when no -Phistsfile was requested, so
  // book them in memory in that case.
  m_res.init(m_app, !m_pdf_path.empty());
}

void TriggerBenchmark_service::addInputFile(const std::string& f) {
  std::lock_guard<std::mutex> lock(m_mutex);
  if (std::find(m_input_files.begin(), m_input_files.end(), f) == m_input_files.end())
    m_input_files.push_back(f);
}

void TriggerBenchmark_service::registerTap() {
  std::lock_guard<std::mutex> lock(m_mutex);
  ++m_taps_registered;
}

void TriggerBenchmark_service::tapFinished() {
  bool last = false;
  {
    std::lock_guard<std::mutex> lock(m_mutex);
    last = (++m_taps_finished >= m_taps_registered);
  }
  if (last)
    report(true);
}

std::vector<TriggerBenchmark_service::FoundKey>
TriggerBenchmark_service::missedCollisions() const {
  std::lock_guard<std::mutex> lock(m_mutex);
  std::vector<FoundKey>       out;
  // Matched with a TOLERANCE, not by key equality. The injected time is the
  // representative of a dt-merge over that collision's MCParticles, while the
  // recovered time comes from the candidate's trigger_classes tail; the two
  // describe the same collision but need not agree to the picosecond.
  const double tol = std::max(m_totals.dt_ns, 1.0);
  for (const auto& [key, t_inj] : m_injected_keys) {
    const auto frame = std::get<0>(key);
    const auto ci    = std::get<1>(key);
    bool       seen  = false;
    for (auto it = m_found.lower_bound(std::make_tuple(frame, ci, LONG_MIN));
         it != m_found.end() && std::get<0>(it->first) == frame && std::get<1>(it->first) == ci;
         ++it)
      if (std::fabs(static_cast<double>(std::get<2>(it->first)) / 1000.0 - t_inj) <= tol) {
        seen = true;
        break;
      }
    if (!seen)
      out.push_back({frame, ci, t_inj, false, false});
  }
  return out;
}

void TriggerBenchmark_service::addFrame(const Totals& d,
                                        const std::map<int, ClassRow>& per_class,
                                        const std::vector<FoundKey>& found_keys,
                                        const std::vector<FoundKey>& injected_keys) {
  std::lock_guard<std::mutex> lock(m_mutex);

  m_totals.frames += d.frames;
  m_totals.candidates += d.candidates;
  m_totals.real += d.real;
  m_totals.fake += d.fake;
  m_totals.trk_ok += d.trk_ok;
  m_totals.trk_fake += d.trk_fake;
  m_totals.cal_ok += d.cal_ok;
  m_totals.cal_fake += d.cal_fake;
  m_totals.trig_ok += d.trig_ok;
  m_totals.trig_fake += d.trig_fake;
  m_totals.gnn_frames += d.gnn_frames;
  m_totals.gnn_passed += d.gnn_passed;
  m_totals.gnn_fake_frames += d.gnn_fake_frames;
  m_totals.gnn_fake_accepted += d.gnn_fake_accepted;
  m_totals.collisions_injected += d.collisions_injected;
  m_totals.multi_coll_cands += d.multi_coll_cands;
  m_totals.collisions_close += d.collisions_close;
  m_totals.collision_gaps += d.collision_gaps;
  if (d.dt_ns > 0.0)
    m_totals.dt_ns = d.dt_ns;
  m_totals.fake_unclassed += d.fake_unclassed;
  m_totals.saw_gnn = m_totals.saw_gnn || d.saw_gnn;
  if (d.cal_threshold >= 0.0) {
    m_totals.trk_threshold = d.trk_threshold;
    m_totals.cal_threshold = d.cal_threshold;
  }

  for (const auto& [ci, row] : per_class) {
    auto& dst = m_classes[ci];
    dst.injected += row.injected;
    dst.fake += row.fake;
    dst.candidates += row.candidates;
    dst.real_cands += row.real_cands;
    dst.trk_ok += row.trk_ok;
    dst.cal_ok += row.cal_ok;
    dst.trig_ok += row.trig_ok;
    // Without these two the per-class cost table was accumulated into the
    // caller's local rows and then dropped here, so it rendered empty however
    // the timing was measured.
    dst.proc_seconds += row.proc_seconds;
    dst.proc_cands += row.proc_cands;
  }

  // Deduplicate recovered collisions: overlapping candidate windows can each
  // claim the same injected collision, and it must count once.
  //
  // The stage terms are OR-ed across those claimants instead of being read off
  // whichever candidate was seen first. A collision IS track-triggered if any
  // candidate that recovered it cleared the track threshold, and first-wins
  // would have charged it to the first claimant's flags -- an arbitrary
  // choice, and a biased one wherever duplicates are common (the time purity
  // here runs near 76%, so roughly one collision in four has a second
  // claimant whose flags were being discarded).
  for (const auto& ik : injected_keys)
    m_injected_keys.emplace(std::make_tuple(ik.frame, ik.cls, static_cast<long>(ik.time * 1000.0)),
                            ik.time);

  for (const auto& fk : found_keys) {
    const auto   ci = fk.cls;
    const double t  = fk.time;
    const auto   frame = fk.frame;
    // Quantise to 1 ps. The trigger_classes time and the MCParticle time come
    // from the same source, so an exact-equality key would work in principle;
    // quantising protects against float32 round-trips through the weights.
    const long key = static_cast<long>(t * 1000.0);

    const auto [slot, first_claim] = m_found.emplace(std::make_tuple(frame, ci, key), 0U);
    if (first_claim) {
      ++m_classes[ci].found;
      ++m_totals.collisions_found;
    }
    unsigned& credited = slot->second;

    if (fk.trk && (credited & kCreditedTrk) == 0U) {
      credited |= kCreditedTrk;
      ++m_classes[ci].found_trk;
      ++m_totals.found_trk;
    }
    if (fk.cal && (credited & kCreditedCal) == 0U) {
      credited |= kCreditedCal;
      ++m_classes[ci].found_cal;
      ++m_totals.found_cal;
    }
    if ((fk.trk || fk.cal) && (credited & kCreditedTrig) == 0U) {
      credited |= kCreditedTrig;
      ++m_classes[ci].found_trig;
      ++m_totals.found_trig;
    }
  }
}

void TriggerBenchmark_service::addEvent(const Totals& d,
                                        const std::map<int, ClassRow>& per_class) {
  std::lock_guard<std::mutex> lock(m_mutex);
  m_totals.trk_matched += d.trk_matched;
  m_totals.trk_expected += d.trk_expected;
  m_totals.cal_matched += d.cal_matched;
  m_totals.cal_expected += d.cal_expected;
  m_totals.trk_reco += d.trk_reco;
  m_totals.trk_reco_matched += d.trk_reco_matched;
  m_totals.trk_matched_gnn += d.trk_matched_gnn;
  m_totals.trk_reco_gnn += d.trk_reco_gnn;
  m_totals.trk_reco_matched_gnn += d.trk_reco_matched_gnn;
  m_totals.cal_reco += d.cal_reco;
  m_totals.cal_reco_matched += d.cal_reco_matched;
  m_totals.cal_matched_gnn += d.cal_matched_gnn;
  m_totals.cal_reco_gnn += d.cal_reco_gnn;
  m_totals.cal_reco_matched_gnn += d.cal_reco_matched_gnn;
  m_totals.children += d.children;
  m_totals.saw_stage3 = m_totals.saw_stage3 || d.saw_stage3;
  m_totals.used_stored_nexp = m_totals.used_stored_nexp || d.used_stored_nexp;
  m_totals.stored_nexp += d.stored_nexp;
  m_totals.cgnn_real += d.cgnn_real;
  m_totals.cgnn_real_acc += d.cgnn_real_acc;
  m_totals.cgnn_fake += d.cgnn_fake;
  m_totals.cgnn_fake_acc += d.cgnn_fake_acc;
  m_totals.cgnn_cls_n += d.cgnn_cls_n;
  m_totals.cgnn_cls_ok += d.cgnn_cls_ok;
  m_totals.saw_cgnn = m_totals.saw_cgnn || d.saw_cgnn;

  for (const auto& [ci, row] : per_class) {
    auto& dst = m_classes[ci];
    dst.trk_matched += row.trk_matched;
    dst.trk_expected += row.trk_expected;
    dst.cal_matched += row.cal_matched;
    dst.cal_expected += row.cal_expected;
    dst.proc_seconds += row.proc_seconds;
    dst.proc_cands += row.proc_cands;
    dst.trk_reco_any += row.trk_reco_any;
    dst.trk_reco_good += row.trk_reco_good;
    dst.trk_matched_gnn += row.trk_matched_gnn;
    dst.trk_reco_any_gnn += row.trk_reco_any_gnn;
    dst.trk_reco_good_gnn += row.trk_reco_good_gnn;
    dst.cal_reco_any += row.cal_reco_any;
    dst.cal_reco_good += row.cal_reco_good;
    dst.cal_matched_gnn += row.cal_matched_gnn;
    dst.cal_reco_any_gnn += row.cal_reco_any_gnn;
    dst.cal_reco_good_gnn += row.cal_reco_good_gnn;
    dst.labeled_hits += row.labeled_hits;
    dst.cgnn_pred += row.cgnn_pred;
    dst.cgnn_pred_ok += row.cgnn_pred_ok;
  }
}

void TriggerBenchmark_service::addMigration(const std::string& collection, const std::string& truth,
                                            const std::string& pred) {
  std::lock_guard<std::mutex> lock(m_mutex);
  ++m_migration[collection][{truth, pred}];
}

void TriggerBenchmark_service::addMigrationPhys(const std::string& collection,
                                                const std::string& truth, const std::string& pred,
                                                bool single) {
  std::lock_guard<std::mutex> lock(m_mutex);
  ++m_migration_phys[collection][{truth, pred}];
  if (single)
    ++m_migration_phys1[collection][{truth, pred}];
}

void TriggerBenchmark_service::addSegmentation(const SegStats& s) {
  std::lock_guard<std::mutex> lock(m_mutex);
  for (int i = 0; i < kSegK; ++i)
    for (int j = 0; j < kSegK; ++j)
      m_seg.cm[i][j] += s.cm[i][j];
  m_seg.sep_n += s.sep_n;
  m_seg.sep_ok += s.sep_ok;
  m_seg.sep_clean += s.sep_clean;
  m_seg.cands += s.cands;
}

void TriggerBenchmark_service::addCandidateGNNFound(
    std::uint64_t frame, const std::vector<std::pair<int, double>>& colls) {
  std::lock_guard<std::mutex> lock(m_mutex);
  for (const auto& [ci, t] : colls)
    if (m_found_cgnn.emplace(frame, ci, static_cast<long>(t * 1000.0)).second) {
      ++m_classes[ci].found_cgnn;
      ++m_totals.collisions_found_cgnn;
    }
}

void TriggerBenchmark_service::addChildFrames(std::uint64_t n) {
  std::lock_guard<std::mutex> lock(m_mutex);
  m_child_frames += n;
  m_have_child_frames = true;
  // Frames the STAGE 3 tap never saw produced no child event, so their
  // injected collisions are missing from that tap's denominators. Counting
  // them by difference is order-independent; inferring them from gaps in the
  // frame numbering was not (see EventBenchmark_processor.cc).
  // NOT a measurement any more: m_totals.frames is incremented once per
  // processFrame() call, and processFrame() runs exactly once per frame in
  // m_seen_frames -- the same set m_child_frames counts. The difference is
  // therefore identically zero (verified: totals.frames=20 child_frames=20).
  //
  // It measured something real only while a separate Timeslice-level tap
  // counted EVERY frame, including those that produced no child. That tap is
  // gone -- JANA throws std::out_of_range from JEventPool::Ingest when a
  // Timeslice tap coexists with the unfold/fold pair -- so a PhysicsEvent-only
  // tap cannot see a childless frame at all, by construction. Reporting the
  // difference of two counters over the same set was reporting nothing.
  m_blind_frames = 0;
}

void TriggerBenchmark_service::addFactoryTime(const std::string& factory, double seconds) {
  std::lock_guard<std::mutex> lock(m_mutex);
  auto& e = m_factory_time[factory];
  e.first += seconds;
  ++e.second;
}

std::vector<std::tuple<std::string, double, std::uint64_t>>
TriggerBenchmark_service::classProfile() const {
  std::lock_guard<std::mutex> lock(m_mutex);
  std::vector<std::tuple<std::string, double, std::uint64_t>> out;
  for (int ci = 0; ci < kNumClasses; ++ci) {
    auto it = m_classes.find(ci);
    if (it == m_classes.end() || it->second.proc_cands == 0)
      continue;
    out.emplace_back(std::string(className(ci)), it->second.proc_seconds, it->second.proc_cands);
  }
  std::sort(out.begin(), out.end(),
            [](const auto& a, const auto& b) { return std::get<1>(a) > std::get<1>(b); });
  return out;
}

std::vector<std::tuple<std::string, double, std::uint64_t>>
TriggerBenchmark_service::factoryProfile() const {
  std::lock_guard<std::mutex> lock(m_mutex);
  std::vector<std::tuple<std::string, double, std::uint64_t>> out;
  out.reserve(m_factory_time.size());
  for (const auto& [name, e] : m_factory_time)
    out.emplace_back(name, e.first, e.second);
  std::sort(out.begin(), out.end(),
            [](const auto& a, const auto& b) { return std::get<1>(a) > std::get<1>(b); });
  return out;
}

void TriggerBenchmark_service::tickClock() {
  std::lock_guard<std::mutex> lock(m_mutex);
  const auto now = std::chrono::steady_clock::now();
  if (!m_clock_started) {
    m_clock_started = true;
    m_t_first       = now;
  }
  m_t_last = now;
}

void TriggerBenchmark_service::addBlindFrames(std::uint64_t n) {
  std::lock_guard<std::mutex> lock(m_mutex);
  m_blind_frames += n;
}

void TriggerBenchmark_service::maybeReport() {
  if (m_report_every <= 0)
    return;
  bool due = false;
  {
    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_totals.frames - m_last_report_frames >= static_cast<std::uint64_t>(m_report_every)) {
      m_last_report_frames = m_totals.frames;
      due                  = true;
    }
  }
  if (due)
    report(false);
}

void TriggerBenchmark_service::report(bool final_report) {
  const std::string table = renderTable(final_report);
  if (m_log)
    m_log->info("\n{}", table);
  if (final_report && !m_csv_path.empty())
    writeCsv();
  if (final_report && !m_pdf_path.empty()) {
    ReportContext ctx;
    {
      std::lock_guard<std::mutex> lock(m_mutex);
      ctx.input_files = m_input_files;
    }
    // The full invocation, straight from the kernel: reporting a hand-picked
    // subset of parameters (as this page used to) hides exactly the flag that
    // turns out to matter when a number looks wrong.
    {
      std::ifstream cl("/proc/self/cmdline", std::ios::binary);
      std::string   raw((std::istreambuf_iterator<char>(cl)), std::istreambuf_iterator<char>());
      for (auto& ch : raw)
        if (ch == '\0')
          ch = ' ';
      while (!raw.empty() && raw.back() == ' ')
        raw.pop_back();
      ctx.command_line = raw;
    }
    ctx.mode       = m_standalone ? "standalone" : "inline";
    ctx.nsigma_window = m_nsigma_window;
    {
      std::lock_guard<std::mutex> lock(m_mutex);
      ctx.frames     = m_totals.frames;
      ctx.candidates = m_totals.candidates;
      ctx.real       = m_totals.real;
      ctx.fake       = m_totals.fake;
      if (m_totals.collisions_injected > 0)
        ctx.overall_eff = static_cast<double>(m_totals.collisions_found) /
                          static_cast<double>(m_totals.collisions_injected);
      if (m_totals.candidates > 0)
        ctx.overall_pur =
            static_cast<double>(m_totals.real) / static_cast<double>(m_totals.candidates);
      for (int ci = 0; ci < kNumClasses; ++ci) {
        auto it = m_classes.find(ci);
        if (it == m_classes.end() || it->second.injected == 0)
          continue; // a class with nothing injected has no efficiency to show
        ClassEff ce;
        ce.name     = std::string(className(ci));
        ce.injected = it->second.injected;
        ce.found    = it->second.found;
        ce.eff      = static_cast<double>(ce.found) / static_cast<double>(ce.injected);
        ctx.classes.push_back(ce);
      }
    }
    ctx.table  = tableCells();
    ctx.footer  = tableFooter();
    ctx.profile       = factoryProfile();
    ctx.class_profile = classProfile();
    {
      std::vector<std::string> gen;
      std::stringstream ss(m_evgen_files);
      for (std::string tok; std::getline(ss, tok, ',');)
        if (!tok.empty())
          gen.push_back(tok);
      std::string out;
      if (m_app->GetJParameterManager()->FindParameter("podio:output_file") != nullptr)
        out = m_app->GetParameterValue<std::string>("podio:output_file");
      ctx.sizes = measureDataSizes(ctx.input_files, out, gen);
    }
    // Factory-contributed items. Rows: the benchmark's own truth vocabulary
    // ("fake", then the physics classes in class_index order) where seen;
    // columns: the classifier's declared labels, in its order, where seen as
    // a prediction or as a truth row.
    ctx.curves = m_items->curves();
    {
      std::lock_guard<std::mutex> lock(m_mutex);
      for (const auto& cl : m_items->classifiers()) {
        auto it = m_migration.find(cl.collection);
        if (it == m_migration.end())
          continue;
        static const std::map<std::pair<std::string, std::string>, std::uint64_t> none;
        const auto ip  = m_migration_phys.find(cl.collection);
        const auto ip1 = m_migration_phys1.find(cl.collection);
        const auto& phys  = ip == m_migration_phys.end() ? none : ip->second;
        const auto& phys1 = ip1 == m_migration_phys1.end() ? none : ip1->second;
        std::vector<std::string> truth{"fake"};
        for (int ci = 0; ci < kNumClasses; ++ci)
          truth.emplace_back(className(ci));
        Migration mg;
        mg.title = cl.title;
        for (const auto& t : truth)
          for (const auto& [key, n] : it->second)
            if (key.first == t && n > 0) {
              mg.rows.push_back(t);
              break;
            }
        for (const auto& l : cl.labels) {
          bool seen = std::find(mg.rows.begin(), mg.rows.end(), l) != mg.rows.end();
          for (const auto* mp : {&std::as_const(it->second), &phys})
            for (const auto& [key, n] : *mp)
              seen = seen || (key.second == l && n > 0);
          if (seen)
            mg.cols.push_back(l);
        }
        // display order: the classifier's (families together); labels it does not list keep theirs
        const auto rank = [&cl](const std::string& l) {
          const auto i = std::find(cl.order.begin(), cl.order.end(), l) - cl.order.begin();
          return i < static_cast<long>(cl.order.size()) ? i : static_cast<long>(cl.order.size());
        };
        const auto by_rank = [&rank](const std::string& x, const std::string& y) { return rank(x) < rank(y); };
        std::stable_sort(mg.rows.begin(), mg.rows.end(), by_rank);
        std::stable_sort(mg.cols.begin(), mg.cols.end(), by_rank);
        const auto fill = [&mg](const std::map<std::pair<std::string, std::string>, std::uint64_t>& src,
                                std::vector<std::vector<std::uint64_t>>& dst) {
          dst.assign(mg.rows.size(), std::vector<std::uint64_t>(mg.cols.size(), 0));
          for (const auto& [key, n] : src) {
            const auto r = std::find(mg.rows.begin(), mg.rows.end(), key.first) - mg.rows.begin();
            const auto k = std::find(mg.cols.begin(), mg.cols.end(), key.second) - mg.cols.begin();
            if (r < static_cast<long>(mg.rows.size()) && k < static_cast<long>(mg.cols.size()))
              dst[r][k] += n;
          }
        };
        fill(it->second, mg.n);
        fill(phys, mg.nphys);
        fill(phys1, mg.nphys1);
        const auto lookup = [&cl](const std::vector<std::string>& v, const std::string& l) {
          const auto i = std::find(cl.labels.begin(), cl.labels.end(), l) - cl.labels.begin();
          return i < static_cast<long>(v.size()) ? v[i] : l;
        };
        for (const auto& r : mg.rows)
          mg.row_group.push_back(lookup(cl.groups, r));
        for (const auto& k : mg.cols)
          mg.col_group.push_back(lookup(cl.groups, k));
        if (!cl.coarse.empty()) {
          for (const auto& r : mg.rows)
            mg.row_coarse.push_back(lookup(cl.coarse, r));
          for (const auto& k : mg.cols)
            mg.col_coarse.push_back(lookup(cl.coarse, k));
        }
        mg.untrained = cl.untrained;
        ctx.migrations.push_back(std::move(mg));
      }
    }
    if (writePdfReport(m_pdf_path, table, m_res.hists(), ctx) && m_log)
      m_log->info("benchmark: wrote {}", m_pdf_path);
  }
  // Name the collisions the trigger never recovered. "199/200" says one was
  // missed; only this says which frame and when, which is what can actually be
  // chased back into the input.
  if (m_log) {
    const auto missed = missedCollisions();
    if (!missed.empty()) {
      m_log->info("benchmark: {} injected collision(s) never recovered", missed.size());
      std::size_t shown = 0;
      for (const auto& m : missed) {
        if (shown++ >= 20) {
          m_log->info("benchmark:   ... and {} more", missed.size() - 20);
          break;
        }
        m_log->info("benchmark:   frame {} class {} t = {:.3f} ns", m.frame, className(m.cls),
                    m.time);
      }
    }
  }
}

std::string TriggerBenchmark_service::renderTable(bool final_report) const {
  std::lock_guard<std::mutex> lock(m_mutex);
  std::ostringstream o;

  const char* mode = m_standalone ? "standalone (reduced denominators -- "
                                    "zero-candidate frames invisible)"
                                  : "inline";
  o << (final_report ? "== Benchmark Factory, PhysicsEvent Builder (final) "
                     : "== Benchmark Factory, PhysicsEvent Builder (progress) ")
    << std::string(30, '=') << "\n"
    << "   frames " << m_totals.frames << " | candidates " << m_totals.candidates << " | real "
    << m_totals.real << " | fake " << m_totals.fake << " | children " << m_totals.children
    << " | mode: " << mode << "\n\n";

  o << "   " << std::left << std::setw(14) << "class" << std::right << std::setw(6) << "inj"
    << std::setw(7) << "found" << std::setw(13) << "time" << std::setw(13) << "track"
    << std::setw(13) << "calo" << std::setw(13) << "trigger" << std::setw(13) << "gnn"
    << std::setw(26) << "acts-trk" << std::setw(26) << "calo-island" << "\n";
  // acts-trk and calo-island: all candidates, (GNN-accepted candidates).
  const char* kPair = "%eff / %pur";
  // With the veto on, rejected candidates are never reconstructed: the cells
  // then hold the accepted candidates only, without brackets.
  const bool gated  = m_totals.saw_cgnn && !m_gate.veto;
  const char* kDual = gated ? "%eff(gnn) / %pur(gnn)" : "%eff / %pur";
  o << "   " << std::left << std::setw(14) << "" << std::right << std::setw(6) << "" << std::setw(7)
    << "" << std::setw(13) << kPair << std::setw(13) << kPair << std::setw(13) << kPair
    << std::setw(13) << kPair << std::setw(13) << kPair << std::setw(26) << kDual
    << std::setw(26) << kDual << "\n";
  o << "   " << std::string(144, '-') << "\n";

  for (int ci = 0; ci < kNumClasses; ++ci) {
    auto it = m_classes.find(ci);
    if (it == m_classes.end() || (it->second.injected == 0 && it->second.candidates == 0))
      continue; // class absent from this stream; a 0/0 row is noise
    const ClassRow& r = it->second;
    // Same cells tableCells() hands the PDF: the two renderers read the same
    // counters through the same expressions, so the text table and the report
    // cannot drift apart. Every efficiency half divides by `injected`; the
    // purity halves are the duplicate shortfall. `gnn` is the per-candidate
    // gate: collisions recovered by an accepted candidate / accepted candidates
    // it labels as this class that are right.
    o << "   " << std::left << std::setw(14) << className(ci) << std::right << num(r.injected, 6)
      << num(r.found, 7) << pair_cell(r.found, r.injected, r.found, r.real_cands)
      << pair_cell(r.trk_ok, r.real_cands, r.found_trk, r.trk_ok)
      << pair_cell(r.cal_ok, r.real_cands, r.found_cal, r.cal_ok)
      << pair_cell(r.found_trig, r.injected, r.found_trig, r.trig_ok)
      << (m_totals.saw_cgnn ? pair_cell(r.found_cgnn, r.injected, r.cgnn_pred_ok, r.cgnn_pred)
                            : dash_pair())
      << (m_totals.saw_stage3
              ? dual_cell(gated, r.trk_matched, r.trk_expected, r.trk_reco_good,
                          r.trk_reco_any, r.trk_matched_gnn, r.trk_reco_good_gnn, r.trk_reco_any_gnn)
              : dash_pair(26))
      << (m_totals.saw_stage3
              ? dual_cell(gated, r.cal_matched, r.cal_expected, r.cal_reco_good,
                          r.cal_reco_any, r.cal_matched_gnn, r.cal_reco_good_gnn, r.cal_reco_any_gnn)
              : dash_pair(26))
      << "\n";
  }

  o << "   " << std::string(144, '-') << "\n";
  o << "   " << std::left << std::setw(14) << "TOTAL" << std::right
    << num(m_totals.collisions_injected, 6) << num(m_totals.collisions_found, 7)
    // time: collisions recovered / injected, and real / all candidates
    << pair_cell(m_totals.collisions_found, m_totals.collisions_injected, m_totals.real,
                 m_totals.candidates)
    // track/calo: each primitive's OWN acceptance over the candidates it
    // judged -- independent of the time column and of each other. trigger is
    // the one COMPOSED column: TIME && (TRACK || CALO), counted in distinct
    // injected collisions, so trigger <= time always holds and the row reads
    // as the trigger chain end to end.
    << pair_cell(m_totals.trk_ok, m_totals.real, m_totals.trk_ok,
                 m_totals.trk_ok + m_totals.trk_fake)
    << pair_cell(m_totals.cal_ok, m_totals.real, m_totals.cal_ok,
                 m_totals.cal_ok + m_totals.cal_fake)
    << pair_cell(m_totals.found_trig, m_totals.collisions_injected, m_totals.trig_ok,
                 m_totals.trig_ok + m_totals.trig_fake)
    // gnn: collisions recovered by a GNN-accepted candidate / real share of
    // the accepted candidates. The frame-level prefilter is the fallback when
    // no per-candidate model ran.
    << (m_totals.saw_cgnn
            ? pair_cell(m_totals.collisions_found_cgnn, m_totals.collisions_injected,
                        m_totals.cgnn_real_acc, m_totals.cgnn_real_acc + m_totals.cgnn_fake_acc)
        : m_totals.saw_gnn ? pair_cell(m_totals.gnn_passed, m_totals.gnn_frames, m_totals.gnn_passed,
                                       m_totals.gnn_passed + m_totals.gnn_fake_accepted)
                           : dash_pair())
    // acts-trk / calo-island: all candidates, and in brackets the candidates
    // the GNN accepts.
    << (m_totals.saw_stage3
            ? dual_cell(gated, m_totals.trk_matched, m_totals.trk_expected,
                        m_totals.trk_reco_matched, m_totals.trk_reco, m_totals.trk_matched_gnn,
                        m_totals.trk_reco_matched_gnn, m_totals.trk_reco_gnn)
            : dash_pair(26))
    << (m_totals.saw_stage3
            ? dual_cell(gated, m_totals.cal_matched, m_totals.cal_expected,
                        m_totals.cal_reco_matched, m_totals.cal_reco, m_totals.cal_matched_gnn,
                        m_totals.cal_reco_matched_gnn, m_totals.cal_reco_gnn)
            : dash_pair(26))
    << "\n";

  // How often each stage ACCEPTS a fake. Not an efficiency: the denominator is
  // the fake population, so lower is better and there is no purity half.
  o << "   " << std::left << std::setw(14) << "FAKE-ACCEPT" << std::right << dash(6) << dash(7)
    << dash_pair() << pair_cell(m_totals.trk_fake, m_totals.fake, 0, 0)
    << pair_cell(m_totals.cal_fake, m_totals.fake, 0, 0)
    << pair_cell(m_totals.trig_fake, m_totals.fake, 0, 0)
    << (m_totals.saw_cgnn ? pair_cell(m_totals.cgnn_fake_acc, m_totals.cgnn_fake, 0, 0)
        : m_totals.saw_gnn ? pair_cell(m_totals.gnn_fake_accepted, m_totals.gnn_fake_frames, 0, 0)
                           : dash_pair())
    << dash_pair(26) << dash_pair(26) << "\n\n";

  // Per-class purity is absent by construction, not by omission: a fake
  // candidate has trigger_classes_mask == 0 and an empty trigger_classes
  // tail, and a ghost track/cluster matches no MC particle, so neither has a
  // class to be charged against.

  if (m_totals.frames > 0) {
    const double per_frame =
        static_cast<double>(m_totals.fake) / static_cast<double>(m_totals.frames);
    const double hz = (m_frame_ns > 0.0) ? per_frame / (m_frame_ns * 1e-9) : 0.0;
    o << "   FAR     " << m_totals.fake << " fakes / " << m_totals.frames << " frames = "
      << std::fixed << std::setprecision(3) << per_frame << "/frame = " << std::setprecision(1)
      << hz * 1e-3 << " kHz  (frame = " << m_frame_ns << " ns)\n";
  }

  const std::uint64_t missed = (m_totals.collisions_injected > m_totals.collisions_found)
                                   ? m_totals.collisions_injected - m_totals.collisions_found
                                   : 0;
  o << "   recovery " << m_totals.collisions_found << " / " << m_totals.collisions_injected
    << " collisions found (" << missed << " missed)\n";

  if (m_totals.used_stored_nexp)
    o << "   in-acceptance charged   " << m_totals.trk_expected << " recomputed   |   "
      << m_totals.stored_nexp << " stored (N_EXPECTED)\n";
  if (m_blind_frames > 0)
    o << "   BLIND   " << m_blind_frames
      << " frame(s) had no candidate; their collisions are not in the denominator (%eff is "
         "an over-estimate)\n";
  if (!m_totals.saw_stage3)
    o << "   note    STAGE 3 columns '--': no ACTS/calo associations seen\n";

  return o.str();
}

std::pair<std::vector<std::string>, std::vector<std::vector<std::string>>>
TriggerBenchmark_service::tableCells() const {
  std::lock_guard<std::mutex> lock(m_mutex);
  auto cell = [](std::uint64_t n, std::uint64_t d, std::uint64_t pn, std::uint64_t pd) {
    auto half = [](std::uint64_t a, std::uint64_t b) {
      if (b == 0)
        return std::string("--");
      std::ostringstream o;
      o << std::fixed << std::setprecision(1) << (100.0 * double(a) / double(b));
      return o.str();
    };
    return half(n, d) + "/" + half(pn, pd);
  };

  // With min_cal_energy = 0 the calo term accepts everything, so the calo and
  // trigger columns are algebraically identical to time -- one measurement
  // printed three times. Say "off" instead of repeating it.
  const bool cal_off = (m_totals.cal_threshold == 0.0);
  // Counts first (inj/found/fake), then the per-stage eff/pur pairs. fake is
  // worth its own column: with the calo term disabled it is the only thing
  // separating a trigger that finds everything from one that also fires on
  // everything.
  std::vector<std::string> header = {"class", "cand.",   "found", "fake",     "time",
                                     "track", "calo",    "trigger", "gnn", "acts-trk",
                                     "calo-island"};
  const bool gated = m_totals.saw_cgnn && !m_gate.veto;
  std::vector<std::vector<std::string>> rows;

  for (int ci = 0; ci < kNumClasses; ++ci) {
    auto it = m_classes.find(ci);
    if (it == m_classes.end() || (it->second.injected == 0 && it->second.candidates == 0))
      continue;
    const ClassRow& r = it->second;
    rows.push_back({std::string(className(ci)), std::to_string(r.candidates),
                    // found over injected: the denominator has to travel with
                    // the numerator now that the injected column is gone.
                    std::to_string(r.found) + "/" + std::to_string(r.injected),
                    // Not the fake's own class -- it has none -- but the class
                    // it fired next to. See ClassRow::fake.
                    std::to_string(r.fake),
                    cell(r.found, r.injected, r.found, r.real_cands),
                    cell(r.trk_ok, r.real_cands, r.found_trk, r.trk_ok),
                    cell(r.cal_ok, r.real_cands, r.found_cal, r.cal_ok),
                    cell(r.found_trig, r.injected, r.found_trig, r.trig_ok),
                    m_totals.saw_cgnn ? cell(r.found_cgnn, r.injected, r.cgnn_pred_ok, r.cgnn_pred)
                                      : "--/--",
                    m_totals.saw_stage3
                        ? dual_text(gated, r.trk_matched, r.trk_expected, r.trk_reco_good,
                                    r.trk_reco_any, r.trk_matched_gnn, r.trk_reco_good_gnn,
                                    r.trk_reco_any_gnn)
                        : "--/--",
                    m_totals.saw_stage3
                        ? dual_text(gated, r.cal_matched, r.cal_expected, r.cal_reco_good,
                                    r.cal_reco_any, r.cal_matched_gnn, r.cal_reco_good_gnn,
                                    r.cal_reco_any_gnn)
                        : "--/--"});
  }
  rows.push_back({});
  rows.push_back(
      {"TOTAL", std::to_string(m_totals.candidates),
       std::to_string(m_totals.collisions_found) + "/" +
           std::to_string(m_totals.collisions_injected),
       std::to_string(m_totals.fake),
       cell(m_totals.collisions_found, m_totals.collisions_injected, m_totals.real,
            m_totals.candidates),
       cell(m_totals.trk_ok, m_totals.real, m_totals.trk_ok, m_totals.trk_ok + m_totals.trk_fake),
       cell(m_totals.cal_ok, m_totals.real, m_totals.cal_ok, m_totals.cal_ok + m_totals.cal_fake),
       cell(m_totals.found_trig, m_totals.collisions_injected, m_totals.trig_ok,
            m_totals.trig_ok + m_totals.trig_fake),
       m_totals.saw_cgnn
           ? cell(m_totals.collisions_found_cgnn, m_totals.collisions_injected,
                  m_totals.cgnn_real_acc, m_totals.cgnn_real_acc + m_totals.cgnn_fake_acc)
       : m_totals.saw_gnn ? cell(m_totals.gnn_passed, m_totals.gnn_frames, m_totals.gnn_passed,
                                 m_totals.gnn_passed + m_totals.gnn_fake_accepted)
                          : "--/--",
       m_totals.saw_stage3
           ? dual_text(gated, m_totals.trk_matched, m_totals.trk_expected,
                       m_totals.trk_reco_matched, m_totals.trk_reco, m_totals.trk_matched_gnn,
                       m_totals.trk_reco_matched_gnn, m_totals.trk_reco_gnn)
           : "--/--",
       m_totals.saw_stage3
           ? dual_text(gated, m_totals.cal_matched, m_totals.cal_expected,
                       m_totals.cal_reco_matched, m_totals.cal_reco, m_totals.cal_matched_gnn,
                       m_totals.cal_reco_matched_gnn, m_totals.cal_reco_gnn)
           : "--/--"});
  rows.push_back({"FAKE-ACCEPT", "--", "--", std::to_string(m_totals.fake), "--/--",
                  cell(m_totals.trk_fake, m_totals.fake, 0, 0),
                  cal_off ? "off" : cell(m_totals.cal_fake, m_totals.fake, 0, 0),
                  cal_off ? "off" : cell(m_totals.trig_fake, m_totals.fake, 0, 0),
                  m_totals.saw_cgnn ? cell(m_totals.cgnn_fake_acc, m_totals.cgnn_fake, 0, 0)
                  : m_totals.saw_gnn ? cell(m_totals.gnn_fake_accepted, m_totals.gnn_fake_frames, 0, 0)
                                     : "--/--",
                  "--/--", "--/--"});
  return {header, rows};
}

std::vector<std::array<std::string, 3>> TriggerBenchmark_service::tableFooter() const {
  std::lock_guard<std::mutex>             lock(m_mutex);
  std::vector<std::array<std::string, 3>> f;
  const auto num = [](double v, int p) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(p) << v;
    return o.str();
  };

  if (m_totals.frames > 0) {
    const double per_frame = double(m_totals.fake) / double(m_totals.frames);
    const double hz        = (m_frame_ns > 0.0) ? per_frame / (m_frame_ns * 1e-9) : 0.0;
    f.push_back({"fake rate", num(per_frame, 3) + " /frame",
                 std::to_string(m_totals.fake) + " fakes / " + std::to_string(m_totals.frames) +
                     " frames = " + num(hz * 1e-3, 1) + " kHz"});
  }
  f.push_back({"recovery",
               std::to_string(m_totals.collisions_found) + " / " +
                   std::to_string(m_totals.collisions_injected),
               "injected collisions recovered"});
  if (m_totals.saw_cgnn) {
    const auto pct = [&](std::uint64_t k, std::uint64_t n) {
      return n ? num(100.0 * double(k) / double(n), 1) + " %" : std::string("--");
    };
    f.push_back({"gnn gate", "trigger && P(fake) < " + num(m_gate.threshold, 2) + (m_gate.veto ? ", veto on" : ""),
                 "keeps " + pct(m_totals.cgnn_real_acc, m_totals.cgnn_real) + " of real, " +
                     pct(m_totals.cgnn_fake_acc, m_totals.cgnn_fake) + " of fake"});
    // The gate's own decision, real vs fake, over every scored candidate:
    // real ones accepted plus fakes rejected.
    const std::uint64_t gate_n  = m_totals.cgnn_real + m_totals.cgnn_fake;
    const std::uint64_t gate_ok = m_totals.cgnn_real_acc + (m_totals.cgnn_fake - m_totals.cgnn_fake_acc);
    f.push_back({"gnn real/fake", pct(gate_ok, gate_n),
                 std::to_string(gate_ok) + " / " + std::to_string(gate_n) +
                     " candidates correctly accepted or rejected"});
    f.push_back({"gnn class ID", pct(m_totals.cgnn_cls_ok, m_totals.cgnn_cls_n),
                 std::to_string(m_totals.cgnn_cls_ok) + " / " +
                     std::to_string(m_totals.cgnn_cls_n) + " accepted real, primary class"});
    if (m_seg.cands > 0) {
      // Recall per truth class; plain accuracy would be meaningless here --
      // "reject" alone is >90% of the hits.
      const auto& M = m_seg.cm;
      auto row = [&](int i) { std::uint64_t n = 0; for (int j = 0; j < kSegK; ++j) n += M[i][j]; return n; };
      auto col = [&](int j) { std::uint64_t n = 0; for (int i = 0; i < kSegK; ++i) n += M[i][j]; return n; };
      f.push_back({"seg reject", pct(M[0][0], row(0)),
                   "background/neighbour hits rejected; purity " + pct(M[0][0], col(0))});
      std::string det;
      std::uint64_t ok = 0, n = 0;
      for (int k = 1; k < kSegK; ++k) {
        if (row(k) == 0) continue;
        det += (det.empty() ? "" : ", ") + std::string("slot") + std::to_string(k) + " " +
               pct(M[k][k], row(k));
        ok += M[k][k]; n += row(k);
      }
      f.push_back({"seg slot", pct(ok, n), det});
      f.push_back({"seg pile-up", pct(m_seg.sep_ok, m_seg.sep_n),
                   std::to_string(m_seg.sep_ok) + " / " + std::to_string(m_seg.sep_n) +
                       " pile-up candidates with every collision on its own slot"});
      f.push_back({"seg clean", pct(m_seg.sep_clean, m_seg.sep_n),
                   std::to_string(m_seg.sep_clean) + " / " + std::to_string(m_seg.sep_n) +
                       " pile-up candidates, each collision owns a label (>= 50 % both ways)"});
    }
  }
  if (m_totals.multi_coll_cands > 0 && m_totals.real > 0)
    f.push_back({"pileup",
                 num(100.0 * double(m_totals.multi_coll_cands) / double(m_totals.real), 1) + " %",
                 std::to_string(m_totals.multi_coll_cands) + " / " +
                     std::to_string(m_totals.real) + " candidates merge >1 collision"});
  if (m_totals.collision_gaps > 0)
    f.push_back({"spacing",
                 num(100.0 * double(m_totals.collisions_close) / double(m_totals.collision_gaps),
                     1) + " %",
                 "neighbour inside dt = " + num(m_totals.dt_ns, 1) + " ns"});
  if (m_clock_started && m_totals.frames > 0) {
    const double secs = std::chrono::duration<double>(m_t_last - m_t_first).count();
    std::string  det  = num(secs, 2) + " s wall";
    if (m_totals.candidates > 0)
      det += ", " + num(1000.0 * secs / double(m_totals.candidates), 2) + " ms/candidate";
    f.push_back({"processing", num(1000.0 * secs / double(m_totals.frames), 1) + " ms/frame", det});
  }
  if (m_totals.cal_threshold >= 0.0) {
    std::string det = "min_tracklets, min_cal_energy";
    if (m_totals.cal_threshold == 0.0)
      det = "calo term DISABLED: duplicates the time column";
    f.push_back({"thresholds",
                 std::to_string(static_cast<long>(m_totals.trk_threshold)) + " trk, " +
                     num(m_totals.cal_threshold, 3) + " GeV",
                 det});
  }
  if (m_totals.used_stored_nexp)
    f.push_back({"in-acceptance", std::to_string(m_totals.trk_expected) + " recomputed",
                 "vs " + std::to_string(m_totals.stored_nexp) +
                     " stored, which carries duplicates"});
  if (m_blind_frames > 0)
    f.push_back({"BLIND", std::to_string(m_blind_frames) + " frames",
                 "no candidate; collisions outside the denominator"});
  f.push_back({"purity", "per trigger only", "a fake or a ghost carries no class"});
  return f;
}

void TriggerBenchmark_service::writeCsv() const {
  std::lock_guard<std::mutex> lock(m_mutex);
  std::ofstream f(m_csv_path);
  if (!f) {
    if (m_log)
      m_log->error("benchmark: cannot write CSV to '{}'", m_csv_path);
    return;
  }
  f << "class,injected,found,candidates,real_cands,trk_matched,trk_expected,"
       "cal_matched,cal_expected,labeled_hits,trk_reco_matched,trk_reco,"
       "cal_reco_matched,cal_reco\n";
  for (int ci = 0; ci < kNumClasses; ++ci) {
    auto it = m_classes.find(ci);
    if (it == m_classes.end())
      continue;
    const ClassRow& r = it->second;
    f << className(ci) << ',' << r.injected << ',' << r.found << ',' << r.candidates << ','
      << r.real_cands << ',' << r.trk_matched << ',' << r.trk_expected << ',' << r.cal_matched
      << ',' << r.cal_expected << ',' << r.labeled_hits << ",,,,\n";
  }
  f << "__TOTAL__," << m_totals.collisions_injected << ',' << m_totals.collisions_found << ','
    << m_totals.candidates << ',' << m_totals.real << ',' << m_totals.trk_matched << ','
    << m_totals.trk_expected << ',' << m_totals.cal_matched << ',' << m_totals.cal_expected
    << ",0," << m_totals.trk_reco_matched << ',' << m_totals.trk_reco << ','
    << m_totals.cal_reco_matched << ',' << m_totals.cal_reco << '\n';
  if (m_log)
    m_log->info("benchmark: wrote {}", m_csv_path);
}

} // namespace eicrecon::eb
