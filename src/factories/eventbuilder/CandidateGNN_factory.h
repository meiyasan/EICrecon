// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026, Marco Meyer-Conde (ARL, Tokyo City University)
//                     Oliver Partridge (Tokyo City University)
//
// CandidateGNN_factory
// --------------------
// Runs the sro-gnn candidate model on ONE unfolded candidate (a PhysicsEvent
// child), on that child's own hits. Complements EventPrefilter_factory, which
// scores a whole Timeslice at once.
//
// Why per child, and why here rather than before unfolding: the model is
// trained on exactly these child collections -- sro-gnn's loader reads the
// RecHits the unfolder writes into each child. A child's hits are only known
// once Unfold() has assembled them: slow Si/B0 hits are re-gated per hit on
// their own time error, and hits from adjacent frames (including forward
// frames the unfolder waits for) are merged in. Nothing upstream of the
// unfolder can reproduce that set, so scoring there would feed the model a
// different input from the one it learned.
//
// Model contract: sro-gnn's `export.py --self-contained`, i.e. ONE input
//   x [n_hits, 6] float32 = [x/4000, y/4000, z/5000, t/50,
//                            clip(e/10, 0, 1), det_id/6]
// with every layer's k-NN graph and the per-detector hit fractions computed
// INSIDE the ONNX graph, exactly as in training. (The edge-input models
// EventPrefilter uses cannot be fed faithfully: sro-gnn's layers >= 1 connect
// neighbours in learned feature space.) Outputs, looked up by name:
//   probs      [1, 27]      class 0 = fake_triggers, 1..26 = physics classes
//   lambda_k   [1, 26]      raw pile-up class-presence logits
//   seg_logits [n_hits, 33] per-hit class logits (SEG_CLASS_NAMES order)
//
// Hit order and features mirror sro-gnn gnn/utils.py::load_hits_from_file:
// the 21 collections below, in this order, det_id from HIT_COLLECTIONS
// (Si/B0 0, MPGD 1, TOF 2, ECal 3, HCal 4), tracker e = edep, calo e = energy.
// Collections sro-gnn lists but the training files never contained are left
// out on purpose: adding them would feed the model hits it never saw.
//
// Hit time follows the model's own convention, read from its ONNX metadata
// (written by sro-gnn scripts/export.py): time_ref = "frame" feeds t / norm_t,
// the absolute time in the frame; "candidate" feeds (t - t0) / norm_t clipped
// to +-t_clip, with t0 the candidate's reconstructed time
// (EventBuilderInfo weights[0]). A model without the metadata is "frame".
//
// Candidates above max_hits are subsampled as in training (a random subset of
// max_hits), with the RNG seeded from the event number so a rerun reproduces
// the same subset. Hits left out get segmentation class -1.
//
// Outputs (all empty when no model is configured):
//   CandidateGNNScores        1 entry, weights = probs
//   CandidateGNNLambdaK       1 entry, weights = raw lambda_k
//   CandidateGNNLabel         1 entry, weights = the verdict (CandidateGNNLabel.h):
//                             physics class, its probability, P(fake),
//                             collision count, accepted
//   CandidateGNNSegmentation  1 entry, weights = per-hit argmax class, in the
//                             flattened hit order above; -1 = not scored.
//                             For a model trained with seg_target "time"
//                             (sro-gnn gnn/seg_time.py: per-hit background
//                             logit, collision time - t0, log sigma), the
//                             weight is the hit's collision instead: 0 =
//                             background, 1..N = the collisions found by
//                             clustering the predicted times, in time order.
//                             With eventbuilder:candidate_gnn:segmentation=time
//                             the weight is instead the hit's collision from
//                             peak finding on the hits' measured times
//                             (timeSegmentation below), whatever the model
//                             (a model must still be configured, since the
//                             factory runs only with one):
//                             1..N in time order, -1 = not scored.
//
// Activation: -Peventbuilder:candidate_gnn:onnx_model=/path/model_selfcontained.onnx
//
// Report items (services/eventbuilder/ReportItems_service.h): the factory
// declares CandidateGNNScores as a classifier over "fake" + the physics class
// names, and publishes the model's training curves from its sro-gnn
// history.json (eventbuilder:candidate_gnn:history; by default the file next
// to the model with .onnx replaced by .history.json, if there is one). Any
// benchmark may draw them; the factory does not know which.

#pragma once

#include <algorithm>
#include <array>
#include <sstream>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <cmath>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include <fstream>
#include <nlohmann/json.hpp>
#include <onnxruntime_cxx_api.h>

#include <edm4eic/CalorimeterHitCollection.h>
#include <edm4eic/TrackerHitCollection.h>
#include <edm4hep/EventHeaderCollection.h>

#include "extensions/jana/JOmniFactory.h"
#include "factories/eventbuilder/CandidateGNNContext.h"
#include "factories/eventbuilder/CandidateGNNLabel.h"
#include "factories/eventbuilder/CandidateGNNSettings.h"
#include "factories/eventbuilder/CandidateGNNVeto.h"
#include "factories/eventbuilder/TruthClassLabels.h"
#include "services/eventbuilder/ReportItems_service.h"
#include "services/onnx/ONNXRuntime_service.h"

struct CandidateGNN_factory : public JOmniFactory<CandidateGNN_factory> {

  std::string m_onnx_model_path;
  std::string m_history_path; ///< sro-gnn history.json, for the report's training curves
  std::string m_settings_path; ///< the model's reconstruction settings (CandidateGNNSettings.h)
  eicrecon::eb::ModelSettings m_settings;
  bool        m_settings_checked = false;
  std::string m_class_groups =
      "NC DIS=ncdisq1,ncdisq10,ncdisq100,ncdisq1000,ddis;CC DIS=ccdisq100,ccdisq1000;"
      "DEMP=dempq3to10,dempq10to20,dempq20to35;"
      "light VM=urho,cohrho,rho,cohphi,dvmp,mesonsf,omega,upi0;"
      "heavy VM / TCS=jpsi,jpsiphoto,tcs,upsilon,ddvcs;DVCS=dvcs;spectroscopy=spectroscopy;"
      "photoprod=photoprod";
  std::string m_class_coarse =
      "DIS=NC DIS,CC DIS,DEMP;exclusive=light VM,heavy VM / TCS,DVCS;"
      "photoprod.=spectroscopy,photoprod";
  int32_t     m_max_hits_val{2048};
  bool        m_after_trigger{true};

  // sro-gnn HIT_COLLECTIONS, restricted to what its training files contain,
  // in that order. The 11th tracker name is padding and must not exist:
  // JOmniFactory splits one flat input-tag list evenly across variadic
  // inputs, and there are 11 calorimeter collections.
  static constexpr size_t kNumTrk = 10;
  std::vector<std::string> m_trk_names = {
      "SiBarrelVertexRecHits",     "SiBarrelTrackerRecHits",   "SiEndcapTrackerRecHits",
      "B0TrackerRecHits",          "MPGDBarrelRecHits",        "OuterMPGDBarrelRecHits",
      "BackwardMPGDEndcapRecHits", "ForwardMPGDEndcapRecHits", "TOFBarrelRecHits",
      "TOFEndcapRecHits",          "CandidateGNNPaddingDoesNotExist"};
  static constexpr int kTrkDetId[kNumTrk] = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2};

  std::vector<std::string> m_calo_names = {
      "EcalBarrelScFiRecHits",    "EcalBarrelImagingRecHits", "EcalEndcapNRecHits",
      "EcalEndcapPRecHits",       "EcalFarForwardZDCRecHits", "B0ECalRecHits",
      "HcalBarrelRecHits",        "HcalEndcapNRecHits",       "HcalEndcapPInsertRecHits",
      "HcalFarForwardZDCRecHits", "LFHCALRecHits"};
  static constexpr int kCaloDetId[11] = {3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4};

  // Declared first: it takes the first input tag, the two variadic inputs
  // split the rest evenly.
  PodioInput<edm4hep::EventHeader, true>                  m_info_in{this, "EventBuilderInfo"};
  // Frame record, for models with the trigger/frame context (CandidateGNNContext.h).
  PodioInput<edm4hep::EventHeader, true>                  m_frame_in{this, "EventBuilderFrameInfo"};
  PodioInput<edm4hep::EventHeader, true>                  m_fctx_in{this, "CandidateFrameContext"};
  VariadicPodioInput<edm4eic::TrackerHit, true, true>     m_trk_in{this, m_trk_names};
  VariadicPodioInput<edm4eic::CalorimeterHit, true, true> m_calo_in{this, m_calo_names};

  PodioOutput<edm4hep::EventHeader> m_scores_out{this, "CandidateGNNScores"};
  PodioOutput<edm4hep::EventHeader> m_lambda_k_out{this, "CandidateGNNLambdaK"};
  PodioOutput<edm4hep::EventHeader> m_seg_out{this, "CandidateGNNSegmentation"};
  PodioOutput<edm4hep::EventHeader> m_label_out{this, "CandidateGNNLabel"};

  std::shared_ptr<Ort::Session> m_session;
  std::vector<std::string>      m_out_name_strs;
  std::vector<const char*>      m_out_names;
  std::string                   m_in_name;
  std::string                   m_ctx_name; // second input "ctx", empty when the model has none
  std::size_t                   m_ctx_n = 0; // context values the model takes (a prefix of ours)
  bool                          m_count_head = false; // lambda_k is a collision count (0..4+)
  eicrecon::eb::CandidateGNNGate m_gate;
  // Hit collections the model was trained without (metadata "exclude_hits",
  // e.g. the MAPS SVT): their hits are not fed, and get segmentation -1.
  std::vector<std::string>      m_excluded;

  static constexpr int   kNumDetTypes = 7; // sro-gnn NUM_DETECTOR_TYPES
  static constexpr float kNormXY = 4000.f, kNormZ = 5000.f, kNormT = 50.f, kNormE = 10.f;

  // Time convention of the loaded model (see the header comment).
  bool  m_time_candidate = false;
  // seg_target "time": per hit, 0 = background (p >= 0.5), else 1..N = its
  // collision, by clustering the predicted collision times in 1-D with each
  // hit's predicted uncertainty -- the same rule as sro-gnn
  // gnn/seg_time.py::cluster_times (pull 3; hits with sigma <= 2 ns found the
  // groups, the others join the most compatible one). Groups are numbered in
  // time order.
  // x: the model's input features (6 per hit, in the order of dat); with the
  // residual form the collision time is the input time (x[3] * norm_t, relative
  // to t0) plus the predicted correction.
  std::vector<int> clusterCollisions(const float* dat, int64_t k, size_t n, const std::vector<float>& x) const {
    constexpr double kPull = 3.0, kPrecise = 2.0, kLogLo = -6.0, kLogHi = 3.0;
    std::vector<double> t(n), s(n);
    std::vector<int>    lab(n, 0);
    std::vector<size_t> sig;
    for (size_t r = 0; r < n; ++r) {
      const float* row = dat + r * k;
      t[r] = double(row[1]) * m_seg_time_scale +
             (m_seg_time_residual ? double(x[6 * r + 3]) * m_norm_t : 0.0);
      s[r] = std::exp(std::clamp(double(row[2]), kLogLo, kLogHi)) * m_seg_time_scale;
      if (1.0 / (1.0 + std::exp(-double(row[0]))) < 0.5)
        sig.push_back(r);
    }
    std::vector<double> mean, wsum;
    std::vector<int>    grp(n, -1);
    std::vector<size_t> prec, rest;
    for (size_t r : sig)
      (s[r] <= kPrecise ? prec : rest).push_back(r);
    std::stable_sort(prec.begin(), prec.end(), [&](size_t a, size_t b) { return t[a] < t[b]; });
    for (size_t r : prec) {
      const double w = 1.0 / (s[r] * s[r]);
      if (!mean.empty() && std::abs(t[r] - mean.back()) <= kPull * std::sqrt(1.0 / wsum.back() + s[r] * s[r])) {
        mean.back() = (mean.back() * wsum.back() + t[r] * w) / (wsum.back() + w);
        wsum.back() += w;
      } else {
        mean.push_back(t[r]);
        wsum.push_back(w);
      }
      grp[r] = int(mean.size()) - 1;
    }
    for (size_t r : rest) {
      int    best = -1;
      double bp   = kPull;
      for (size_t g = 0; g < mean.size(); ++g) {
        const double p = std::abs(t[r] - mean[g]) / std::sqrt(1.0 / wsum[g] + s[r] * s[r]);
        if (p < bp) {
          bp   = p;
          best = int(g);
        }
      }
      if (best < 0) {
        mean.push_back(t[r]);
        wsum.push_back(1.0 / (s[r] * s[r]));
        best = int(mean.size()) - 1;
      }
      grp[r] = best;
    }
    // number the groups 1..N in time order
    std::vector<size_t> order(mean.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return mean[a] < mean[b]; });
    std::vector<int> rank(mean.size());
    for (size_t i = 0; i < order.size(); ++i)
      rank[order[i]] = int(i) + 1;
    for (size_t r : sig)
      lab[r] = rank[grp[r]];
    return lab;
  }

  bool  m_seg_time       = false; ///< seg_target "time": cluster predicted collision times
  float m_seg_time_scale = 10.0f; ///< the head's time unit, ns (metadata seg_time_scale_ns)
  bool  m_seg_time_residual = false; ///< metadata seg_time_param "residual": channel 1 corrects the input time
  float m_norm_t         = kNormT;
  float m_t_clip         = 0.f;
  bool  m_warned_no_t0   = false;
  std::string m_segmentation = "model"; ///< eventbuilder:candidate_gnn:segmentation: model | time

  // segmentation=time: the candidate's hits grouped into collisions by their
  // measured times, without any learned input, so it does not depend on the
  // pile-up rate the model was trained at. t: hit time - t0 (ns; calorimeter
  // hits without the IP flight time r/c); s: the hit's time resolution (ns).
  // Peaks of a Gaussian kernel density of the times (bandwidth 1 ns, weights
  // 1/max(s, 1 ns), peaks above 5 % of the highest); each hit joins the
  // nearest peak within 3 x hypot(s, 1 ns), else forms its own group. Groups
  // are numbered 1..N in time order. Held-out pile-up candidates, fully
  // separated: 62 / 62 / 53 / 39 % at 0.5 / 1 / 2 / 5 times the nominal rate
  // (var/gnn_eval_scripts/pileup_ceiling.py), against 28 % at 1x for prod6's
  // slot head.
  static std::vector<int> timeSegmentation(const std::vector<double>& t, const std::vector<double>& s) {
    constexpr double kH = 1.0, kPull = 3.0, kPeakFrac = 0.05;
    const size_t n = t.size();
    std::vector<int> lab(n, -1);
    if (n == 0)
      return lab;
    std::vector<size_t> ord(n);
    std::iota(ord.begin(), ord.end(), size_t{0});
    std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return t[a] < t[b]; });
    const double lo = t[ord.front()] - 3 * kH, hi = t[ord.back()] + 3 * kH, step = kH / 4;
    const size_t ng = static_cast<size_t>((hi - lo) / step) + 1;
    std::vector<double> dens(ng, 0.0);
    size_t first = 0; // sliding window over the sorted hits, +-4 bandwidths
    for (size_t g = 0; g < ng; ++g) {
      const double x = lo + step * double(g);
      while (first < n && t[ord[first]] < x - 4 * kH)
        ++first;
      for (size_t j = first; j < n && t[ord[j]] <= x + 4 * kH; ++j) {
        const double d = (x - t[ord[j]]) / kH;
        dens[g] += std::exp(-0.5 * d * d) / std::max(s[ord[j]], kH);
      }
    }
    const double dmax = *std::max_element(dens.begin(), dens.end());
    std::vector<double> peaks;
    for (size_t g = 1; g + 1 < ng; ++g)
      if (dens[g] > dens[g - 1] && dens[g] >= dens[g + 1] && dens[g] > kPeakFrac * dmax)
        peaks.push_back(lo + step * double(g));
    std::vector<double> own; // times of hits that join no peak (their own groups)
    std::vector<int>    raw(n);
    for (size_t i = 0; i < n; ++i) {
      int    best = -1;
      double bd   = 0.0;
      for (size_t k = 0; k < peaks.size(); ++k) {
        const double d = std::abs(t[i] - peaks[k]);
        if (best < 0 || d < bd) {
          bd   = d;
          best = int(k);
        }
      }
      if (best >= 0 && bd <= kPull * std::hypot(s[i], kH)) {
        raw[i] = best;
      } else {
        raw[i] = int(peaks.size() + own.size());
        own.push_back(t[i]);
      }
    }
    // number all groups in time order (peaks and single-hit groups)
    std::vector<double> gt(peaks);
    gt.insert(gt.end(), own.begin(), own.end());
    std::vector<size_t> go(gt.size());
    std::iota(go.begin(), go.end(), size_t{0});
    std::sort(go.begin(), go.end(), [&](size_t a, size_t b) { return gt[a] < gt[b]; });
    std::vector<int> rank(gt.size());
    for (size_t r = 0; r < go.size(); ++r)
      rank[go[r]] = int(r) + 1;
    for (size_t i = 0; i < n; ++i)
      lab[i] = rank[raw[i]];
    return lab;
  }

  void Configure() {
    auto* pm = GetApplication()->GetJParameterManager();
    m_gate.configure(GetApplication());
    pm->SetDefaultParameter("eventbuilder:candidate_gnn:segmentation", m_segmentation,
                            "Per-hit segmentation written to CandidateGNNSegmentation: model (the "
                            "model's segmentation head) or time (peak finding on the hits' measured "
                            "times, independent of the model and of the pile-up rate).");
    if (m_segmentation != "model" && m_segmentation != "time")
      throw JException("eventbuilder:candidate_gnn:segmentation must be model or time, not '%s'",
                       m_segmentation.c_str());
    pm->SetDefaultParameter("eventbuilder:candidate_gnn:onnx_model", m_onnx_model_path,
                            "Self-contained sro-gnn ONNX model (export.py --self-contained), "
                            "run on each unfolded candidate's own hits. Empty = off.");
    pm->SetDefaultParameter("eventbuilder:candidate_gnn:max_hits", m_max_hits_val,
                            "Hits per candidate above which a seeded random subset is scored, "
                            "as in training (--max-hits). 0 = never subsample.");
    pm->SetDefaultParameter("eventbuilder:candidate_gnn:after_trigger", m_after_trigger,
                            "1 (default) = score only the candidates that pass the trigger "
                            "(trk_pass || cal_pass): the GNN cleans the trigger's output. "
                            "0 = score every time candidate.");
    pm->SetDefaultParameter("eventbuilder:candidate_gnn:history", m_history_path,
                            "sro-gnn training history (history.json) whose curves are offered to "
                            "reports. Empty (default) = the model path with .onnx replaced by "
                            ".history.json, if that file exists.");
    pm->SetDefaultParameter("eventbuilder:candidate_gnn:class_groups", m_class_groups,
                            "Physics classes reported as one family (same final state, e.g. "
                            "Q2 bins): family=class,class;family=class,... Reports outline "
                            "them in the class matrix and also quote the result per family. "
                            "Empty = none.");
    pm->SetDefaultParameter("eventbuilder:candidate_gnn:class_coarse", m_class_coarse,
                            "Families of class_groups reported together at a coarser level: "
                            "group=family,family;... Empty = none.");
    pm->SetDefaultParameter("eventbuilder:candidate_gnn:settings", m_settings_path,
                            "Reconstruction settings the model was trained with, as JSON "
                            "{parameter: value}; applied at plugin load, checked before scoring. "
                            "Empty (default) = the model path with .onnx replaced by "
                            ".settings.json, if that file exists.");
    if (m_onnx_model_path.empty())
      return;
    m_settings = eicrecon::eb::readModelSettings(
        eicrecon::eb::modelSettingsPath(m_onnx_model_path, m_settings_path));
    if (m_settings.empty())
      fprintf(stderr, "[CandidateGNN] WARNING: no reconstruction settings next to %s; the "
                      "model's inputs are only right if this job uses its training settings\n",
              m_onnx_model_path.c_str());
    publishReportItems();

    loadModel(GetApplication(), m_onnx_model_path);
  }

  /// Report items (ReportItems_service.h): the score collection as a
  /// classifier, and the training curves. Plain data; no report is assumed.
  /// The ONNX session and the model's conventions (its metadata). Also used by
  /// the EventUnfolder (eventbuilder:split=gnn) on its own instance.
  void loadModel(JApplication* app, const std::string& path) {
    m_onnx_model_path = path;
    m_session = app->GetService<ONNXRuntime_service>()->session(m_onnx_model_path);
    Ort::AllocatorWithDefaultOptions alloc;
    if (m_session->GetInputCount() != 1 && m_session->GetInputCount() != 2)
      throw JException("CandidateGNN: %s declares %zu inputs; expected x, or x and ctx. Export it "
                       "with sro-gnn scripts/export.py --self-contained.",
                       m_onnx_model_path.c_str(), m_session->GetInputCount());
    m_in_name = m_session->GetInputNameAllocated(0, alloc).get();
    if (m_session->GetInputCount() == 2)
      m_ctx_name = m_session->GetInputNameAllocated(1, alloc).get();
    for (size_t i = 0; i < m_session->GetOutputCount(); ++i)
      m_out_name_strs.push_back(m_session->GetOutputNameAllocated(i, alloc).get());
    for (const auto& s : m_out_name_strs)
      m_out_names.push_back(s.c_str());
    Ort::ModelMetadata md  = m_session->GetModelMetadata();
    auto               meta = [&](const char* key) -> std::string {
      auto v = md.LookupCustomMetadataMapAllocated(key, alloc);
      return v ? std::string(v.get()) : std::string();
    };
    if (!m_ctx_name.empty()) {
      // The model's context list must be ours, or a leading part of it
      // (models trained before later fields were added; CandidateGNNContext.h).
      std::string ours;
      const std::string theirs = meta("event_ctx");
      for (const auto& n : eicrecon::eb::eventCtxNames()) {
        ours += (ours.empty() ? "" : ",") + n;
        if (ours == theirs) {
          m_ctx_n = static_cast<std::size_t>(&n - &eicrecon::eb::eventCtxNames()[0]) + 1;
          break;
        }
      }
      if (m_ctx_n == 0)
        throw JException("CandidateGNN: %s takes a context vector this eicrecon does not build "
                         "(metadata event_ctx = '%s'); update CandidateGNNContext.h with "
                         "sro-gnn gnn/event_ctx.py.",
                         m_onnx_model_path.c_str(), meta("event_ctx").c_str());
      fprintf(stderr, "[CandidateGNN] trigger/frame context: %zu values\n", m_ctx_n);
    }
    {
      std::stringstream ss(meta("exclude_hits"));
      for (std::string n; std::getline(ss, n, ',');)
        if (!n.empty())
          m_excluded.push_back(n);
      if (!m_excluded.empty())
        fprintf(stderr, "[CandidateGNN] input excludes %zu hit collections (%s)\n", m_excluded.size(),
                meta("exclude_hits").c_str());
    }
    m_count_head = meta("mult_target") == "count";
    if (meta("seg_target") == "time") {
      m_seg_time = true;
      if (!meta("seg_time_scale_ns").empty())
        m_seg_time_scale = std::stof(meta("seg_time_scale_ns"));
      m_seg_time_residual = meta("seg_time_param") == "residual";
      if (m_seg_time_residual && !(meta("time_ref") == "candidate"))
        throw JException("CandidateGNN: %s predicts a correction to the candidate-relative hit "
                         "time but its time_ref is '%s'", m_onnx_model_path.c_str(),
                         meta("time_ref").c_str());
      fprintf(stderr, "[CandidateGNN] segmentation: per-hit collision time (unit %.1f ns) + clustering\n",
              m_seg_time_scale);
    }
    if (meta("time_ref") == "candidate") {
      m_time_candidate = true;
      m_norm_t         = std::stof(meta("norm_t"));
      m_t_clip         = std::stof(meta("t_clip"));
    }
    fprintf(stderr, "[CandidateGNN] time: %s, norm %.1f ns, clip %.1f\n",
            m_time_candidate ? "relative to the candidate t0" : "absolute in the frame", m_norm_t,
            m_t_clip);
    fprintf(stderr, "[CandidateGNN] model: %s  outputs:", m_onnx_model_path.c_str());
    for (const auto& s : m_out_name_strs)
      fprintf(stderr, " %s", s.c_str());
    fprintf(stderr, "\n");
  }

  void publishReportItems() {
    auto items = GetApplication()->GetService<eicrecon::ReportItems_service>();
    std::vector<std::string> labels{"fake"};
    for (const auto& n : eicrecon::eb::kClassNames)
      labels.emplace_back(n);
    // class_groups "family=a,b;family2=c,d": each listed class takes its family's name
    std::vector<std::string> groups = labels;
    std::vector<std::string> order{"fake"}; // display order: families together, as listed
    std::stringstream        fams(m_class_groups);
    for (std::string fam; std::getline(fams, fam, ';');) {
      const auto eq = fam.find('=');
      if (eq == std::string::npos)
        continue;
      std::stringstream members(fam.substr(eq + 1));
      for (std::string mem; std::getline(members, mem, ',');) {
        const auto it = std::find(labels.begin(), labels.end(), mem);
        if (it == labels.end())
          throw JException("eventbuilder:candidate_gnn:class_groups: unknown class '%s'", mem.c_str());
        groups[it - labels.begin()] = fam.substr(0, eq);
        order.push_back(mem);
      }
    }
    for (const auto& l : labels)
      if (std::find(order.begin(), order.end(), l) == order.end())
        order.push_back(l);
    // class_coarse "group=family,family;...": each label takes its family's coarse group
    std::vector<std::string> coarse;
    if (!m_class_coarse.empty()) {
      coarse = groups;
      std::stringstream cgs(m_class_coarse);
      for (std::string cg; std::getline(cgs, cg, ';');) {
        const auto eq = cg.find('=');
        if (eq == std::string::npos)
          continue;
        std::stringstream members(cg.substr(eq + 1));
        for (std::string fam; std::getline(members, fam, ',');) {
          if (std::find(groups.begin(), groups.end(), fam) == groups.end())
            throw JException("eventbuilder:candidate_gnn:class_coarse: unknown family '%s'", fam.c_str());
          for (std::size_t i = 0; i < groups.size(); ++i)
            if (groups[i] == fam)
              coarse[i] = cg.substr(0, eq);
        }
      }
    }
    std::string path = m_history_path;
    const bool  explicit_path = !path.empty();
    if (!explicit_path) {
      path = m_onnx_model_path;
      const auto dot = path.rfind(".onnx");
      path = (dot == std::string::npos ? path : path.substr(0, dot)) + ".history.json";
    }
    std::ifstream in(path);
    if (!in) {
      if (explicit_path)
        fprintf(stderr, "[CandidateGNN] training history %s not readable; no curves\n", path.c_str());
    }
    nlohmann::json h;
    try {
      if (in)
        h = nlohmann::json::parse(in);
    } catch (const std::exception& e) {
      fprintf(stderr, "[CandidateGNN] training history %s: %s; no curves\n", path.c_str(), e.what());
    }
    // classes the model never learned: F1 = 0 in every training epoch (no examples)
    std::vector<std::string> untrained;
    if (h.is_array() && !h.empty())
      for (const auto& l : labels) {
        const std::string key = l == "fake" ? "fake_triggers" : l;
        bool              never = true, seen = false;
        for (const auto& r : h)
          if (r.contains("train") && r["train"].contains("f1_per_class") &&
              r["train"]["f1_per_class"].contains(key)) {
            seen  = true;
            never = never && r["train"]["f1_per_class"][key].get<double>() == 0.0;
          }
        if (seen && never)
          untrained.push_back(l);
      }
    items->declareClassifier({"Candidate GNN: physics class, truth vs prediction",
                              "CandidateGNNScores", 0, labels, groups, untrained, coarse, order});

    const std::string page = "Candidate GNN: training curves";
    if (items->hasPage(page))
      return;
    if (!h.is_array())
      return;
    // sro-gnn history.json: one record per epoch, {"epoch", "train": {...}, "val": {...}}.
    const std::vector<std::array<const char*, 3>> plots = {
        {"loss", "total loss", "loss"},
        {"acc", "class accuracy (27 classes, fake included)", "accuracy"},
        {"macro_f1", "class macro F1", "macro F1"},
        {"seg_acc", "per-hit segmentation accuracy", "accuracy"},
        {"seg_macro_f1", "segmentation macro F1", "macro F1"},
        {"mult_mae", "multiplicity mean absolute error", "collisions"}};
    int n = 0;
    for (const auto& [key, title, ylab] : plots)
      for (const char* split : {"train", "val"}) {
        eicrecon::ReportItems_service::Curve c{page, title, "epoch", ylab, split, {}, {}, false};
        for (const auto& r : h)
          if (r.contains("epoch") && r.contains(split) && r[split].contains(key) &&
              r[split][key].is_number()) {
            c.x.push_back(r["epoch"].get<double>());
            c.y.push_back(r[split][key].get<double>());
          }
        if (!c.x.empty()) {
          items->addCurve(std::move(c));
          ++n;
        }
      }
    fprintf(stderr, "[CandidateGNN] training history %s: %zu epochs, %d curves offered to reports\n",
            path.c_str(), h.size(), n);
  }

  struct ScoreResult {
    std::vector<double> probs;    ///< empty = not scored
    std::vector<double> lambda_k; ///< raw count/presence head
    std::vector<double> seg;      ///< per hit, in the flattened order (see the header comment)
  };
  /// One candidate's hits (the 21 collections in m_trk_names/m_calo_names
  /// order, nullptr = absent), its EventBuilderInfo / EventBuilderFrameInfo /
  /// CandidateFrameContext weights and t0, through the model.
  ScoreResult score(const std::vector<const edm4eic::TrackerHitCollection*>& trk,
                    const std::vector<const edm4eic::CalorimeterHitCollection*>& calo,
                    const std::vector<double>& iw, const std::vector<double>& fw,
                    const std::vector<double>& cw, double t0, uint64_t event_number) {
    // -- features, in sro-gnn's load order ----------------------------------
    std::vector<float> feat;
    auto push = [&](double x, double y, double z, double t, double e, int det) {
      feat.push_back(static_cast<float>(x) / kNormXY);
      feat.push_back(static_cast<float>(y) / kNormXY);
      feat.push_back(static_cast<float>(z) / kNormZ);
      feat.push_back(m_time_candidate
                         ? std::clamp(static_cast<float>(t - t0) / m_norm_t, -m_t_clip, m_t_clip)
                         : static_cast<float>(t) / kNormT);
      feat.push_back(std::clamp(static_cast<float>(e) / kNormE, 0.f, 1.f));
      feat.push_back(static_cast<float>(det) / static_cast<float>(kNumDetTypes - 1));
    };
    std::vector<char> fed; // per hit: 1 = given to the model, 0 = excluded collection
    std::vector<double> t_meas, s_meas; // segmentation=time: hit time - t0 (ns) and resolution
    for (size_t c = 0; c < kNumTrk && c < trk.size(); ++c)
      if (trk[c] != nullptr) {
        const bool ex = std::find(m_excluded.begin(), m_excluded.end(), m_trk_names[c]) != m_excluded.end();
        for (const auto& h : *trk[c]) {
          const auto& p = h.getPosition();
          push(p.x, p.y, p.z, h.getTime(), h.getEdep(), kTrkDetId[c]);
          fed.push_back(ex ? 0 : 1);
          t_meas.push_back(double(h.getTime()) - t0); // tracker hits are already IP-aligned
          s_meas.push_back(h.getTimeError() > 0 ? double(h.getTimeError()) : 1.0);
        }
      }
    for (size_t c = 0; c < calo.size(); ++c)
      if (calo[c] != nullptr)
        for (const auto& h : *calo[c]) {
          const auto& p = h.getPosition();
          push(p.x, p.y, p.z, h.getTime(), h.getEnergy(), kCaloDetId[c]);
          fed.push_back(1);
          const double r = std::sqrt(double(p.x) * p.x + double(p.y) * p.y + double(p.z) * p.z);
          t_meas.push_back(double(h.getTime()) - r / 299.792458 - t0);
          const double te = h.getTimeError();
          s_meas.push_back(std::clamp(te > 0 ? te : 1.0, 0.25, 2.0));
        }
    const size_t n_all = feat.size() / 6;

    ScoreResult res;
    if (n_all == 0) // nothing to score: no probabilities, "not scored"
      return res;

    // -- subsample exactly as training does above max_hits ------------------
    std::vector<size_t> keep;
    keep.reserve(n_all);
    for (size_t i = 0; i < n_all; ++i)
      if (fed[i] != 0)
        keep.push_back(i);
    if (keep.empty()) { // only excluded hits: nothing the model can score
      res.seg.assign(n_all, -1.0);
      return res;
    }
    if (m_max_hits_val > 0 && keep.size() > static_cast<size_t>(m_max_hits_val)) {
      std::mt19937_64 rng(event_number);
      std::shuffle(keep.begin(), keep.end(), rng);
      keep.resize(static_cast<size_t>(m_max_hits_val));
      std::sort(keep.begin(), keep.end()); // keep sro-gnn's collection order
    }
    std::vector<float> x;
    x.reserve(keep.size() * 6);
    for (size_t i : keep)
      x.insert(x.end(), feat.begin() + 6 * i, feat.begin() + 6 * i + 6);

    Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const std::vector<int64_t> x_sh{static_cast<int64_t>(keep.size()), 6};
    std::vector<Ort::Value>  ins;
    std::vector<const char*> in_names = {m_in_name.c_str()};
    ins.push_back(Ort::Value::CreateTensor<float>(mem, x.data(), x.size(), x_sh.data(), 2));
    std::vector<float> ctx;
    const std::vector<int64_t> ctx_sh{1, static_cast<int64_t>(m_ctx_n)};
    if (!m_ctx_name.empty()) {
      ctx = eicrecon::eb::eventCtx(iw, fw, cw);
      ctx.resize(m_ctx_n);
      ins.push_back(Ort::Value::CreateTensor<float>(mem, ctx.data(), ctx.size(), ctx_sh.data(), 2));
      in_names.push_back(m_ctx_name.c_str());
    }
    auto out = m_session->Run(Ort::RunOptions{nullptr}, in_names.data(), ins.data(), ins.size(),
                              m_out_names.data(), m_out_names.size());

    for (size_t oi = 0; oi < m_out_name_strs.size(); ++oi) {
      const auto   shp  = out[oi].GetTensorTypeAndShapeInfo().GetShape();
      const float* dat  = out[oi].GetTensorMutableData<float>();
      const auto&  name = m_out_name_strs[oi];
      if (name == "probs" || name == "lambda_k") {
        const int64_t n = shp.empty() ? 0 : shp.back();
        (name == "probs" ? res.probs : res.lambda_k).assign(dat, dat + n);
      } else if (name == "seg_logits") {
        const int64_t k = shp.size() >= 2 ? shp.back() : 0;
        std::vector<double> cls(n_all, -1.0);
        if (m_seg_time && k >= 3) {
          const auto lab = clusterCollisions(dat, k, keep.size(), x);
          for (size_t r = 0; r < keep.size(); ++r)
            cls[keep[r]] = static_cast<double>(lab[r]);
        } else {
          for (size_t r = 0; r < keep.size() && k > 0; ++r) {
            const float* row = dat + r * k;
            cls[keep[r]] = static_cast<double>(std::max_element(row, row + k) - row);
          }
        }
        if (m_segmentation == "model")
          res.seg = cls;
      }
    }
    if (m_segmentation == "time") {
      // every hit the model is fed (excluded collections stay -1), not subsampled
      std::vector<double> tt, ss;
      std::vector<size_t> idx;
      for (size_t i = 0; i < n_all; ++i)
        if (fed[i] != 0) {
          idx.push_back(i);
          tt.push_back(t_meas[i]);
          ss.push_back(s_meas[i]);
        }
      const auto lab = timeSegmentation(tt, ss);
      std::vector<double> cls(n_all, -1.0);
      for (size_t k = 0; k < idx.size(); ++k)
        cls[idx[k]] = double(lab[k]);
      res.seg = cls;
    }
    return res;
  }

  void ChangeRun(int32_t) {}

  void Process(int32_t, uint64_t event_number) {
    if (!m_session)
      return;
    if (!m_settings_checked) {
      // every factory feeding this one has run, so its parameters are final
      const auto bad = eicrecon::eb::modelSettingsMismatch(GetApplication(), m_settings);
      if (!bad.empty())
        throw JException("CandidateGNN: %s runs under other settings than it was trained "
                         "with:%s",
                         m_onnx_model_path.c_str(), bad.c_str());
      m_settings_checked = true;
    }

    // -- the GNN cleans the trigger's output: a candidate the trigger rejected
    // (neither trk_pass nor cal_pass) is not scored, and costs no inference.
    if (m_after_trigger) {
      const auto* info = m_info_in();
      if (info != nullptr && info->size() > 0) {
        const auto wv = (*info)[0].getWeights();
        if (!eicrecon::eb::CandidateGNNGate::triggerPasses(std::vector<double>(wv.begin(), wv.end()))) {
          m_seg_out()->push_back(edm4hep::MutableEventHeader{});
          return;
        }
      }
    }

    // -- candidate time, for models trained on time relative to it ----------
    double t0 = 0.0;
    if (m_time_candidate) {
      const auto* info = m_info_in();
      if (info == nullptr || info->size() == 0 || (*info)[0].getWeights().empty()) {
        // No t0, no valid time column: leave the candidate unscored rather
        // than feed the model a time it was not trained on.
        if (!m_warned_no_t0) {
          fprintf(stderr, "[CandidateGNN] no EventBuilderInfo t0 for a candidate; not scored\n");
          m_warned_no_t0 = true;
        }
        m_seg_out()->push_back(edm4hep::MutableEventHeader{});
        return;
      }
      t0 = (*info)[0].getWeights()[0];
    }

    std::vector<double> iw, fw, cw;
    if (const auto* info = m_info_in(); info != nullptr && info->size() > 0)
      for (const auto v : (*info)[0].getWeights())
        iw.push_back(v);
    if (const auto* fr = m_frame_in(); fr != nullptr && fr->size() > 0)
      for (const auto v : (*fr)[0].getWeights())
        fw.push_back(v);
    if (const auto* fc = m_fctx_in(); fc != nullptr && fc->size() > 0)
      for (const auto v : (*fc)[0].getWeights())
        cw.push_back(v);
    const auto trk_in = m_trk_in();
    const auto calo_in = m_calo_in();
    const std::vector<const edm4eic::TrackerHitCollection*>     trk(trk_in.begin(), trk_in.end());
    const std::vector<const edm4eic::CalorimeterHitCollection*> calo(calo_in.begin(), calo_in.end());
    const auto r = score(trk, calo, iw, fw, cw, t0, event_number);
    edm4hep::MutableEventHeader seg_hdr;
    for (double c : r.seg)
      seg_hdr.addToWeights(c);
    m_seg_out()->push_back(seg_hdr);
    if (r.probs.empty())
      return;
    for (const auto& [vals, out] : {std::pair{&r.probs, &m_scores_out}, std::pair{&r.lambda_k, &m_lambda_k_out}})
      if (!vals->empty()) {
        edm4hep::MutableEventHeader hdr;
        for (double v : *vals)
          hdr.addToWeights(v);
        (*out)()->push_back(hdr);
      }
    edm4hep::MutableEventHeader lab;
    for (const double v : eicrecon::eb::gnnLabel(r.probs, m_count_head ? r.lambda_k : std::vector<double>{},
                                                 m_gate.threshold))
      lab.addToWeights(v);
    m_label_out()->push_back(lab);
  }
};

