// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026, Marco Meyer-Conde (ARL, Tokyo City University)
//                     Oliver Partridge (Tokyo City University)
// Subject to the terms in the LICENSE file found in the top-level directory.
//
// The reconstruction settings a candidate GNN was trained with.
//
// Some model inputs are computed by the eventbuilder itself (S and p_tail
// depend on eventbuilder:statistics:null, the hits depend on the gates and the
// calorimeter crossing windows). A model run under other settings sees inputs
// it never learned, silently. The settings travel with the model, as a JSON
// object {"parameter": "value", ...} next to it (the model path with .onnx
// replaced by .settings.json, or eventbuilder:candidate_gnn:settings).
//
// applyModelSettings() runs at plugin load: each setting the user did not
// give is set to the model's value; one the user gave with another value is
// an error. CandidateGNN_factory checks the values again before it scores.
#pragma once

#include <cstdlib>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include <JANA/JApplication.h>
#include <JANA/JException.h>
#include <JANA/Services/JParameterManager.h>
#include <nlohmann/json.hpp>

#include "factories/eventbuilder/CandidateGNNSettingsValues.h"

namespace eicrecon::eb {

using ModelSettings = std::vector<std::pair<std::string, std::string>>;

/// Empty when the file does not exist.
inline ModelSettings readModelSettings(const std::string& path) {
  ModelSettings s;
  std::ifstream f(path);
  if (path.empty() || !f)
    return s;
  const auto j = nlohmann::json::parse(f);
  for (const auto& [k, v] : j.items())
    s.emplace_back(k, v.is_string() ? v.get<std::string>() : v.dump());
  return s;
}

/// Applies the settings of `model` (see the header comment). Returns them.
inline ModelSettings applyModelSettings(JApplication* app, const std::string& model,
                                        const std::string& explicit_path) {
  const auto path     = modelSettingsPath(model, explicit_path);
  const auto settings = readModelSettings(path);
  if (!explicit_path.empty() && settings.empty())
    throw JException("eventbuilder:candidate_gnn:settings: cannot read '%s'", path.c_str());
  auto*       pm = app->GetJParameterManager();
  std::string conflicts;
  for (const auto& [key, value] : settings) {
    const auto* p = pm->FindParameter(key);
    if (p != nullptr && !p->IsDefault() && !sameSetting(p->GetValue(), value)) {
      conflicts += "\n  " + key + " = " + p->GetValue() + " (model: " + value + ")";
      continue;
    }
    // Marked used: it is consumed by a factory that registers it only when
    // it first runs, after eicrecon's unrecognised-parameter check.
    pm->SetParameter(key, value)->SetIsUsed(true);
  }
  if (!conflicts.empty())
    throw JException("The candidate GNN %s was trained with other reconstruction settings (%s):%s"
                     "\nDrop these -P options to run the model as trained.",
                     model.c_str(), path.c_str(), conflicts.c_str());
  return settings;
}

/// Settings whose current value differs from the model's, as text; empty when
/// all match.
inline std::string modelSettingsMismatch(JApplication* app, const ModelSettings& settings) {
  std::string out;
  for (const auto& [key, value] : settings) {
    const auto* p = app->GetJParameterManager()->FindParameter(key);
    if (p == nullptr || !sameSetting(p->GetValue(), value))
      out += "\n  " + key + " = " + (p ? p->GetValue() : std::string("(unset)")) + " (model: " +
             value + ")";
  }
  return out;
}

} // namespace eicrecon::eb
