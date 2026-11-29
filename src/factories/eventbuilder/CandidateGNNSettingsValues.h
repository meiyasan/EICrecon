// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026, Marco Meyer-Conde (ARL, Tokyo City University)
//                     Oliver Partridge (Tokyo City University)
// Subject to the terms in the LICENSE file found in the top-level directory.
//
// Framework-free helpers of CandidateGNNSettings.h (unit-tested standalone).
#pragma once

#include <cstdlib>
#include <string>
#include <vector>

namespace eicrecon::eb {

/// Path of the settings file of a model: the explicit one, else the model
/// path with .onnx replaced by .settings.json.
inline std::string modelSettingsPath(const std::string& model, const std::string& explicit_path) {
  if (!explicit_path.empty() || model.empty())
    return explicit_path;
  const auto dot = model.rfind(".onnx");
  return (dot == std::string::npos ? model : model.substr(0, dot)) + ".settings.json";
}

/// Equal as numbers when both sides are numbers, element by element for
/// comma-separated lists; else as strings.
inline bool sameSetting(const std::string& a, const std::string& b) {
  const auto split = [](const std::string& s) {
    std::vector<std::string> out;
    std::string              cur;
    for (const char c : s + ",")
      if (c == ',') {
        out.push_back(cur);
        cur.clear();
      } else if (c != ' ')
        cur += c;
    return out;
  };
  const auto ta = split(a), tb = split(b);
  if (ta.size() != tb.size())
    return false;
  for (std::size_t i = 0; i < ta.size(); ++i) {
    char*        ea = nullptr;
    char*        eb = nullptr;
    const double va = std::strtod(ta[i].c_str(), &ea);
    const double vb = std::strtod(tb[i].c_str(), &eb);
    const bool   numbers = !ta[i].empty() && !tb[i].empty() && *ea == '\0' && *eb == '\0';
    if (numbers ? va != vb : ta[i] != tb[i])
      return false;
  }
  return true;
}

} // namespace eicrecon::eb
