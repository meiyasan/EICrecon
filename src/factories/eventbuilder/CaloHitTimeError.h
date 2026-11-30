// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026, Marco Meyer-Conde (ARL, Tokyo City University)
//                     Oliver Partridge (Tokyo City University)
// Subject to the terms in the LICENSE file found in the top-level directory.
//
// Time error the eventbuilder assumes for a calorimeter hit that carries none.
//
// The calo hit gates (trigger E_calo, the unfolder's hit gate) widen with the
// hit's own getTimeError(). Several calorimeters leave it 0. For those named
// in eventbuilder:cal_time_error the builder uses its own provisional model,
//   sigma_t(E) = hypot(a / sqrt(E[GeV]), b)  [ns],
// fit on simulation; the others keep the gate's 1 ns fallback. A hit's own
// non-zero time error always wins. Format: "prefix=a,b;prefix=a,b", where
// prefix matches the start of the hit collection name.
#pragma once

#include <algorithm>
#include <cmath>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace eicrecon::eb {

struct CaloHitTimeError {
  std::vector<std::pair<std::string, std::pair<double, double>>> models;

  static CaloHitTimeError parse(const std::string& spec) {
    CaloHitTimeError  m;
    std::stringstream ss(spec);
    for (std::string item; std::getline(ss, item, ';');) {
      const auto eq = item.find('=');
      const auto cm = item.find(',', eq);
      if (eq == std::string::npos || cm == std::string::npos)
        continue;
      m.models.push_back({item.substr(0, eq),
                          {std::stod(item.substr(eq + 1, cm - eq - 1)), std::stod(item.substr(cm + 1))}});
    }
    return m;
  }

  /// The hit's own time error when set, else the model of its collection,
  /// else 0 (unknown: the caller keeps its fallback).
  double sigma(const std::string& collection, double hit_time_error, double energy) const {
    if (hit_time_error > 0.0)
      return hit_time_error;
    for (const auto& [prefix, ab] : models)
      if (collection.rfind(prefix, 0) == 0)
        return std::hypot(ab.first / std::sqrt(std::max(energy, 1e-6)), ab.second);
    return 0.0;
  }

  /// Model value alone (no hit value to prefer): used for the time offset,
  /// offset(E) = a + b / sqrt(E[GeV]) [ns]; 0 for a collection without a model.
  double offset(const std::string& collection, double energy) const {
    for (const auto& [prefix, ab] : models)
      if (collection.rfind(prefix, 0) == 0)
        return ab.first + ab.second / std::sqrt(std::max(energy, 1e-6));
    return 0.0;
  }
};

// Time a calorimeter hit arrives after its collision, beyond the flight time
// r/c the gates already subtract (light transport, time walk): the builder
// subtracts it in its own gates; the hit keeps its reconstructed time.
inline constexpr const char* kCaloHitTimeOffsetDefault = "EcalBarrelScFi=29.03,1.043";
inline constexpr const char* kCaloHitTimeOffsetHelp =
    "Delay (ns) of calorimeter hits relative to their collision beyond r/c, per hit collection "
    "prefix: prefix=a,b;... gives a + b/sqrt(E[GeV]), subtracted in the builder's hit gates. "
    "Default: ScFi barrel ECal, fit on truth-matched simulated hits (provisional).";

inline constexpr const char* kCaloHitTimeErrorDefault = "EcalBarrelScFi=0.215,0.28";
inline constexpr const char* kCaloHitTimeErrorHelp =
    "Time error (ns) assumed for calorimeter hits that carry none, per hit collection prefix: "
    "prefix=a,b;... gives hypot(a/sqrt(E[GeV]), b). Default: ScFi barrel ECal, fit on "
    "truth-matched simulated hits (provisional). Others without a time error: 1 ns.";

} // namespace eicrecon::eb
