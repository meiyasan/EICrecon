// Copyright (C) 2023 Wouter Deconinck
// SPDX-License-Identifier: LGPL-3.0-or-later

#pragma once

#include <string>
#include <variant>
#include <vector>

namespace eicrecon {

struct CalorimeterIslandClusterConfig {

  std::string adjacencyMatrix;
  std::string peakNeighbourhoodMatrix;
  std::string readout;

  // neighbour checking distances
  double sectorDist;
  std::vector<std::variant<std::string, double>> localDistXY;
  std::vector<double> localDistXZ;
  std::vector<double> localDistYZ;
  std::vector<double> globalDistRPhi;
  std::vector<double> globalDistEtaPhi;
  std::vector<double> dimScaledLocalDistXY;

  bool splitCluster{false};
  double minClusterHitEdep;
  double minClusterCenterEdep;

  std::string transverseEnergyProfileMetric;
  double transverseEnergyProfileScale;
  double transverseEnergyProfileScaleUnits;

  // > 0: two hits are neighbours only if their times differ by at most this
  // (plain ns, not DD4hep units). For streaming frames, where one input spans
  // microseconds; 0 = off.
  double timeWindow{0.0};
};

} // namespace eicrecon
