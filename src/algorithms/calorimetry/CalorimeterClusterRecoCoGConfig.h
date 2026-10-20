// Subject to the terms in the LICENSE file found in the top-level directory.
//

#pragma once

#include <string>
#include <vector>
#include <Evaluator/DD4hepUnits.h>

namespace eicrecon {

struct CalorimeterClusterRecoCoGConfig {

  std::string energyWeight;

  double sampFrac      = 1.;
  double logWeightBase = 3.6;

  //optional:  have the log weight base depend on the energy
  //  logWeightBaseCoeffs[0]+logWeightBaseCoeffs[1]*l+logWeightBaseCoeffs[2]*l*l + ...
  // where l = log(cl.getEnergy()/logWeightBase_Eref)
  // If this is empty, use the logWeightBase parameter for backwards compatibility.
  std::vector<double> logWeightBaseCoeffs{};
  double logWeightBase_Eref = 50 * dd4hep::MeV;

  // Constrain the cluster position eta to be within
  // the eta of the contributing hits. This is useful to avoid edge effects
  // for endcaps.
  bool enableEtaBounds = false;

  // List of PDGs that are treated as promptly decaying
  std::vector<int> promptDecayPDGs{111, 221, 331, 310, 3122};

  // Streaming frames, where one sim hit holds every deposit of a cell over
  // microseconds and the digitizer splits it into crossings
  // (CalorimeterHitDigi crossingWindow): > 0 makes the cluster truth use only
  // the deposits of each hit's own crossing, those within
  // [t_hit - crossingMargin, t_hit + crossingWindow + crossingMargin], in plain
  // ns (not DD4hep units).
  // Must equal the frame digitizer's crossingWindow (nothing checks it); a
  // shorter window drops late deposits, a longer one takes the next crossing's.
  // crossingMargin: at least half the digitizer's TDC step. 0 = whole sim hit.
  double crossingWindow{0.0};
  double crossingMargin{0.01};
};

} // namespace eicrecon
