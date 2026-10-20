// Subject to the terms in the LICENSE file found in the top-level directory.
//

#pragma once

#include <string>
#include <vector>

namespace eicrecon {

struct CalorimeterHitsMergerConfig {

  std::string readout{""};
  std::vector<std::string> fieldTransformations{};

  // > 0: hits of one merged cell are merged only within crossings of this
  // length (plain ns, not DD4hep units): time-sorted, a crossing starts at its first hit. For
  // streaming frames; 0 = one merged hit per cell (off).
  double timeWindow{0.0};
};

} // namespace eicrecon
