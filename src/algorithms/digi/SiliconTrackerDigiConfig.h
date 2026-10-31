// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2022 Whitney Armstrong, Wouter Deconinck, Sylvester Joosten, Dmitry Romanov

#pragma once

#include <DD4hep/DD4hepUnits.h>

namespace eicrecon {

struct SiliconTrackerDigiConfig {
  // sub-systems should overwrite their own
  // NB: be aware of thresholds in npsim! E.g. https://github.com/eic/npsim/pull/9/files
  double threshold      = 0 * dd4hep::keV;
  double timeResolution = 8; /// TODO 8 of what units??? Same TODO in juggler. Probably [ns]
  /// Readout-frame (integration-window) timing, for sensors that do not time-stamp hits,
  /// such as MAPS: when > 0 (ns), the hit time is the centre of the readout frame the
  /// true time falls in, [phase + n*T, phase + (n+1)*T), and timeResolution is not
  /// applied. The matching reconstruction time error is T/sqrt(12). 0 (default) keeps
  /// the Gaussian smearing above.
  double integrationTime  = 0;
  double integrationPhase = 0; ///< ns, start of a readout frame
  /// Discriminator on the cell's summed deposit, as a real readout sees it. threshold above
  /// is applied to each Geant4 step before summing, so it drops low-energy steps rather
  /// than low-amplitude cells. > 0 drops cells whose summed deposit is below this value
  /// (DD4hep energy units); 0 (default) applies no cell cut.
  double cellThreshold = 0;
};

} // namespace eicrecon
