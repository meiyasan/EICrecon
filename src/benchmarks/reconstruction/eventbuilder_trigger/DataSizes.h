#pragma once
// Data size per detector for the benchmark report: bytes on disk (compressed)
// and in memory (uncompressed) per detector, for the simulation input, the
// reconstruction output and, optionally, the generator files.

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

class TTree;

namespace eicrecon::eb {

/// Detector (or data family) a podio branch belongs to: "TOFBarrel",
/// "EcalEndcapP", "MC truth", "event builder", ... from the collection name.
/// Relation and vector-member branches ("_<collection>_<member>") count with
/// their collection.
std::string detectorOf(const std::string& branch);

struct DataSizes {
  /// detector -> {sim compressed, sim uncompressed, reco compressed, reco uncompressed}, bytes
  std::map<std::string, std::array<double, 4>> det;
  std::uint64_t sim_entries  = 0; ///< frames in the simulation input
  std::uint64_t reco_entries = 0; ///< entries in the output "events" tree (children)
  double        gen_bytes    = -1.0; ///< generator files on disk, < 0 = not given
  std::uint64_t gen_events   = 0;
  std::vector<std::string> notes; ///< what could not be measured, and why
};

/// Adds each top-level branch of t (with its sub-branches) to out at slot
/// {zip, tot} = {0,1} (sim) or {2,3} (reco). Returns the entries.
std::uint64_t addTreeSizes(TTree* t, DataSizes& out, int slot);

/// Fills sizes from the simulation inputs, the podio output file (read from
/// the still-open writer's tree when the job has not closed it yet, flushed
/// first) and, if given, the generator files.
DataSizes measureDataSizes(const std::vector<std::string>& sim_files, const std::string& reco_file,
                           const std::vector<std::string>& gen_files);

} // namespace eicrecon::eb
