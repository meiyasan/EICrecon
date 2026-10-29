#include "DataSizes.h"

#include <TBranch.h>
#include <TFile.h>
#include <TKey.h>
#include <TList.h>
#include <TObjArray.h>
#include <TROOT.h>
#include <TTree.h>
#include <algorithm>
#include <memory>
#include <utility>

namespace eicrecon::eb {

std::string detectorOf(const std::string& branch) {
  // "_TOFBarrelRawHitLinks_from" -> "TOFBarrelRawHitLinks"
  std::string n = branch;
  if (!n.empty() && n[0] == '_') {
    n = n.substr(1);
    if (const auto u = n.find('_'); u != std::string::npos)
      n = n.substr(0, u);
  }
  // Longest prefixes first where one detector's name starts another's.
  static const std::vector<std::pair<std::string, std::string>> kPrefix = {
      {"MCParticles", "MC truth"},
      {"MCBeam", "MC truth"},
      {"MCScattered", "MC truth"},
      {"EventHeader", "event header"},
      {"TimesliceHeader", "event header"},
      {"EventBuilder", "PhysicsEvent Builder"},
      {"EventCandidates", "PhysicsEvent Builder"},
      {"Candidate", "PhysicsEvent Builder"},
      {"Trigger", "PhysicsEvent Builder"},
      {"OuterMPGDBarrel", "OuterMPGDBarrel"},
      {"MPGDBarrel", "MPGDBarrel"},
      {"BackwardMPGDEndcap", "BackwardMPGDEndcap"},
      {"ForwardMPGDEndcap", "ForwardMPGDEndcap"},
      {"TOFBarrel", "TOFBarrel"},
      {"TOFEndcap", "TOFEndcap"},
      {"SiBarrelVertex", "SVT vertex"},
      {"VertexBarrel", "SVT vertex"},
      {"SiBarrel", "SVT barrel"},
      {"TrackerBarrel", "SVT barrel"},
      {"SiEndcapTracker", "SVT endcaps"},
      {"TrackerEndcap", "SVT endcaps"},
      {"B0Tracker", "B0Tracker"},
      {"B0ECal", "B0ECal"},
      {"EcalBarrelScFi", "EcalBarrelScFi"},
      {"EcalBarrelImaging", "EcalBarrelImaging"},
      {"EcalBarrel", "EcalBarrel (merged)"},
      {"EcalEndcapPInsert", "EcalEndcapPInsert"},
      {"EcalEndcapP", "EcalEndcapP"},
      {"EcalEndcapN", "EcalEndcapN"},
      {"HcalEndcapPInsert", "HcalEndcapPInsert"},
      {"HcalEndcapN", "HcalEndcapN"},
      {"HcalBarrel", "HcalBarrel"},
      {"LFHCAL", "LFHCAL"},
      {"EcalFarForwardZDC", "ZDC ECal"},
      {"HcalFarForwardZDC", "ZDC HCal"},
      {"ZDC", "ZDC"},
      {"DIRC", "DIRC"},
      {"DRICH", "DRICH"},
      {"RICHEndcapN", "PFRICH"},
      {"PFRICH", "PFRICH"},
      {"Lumi", "luminosity"},
      {"EcalLumiSpec", "luminosity"},
      {"TaggerTracker", "low-Q2 tagger"},
      {"ForwardRomanPot", "Roman pots"},
      {"ForwardOffMTracker", "off-momentum tracker"},
      {"CentralCKF", "tracking"},
      {"CentralTrack", "tracking"},
      {"Reconstructed", "particles"},
  };
  for (const auto& [p, d] : kPrefix)
    if (n.rfind(p, 0) == 0)
      return d;
  return "other";
}

std::uint64_t addTreeSizes(TTree* t, DataSizes& out, int slot) {
  if (t == nullptr)
    return 0;
  auto* branches = t->GetListOfBranches();
  for (int i = 0; branches != nullptr && i < branches->GetEntriesFast(); ++i) {
    auto* b = static_cast<TBranch*>(branches->At(i));
    auto& d = out.det[detectorOf(b->GetName())];
    d[slot] += static_cast<double>(b->GetZipBytes("*"));
    d[slot + 1] += static_cast<double>(b->GetTotBytes("*"));
  }
  return static_cast<std::uint64_t>(t->GetEntries());
}

DataSizes measureDataSizes(const std::vector<std::string>& sim_files, const std::string& reco_file,
                           const std::vector<std::string>& gen_files) {
  DataSizes out;
  for (const auto& f : sim_files) {
    std::unique_ptr<TFile> in(TFile::Open(f.c_str(), "READ"));
    if (!in || in->IsZombie()) {
      out.notes.push_back("simulation input not readable: " + f);
      continue;
    }
    out.sim_entries += addTreeSizes(in->Get<TTree>("events"), out, 0);
  }
  if (!reco_file.empty()) {
    // The podio writer usually still holds the output open when the report
    // is written: read its tree in place, after flushing its baskets so the
    // compressed sizes are complete. Otherwise the file is closed: open it.
    TFile* open = nullptr;
    if (auto* files = gROOT->GetListOfFiles())
      for (auto* o : *files)
        if (auto* tf = dynamic_cast<TFile*>(o); tf != nullptr && reco_file == tf->GetName())
          open = tf;
    if (open != nullptr) {
      if (auto* t = open->Get<TTree>("events")) {
        t->FlushBaskets();
        out.reco_entries = addTreeSizes(t, out, 2);
      }
    } else {
      std::unique_ptr<TFile> in(TFile::Open(reco_file.c_str(), "READ"));
      if (in && !in->IsZombie())
        out.reco_entries = addTreeSizes(in->Get<TTree>("events"), out, 2);
      else
        out.notes.push_back("reconstruction output not readable: " + reco_file);
    }
  }
  for (const auto& f : gen_files) {
    std::unique_ptr<TFile> in(TFile::Open(f.c_str(), "READ"));
    if (!in || in->IsZombie()) {
      out.notes.push_back("generator file not readable: " + f);
      continue;
    }
    // HepMC3 ROOT tree files carry one tree ("hepmc3_tree"); count its entries.
    std::uint64_t n = 0;
    for (auto* k : *in->GetListOfKeys())
      if (auto* t = dynamic_cast<TTree*>(static_cast<TKey*>(k)->ReadObj()); t != nullptr) {
        n = static_cast<std::uint64_t>(t->GetEntries());
        break;
      }
    out.gen_bytes = std::max(out.gen_bytes, 0.0) + static_cast<double>(in->GetSize());
    out.gen_events += n;
  }
  return out;
}

} // namespace eicrecon::eb
