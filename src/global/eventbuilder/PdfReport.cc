// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026, Marco Meyer-Conde (ARL, Tokyo City University)
//                     Oliver Partridge (Tokyo City University)
//                     Takuya Kumaoka (QNSI, The University of Tokyo)
// Subject to the terms in the LICENSE file found in the top-level directory.

#include "PdfReport.h"

#include <cstdlib>
#include <ctime>
#include <unistd.h>
#include <set>
#include <sstream>
#include <vector>

#include <JANA/JVersion.h>
#include <TCanvas.h>
#include <TColor.h>
#include <TF1.h>
#include <TH1.h>
#include <TH1D.h>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <TH2D.h>
#include <TLine.h>
#include <TBox.h>
#include <TPad.h>
#include <TLatex.h>
#include <TGraph.h>
#include <TGraphAsymmErrors.h>
#include <TLegend.h>
#include <TROOT.h>
#include <TStyle.h>
#include <edm4eic/EDM4eicVersion.h>
#include <podio/podioVersion.h>

#include "ResolutionHists.h"

namespace eicrecon::eb {

namespace {

// Portrait, in the proportions of the octofit reports (399 x 567 pt).
constexpr int kCanvasW = 850;
constexpr int kCanvasH = 1208;
// Font ids taken from octofit's Report::Style (tools/xfitter-report.cc:302,
// Report/ExperimentComparisonPage.cc:574): 132 = Times-Roman, 32 = the bold
// face its headings use, 82 = Courier for table cells.
constexpr int kFont     = 132;
constexpr int kFontBold = 32;
constexpr int kMono     = 82;

/// Draw pre-formatted lines top-down. Returns nothing; callers paginate.
[[maybe_unused]] void drawLines(const std::vector<std::string>& lines, double x0, double y0,
                                double dy, double size, int font = kMono) {
  TLatex t;
  t.SetNDC();
  t.SetTextFont(font);
  t.SetTextSize(size);
  double y = y0;
  for (const auto& l : lines) {
    // TLatex treats '#' and '^' as markup; the table has neither, but a
    // detector name could. SetTextFont(82) still parses them, so draw with
    // TLatex only after neutralising the one character we actually emit.
    std::string safe = l;
    for (auto& c : safe)
      if (c == '#')
        c = '+';
    t.DrawLatex(x0, y, safe.c_str());
    y -= dy;
  }
}


/// Gaussian sigma of the CORE of a distribution: fit within +-2 RMS of the
/// peak, not the full range. For the time residuals this matters -- the tails
/// are the coincidence gate, flat out to +-dt, and a full-range fit would
/// report the gate width instead of the detector.
/// Fit and leave the function attached to the histogram so it can be drawn.
/// Returns nullptr if the fit did not produce a usable core. coreSigma() below
/// is the measurement-only wrapper.
TF1* fitCore(TH1* h, double& sigma, double& err, double* mu_out = nullptr) {
  if (h == nullptr || h->GetEntries() < 200)
    return nullptr;
  const double axis_lo   = h->GetXaxis()->GetXmin();
  const double axis_hi   = h->GetXaxis()->GetXmax();
  const double half_span = 0.5 * (axis_hi - axis_lo);
  const double bin_w     = h->GetBinWidth(1);
  const double rms       = h->GetRMS();
  const double peak      = h->GetBinContent(h->GetMaximumBin());
  const double peak_x    = h->GetBinCenter(h->GetMaximumBin());
  if (!(rms > 0) || !(peak > 0))
    return nullptr;

  // A SINGLE Gaussian, iterated over +-2.5 sigma of the peak -- which is what
  // the comment above always described, and what the code did not do.
  //
  // It used to fit gaus(0)+gaus(3) across the whole axis and report whichever
  // component came out NARROWER, guarded only by that component holding 5% of
  // the peak height. On a genuinely double-humped distribution that is fine.
  // On a clean single Gaussian the two components are degenerate: the fit
  // parks a narrow spike on the top few bins, lets the broad one absorb the
  // rest, and reports the spike. That is how the TOF sensor residual -- a pure
  // 25 ps digitisation smear, about as Gaussian as it gets -- came back as
  // 9.78 ps, well under the width actually injected into it.
  //
  // Restricting the range instead of adding a second component gets the same
  // tail rejection honestly: the coincidence-gate tails sit far outside
  // 2.5 sigma and are simply not fitted.
  auto* f = new TF1("core", "gaus", axis_lo, axis_hi);
  double mu = peak_x;
  double sg = std::max(rms, 2.0 * bin_w);
  for (int pass = 0; pass < 4; ++pass) {
    const double lo = std::max(mu - 2.5 * sg, axis_lo);
    const double hi = std::min(mu + 2.5 * sg, axis_hi);
    if (!(hi > lo)) {
      delete f;
      return nullptr;
    }
    f->SetParameters(peak, mu, sg);
    f->SetParLimits(0, 0.0, 10.0 * peak);
    f->SetParLimits(1, lo, hi);
    f->SetParLimits(2, 0.5 * bin_w, 4.0 * half_span);
    if (h->Fit(f, "QNR", "", lo, hi) != 0) {
      delete f;
      return nullptr;
    }
    mu                 = f->GetParameter(1);
    const double new_s = std::fabs(f->GetParameter(2));
    if (!(new_s > 0)) {
      delete f;
      return nullptr;
    }
    const bool settled = std::fabs(new_s - sg) < 0.01 * sg;
    sg                 = new_s;
    if (settled)
      break; // converged: another pass would move it by <1%
  }
  sigma = sg;
  err   = f->GetParError(2);
  // Unresolved (narrower than a bin) or so wide it is the axis, not a core.
  if (sigma <= bin_w || sigma >= 0.5 * half_span) {
    delete f;
    return nullptr;
  }
  if (mu_out != nullptr)
    *mu_out = mu;
  f->SetRange(mu - 3.0 * sg, mu + 3.0 * sg); // draw over what was fitted
  return f;
}

bool coreSigma(TH1* h, double& sigma, double& err) {
  TF1* f = fitCore(h, sigma, err);
  if (f == nullptr)
    return false;
  delete f;
  return true;
}

/// Two Gaussians sharing one mean: a narrow core (the resolution) and a wide
/// tail. This is the traditional two-scale model for a residual -- a single
/// Gaussian is dragged wide by the tail and reports neither. Returns the
/// fitted TF1 with core/tail widths and the tail-only amplitude, so the caller
/// can draw the TAIL alone and leave the core as visible excess above it.
/// sigma_core <= sigma_tail by construction.
/// Gaussian core with a power-law tail on the LOW side: the standard shape
/// for a calorimeter response, where the tail comes from shower leakage and
/// dead material and so only ever loses energy. Measured on EcalEndcapP the
/// energy residual has skewness +3.3 and excess kurtosis +12, which no
/// symmetric model describes.
TF1* fitCrystalBall(TH1* h, double& mu, double& sigma, double& alpha, double& nn) {
  if (h == nullptr || h->GetEntries() < 50)
    return nullptr;
  const double lo = h->GetXaxis()->GetBinLowEdge(h->GetXaxis()->GetFirst());
  const double hi = h->GetXaxis()->GetBinUpEdge(h->GetXaxis()->GetLast());
  if (!(hi > lo))
    return nullptr;
  auto* f = new TF1((std::string(h->GetName()) + "_cb").c_str(), "crystalball", lo, hi);
  // Constant, Mean, Sigma, Alpha, N. Alpha is where the power law takes over,
  // in sigmas; negative puts the tail on the low side.
  f->SetParameters(h->GetMaximum(), h->GetBinCenter(h->GetMaximumBin()), 0.3 * h->GetRMS(), -1.0,
                   3.0);
  f->SetParLimits(0, 0.0, 10.0 * std::max(h->GetMaximum(), 1.0));
  f->SetParLimits(2, 0.2 * h->GetBinWidth(1), hi - lo);
  f->SetParLimits(3, -5.0, -0.2);
  f->SetParLimits(4, 0.5, 20.0);
  if (h->Fit(f, "QNR", "", lo, hi) != 0) {
    delete f;
    return nullptr;
  }
  mu    = f->GetParameter(1);
  sigma = std::fabs(f->GetParameter(2));
  alpha = f->GetParameter(3);
  nn    = f->GetParameter(4);
  // A mean outside the drawn window, or a width comparable to it, is the fit
  // having run away rather than a measurement: EcalEndcapP came back with
  // mu = 117 ns and sigma = 48 ns on a +-40 ns axis.
  if (!(sigma > 0.0) || mu < lo || mu > hi || sigma > 0.5 * (hi - lo)) {
    delete f;
    return nullptr;
  }
  return f;
}

TF1* fitDoubleGaussian(TH1* h, double& core, double& tail, double& mu, double& tail_amp) {
  // 100 was too strict: a sparse panel then showed no fit at all, which
  // reads as "the fit failed" rather than "there are 63 entries".
  if (h == nullptr || h->GetEntries() < 30)
    return nullptr;
  const double lo = h->GetXaxis()->GetXmin();
  const double hi = h->GetXaxis()->GetXmax();
  const double w  = 0.5 * (hi - lo);
  const double bw = h->GetBinWidth(1);
  const double s0 = h->GetRMS();
  const double a0 = h->GetMaximum();
  const double m0 = h->GetBinCenter(h->GetMaximumBin());
  if (!(s0 > 0) || !(a0 > 0))
    return nullptr;

  // Shared mean (par 4): the two components describe one population, so
  // letting the means float independently fits two unrelated peaks instead.
  auto* f = new TF1((std::string(h->GetName()) + "_dg").c_str(),
                    "[0]*exp(-0.5*((x-[4])/[1])^2)+[2]*exp(-0.5*((x-[4])/[3])^2)", lo, hi);
  f->SetParameters(0.7 * a0, 0.5 * s0, 0.3 * a0, 3.0 * s0, m0);
  f->SetParLimits(0, 0.0, 10.0 * a0);
  f->SetParLimits(1, bw, w);
  f->SetParLimits(2, 0.0, 10.0 * a0);
  f->SetParLimits(3, bw, w);
  f->SetParLimits(4, m0 - s0, m0 + s0);
  if (h->Fit(f, "QNR") != 0) {
    // Two components need enough entries to separate. Fall back to a single
    // Gaussian rather than reporting nothing: core is then the whole width
    // and tail is reported as absent.
    delete f;
    auto* g = new TF1((std::string(h->GetName()) + "_sg").c_str(), "gaus", lo, hi);
    g->SetParameters(a0, m0, s0);
    if (h->Fit(g, "QNR") != 0 || !(g->GetParameter(2) > 0)) {
      delete g;
      return nullptr;
    }
    core     = std::fabs(g->GetParameter(2));
    tail     = 0.0;
    mu       = g->GetParameter(1);
    tail_amp = 0.0;
    return g;
  }
  double a1 = f->GetParameter(0), s1 = std::fabs(f->GetParameter(1));
  double a2 = f->GetParameter(2), s2 = std::fabs(f->GetParameter(3));
  mu        = f->GetParameter(4);
  if (!(s1 > 0) || !(s2 > 0)) {
    delete f;
    return nullptr;
  }
  if (s1 > s2) { // convention: first component is the core
    std::swap(a1, a2);
    std::swap(s1, s2);
  }
  core     = s1;
  tail     = s2;
  tail_amp = a2;
  return f;
}

/// Background under the resolution peak: a wide Gaussian fitted to the
/// SIDEBANDS only, with the core region masked out. Fitting core+background
/// together and drawing the sum tells you the fit converged; fitting the
/// background alone and drawing only that leaves the core standing above it
/// as visible excess, which is what a resolution plot is actually asked.
/// Returns nullptr when the sidebands carry too little to constrain a shape.
[[maybe_unused]] TF1* fitBackground(TH1* h, double mu, double core_sigma) {
  if (h == nullptr || !(core_sigma > 0))
    return nullptr;
  // Mask +-3 sigma around the core; ROOT has no fit-range exclusion, so mask
  // by zeroing a clone rather than fitting a piecewise range.
  auto* side = static_cast<TH1D*>(h->Clone((std::string(h->GetName()) + "_side").c_str()));
  side->SetDirectory(nullptr);
  double kept = 0.0;
  for (int b = 1; b <= side->GetNbinsX(); ++b) {
    if (std::fabs(side->GetBinCenter(b) - mu) < 3.0 * core_sigma)
      side->SetBinContent(b, 0.0);
    else
      kept += side->GetBinContent(b);
  }
  if (kept < 50.0) { // no meaningful background to describe
    delete side;
    return nullptr;
  }
  auto* bkg = new TF1((std::string(h->GetName()) + "_bkg").c_str(), "gaus",
                      h->GetXaxis()->GetXmin(), h->GetXaxis()->GetXmax());
  bkg->SetParameters(side->GetMaximum(), mu, 4.0 * core_sigma);
  bkg->SetParLimits(0, 0.0, 10.0 * std::max(side->GetMaximum(), 1.0));
  bkg->SetParLimits(2, core_sigma, 20.0 * core_sigma);
  const int rc = side->Fit(bkg, "QNR");
  delete side;
  if (rc != 0 || !(bkg->GetParameter(2) > 0)) {
    delete bkg;
    return nullptr;
  }
  return bkg;
}

/// 68% containment. The position residuals are |rec - sim| and the calo
/// angular residual is dR: both are positive-definite and not Gaussian, so a
/// sigma is meaningless and the quantile is the honest summary.
bool quantile68(TH1* h, double& q) {
  if (h == nullptr || h->GetEntries() < 20)
    return false;
  double prob = 0.68, out = 0.0;
  h->GetQuantiles(1, &out, &prob);
  q = out;
  return true;
}

std::string fmt(double v, int prec, bool ok) {
  if (!ok)
    return "     --";
  std::ostringstream os;
  os << std::fixed << std::setprecision(prec) << v;
  return os.str();
}

/// The unit out of an axis title's trailing "[...]"; empty if dimensionless.
/// Reading it off the histogram is what lets one column hold two units without
/// lying: the tracker `position` cells are microns and the calo ones radians,
/// because those axes say so.
std::string axisUnit(const TH1* h) {
  if (h == nullptr)
    return {};
  const std::string at = h->GetXaxis()->GetTitle();
  const auto        ob = at.rfind('[');
  const auto        cb = at.rfind(']');
  if (ob == std::string::npos || cb == std::string::npos || cb <= ob + 1)
    return {};
  return at.substr(ob + 1, cb - ob - 1);
}

/// "value unit", with the precision matched to the magnitude so 265 microns
/// does not print as 265.0000 and 0.445 rad does not print as 0.
std::string fmtUnit(double v, bool ok, const std::string& unit) {
  if (!ok)
    return "--";
  const double a    = std::fabs(v);
  const int    prec = (a >= 100.0) ? 0 : (a >= 10.0 ? 1 : (a >= 1.0 ? 2 : 3));
  std::ostringstream os;
  os << std::fixed << std::setprecision(prec) << v;
  if (!unit.empty())
    os << " " << unit;
  return os.str();
}

/// A fraction as a percentage. The energy residual is (E_rec - E_MC)/E_MC, so
/// "-85.8%" says the reconstructed energy is 86% below truth -- far easier to
/// read at a glance than "-0.858".
std::string fmtPercent(double v, bool ok) {
  if (!ok)
    return "--";
  std::ostringstream os;
  os << std::fixed << std::setprecision(1) << 100.0 * v << "%";
  return os.str();
}


/// One table cell: text, plus the colour that carries its meaning.
struct Cell {
  std::string text;
  Color_t     color = kBlack;
};

/// Column geometry: NDC x, and TLatex alignment (11 = left, 31 = right).
struct Col {
  double x;
  short  align;
};

/// Draw a table the way the octofit reports do: header row, a rule spanning
/// the columns, then rows with per-cell colour. Drawing cell by cell rather
/// than one monospace string per line is what makes both the alignment and
/// the colouring possible.
/// octofit ParameterTablePage metrics: rows start at yTop, are baseDY apart,
/// and the body is drawn at 0.024. When there are more rows than fit, the row
/// height shrinks and the text shrinks with it by the same factor -- rather
/// than rows being silently dropped off the bottom.
constexpr double kTableYTop  = 0.818;
/// Table top on the resolution page only, which needs the space above for the
/// legend explaining what each column measures.
constexpr double kResTableYTop = 0.780;
constexpr double kTableYBot  = 0.05;
constexpr double kTableBaseDY = 0.032;
constexpr double kTableTextSize = 0.024;

/// Largest text size at which `ncols` columns of at most `maxchars` monospace
/// characters still fit inside `width` (NDC). octofit's 0.024 body size is
/// sized for its 8 narrow columns; a 10-column eff/pur table needs less, and
/// hard-coding 0.024 there just overlaps the columns.
double fitTextSize(int ncols, int maxchars, double width, double cap = kTableTextSize) {
  if (ncols <= 0 || maxchars <= 0)
    return cap;
  const double pitch = width / ncols;
  return std::min(cap, pitch / (0.62 * maxchars));
}

void drawTable(const std::vector<Col>& cols, const std::vector<std::string>& header,
               const std::vector<std::vector<Cell>>& rows, double y0, double dy, double size,
               double rule_x0, double rule_x1) {
  TLatex t;
  t.SetNDC();
  t.SetTextFont(kMono);
  t.SetTextSize(size);

  double y = y0;
  t.SetTextColor(kBlack);
  for (std::size_t i = 0; i < header.size() && i < cols.size(); ++i) {
    t.SetTextAlign(cols[i].align);
    t.DrawLatex(cols[i].x, y, header[i].c_str());
  }
  y -= 0.45 * dy;
  TLine rule;
  rule.SetNDC();
  rule.DrawLineNDC(rule_x0, y, rule_x1, y);
  y -= 0.75 * dy;

  for (const auto& row : rows) {
    if (row.empty()) { // blank spacer row
      y -= 0.5 * dy;
      continue;
    }
    for (std::size_t i = 0; i < row.size() && i < cols.size(); ++i) {
      t.SetTextAlign(cols[i].align);
      t.SetTextColor(row[i].color);
      t.DrawLatex(cols[i].x, y, row[i].text.c_str());
    }
    y -= dy;
  }
  t.SetTextColor(kBlack);
}

/// Bold serif centred page title with an optional subtitle and a rule under
/// it -- the header every c6 page carries.
double pageTitle(const std::string& title, const std::string& subtitle = "",
                 double y = 0.90) {
  TLatex t;
  t.SetNDC();
  t.SetTextAlign(22);
  t.SetTextFont(kFontBold);
  t.SetTextSize(0.044);
  t.DrawLatex(0.5, y, title.c_str());
  double next = y - 0.040;
  if (!subtitle.empty()) {
    t.SetTextFont(132); // Times-Roman
    t.SetTextSize(0.022);
    t.DrawLatex(0.5, next, subtitle.c_str());
    next -= 0.030;
  }
  TLine rule;
  rule.SetNDC();
  rule.DrawLineNDC(0.13, next, 0.87, next);
  return next - 0.045;
}

/// Longest monospace string that fits between x and the right margin.
int monoFit(double x, double size, double right = 0.94) {
  return std::max(8, static_cast<int>((right - x) / (0.62 * size)));
}

/// One colour per detector family, so a reader scanning the residual pages
/// can tell at a glance which subsystem a panel belongs to without reading the
/// title. Matched longest-prefix-first: OuterMPGDBarrel must not fall through
/// to the generic MPGD entry ahead of its own.
Color_t detectorColor(const std::string& name) {
  static const std::vector<std::pair<const char*, Color_t>> kFamilies = {
      {"TOF", kAzure + 1},        {"MPGD", kOrange + 7},
      {"SiBarrelVertex", kViolet + 1}, {"SiBarrel", kViolet - 5},
      {"SiEndcap", kViolet - 5},  {"B0Tracker", kTeal + 2},
      {"B0ECal", kTeal - 1},      {"EcalFarForward", kMagenta - 4},
      {"HcalFarForward", kMagenta - 7}, {"LFHCAL", kSpring - 6},
      {"Ecal", kRed - 4},         {"Hcal", kBlue - 4},
  };
  for (const auto& [prefix, col] : kFamilies)
    if (name.find(prefix) != std::string::npos)
      return col;
  return kGray + 2;
}

/// Split a path into at most `w`-character lines, breaking after a '/' so each
/// line is a run of whole directory names. Counting characters only works in
/// the MONO font -- the serif value column is proportional, which is why a
/// 48-character DETECTOR_PATH still ran off the right edge of the page.
std::vector<std::string> wrapPath(const std::string& path, int w) {
  std::vector<std::string> out;
  std::size_t              i = 0;
  while (i < path.size()) {
    std::size_t take = std::min(static_cast<std::size_t>(w), path.size() - i);
    if (i + take < path.size()) {
      // Back up to just after the last '/' that fits, unless that would leave
      // a stub -- a spack hash is one 60-character name with no break in it.
      const std::size_t cut = path.rfind('/', i + take);
      if (cut != std::string::npos && cut > i && (cut - i) > static_cast<std::size_t>(w) / 3)
        take = cut - i + 1;
    }
    out.push_back(path.substr(i, take));
    i += take;
  }
  return out;
}

/// Two-column label/value block in serif, as on c6's reference-set page.
double drawKeyValueEnd(const std::vector<std::pair<std::string, std::string>>& kv, double y0,
                       double dy = 0.034, double size = 0.026, double x_label = 0.20,
                       double x_value = 0.46);

void drawKeyValue(const std::vector<std::pair<std::string, std::string>>& kv, double y0,
                  double dy = 0.034, double size = 0.026, double x_label = 0.20,
                  double x_value = 0.46) {
  TLatex t;
  t.SetNDC();
  t.SetTextFont(132);
  t.SetTextSize(size);
  double y = y0;
  for (const auto& [k, v] : kv) {
    if (k.empty() && v.empty()) {
      y -= 0.5 * dy;
      continue;
    }
    t.SetTextAlign(11);
    t.DrawLatex(x_label, y, k.c_str());
    t.DrawLatex(x_value, y, v.c_str());
    y -= dy;
  }
}

/// Project the class axis away and rebin toward ~15 entries per bin. BOTH the
/// summary table and the plots go through this: fitting a raw 2000-bin
/// projection in one place and a rebinned one in the other made the same
/// quantity read 39.4 ps on its plot and "--" in the table.
/// drawKeyValue, returning the y it finished at so a caller can place
/// something underneath without recounting the rows.
double drawKeyValueEnd(const std::vector<std::pair<std::string, std::string>>& kv, double y0,
                       double dy, double size, double x_label, double x_value) {
  drawKeyValue(kv, y0, dy, size, x_label, x_value);
  double y = y0;
  for (const auto& [k, v] : kv)
    y -= (k.empty() && v.empty()) ? 0.5 * dy : dy;
  return y - 0.5 * dy;
}

/// Clip the x axis to the central 99% of the entries, so a peak that occupies
/// a percent of a deliberately generous axis still fills its pad.
void zoomToData(TH1* px) {
  if (px == nullptr)
    return;
  double q[2] = {0, 0}, pr[2] = {0.005, 0.995};
  px->GetQuantiles(2, q, pr);
  if (!(q[1] > q[0]))
    return;
  const double pad = 0.10 * (q[1] - q[0]);
  double lo = q[0] - pad, hi = q[1] + pad;
  if (px->GetXaxis()->GetXmin() >= 0.0)
    lo = std::max(0.0, lo);
  px->GetXaxis()->SetRangeUser(std::max(lo, px->GetXaxis()->GetXmin()),
                               std::min(hi, px->GetXaxis()->GetXmax()));
}

/// `force_factor` reuses a rebinning already chosen for another slice of the
/// same histogram -- two slices drawn in one pad must share bin edges -- and
/// `factor_out` reports the factor this call picked.
TH1D* projection(TH2D* h, const std::string& suffix, int ybin_lo = 1,
                 int ybin_hi = kNumClasses, int force_factor = 0, int* factor_out = nullptr) {
  if (h == nullptr)
    return nullptr;
  auto* px =
      h->ProjectionX((std::string(h->GetName()) + suffix).c_str(), ybin_lo, ybin_hi);
  if (px == nullptr)
    return nullptr;

  // Rebin for the window the reader will actually SEE, not the whole axis.
  // Ranges are booked generously (a TOF time axis is +-2 ns for a ~20 ps
  // core), so the data occupies a percent or so of it. Targeting entries per
  // bin across the full axis then merged a 63-entry histogram down to about
  // four fat bars. Find the occupied window first, count how many bins fall
  // inside it, and choose the bin WIDTH there by Freedman-Diaconis,
  //
  //     w = 2 * IQR / N^(1/3)
  //
  // the standard rule for exactly this question. It reads the width off the
  // data's own interquartile spread, so a narrow core gets fine bins and a
  // broad one coarse bins, and it backs off as N^(-1/3) so a 60-entry panel is
  // not cut into forty one-count spikes. No fixed target can do both: 40 bins
  // shattered the sparse panels, and few enough bins to fix those threw away
  // the resolution on the 8000-entry ones.
  double qv[4] = {0, 0, 0, 0}, pr[4] = {0.005, 0.25, 0.75, 0.995};
  px->GetQuantiles(4, qv, pr);
  const double lo = qv[0], iqr = qv[2] - qv[1], hi = qv[3];
  if (hi > lo) {
    const double bw   = px->GetBinWidth(1);
    const double neff = std::max(1.0, px->GetEffectiveEntries());
    // A degenerate IQR -- the whole core inside one bin -- offers no scale to
    // read, so fall back to the visible span.
    const double w_fd = (iqr > 0.0) ? 2.0 * iqr / std::cbrt(neff) : (hi - lo) / 20.0;
    const int target = std::clamp(static_cast<int>((hi - lo) / std::max(w_fd, 1e-12)), 10, 60);
    const int in_view = std::max(1, static_cast<int>((hi - lo) / bw));
    int       factor  = force_factor > 0 ? force_factor : std::max(1, in_view / target);
    // Rebin() needs a divisor of the bin count.
    while (factor > 1 && px->GetNbinsX() % factor != 0)
      --factor;
    if (factor > 1)
      px->Rebin(factor);
    if (factor_out != nullptr)
      *factor_out = factor;
  }
  return px;
}

[[maybe_unused]] std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> out;
  std::istringstream is(s);
  std::string         line;
  while (std::getline(is, line))
    out.push_back(line);
  return out;
}

std::string nowString() {
  const std::time_t t = std::time(nullptr);
  char buf[64];
  std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S %Z", std::localtime(&t));
  return buf;
}

std::string envOr(const char* k, const char* fallback) {
  const char* v = std::getenv(k);
  return (v != nullptr && *v != '\0') ? v : fallback;
}

} // namespace

bool writePdfReport(const std::string& path, [[maybe_unused]] const std::string& table,
                    const std::map<std::string, TH2D*>& hists, const ReportContext& ctx) {
  const bool batch_before = gROOT->IsBatch();
  gROOT->SetBatch(kTRUE);
  // octofit Report::Style::Apply(), same values.
  gStyle->SetOptStat(0);
  gStyle->SetOptTitle(1);
  gStyle->SetTitleAlign(23);
  gStyle->SetTitleX(0.5);
  gStyle->SetTitleBorderSize(0);
  gStyle->SetTitleFillColor(0);
  gStyle->SetTitleFont(kFont, "T");
  gStyle->SetTitleSize(0.05, "T");
  gStyle->SetLabelFont(kFont, "XYZ");
  gStyle->SetTitleFont(kFont, "XYZ");
  gStyle->SetTextFont(kFont);
  gStyle->SetStatFont(kFont);
  gStyle->SetLegendFont(kFont);
  gStyle->SetLabelSize(0.045, "XYZ");
  gStyle->SetTitleSize(0.050, "XYZ");
  gStyle->SetTitleOffset(1.1, "X");
  gStyle->SetTitleOffset(1.3, "Y");
  gStyle->SetPadLeftMargin(0.14);
  gStyle->SetPadRightMargin(0.06);
  gStyle->SetPadBottomMargin(0.12);
  gStyle->SetPadTopMargin(0.10);
  gStyle->SetEndErrorSize(3);
  gStyle->SetFrameLineWidth(1);
  gStyle->SetTickLength(0.025, "XYZ");
  gStyle->SetGridStyle(3);
  gStyle->SetGridColor(kGray + 1);
  gStyle->SetPalette(kBird);

  TCanvas c("eb_report", "report", kCanvasW, kCanvasH);

  // ---- page 1: title -------------------------------------------------------
  c.Clear();
  {
    TLatex t;
    t.SetNDC();
    t.SetTextAlign(22);
    t.SetTextFont(kFontBold);
    t.SetTextSize(0.055);
    t.DrawLatex(0.5, 0.80, "Benchmark Factory");
    t.SetTextFont(kFont);
    t.SetTextSize(0.034);
    // "inline"/"standalone" alone means nothing to a reader of the PDF.
    t.DrawLatex(0.5, 0.745, "PhysicsEvent Builder: software trigger, candidate GNN, reconstruction");
    if (ctx.overall_eff >= 0.0) {
      std::ostringstream os;
      os << std::fixed << std::setprecision(1) << "Efficiency = " << 100.0 * ctx.overall_eff
         << "%   Purity = " << 100.0 * ctx.overall_pur << "%";
      t.SetTextSize(0.030);
      t.DrawLatex(0.5, 0.705, os.str().c_str());
    }
    TLine rule;
    rule.SetNDC();
    rule.DrawLineNDC(0.13, 0.675, 0.87, 0.675);

    std::vector<std::pair<std::string, std::string>> kv;
    kv.emplace_back("Frames:", std::to_string(ctx.frames));
    {
      std::ostringstream o;
      o << ctx.candidates << "   (real " << ctx.real << ", fake " << ctx.fake << ")";
      kv.emplace_back("Candidates:", o.str());
    }
    kv.emplace_back("Classes seen:", std::to_string(ctx.classes.size()));
    kv.emplace_back("", "");
    // Every input, not just the first: a run over many files used to report
    // one of them as if it were the whole input.
    {
      std::ostringstream n;
      n << ctx.input_files.size() << " file" << (ctx.input_files.size() == 1 ? "" : "s");
      kv.emplace_back("Input:", n.str());
    }

    const double after_kv = drawKeyValueEnd(kv, 0.615);

    // Inputs in FULL, in mono, broken after '/'. They were front-truncated to
    // "...0_minQ2=1_beamEffects_..." -- which hides the directory, the one part
    // that says which dataset this is -- and wrapped by character count in a
    // proportional font, so the block ran off the page and into the timestamp
    // below. Mono makes the count exact; '/' makes the breaks readable.
    if (!ctx.input_files.empty()) {
      TLatex m;
      m.SetNDC();
      m.SetTextFont(kMono);
      m.SetTextSize(0.014);
      m.SetTextAlign(11);
      const int    wrap  = monoFit(0.20, 0.014);
      const double y_min = 0.135; // clear of the timestamp at 0.10
      double       y     = after_kv;
      std::size_t  shown = 0;
      for (const auto& in : ctx.input_files) {
        const auto lines = wrapPath(in, wrap);
        // Whole files only: half a path, cut mid-name, tells the reader less
        // than an honest "+N more".
        if (y - 0.021 * static_cast<double>(lines.size()) < y_min)
          break;
        for (const auto& line : lines) {
          m.DrawLatex(0.20, y, line.c_str());
          y -= 0.021;
        }
        ++shown;
      }
      if (shown < ctx.input_files.size()) {
        std::ostringstream o;
        o << "(+" << ctx.input_files.size() - shown << " more)";
        m.DrawLatex(0.20, y, o.str().c_str());
      }
    }

    t.SetTextFont(kFont);
    t.SetTextSize(0.020);
    t.DrawLatex(0.5, 0.10,
                ("Generated by the EICrecon Benchmark Factory (eventbuilder:benchmark): " + nowString()).c_str());
  }
  c.Print((path + "(").c_str(), "pdf");

  // ---- page 2: software provenance ----------------------------------------
  c.Clear();
  {
    const double y0 = pageTitle("Software and configuration",
                                "versions this report was produced with");
    std::vector<std::pair<std::string, std::string>> kv;
    kv.emplace_back("ROOT:", gROOT->GetVersion());
    kv.emplace_back("JANA2:", JVersion::GetVersion());
    {
      std::ostringstream os;
      os << podio::version::build_version;
      kv.emplace_back("podio:", os.str());
    }
    {
      std::ostringstream os;
      os << EDM4EIC_VERSION_MAJOR << "." << EDM4EIC_VERSION_MINOR << "."
         << EDM4EIC_VERSION_PATCH;
      kv.emplace_back("EDM4eic:", os.str());
    }
    std::string compiler_str =
#if defined(__clang__)
        "clang " __clang_version__
#elif defined(__GNUC__)
        "gcc " __VERSION__
#else
        "unknown"
#endif
        ;
    if (compiler_str.size() > 42)
      compiler_str = compiler_str.substr(0, 42) + "...";
    kv.emplace_back("Compiler:", compiler_str);
    kv.emplace_back("Built:", std::string(__DATE__) + " " + __TIME__);
    kv.emplace_back("", "");
    // The actual compact FILE, not just the config name: "Config: epic" says
    // nothing about which geometry was loaded.
    std::string geometry, geometry_label;
    {
      const std::string dpath = envOr("DETECTOR_PATH", "");
      const std::string dcfg  = ctx.detector_config.empty() ? envOr("DETECTOR_CONFIG", "")
                                                            : ctx.detector_config;
      std::string xml;
      if (!dpath.empty() && !dcfg.empty()) {
        const std::string cand = dpath + "/" + dcfg + ".xml";
        if (::access(cand.c_str(), R_OK) == 0)
          xml = cand;
      }
      // DETECTOR_PATH is the directory of this same file, so printing both
      // spent four lines saying one thing. Show the resolved file when there
      // is one, the search path only when there is not.
      geometry = xml.empty() ? dpath : xml;
      if (xml.empty() && dpath.empty())
        geometry = dcfg.empty() ? "(unset)" : dcfg + " (file not found)";
      geometry_label = xml.empty() ? "DETECTOR_PATH:" : "Geometry:";
    }
    kv.emplace_back("", "");

    double after = drawKeyValueEnd(kv, y0);

    if (!geometry.empty()) {
      TLatex t;
      t.SetNDC();
      t.SetTextFont(kFont);
      t.SetTextSize(0.026);
      t.SetTextAlign(11);
      t.DrawLatex(0.20, after, geometry_label.c_str());
      TLatex m;
      m.SetNDC();
      m.SetTextFont(kMono);
      m.SetTextSize(0.016);
      m.SetTextAlign(11);
      double y = after;
      for (const auto& line : wrapPath(geometry, monoFit(0.40, 0.016))) {
        m.DrawLatex(0.40, y, line.c_str());
        y -= 0.021;
      }
      after = std::min(after - 0.030, y - 0.012);
    }

    // The whole invocation. Listing selected parameters (this page used to
    // show only nsigma_window) hides the one flag that matters when a number
    // looks wrong.
    if (!ctx.command_line.empty()) {
      TLatex t;
      t.SetNDC();
      t.SetTextFont(kFont);
      t.SetTextSize(0.026);
      t.SetTextAlign(11);
      t.DrawLatex(0.20, after, "Command:");
      TLatex m;
      m.SetNDC();
      m.SetTextFont(kMono);
      m.SetTextSize(0.016);
      m.SetTextAlign(11);
      // Break on argument boundaries, not mid-token: a command chopped every
      // 78 characters splits flags and paths and is unreadable. Continuations
      // are indented so the argument list reads as one block.
      const int         wrap = monoFit(0.22, 0.016);
      std::vector<std::string> lines;
      {
        std::istringstream is(ctx.command_line);
        std::string        tok, cur;
        while (is >> tok) {
          if (!cur.empty() && cur.size() + 1 + tok.size() > static_cast<std::size_t>(wrap)) {
            lines.push_back(cur);
            cur.clear();
          }
          if (tok.size() > static_cast<std::size_t>(wrap)) { // a very long path
            if (!cur.empty()) {
              lines.push_back(cur);
              cur.clear();
            }
            for (std::size_t i = 0; i < tok.size(); i += wrap)
              lines.push_back(tok.substr(i, wrap));
            continue;
          }
          cur += (cur.empty() ? "" : " ") + tok;
        }
        if (!cur.empty())
          lines.push_back(cur);
      }
      double y = after - 0.030;
      for (std::size_t i = 0; i < lines.size() && y > 0.06; ++i) {
        m.DrawLatex(i == 0 ? 0.20 : 0.22, y, lines[i].c_str());
        y -= 0.021;
      }
    }
  }
  c.Print(path.c_str(), "pdf");

  // ---- per-class efficiency, as a bar chart -------------------------------
  // Traffic-light coded and annotated with the raw counts, so a low bar can be
  // told apart from a bar that is low because almost nothing was injected.
  if (!ctx.classes.empty()) {
    c.Clear();
    c.SetLeftMargin(0.30);
    c.SetRightMargin(0.06);
    const int    n   = static_cast<int>(ctx.classes.size());
    const double x0  = 0.0;
    const double x1  = 145.0; // headroom for the annotation past 100%
    // Annotations sit in one column just right of the 100% reference line
    // rather than chasing each bar's end. Ragged labels make the values hard
    // to compare down the page, and a short bar pushes its own label into the
    // middle of the plot where it reads as data.
    const double x_ann = 101.5;
    TH2D frame_h("eff_frame", ";efficiency [%];", 100, x0, x1, n, -0.5, n - 0.5);
    frame_h.SetStats(0);
    for (int i = 0; i < n; ++i)
      frame_h.GetYaxis()->SetBinLabel(i + 1, ctx.classes[i].name.c_str());
    frame_h.GetYaxis()->SetLabelSize(std::min(0.022, 0.65 / std::max(n, 1)));
    frame_h.GetYaxis()->SetLabelFont(kFont);
    frame_h.GetXaxis()->SetLabelSize(0.020);
    frame_h.GetXaxis()->SetLabelFont(kFont);
    frame_h.GetXaxis()->SetTitleSize(0.026);
    frame_h.GetXaxis()->SetTitleFont(kFont);
    frame_h.GetXaxis()->SetTitleOffset(1.3);
    c.SetGridx(); // dotted verticals, as octofit draws behind its chi2 bars
    frame_h.Draw();

    TBox   box;
    TLatex ann;
    ann.SetTextFont(kFont);
    ann.SetTextSize(std::min(0.020, 0.60 / std::max(n, 1)));
    ann.SetTextAlign(12);
    for (int i = 0; i < n; ++i) {
      const auto&  ce  = ctx.classes[i];
      const double pct = 100.0 * ce.eff;
      // green >= 90%, orange >= 60%, red below: the same three-band reading as
      // the octofit chi2/N bars.
      box.SetFillColor(pct >= 90.0 ? kGreen + 1 : (pct >= 60.0 ? kOrange + 7 : kRed + 1));
      box.DrawBox(0.0, i - 0.28, pct, i + 0.28);
      std::ostringstream os;
      os << std::fixed << std::setprecision(1) << pct << "  (" << ce.found << "/" << ce.injected
         << ")";
      ann.DrawLatex(x_ann, i, os.str().c_str());
    }
    TLine ref;
    ref.SetLineStyle(2);
    ref.DrawLine(100.0, -0.5, 100.0, n - 0.5);
    c.Print(path.c_str(), "pdf");
    c.SetGridx(0);
    c.SetLeftMargin(0.10);
    c.SetRightMargin(0.10);
  }

  // ---- fitted resolution summary, one row per subsystem ------------------
  c.Clear();
  {
    TLatex h;
    h.SetNDC();
    h.SetTextAlign(22);
    h.SetTextFont(132);
    h.SetTextSize(0.044);
    h.DrawLatex(0.5, 0.930, "Fitted resolution by subsystem");
    h.SetTextFont(kFont);
    // Spell the columns out. "time sigma" and "space 68%" assumed the reader
    // already knew which width, of what, in what unit -- and the position
    // column silently changes both quantity and unit between trackers and
    // calorimeters, which no header can carry on its own.
    h.SetTextSize(0.017);
    h.DrawLatex(0.5, 0.893, "residuals measured against MC truth: the sim hit, not the collision");
    h.SetTextColor(static_cast<Color_t>(kGray + 3));
    h.SetTextSize(0.015);
    h.DrawLatex(0.5, 0.868,
                "time = sensor resolution: core width of (t_{rec} + |r|/c - t_{sim}), "
                "TOF in ps and gaseous/silicon in ns");
    h.DrawLatex(0.5, 0.848,
                "position = 68% of hits land within this of truth: trackers in #mum, "
                "calorimeters in rad (the cluster-to-particle opening angle)");
    h.DrawLatex(0.5, 0.828,
                "energy = Gaussian width of (E_{rec} - E_{MC}) / E_{MC},  and E bias its mean "
                "(negative = reconstructed energy low)");
    h.DrawLatex(0.5, 0.810, "-- = the fit did not converge, usually for want of entries");
    h.SetTextColor(kBlack);

    const std::vector<Col> cols = {{0.09, 11}, {0.42, 31}, {0.56, 31},
                                   {0.70, 31}, {0.82, 31}, {0.93, 31}};
    const std::vector<std::string> header = {"Subsystem", "entries", "time",
                                             "position",  "energy",  "E bias"};
    std::vector<std::vector<Cell>> rows;

    auto add = [&](const std::string& det, bool calo) {
      auto grab = [&](const std::string& key) -> TH2D* {
        auto it = hists.find(key);
        return (it != hists.end()) ? it->second : nullptr;
      };
      TH2D* ht = grab("time_" + det);
      TH2D* hs = grab("space_" + det);
      TH2D* he = calo ? grab("energy_" + det) : nullptr;
      if (ht == nullptr && hs == nullptr && he == nullptr)
        return;

      double ts = 0, te = 0, sq = 0, es = 0, ee = 0, emean = 0;
      bool   ok_t = false, ok_s = false, ok_e = false;
      long   n    = 0;
      if (ht != nullptr && ht->GetEntries() > 0) {
        ok_t = coreSigma(projection(ht, "_t_fit"), ts, te);
        n    = static_cast<long>(ht->GetEntries());
      }
      if (hs != nullptr && hs->GetEntries() > 0)
        ok_s = quantile68(projection(hs, "_s_fit"), sq);
      if (he != nullptr && he->GetEntries() > 0) {
        auto* px = projection(he, "_e_fit");
        ok_e     = coreSigma(px, es, ee);
        emean    = px->GetMean();
      }
      // Green where a fit converged, grey where it did not: a blank cell then
      // reads as "not resolved" rather than as a missing detector.
      const auto ok_c   = static_cast<Color_t>(kGreen + 2);
      const auto none_c = static_cast<Color_t>(kGray + 2);
      // Thin statistics are the usual reason a fit is blank, so flag the count
      // itself rather than leaving the reader to guess.
      const auto n_c = static_cast<Color_t>((n > 0 && n < 500) ? kOrange + 7 : kBlack);
      // Units come off each histogram's own axis, so a row cannot claim a unit
      // its histogram does not use.
      rows.push_back({{det},
                      {std::to_string(n), n_c},
                      {fmtUnit(ts, ok_t, axisUnit(ht)), ok_t ? ok_c : none_c},
                      {fmtUnit(sq, ok_s, axisUnit(hs)), ok_s ? ok_c : none_c},
                      {fmtPercent(es, ok_e), ok_e ? ok_c : none_c},
                      {fmtPercent(emean, ok_e), ok_e ? ok_c : none_c}});
    };

    for (const auto& d : ResolutionHists::trackerNames())
      add(d, false);
    rows.push_back({});
    for (const auto& d : ResolutionHists::caloNames())
      add(d, true);

    {
      // Shrink to fit, octofit-style: dY = min(baseDY, available / rows).
      // Lower than kTableYTop: this page carries a five-line legend above the
      // table, and the header row has to clear it.
      const double avail  = kResTableYTop - kTableYBot;
      const double dY = std::min(kTableBaseDY, avail / std::max<double>(rows.size() + 12, 1));
      const double sz = std::min(kTableTextSize * (dY / kTableBaseDY),
                                 fitTextSize(static_cast<int>(cols.size()), 12, 0.88));
      drawTable(cols, header, rows, kResTableYTop, dY, sz, 0.075, 0.945);
    }

    // ---- candidate t0: measured spread against the quoted uncertainty ------
    auto grab = [&](const std::string& k) -> TH2D* {
      auto it = hists.find(k);
      return (it != hists.end()) ? it->second : nullptr;
    };
    TH2D* hr = grab("t0_residual");
    if (hr != nullptr && hr->GetEntries() > 0) {
      double rs = 0, re = 0, ps = 0, pe = 0, mean_sig = 0;
      const bool ok_r = coreSigma(projection(hr, "_t0r_fit"), rs, re);
      if (TH2D* hs2 = grab("t0_sigma"); hs2 != nullptr && hs2->GetEntries() > 0)
        mean_sig = projection(hs2, "_t0s_fit")->GetMean();
      bool ok_p = false;
      if (TH2D* hp = grab("t0_pull"); hp != nullptr && hp->GetEntries() > 0)
        ok_p = coreSigma(projection(hp, "_t0p_fit"), ps, pe);

      // Anchor to the row height actually used above; with octofit's taller
      // rows a stale constant put this block on top of the table.
      const double avail_r = kResTableYTop - kTableYBot;
      const double dY_r    = std::min(kTableBaseDY, avail_r / std::max<double>(rows.size() + 12, 1));
      const double ybase   = kResTableYTop - dY_r * static_cast<double>(rows.size() + 3);
      h.SetTextFont(132);
      h.SetTextAlign(11);
      h.SetTextSize(0.020);
      h.DrawLatex(0.09, ybase, "Candidate t0");

      const std::vector<Col>         c2  = {{0.11, 11}, {0.62, 31}, {0.72, 11}};
      const std::vector<std::string> hd2 = {"", "", ""};
      std::vector<std::vector<Cell>> r2;
      // rs / mean_sig are already picoseconds: the t0 histograms are booked
      // in ps, so no conversion here (there used to be a x1000).
      r2.push_back({{"measured   sigma(t0 - t_MC)"},
                    {fmt(rs, 1, ok_r), static_cast<Color_t>(ok_r ? kGreen + 2 : kGray + 2)},
                    {"ps"}});
      r2.push_back({{"reported   mean delta_t0 / nsigma"},
                    {fmt(mean_sig, 1, mean_sig > 0), kBlack},
                    {"ps"}});
      // A calibrated uncertainty gives a unit-width pull. Colour says which way
      // it is wrong without the reader having to remember the convention.
      const auto pull_c = static_cast<Color_t>(
          !ok_p ? kGray + 2 : (ps > 1.25 ? kRed + 1 : (ps < 0.8 ? kOrange + 7 : kGreen + 2)));
      r2.push_back({{"pull       sigma[(t0-t_MC)/delta_t0]"},
                    {fmt(ps, 3, ok_p), pull_c},
                    {ok_p ? (ps > 1.25 ? "underestimated" : (ps < 0.8 ? "conservative" : "calibrated"))
                          : ""}});
      {
        std::ostringstream note;
        note << "weights[T0SIGMA] is a " << std::fixed << std::setprecision(1)
             << ctx.nsigma_window << "-sigma half-width; divided out above";
        r2.push_back({});
        r2.push_back({{note.str(), static_cast<Color_t>(kGray + 2)}});
      }
      drawTable(c2, hd2, r2, ybase - 0.030, dY_r, kTableTextSize * (dY_r / kTableBaseDY),
                0.075, 0.945);
    }
  }
  c.Print(path.c_str(), "pdf");

  // ---- the per-class statistics table --------------------------------------
  // Rendered as cells, not as dumped monospace lines: only that way do the
  // columns align and the numbers carry colour.
  {
    auto header = ctx.table.first;
    auto rows   = ctx.table.second;
    // Drop columns with nothing in them (gnn when no model ran). They are pure
    // width, and width is why the last real column fell off the page.
    for (std::size_t col = header.size(); col-- > 3;) {
      bool any = false;
      for (const auto& r : rows)
        if (col < r.size() && r[col].rfind("--", 0) != 0 && r[col] != "n/a" && !r[col].empty()) {
          any = true;
          break;
        }
      if (any)
        continue;
      header.erase(header.begin() + static_cast<long>(col));
      for (auto& r : rows)
        if (col < r.size())
          r.erase(r.begin() + static_cast<long>(col));
    }
    // Stage columns carry "XX(YY)/ZZ(WW)" when a GNN ran, about twice a plain pair; the
    // subheader then names both halves.
    const std::size_t   nstage = header.size() - 4; // class, inj, found, fake
    std::vector<double> wch(nstage, 11.0);
    for (std::size_t k = 0; k < nstage; ++k)
      for (const auto& r : rows)
        if (4 + k < r.size())
          wch[k] = std::max(wch[k], double(r[4 + k].size()));
    std::vector<std::string> subhdr = {"", "count", "x/inj", "count"};
    for (std::size_t k = 0; k < nstage; ++k)
      subhdr.push_back(wch[k] > 13.0 ? "%eff(gnn) / %pur(gnn)" : "%eff / %pur");

    // Every column, the first four included, is as wide as its widest entry (header,
    // subheader, rows) plus a fixed gap. Fixed positions for class/cand./found/fake let
    // long class names and 5-digit totals run into the next column while the spare
    // width piled up before the first stage column.
    std::vector<std::size_t> wcol(header.size(), 0);
    for (std::size_t k = 0; k < header.size(); ++k) {
      wcol[k] = std::max(header[k].size(), k < subhdr.size() ? subhdr[k].size() : 0);
      for (const auto& r : rows)
        if (k < r.size())
          wcol[k] = std::max(wcol[k], r[k].size());
    }
    constexpr std::size_t kGapChars = 2;
    std::size_t           nchars    = 0;
    for (std::size_t k = 0; k < wcol.size(); ++k)
      nchars += wcol[k] + (k > 0 ? kGapChars : 0);
    // Monospace advance per unit text size, as in fitTextSize(): on this portrait page
    // ROOT sizes text by the pad width, so one character is ~0.62 x size wide in NDC.
    constexpr double adv = 0.62;
    const double tx0 = 0.050, tx1 = 0.965;
    const double cw  = (tx1 - tx0) / double(std::max<std::size_t>(nchars, 1)); // NDC per char
    std::vector<Col> cols;
    cols.push_back({tx0, 11}); // class name, left
    std::size_t at = wcol.empty() ? 0 : wcol[0];
    for (std::size_t k = 1; k < wcol.size(); ++k) {
      at += kGapChars + wcol[k];
      cols.push_back({tx0 + cw * double(at), 31}); // right edge, right-aligned
    }

    constexpr std::size_t kPerPage = 34;
    std::size_t           page     = 0;
    for (std::size_t i = 0; i < rows.size(); i += kPerPage, ++page) {
      c.Clear();
      TLatex h;
      h.SetNDC();
      h.SetTextAlign(22);
      h.SetTextFont(132);
      h.SetTextSize(0.044);
      h.DrawLatex(0.5, 0.930, page == 0 ? "Per-class trigger performance"
                                        : "Per-class trigger performance (cont.)");
      h.SetTextFont(kFont);
      h.SetTextSize(0.028);
      h.DrawLatex(0.5, 0.888,
                  "efficiency / purity in %; (brackets): GNN-accepted candidates");

      // Second header line naming what the pair means, so a bare number is
      // never ambiguous about which stage it belongs to.
      std::vector<std::vector<Cell>> body;
      {
        std::vector<Cell> sub;
        // Counts are counts: labelling them eff/pur too said inj and found
        // were percentages.
        for (const auto& t : subhdr)
          sub.push_back({t, static_cast<Color_t>(kGray + 2)});
        body.push_back(sub);
      }
      for (std::size_t r = i; r < rows.size() && r < i + kPerPage; ++r) {
        if (rows[r].empty()) {
          body.push_back({});
          continue;
        }
        std::vector<Cell> cells;
        // FAKE-ACCEPT counts fakes let through, so lower is better and the
        // efficiency bands would paint a good stage red: left uncoloured.
        const bool fake_row = rows[r][0] == "FAKE-ACCEPT";
        for (std::size_t k = 0; k < rows[r].size(); ++k) {
          Color_t col = kBlack;
          if (k >= 3 && !fake_row) {
            // Colour the efficiency half: green >= 90, orange >= 60, red below,
            // grey when the stage has nothing to say for this class.
            const std::string& t = rows[r][k];
            if (t.rfind("--", 0) == 0)
              col = static_cast<Color_t>(kGray + 2);
            else {
              const double v = std::atof(t.c_str());
              col            = static_cast<Color_t>(v >= 90.0 ? kGreen + 2
                                                    : (v >= 60.0 ? kOrange + 7 : kRed + 1));
            }
          }
          cells.push_back({rows[r][k], col});
        }
        body.push_back(cells);
      }
      const double avail = kTableYTop - kTableYBot;
      // Budget for what is drawn AFTER the table too -- the FAR / recovery /
      // in-acceptance / BLIND footer and its note all use this same dY. Counting
      // only the rows pushed the last footer lines below yBot and off the page
      // (octofit's ParameterTablePage carries a comment about hitting exactly
      // this with its trailing Minuit commands).
      const double footerUnits = ctx.footer.empty() ? 0.0 : 1.5 + 0.9 * ctx.footer.size();
      const double dY =
          std::min(kTableBaseDY, avail / std::max<double>(body.size() + 4 + footerUnits, 1));
      // "100.0/100.0" is the widest cell; 10 columns of it will not fit at
      // octofit's body size, so take the smaller of the row- and width-limited
      // sizes instead of overlapping the columns.
      // Row-limited size, or the size at which one character is exactly one column
      // character wide, whichever is smaller.
      const double sz = std::min(kTableTextSize * (dY / kTableBaseDY), cw / adv);
      drawTable(cols, header, body, kTableYTop, dY, sz, 0.045, 0.975);

      // Footer facts once, on the last page of the table.
      // Set as a table, not as prose. As free text the values never lined up
      // under each other and the long lines had to be ellipsised, which cut
      // "dt = 42.4 ns" off exactly the line that needed it.
      if (i + kPerPage >= rows.size() && !ctx.footer.empty()) {
        // Anchored to the rows actually drawn: a fixed constant here put the
        // footer on top of the last few class rows once the rows grew.
        const double y0 = kTableYTop - dY * static_cast<double>(body.size() + 2.5);
        const std::vector<Col>         fcols = {{0.050, 11}, {0.400, 31}, {0.425, 11}};
        const std::vector<std::string> fhdr  = {"", "", ""};
        std::vector<std::vector<Cell>> frows;
        for (const auto& [k, v, det] : ctx.footer)
          frows.push_back({{k}, {v}, {det, static_cast<Color_t>(kGray + 2)}});
        drawTable(fcols, fhdr, frows, y0, dY * 0.85, std::min(0.017, sz * 1.1), 0.045, 0.975);
      }
      c.Print(path.c_str(), "pdf");
    }
  }

  // ---- per-factory timing, when profiling is on -------------------------
  if (!ctx.profile.empty()) {
    c.Clear();
    TLatex h;
    h.SetNDC();
    h.SetTextAlign(22);
    h.SetTextFont(kFontBold);
    h.SetTextSize(0.044);
    h.DrawLatex(0.5, 0.930, "Timing profiler");
    h.SetTextFont(kFont);
    h.SetTextSize(0.028);
    h.DrawLatex(0.5, 0.888, "per-factory self time -- callees subtracted -- from JANA's call graph");

    double total = 0.0;
    for (const auto& [n, sec, calls] : ctx.profile)
      total += sec;

    const std::vector<Col> cols = {{0.07, 11}, {0.62, 31}, {0.74, 31}, {0.86, 31}, {0.95, 31}};
    const std::vector<std::string> hdr = {"Factory", "total s", "share", "calls", "ms/call"};
    std::vector<std::vector<Cell>> rows;
    std::size_t shown = 0;
    for (const auto& [name, sec, calls] : ctx.profile) {
      if (shown++ >= 28)
        break;
      const double share = (total > 0.0) ? 100.0 * sec / total : 0.0;
      std::ostringstream a, b, cc, d;
      a << std::fixed << std::setprecision(3) << sec;
      b << std::fixed << std::setprecision(1) << share << "%";
      cc << calls;
      d << std::fixed << std::setprecision(3) << (calls ? 1000.0 * sec / calls : 0.0);
      // Red where one factory dominates: that is the thing to look at.
      const auto col = static_cast<Color_t>(share >= 20.0 ? kRed + 1
                                            : (share >= 5.0 ? kOrange + 7 : kBlack));
      rows.push_back({{name}, {a.str(), col}, {b.str(), col}, {cc.str()}, {d.str()}});
    }
    const double avail = kTableYTop - kTableYBot;
    const double dY    = std::min(kTableBaseDY, avail / std::max<double>(rows.size() + 4, 1));
    drawTable(cols, hdr, rows, kTableYTop, dY,
              std::min(kTableTextSize * (dY / kTableBaseDY),
                       fitTextSize(static_cast<int>(cols.size()), 14, 0.90)),
              0.06, 0.96);

    double yAfter = kTableYTop - dY * (rows.size() + 3.0);

    {
      TLatex n;
      n.SetNDC();
      n.SetTextFont(kMono);
      n.SetTextSize(0.016);
      n.SetTextColor(static_cast<Color_t>(kGray + 2));
      n.DrawLatex(0.07, std::max(0.04, yAfter),
                  "RECORD_CALL_STACK was on: absolute throughput here is not representative");
    }
    c.Print(path.c_str(), "pdf");

    // Cost per physics class, as its own table: which classes are expensive
    // is a different question from which factories are, and merging them into
    // one table would make both unreadable. It also needs a page of its own --
    // the factory list is long enough to leave no room, and the two collided.
    if (!ctx.class_profile.empty()) {
      c.Clear();
      yAfter = kTableYTop;
      TLatex ch;
      ch.SetNDC();
      ch.SetTextAlign(22);
      ch.SetTextFont(kFontBold);
      ch.SetTextSize(0.032);
      ch.DrawLatex(0.5, 0.960, "Cost per physics class");
      ch.SetTextFont(kFont);
      ch.SetTextSize(0.020);
      ch.DrawLatex(0.5, 0.932, "frame wall time charged to the classes the frame carried");

      const std::vector<Col> ccols = {{0.09, 11}, {0.46, 31}, {0.62, 31}, {0.78, 31}};
      const std::vector<std::string> chdr = {"Class", "frames", "total s", "ms/frame"};
      std::vector<std::vector<Cell>> crows;
      double cmax = 0.0;
      for (const auto& [n2, sec, cands] : ctx.class_profile)
        cmax = std::max(cmax, cands ? 1000.0 * sec / cands : 0.0);
      for (const auto& [name, sec, cands] : ctx.class_profile) {
        const double per = cands ? 1000.0 * sec / cands : 0.0;
        std::ostringstream a, b, cc;
        a << cands;
        b << std::fixed << std::setprecision(2) << sec;
        cc << std::fixed << std::setprecision(1) << per;
        // Flag the classes costing most per candidate.
        const auto col = static_cast<Color_t>(
            (cmax > 0.0 && per >= 0.75 * cmax) ? kRed + 1
                                               : ((cmax > 0.0 && per >= 0.5 * cmax) ? kOrange + 7
                                                                                    : kBlack));
        crows.push_back({{name}, {a.str()}, {b.str()}, {cc.str(), col}});
      }
      const double cdY = std::min(kTableBaseDY * 0.8,
                                  std::max(0.012, (yAfter - 0.10) / (crows.size() + 3.0)));
      drawTable(ccols, chdr, crows, yAfter - 0.030, cdY,
                std::min(kTableTextSize * (cdY / kTableBaseDY),
                         fitTextSize(static_cast<int>(ccols.size()), 14, 0.80)),
                0.06, 0.90);
      yAfter -= 0.030 + cdY * (crows.size() + 3.0);
      TLatex n;
      n.SetNDC();
      n.SetTextFont(kMono);
      n.SetTextSize(0.016);
      n.SetTextColor(static_cast<Color_t>(kGray + 2));
      n.DrawLatex(0.07, std::max(0.04, yAfter),
                  "a frame's time is charged in full to every class it carried, so the "
                  "column sums past the wall time");
      c.Print(path.c_str(), "pdf");
    }
  }

  // ---- data size per detector: generation, simulation, reconstruction ----
  // Bytes on disk (compressed) per detector, from the simulation input and the
  // reconstruction output, per frame and per candidate: which detector costs
  // the storage, at which stage. Uncompressed totals and the generator files
  // (eventbuilder:benchmark:evgen_files) in the footer.
  if (!ctx.sizes.det.empty()) {
    const auto& S = ctx.sizes;
    c.Clear();
    TLatex h;
    h.SetNDC();
    h.SetTextAlign(22);
    h.SetTextFont(kFontBold);
    h.SetTextSize(0.044);
    h.DrawLatex(0.5, 0.930, "Data size per detector");
    h.SetTextFont(kFont);
    h.SetTextSize(0.026);
    h.DrawLatex(0.5, 0.888, "compressed bytes on disk: simulation input per frame, reconstruction output per frame and per candidate");

    const double frames = ctx.frames > 0 ? double(ctx.frames) : double(S.sim_entries);
    double sim_zip = 0, sim_tot = 0, reco_zip = 0, reco_tot = 0;
    std::vector<std::pair<std::string, std::array<double, 4>>> dets(S.det.begin(), S.det.end());
    for (const auto& [d, v] : dets) {
      sim_zip += v[0]; sim_tot += v[1]; reco_zip += v[2]; reco_tot += v[3];
    }
    std::sort(dets.begin(), dets.end(), [&](const auto& a, const auto& b) {
      return a.second[2] / std::max(reco_zip, 1.0) + a.second[0] / std::max(sim_zip, 1.0) >
             b.second[2] / std::max(reco_zip, 1.0) + b.second[0] / std::max(sim_zip, 1.0);
    });
    const auto kb = [](double bytes, double n) {
      std::ostringstream o;
      if (n <= 0.0 || bytes <= 0.0)
        return std::string("--");
      o << std::fixed << std::setprecision(bytes / n >= 10240.0 ? 0 : 1) << bytes / n / 1024.0;
      return o.str();
    };
    const auto pct = [](double a, double b) {
      std::ostringstream o;
      if (b <= 0.0)
        return std::string("--");
      o << std::fixed << std::setprecision(1) << 100.0 * a / b << "%";
      return o.str();
    };
    const std::vector<Col> cols = {{0.07, 11}, {0.43, 31}, {0.55, 31}, {0.67, 31}, {0.79, 31}, {0.93, 31}};
    const std::vector<std::string> hdr = {"Detector", "sim kB/frame", "sim share", "reco kB/frame",
                                          "reco kB/cand.", "reco share"};
    std::vector<std::vector<Cell>> rows;
    for (const auto& [d, v] : dets) {
      if (rows.size() >= 30)
        break;
      if (v[0] <= 0.0 && v[2] <= 0.0)
        continue;
      const double share = reco_zip > 0.0 ? v[2] / reco_zip : 0.0;
      const auto col = static_cast<Color_t>(share >= 0.20 ? kRed + 1 : (share >= 0.05 ? kOrange + 7 : kBlack));
      rows.push_back({{d}, {kb(v[0], double(S.sim_entries))}, {pct(v[0], sim_zip)},
                      {kb(v[2], frames)}, {kb(v[2], double(S.reco_entries))}, {pct(v[2], reco_zip), col}});
    }
    rows.push_back({{"total", kBlack}, {kb(sim_zip, double(S.sim_entries))}, {"100%"},
                    {kb(reco_zip, frames)}, {kb(reco_zip, double(S.reco_entries))}, {"100%"}});
    const double avail = kTableYTop - kTableYBot;
    const double dY    = std::min(kTableBaseDY, avail / std::max<double>(rows.size() + 6, 1));
    drawTable(cols, hdr, rows, kTableYTop, dY,
              std::min(kTableTextSize * (dY / kTableBaseDY), fitTextSize(static_cast<int>(cols.size()), 14, 0.90)),
              0.06, 0.96);
    double y = kTableYTop - dY * (rows.size() + 2.5);
    TLatex n;
    n.SetNDC();
    n.SetTextFont(kMono);
    n.SetTextSize(0.015);
    n.SetTextColor(static_cast<Color_t>(kGray + 2));
    std::ostringstream l1, l2, l3;
    l1 << "simulation input: " << S.sim_entries << " frames in the file(s), " << kb(sim_zip, 1.0) << " kB on disk, "
       << kb(sim_tot, 1.0) << " kB in memory (compression x"
       << std::fixed << std::setprecision(1) << (sim_zip > 0 ? sim_tot / sim_zip : 0.0) << ")";
    l2 << "reconstruction: " << S.reco_entries << " candidates in " << static_cast<std::uint64_t>(frames)
       << " processed frames, " << kb(reco_zip, 1.0) << " kB on disk, " << kb(reco_tot, 1.0)
       << " kB in memory (compression x" << std::setprecision(1) << (reco_zip > 0 ? reco_tot / reco_zip : 0.0) << ")";
    if (S.gen_bytes >= 0.0 && S.gen_events > 0)
      l3 << "generation: " << S.gen_events << " generated events, " << kb(S.gen_bytes, double(S.gen_events))
         << " kB/event on disk (eventbuilder:benchmark:evgen_files)";
    else
      l3 << "generation: in the 'MC truth' row; generator files via eventbuilder:benchmark:evgen_files";
    for (const auto& line : {l1.str(), l2.str(), l3.str()}) {
      n.DrawLatex(0.07, std::max(0.04, y), line.c_str());
      y -= 0.022;
    }
    for (const auto& note : S.notes) {
      n.DrawLatex(0.07, std::max(0.04, y), note.c_str());
      y -= 0.022;
    }
    c.Print(path.c_str(), "pdf");
  }

  // ---- residual grid: one row per detector, one column per quantity ------
  // The panel title names the detector and the quantity, so it has to be
  // readable; the style default is smaller than the axis numbers beneath it.
  const float saved_title_size = gStyle->GetTitleFontSize();
  gStyle->SetTitleFontSize(0.105);
  // Trackers and calo get their own pages: they do not share quantities (dx/dy
  // vs dR/energy), and interleaving them made a reader hunt for a detector.
  {
    struct Panel { std::string key; };
    // `ybin` selects the class-axis row: the all-real aggregate, or the fake
    // one. Each detector contributes two Rows, drawn one above the other.
    // `ybin` is the slice drawn filled, `fakebin` the one overlaid as a dashed
    // outline in the same pad (0 = none).
    struct Row { std::string name; std::vector<std::string> keys; int ybin; int fakebin; };

    // Below this a panel is a few counts smeared over the whole gate: no fit is
    // meaningful and the bars do not even render at this pad size.
    constexpr double kMinEntries = 20;
    // Per-column fit model. 'g' double Gaussian, 'c' Crystal Ball, 'q' 68%
    // quantile. A column marked 'g' still falls back to a flat-top summary
    // when the data says the distribution is a box -- see below.
    auto drawGrid = [&](const std::string& title, const std::vector<std::string>& colnames,
                        const std::string& models, const std::vector<Row>& all_rows) {
      // Drop detectors with nothing drawable rather than spending a sixth of
      // the page on three "no data" boxes in a row.
      const auto binEntries = [&](const std::string& k, int ybin) {
        auto i = hists.find(k);
        if (i == hists.end() || i->second == nullptr)
          return 0.0;
        return i->second->Integral(1, i->second->GetNbinsX(), ybin, ybin);
      };
      std::vector<Row> rows;
      for (const auto& r : all_rows) {
        // Count in THIS row's class-axis bin. Judging a row by the whole
        // histogram kept detectors alive whose every panel then blanked --
        // a page of "no data" boxes under a real title.
        const bool any = std::any_of(r.keys.begin(), r.keys.end(), [&](const std::string& k) {
          return binEntries(k, r.ybin) >= kMinEntries;
        });
        if (any)
          rows.push_back(r);
      }
      if (rows.empty())
        return;

      // ROOT shrinks a pad title that does not fit its box, so "TOFBarrel dt"
      // came out large and "BackwardMPGDEndcap dt" small on the same page.
      // Size every title from the LONGEST label instead, so a page reads as
      // one set of plots rather than a dozen different ones.
      // The stats line renders at 70%, so ~26 characters of it costs about 18
      // of the name line; size for whichever of the two is wider.
      std::size_t longest = 18;
      for (const auto& r : rows)
        for (const auto& q : colnames)
          longest = std::max(longest, r.name.size() + 1 + q.size());
      gStyle->SetTitleFontSize(
          std::clamp(0.105 * 17.0 / static_cast<double>(longest), 0.050, 0.105));
      // ONE DETECTOR PER ROW. Packing two detectors side by side fitted each
      // system onto a single page, but at six panels across nothing could be
      // read off them: the point of these pages is the width of a peak, and a
      // pad too small to show the peak's shape does not carry it. Four rows a
      // page keeps the pads square and large; a system spans as many pages as
      // it needs.
      constexpr std::size_t kMaxRows = 4;
      const std::size_t     ncol     = colnames.size();
      const std::size_t     ntot     = ncol;
      for (std::size_t r0 = 0; r0 < rows.size(); r0 += kMaxRows) {
        const std::size_t nrow = std::min(kMaxRows, rows.size() - r0);
        c.Clear();
        TLatex pt;
        pt.SetNDC();
        pt.SetTextAlign(22);
        pt.SetTextFont(kFontBold);
        pt.SetTextSize(0.032);
        pt.DrawLatex(0.5, 0.960, title.c_str());
        pt.SetTextFont(kFont);
        pt.SetTextSize(0.020);
        pt.DrawLatex(0.5, 0.932,
                     "filled = real candidates   dashed = fake, area-normalised   "
                     "curve = fitted model, grey = its wide component");

        const double x0 = 0.070, x1 = 0.980, yTop = 0.900, yBot = 0.030;
        const double pw = (x1 - x0) / ntot;
        // Divide by the page capacity, not by how many rows this page got:
        // a last page with two rows was stretching them to half a page each.
        const double ph = (yTop - yBot) / kMaxRows;
        std::vector<TPad*> pads;
        for (std::size_t r = 0; r < nrow; ++r) {
          for (std::size_t k = 0; k < ntot; ++k) {
            const double px0 = x0 + pw * k;
            const double py1 = yTop - ph * r;
            auto* pad = new TPad(("g" + std::to_string(r0 + r) + "_" + std::to_string(k)).c_str(),
                                 "", px0, py1 - ph, px0 + pw, py1);
            pad->SetLeftMargin(0.17);
            pad->SetBottomMargin(0.28); // the centred axis title sits here
            pad->SetRightMargin(0.04);
            pad->SetTopMargin(0.21);
            pad->Draw();
            pads.push_back(pad);
          }
        }
        std::size_t ip = 0;
        for (std::size_t r = 0; r < nrow; ++r) {
          for (std::size_t k = 0; k < ntot; ++k, ++ip) {
            pads[ip]->cd();
            const std::size_t q  = k % ncol;                 // quantity within a block
            const std::size_t di = r0 + (k / ncol) * nrow + r; // detector this pad shows
            if (di >= rows.size())
              continue;                                      // ragged last block
            // Say WHY a panel is blank rather than leaving dead space.
            auto blank = [&] {
              TLatex e;
              e.SetNDC();
              e.SetTextAlign(22);
              e.SetTextFont(kFont);
              e.SetTextSize(0.13);
              e.SetTextColor(static_cast<Color_t>(kGray + 1));
              e.DrawLatex(0.5, 0.55, "no data");
              e.SetTextSize(0.10);
              e.DrawLatex(0.5, 0.35, (rows[di].name + " " + colnames[q]).c_str());
            };
            auto it = hists.find(rows[di].keys[q]);
            if (it == hists.end() || it->second == nullptr ||
                binEntries(rows[di].keys[q], rows[di].ybin) < kMinEntries) {
              blank();
              continue;
            }
            int   fac = 0;
            auto* px  = projection(it->second, "_g" + std::to_string(rows[di].ybin),
                                   rows[di].ybin, rows[di].ybin, 0, &fac);
            // The fake slice of the SAME histogram, rebinned to the same edges
            // so the two can share a frame.
            TH1D* pf = (rows[di].fakebin > 0)
                           ? projection(it->second, "_gf", rows[di].fakebin, rows[di].fakebin, fac)
                           : nullptr;
            if (pf != nullptr && pf->GetEntries() < kMinEntries)
              pf = nullptr;
            // The parent can hold entries this slice does not: a shared-hit TH2
            // counts every class row, so a per-detector projection of it came
            // out empty and drew a bare +-2 ns frame with no bars in it.
            // A peak of one or two counts is a flat smear, not a distribution:
            // the shared-hit time residual is uniform across the whole
            // coincidence gate by construction and rendered as a bare frame.
            if (px == nullptr || px->GetEntries() < kMinEntries || px->GetMaximum() < 3) {
              blank();
              continue;
            }
            px->SetTitle((rows[di].name + " " + colnames[q]).c_str());
            const Color_t dcol = detectorColor(rows[di].name);
            // Real: filled, no outline of its own. Fake: dashed outline, no
            // fill, so the two are told apart by style rather than by colour
            // and can sit in one frame.
            px->SetLineWidth(1);
            px->SetLineColor(dcol);
            px->SetFillColorAlpha(dcol, 0.35);
            if (pf != nullptr) {
              pf->SetLineColor(dcol);
              pf->SetLineStyle(2);
              pf->SetLineWidth(2);
              pf->SetFillStyle(0);
            }
            // Default ~10 divisions collide at this pad size.
            px->GetXaxis()->SetNdivisions(505);
            px->GetYaxis()->SetNdivisions(505);
            // Times Roman (132) everywhere, matching the body text; ROOT's
            // default 42 is Helvetica and read as a different document.
            px->GetXaxis()->SetLabelFont(kFont);
            px->GetXaxis()->SetTitleFont(kFont);
            px->GetYaxis()->SetLabelFont(kFont);
            px->GetYaxis()->SetTitleFont(kFont);
            px->GetXaxis()->SetLabelSize(0.070);
            px->GetXaxis()->SetTitleSize(0.085);
            px->GetXaxis()->SetTitleOffset(1.20);
            px->GetXaxis()->CenterTitle(true);
            px->GetYaxis()->SetLabelSize(0.065);
            px->GetYaxis()->CenterTitle(true);
            // NOT px->SetTitleSize(): TH1::SetTitleSize defaults to axis "X",
            // so it silently resized the axis title -- pushing it off the pad
            // -- and left the panel title at the style default. The pad title
            // is a gStyle property, set once around the grid below.
            zoomToData(px);
            if (pf != nullptr) {
              // One frame, so one x range.
              const TAxis* a = px->GetXaxis();
              pf->GetXaxis()->SetRangeUser(a->GetBinLowEdge(a->GetFirst()),
                                           a->GetBinUpEdge(a->GetLast()));
              // Scale the fake to the real's area over the visible window. The
              // two are DISJOINT samples of very different size -- fakes
              // outnumber real candidates about two to one, so on SiEndcap the
              // fake curve stood higher than the real one and looked like a
              // background exceeding its own signal. Only the SHAPES are
              // comparable, so equalise the areas and say so on the page.
              const int    f1 = a->GetFirst(), f2 = a->GetLast();
              const double ir = px->Integral(f1, f2), ifk = pf->Integral(f1, f2);
              if (ir > 0.0 && ifk > 0.0)
                pf->Scale(ir / ifk);
            }
            // Scale the y axis only AFTER fitting. fitDoubleGaussian seeds its
            // amplitude from GetMaximum(), and GetMaximum() returns the USER
            // maximum once one has been set -- so raising the axis first fed
            // the fit a wrong peak height and moved the sigma it reported
            // (TOFBarrel dx read 0.055 mm against the 0.132 mm it fits to).
            const auto applyMax = [&] {
              const double top =
                  (pf != nullptr) ? std::max(px->GetMaximum(), pf->GetMaximum()) : px->GetMaximum();
              px->SetMaximum(top * 1.25);
            };

            // The fitted values belong in the title, so fit BEFORE drawing.
            // Two lines: the panel's name stays large, the numbers sit under
            // it at 70%. One line would have to shrink the whole title to
            // about a third to fit "(mu = -6.86 ps; sigma = 23.7 ps)" across a
            // pad three to a row.
            const std::string base  = rows[di].name + " " + colnames[q];
            const std::string unit  = axisUnit(px);
            const auto        stats = [&](const std::string& t) {
              return "#splitline{" + base + "}{#scale[0.7]{" + t + "}}";
            };

            // A residual booked over [0, x] is a distance, not a signed
            // residual: it has no Gaussian core about zero, and fitting one
            // gave an upward-arcing "tail" through the bulk. Quote the 68%
            // containment radius instead, the standard for such a quantity.
            if (it->second->GetXaxis()->GetXmin() >= 0.0) {
              double r68 = 0, pr68[1] = {0.68};
              px->GetQuantiles(1, &r68, pr68);
              px->SetTitle(stats("R_{68} = " + fmtUnit(r68, true, unit)).c_str());
              applyMax();
              px->Draw("hist");
              if (pf != nullptr)
                pf->Draw("hist same");
              TLine q68;
              q68.SetLineColor(kBlue + 2);
              q68.SetLineStyle(2);
              q68.SetLineWidth(1);
              q68.DrawLine(r68, 0, r68, px->GetMaximum());
              continue;
            }

            const char model = q < models.size() ? models[q] : 'g';

            if (model == 'c') {
              double cmu = 0, csig = 0, cal_a = 0, cal_n = 0;
              TF1*   cb = fitCrystalBall(px, cmu, csig, cal_a, cal_n);
              if (cb != nullptr)
                px->SetTitle(stats("#mu = " + fmtUnit(cmu, true, unit) + ",  #sigma = " +
                                   fmtUnit(csig, true, unit) + " (CB)")
                                 .c_str());
              applyMax();
              px->Draw("hist");
              if (pf != nullptr)
                pf->Draw("hist same");
              if (cb != nullptr) {
                cb->SetLineColor(kBlack);
                cb->SetLineWidth(2);
                cb->SetNpx(400);
                cb->Draw("same");
                const double top = px->GetMaximum();
                TLine lc;
                lc.SetLineColor(kBlack);
                lc.SetLineWidth(1);
                lc.DrawLine(cmu, 0, cmu, top);
                lc.SetLineColor(kBlue + 2);
                lc.SetLineStyle(2);
                for (int sg = -1; sg <= 1; sg += 2)
                  lc.DrawLine(cmu + sg * csig, 0, cmu + sg * csig, top);
              }
              continue;
            }

            double fs = 0, ts = 0, mu = 0, ta = 0;
            TF1*   fit = fitDoubleGaussian(px, fs, ts, mu, ta);
            // Below the fit's entry threshold, quote what the histogram itself
            // says. Five free parameters against twenty entries would print
            // numbers without meaning, but a silent panel is worse: it reads
            // as a failure rather than as thin statistics. mean/RMS need no
            // fit, so they are labelled as what they are.
            if (fit == nullptr) {
              mu = px->GetMean(); // over the visible range
              fs = px->GetRMS();
              if (fs > 0.0)
                px->SetTitle(stats("mean = " + fmtUnit(mu, true, unit) + ",  RMS = " +
                                   fmtUnit(fs, true, unit))
                                 .c_str());
            }
            if (fit != nullptr)
              // NOT a semicolon: TH1::SetTitle reads ';' as the axis-title
              // separator, so "mu = ...; sigma = ..." set the x axis title to
              // the sigma half and left the title with unbalanced braces.
              px->SetTitle(stats("#mu = " + fmtUnit(mu, true, unit) + ",  #sigma = " +
                                 fmtUnit(fs, true, unit))
                               .c_str());
            applyMax();
            px->Draw("hist");
            if (pf != nullptr)
              pf->Draw("hist same");
            {
              TF1* f = fit;
              if (f != nullptr || fs > 0.0) {
                if (f != nullptr) {
                  // The SUM, solid. Drawing only the wide component left a
                // curve that visibly did not describe the histogram under it,
                // which reads as a broken fit rather than as a background
                // contour. The wide component stays, thin and grey, so the
                // background shape is still there to be read off.
                f->SetLineColor(kBlack);
                f->SetLineWidth(2);
                f->SetNpx(400);
                f->Draw("same");
                if (ts > 0.0 && ta > 0.0) {
                  auto* bg = new TF1((std::string(px->GetName()) + "_tl").c_str(), "gaus",
                                     px->GetXaxis()->GetXmin(), px->GetXaxis()->GetXmax());
                  bg->SetParameters(ta, mu, ts);
                  bg->SetLineColor(static_cast<Color_t>(kGray + 2));
                  bg->SetLineWidth(1);
                  bg->SetNpx(400);
                  bg->Draw("same");
                }
                }
              // mu solid, mu +- sigma dashed. Drawn to the frame top so they
              // read as reference lines rather than as part of the data.
              const double top = px->GetMaximum();
              TLine ln;
              ln.SetLineColor(kBlack);
              ln.SetLineWidth(1);
              ln.DrawLine(mu, 0, mu, top);
              ln.SetLineColor(kBlue + 2);
              ln.SetLineStyle(2);
              for (int sg = -1; sg <= 1; sg += 2) {
                const double xv = mu + sg * fs;
                const TAxis* ax = px->GetXaxis();
                if (xv > ax->GetBinLowEdge(ax->GetFirst()) && xv < ax->GetBinUpEdge(ax->GetLast()))
                  ln.DrawLine(xv, 0, xv, top);
              }
              }
            }
          }
        }
        c.Print(path.c_str(), "pdf");
      }
    };

    // Signal+background filled, fake overlaid on it as a dashed outline: one
    // pad per detector and quantity, so the two shapes are compared directly
    // rather than across a row boundary. ROOT bins are 1-based, hence the +1.
    constexpr int kBinReal = ResolutionHists::kAllReal + 1;
    constexpr int kBinFake = ResolutionHists::kFake + 1;

    std::vector<Row> trk;
    for (const auto& d : ResolutionHists::trackerNames())
      trk.push_back({d, {"time_" + d, "dx_" + d, "dy_" + d}, kBinReal, kBinFake});
    drawGrid("Tracker residuals", {"#Deltat", "#Deltax", "#Deltay"}, "ggg", trk);

    // TOF against the collision: the delay r/c cannot remove (beta < 1,
    // curvature, secondaries produced late), which the sensor residual above
    // cannot show because the sim hit time already contains it. Its spread is
    // the trigger's flight_spread term in the t0 error.
    std::vector<Row> fl;
    for (const auto& d : ResolutionHists::trackerNames())
      if (d.rfind("TOF", 0) == 0)
        fl.push_back({d, {"flightp_" + d, "flights_" + d}, kBinReal, kBinFake});
    // Children keep only the TOF hits within their gate around t0 (3 x 25 ps
    // after r/c), so this is the delay of the hits the trigger kept; the full
    // distribution (all TOF hits of a collision) needs the frame-level sim hits.
    drawGrid("TOF hits kept in the children: time against the collision", {"primaries", "secondaries"}, "qq", fl);

    // Calorimeter time and energy both carry a one-sided tail -- leakage and
    // dead material only ever lose energy, and late shower components only
    // ever arrive late. dR stays a quantile: it is positive definite and has
    // no Gaussian core about zero to fit.
    std::vector<Row> cal;
    for (const auto& d : ResolutionHists::caloNames())
      cal.push_back({d, {"time_" + d, "space_" + d, "energy_" + d}, kBinReal, kBinFake});
    drawGrid("Calorimeter residuals", {"#Deltat", "#DeltaR", "#DeltaE/E"}, "cqc", cal);

    // ---- kinematic coverage: efficiency vs pT / E and eta ------------------
    // Truth = in-acceptance stable particles of the collisions the trigger
    // credited (the acts-trk / calo-island denominators); black = matched by
    // any candidate, blue = by a candidate the GNN accepts. Where a curve
    // drops, the event builder (gates, trigger) or the reconstruction loses
    // that part of phase space.
    {
      const auto grabK = [&](const std::string& k) -> TH2D* {
        auto it = hists.find("kin_" + k);
        return (it != hists.end()) ? it->second : nullptr;
      };
      const auto row1d = [&](TH2D* h, const char* sfx) -> TH1D* {
        return h != nullptr ? h->ProjectionX((std::string(h->GetName()) + sfx).c_str(), kBinReal, kBinReal)
                            : nullptr;
      };
      struct EffPanel { std::string pfx, var, title, xlabel; };
      const std::vector<EffPanel> eps = {
          {"trk", "pt", "tracking efficiency vs p_{T}", "log_{10}(p_{T} / GeV)"},
          {"trk", "eta", "tracking efficiency vs #eta", "#eta"},
          {"cal", "e", "neutral finding vs E", "log_{10}(E / GeV)"},
          {"cal", "eta", "neutral finding vs #eta", "#eta"}};
      bool any = false;
      for (const auto& e : eps)
        if (TH2D* h = grabK(e.pfx + "_den_" + e.var); h != nullptr && h->GetEntries() > 0)
          any = true;
      // A GNN ran when the table's gnn column holds a value anywhere (it reads "--"
      // throughout when no model was loaded).
      bool gnn_ran = false;
      {
        const auto& th = ctx.table.first;
        for (std::size_t k = 0; k < th.size(); ++k)
          if (th[k] == "gnn")
            for (const auto& r : ctx.table.second)
              if (k < r.size() && !r[k].empty() && r[k].rfind("--", 0) != 0 && r[k] != "n/a")
                gnn_ran = true;
      }
      if (any) {
        c.Clear();
        c.cd();
        TLatex tl;
        tl.SetNDC();
        tl.SetTextAlign(22);
        tl.SetTextFont(132);
        tl.SetTextSize(0.032);
        tl.DrawLatex(0.5, 0.965, "#it{Kinematic coverage}");
        tl.SetTextSize(0.016);
        tl.DrawLatex(0.5, 0.935,
                     gnn_ran ? "truth: in-acceptance stable particles of credited collisions;  "
                               "black = matched by any candidate,  blue = by a GNN-accepted candidate"
                             : "truth: in-acceptance stable particles of credited collisions;  "
                               "black = matched by any candidate");
        for (std::size_t q = 0; q < eps.size(); ++q) {
          const double x0 = (q % 2 == 0) ? 0.03 : 0.52, y1 = (q < 2) ? 0.91 : 0.47;
          auto* pad = new TPad(("kin_pad" + std::to_string(q)).c_str(), "", x0, y1 - 0.43, x0 + 0.46, y1);
          pad->SetLeftMargin(0.14);
          pad->SetBottomMargin(0.15);
          pad->Draw();
          pad->cd();
          const auto& e = eps[q];
          TH1D* den = row1d(grabK(e.pfx + "_den_" + e.var), "_kden");
          TH1D* num = row1d(grabK(e.pfx + "_num_" + e.var), "_knum");
          TH1D* gnn = row1d(grabK(e.pfx + "_gnn_" + e.var), "_kgnn");
          if (den == nullptr || den->GetEntries() <= 0) {
            c.cd();
            continue;
          }
          auto* frame = new TH1D(("kin_frame" + std::to_string(q)).c_str(),
                                 (e.title + ";" + e.xlabel + ";efficiency").c_str(), den->GetNbinsX(),
                                 den->GetXaxis()->GetXmin(), den->GetXaxis()->GetXmax());
          frame->SetMinimum(0.0);
          frame->SetMaximum(1.08);
          frame->Draw("axis");
          // truth population, scaled to the frame, as a light grey reference
          auto* shape = static_cast<TH1D*>(den->Clone(("kin_shape" + std::to_string(q)).c_str()));
          if (shape->GetMaximum() > 0)
            shape->Scale(1.0 / shape->GetMaximum());
          shape->SetLineColor(static_cast<Color_t>(kGray + 1));
          shape->SetFillColorAlpha(static_cast<Color_t>(kGray), 0.3);
          shape->Draw("hist same");
          const auto drawEff = [&](TH1D* n, Color_t col, const char* nm) {
            if (n == nullptr)
              return;
            auto* g = new TGraphAsymmErrors();
            g->SetName(nm);
            g->Divide(n, den, "cl=0.683 b(1,1) mode");
            g->SetMarkerStyle(20);
            g->SetMarkerSize(0.6);
            g->SetMarkerColor(col);
            g->SetLineColor(col);
            g->Draw("p same");
          };
          drawEff(num, kBlack, ("kin_g_all" + std::to_string(q)).c_str());
          drawEff(gnn, static_cast<Color_t>(kAzure + 1), ("kin_g_gnn" + std::to_string(q)).c_str());
          TLatex nt;
          nt.SetNDC();
          nt.SetTextSize(0.05);
          nt.SetTextAlign(31);
          std::ostringstream os;
          os << "truth " << static_cast<long long>(den->GetEntries()) << ",  eff "
             << std::fixed << std::setprecision(1)
             << (num != nullptr ? 100.0 * num->GetEntries() / den->GetEntries() : 0.0) << " %";
          // Without a model no candidate is GNN-accepted; "GNN 0.0 %" read as a GNN failure.
          if (gnn_ran)
            os << ",  GNN " << (gnn != nullptr ? 100.0 * gnn->GetEntries() / den->GetEntries() : 0.0)
               << " %";
          else
            os << ",  GNN off";
          nt.DrawLatex(0.95, 0.2, os.str().c_str());
          c.cd();
        }
        c.Print(path.c_str(), "pdf");
      }
    }

    // ---- kinematic resolution by eta region ------------------------------
    std::vector<Row> kres;
    for (const auto& [reg, lab] : std::vector<std::pair<std::string, std::string>>{
             {"bwd", "#eta < -2"}, {"bwdtr", "-2 < #eta < -1"}, {"barrel", "|#eta| < 1"},
             {"fwdtr", "1 < #eta < 2"}, {"fwd", "#eta > 2"}})
      kres.push_back({lab, {"kin_trk_dpp_" + reg, "kin_cal_resp_" + reg}, kBinReal, 0});
    drawGrid("Kinematic resolution by #eta region", {"track #Deltap/p", "cluster E / E_{true}"}, "gq", kres);
    gStyle->SetTitleFontSize(saved_title_size);
  }

  // ---- factory-contributed pages (ReportItems_service.h) -----------------
  // Drawn from the declared shapes only: a matrix of counts with names, and
  // named y(x) series. Nothing here knows which factory produced them.
  for (const auto& m : ctx.migrations) {
    const int nr = static_cast<int>(m.rows.size()), nc = static_cast<int>(m.cols.size());
    if (nr == 0 || nc == 0)
      continue;
    const bool families = m.row_group != m.rows || m.col_group != m.cols;
    c.Clear();
    c.cd();
    const auto untrained = [&m](const std::string& l) {
      return std::find(m.untrained.begin(), m.untrained.end(), l) != m.untrained.end();
    };
    std::uint64_t total = 0, un_n = 0;
    for (int r = 0; r < nr; ++r)
      for (int k = 0; k < nc; ++k) {
        total += m.n[r][k];
        un_n += untrained(m.rows[r]) ? m.n[r][k] : 0;
      }
    std::ostringstream sub;
    sub << total << " candidates; rows = truth, columns = prediction (argmax of the declared scores)";
    const double y0 = pageTitle(m.title, sub.str());
    {
      TLatex t;
      t.SetNDC();
      t.SetTextAlign(22);
      t.SetTextFont(kFont);
      t.SetTextSize(0.016);
      t.DrawLatex(0.5, y0 + 0.014,
                  families ? "row-normalised [%]; red = physics family; orange = never trained"
                           : "row-normalised [%]; orange = never trained");
      if (!m.untrained.empty()) {
        std::ostringstream ot;
        ot << "orange: classes the model was never trained on (no examples); their " << un_n
           << " real candidates are shown but not counted in the scores";
        t.SetTextColor(kOrange + 7);
        t.DrawLatex(0.5, y0 - 0.006, ot.str().c_str());
        t.SetTextColor(kBlack);
      }
    }
    // white to dark blue: an empty cell (< 1 %) stays white
    {
      Double_t stops[] = {0.0, 1.0}, red[] = {1.0, 0.03}, green[] = {1.0, 0.19}, blue[] = {1.0, 0.42};
      TColor::CreateGradientColorTable(2, stops, red, green, blue, 100);
      gStyle->SetNumberContours(100);
    }
    // One row-normalised matrix with numbers, orange bands for untrained labels
    // and red boxes around runs of equal group. Rows/columns arrive in display order.
    const auto draw = [&](const char* name, double x0, double ya, double x1, double yb,
                          const std::vector<std::string>& rl, const std::vector<std::string>& cl,
                          const std::vector<std::string>& rg, const std::vector<std::string>& cg,
                          const std::vector<std::vector<std::uint64_t>>& n, double lmargin,
                          double bmargin, double min_pct, bool bands, bool boxes, double lab_size) {
      c.cd();
      const int R = static_cast<int>(rl.size()), K = static_cast<int>(cl.size());
      auto* pad = new TPad(name, "", x0, ya, x1, yb);
      pad->SetLeftMargin(lmargin);
      pad->SetBottomMargin(bmargin);
      pad->SetRightMargin(0.02);
      pad->SetTopMargin(0.01);
      pad->Draw();
      pad->cd();
      auto* h = new TH2D(name, ";prediction;truth", K, 0, K, R, 0, R);
      h->SetDirectory(nullptr);
      h->SetBit(kCanDelete); // the pad owns it; c.Clear() frees it
      h->SetStats(0);
      for (int r = 0; r < R; ++r) {
        std::uint64_t row = 0;
        for (int k = 0; k < K; ++k)
          row += n[r][k];
        for (int k = 0; k < K; ++k)
          h->SetBinContent(k + 1, R - r, row > 0 ? 100.0 * n[r][k] / row : 0.0);
        h->GetYaxis()->SetBinLabel(R - r, Form("%s (%llu)", rl[r].c_str(), static_cast<unsigned long long>(row)));
      }
      for (int k = 0; k < K; ++k)
        h->GetXaxis()->SetBinLabel(k + 1, cl[k].c_str());
      h->GetXaxis()->SetLabelSize(lab_size);
      h->GetYaxis()->SetLabelSize(lab_size);
      h->GetXaxis()->LabelsOption("v");
      h->GetXaxis()->SetTickLength(0.0);
      h->GetYaxis()->SetTickLength(0.0);
      h->GetXaxis()->SetTitleSize(0.0);
      h->GetYaxis()->SetTitleSize(0.0);
      h->SetMinimum(0.0);
      h->SetMaximum(100.0);
      h->Draw("COL");
      if (bands) {
        for (int r = 0; r < R; ++r)
          if (untrained(rl[r])) {
            TBox band(0, R - r - 1, K, R - r);
            band.SetFillColorAlpha(kOrange + 1, 0.22);
            band.SetLineWidth(0);
            band.DrawClone();
          }
        for (int k = 0; k < K; ++k)
          if (untrained(cl[k])) {
            TBox band(k, 0, k + 1, R);
            band.SetFillColorAlpha(kOrange + 1, 0.22);
            band.SetLineWidth(0);
            band.DrawClone();
          }
      }
      TLatex v;
      v.SetTextAlign(22);
      v.SetTextFont(kFont);
      v.SetTextSize(0.55 * (1.0 - bmargin - 0.01) / R);
      for (int r = 0; r < R; ++r)
        for (int k = 0; k < K; ++k) {
          const double pct = h->GetBinContent(k + 1, R - r);
          if (pct < min_pct)
            continue;
          v.SetTextColor(pct > 55.0 ? kWhite : kBlack);
          v.DrawLatex(k + 0.5, R - r - 0.5, Form("%.0f", pct));
        }
      for (int r0 = 0; boxes && r0 < R;) {
        int r1 = r0;
        while (r1 + 1 < R && rg[r1 + 1] == rg[r0])
          ++r1;
        for (int k0 = 0; k0 < K;) {
          int k1 = k0;
          while (k1 + 1 < K && cg[k1 + 1] == cg[k0])
            ++k1;
          if (cg[k0] == rg[r0] && rg[r0] != "fake") {
            TBox box(k0, R - r1 - 1, k1 + 1, R - r0);
            box.SetFillStyle(0);
            box.SetLineColor(kRed + 1);
            box.SetLineWidth(2);
            box.DrawClone();
          }
          k0 = k1 + 1;
        }
        r0 = r1 + 1;
      }
      TBox frame(0, 0, K, R); // the white cells cover the axis frame: draw it last
      frame.SetFillStyle(0);
      frame.SetLineColor(kBlack);
      frame.SetLineWidth(1);
      frame.DrawClone();
    };
    const double ytop = y0 - (m.untrained.empty() ? 0.008 : 0.020);
    draw("mig_cls", 0.0, 0.33, 1.0, ytop, m.rows, m.cols, m.row_group, m.col_group, m.n, 0.17, 0.13,
         1.0, true, families, std::min(0.024, 0.60 / std::max(nr, nc)));

    // families: the same candidates summed over each group
    if (families) {
      std::vector<std::string> fams;
      for (const auto* v : {&m.row_group, &m.col_group})
        for (const auto& g : *v)
          if (std::find(fams.begin(), fams.end(), g) == fams.end())
            fams.push_back(g);
      // keep the class matrix's order: rows first, then groups seen only as predictions
      const int F = static_cast<int>(fams.size());
      std::vector<std::vector<std::uint64_t>> fn(F, std::vector<std::uint64_t>(F, 0));
      const auto fi = [&fams](const std::string& g) { return std::find(fams.begin(), fams.end(), g) - fams.begin(); };
      for (int r = 0; r < nr; ++r)
        for (int k = 0; k < nc; ++k)
          fn[fi(m.row_group[r])][fi(m.col_group[k])] += m.n[r][k];
      draw("mig_fam", 0.0, 0.01, 0.50, 0.32, fams, fams, fams, fams, fn, 0.30, 0.30, 0.5, false, false, 0.040);
      c.cd();
      TLatex ft;
      ft.SetNDC();
      ft.SetTextAlign(22);
      ft.SetTextFont(kFont);
      ft.SetTextSize(0.013);
      ft.DrawLatex(0.30, 0.322, "physics families, row-normalised [%] (all real candidates)");
    }

    // scores with binomial 1-sigma errors: real candidates of trained classes
    {
      const auto rgrp = [&](int r, const std::vector<std::string>& v) { return v.empty() ? m.rows[r] : v[r]; };
      const auto cgrp = [&](int k, const std::vector<std::string>& v) { return v.empty() ? m.cols[k] : v[k]; };
      struct Score { std::string name; std::uint64_t ok = 0, n = 0; };
      std::vector<Score> sc;
      Score fake_ok{"fake called fake"}, real_fake{"real called fake"}, exact{"exact class, trained"},
          exact1{"exact class, trained, 1 collision"};
      std::set<std::string> fam_names;
      for (const auto& g : m.row_group)
        if (g != "fake")
          fam_names.insert(g);
      const std::string nf = std::to_string(fam_names.size()) + " families";
      std::string cn;
      for (const auto& g : m.row_coarse)
        if (g != "fake" && cn.find(g) == std::string::npos)
          cn += (cn.empty() ? "" : "/") + g;
      Score fam1{nf + ", trained, 1 collision"}, fam{nf + ", trained, all"}, co1{cn + ", trained, 1 collision"},
          co{cn + ", trained, all"};
      std::uint64_t n_real = 0, n_fake = 0;
      const auto fk = std::find(m.cols.begin(), m.cols.end(), "fake") - m.cols.begin();
      for (int r = 0; r < nr; ++r) {
        const bool is_fake = m.rows[r] == "fake", tr = !is_fake && !untrained(m.rows[r]);
        for (int k = 0; k < nc; ++k) {
          const auto x = m.n[r][k];
          (is_fake ? n_fake : n_real) += x;
          if (is_fake) {
            fake_ok.n += x;
            fake_ok.ok += k == fk ? x : 0;
            continue;
          }
          real_fake.n += x;
          real_fake.ok += k == fk ? x : 0;
          if (tr) {
            exact.n += x;
            exact.ok += m.rows[r] == m.cols[k] ? x : 0;
          }
          if (!tr)
            continue;
          const auto add = [&](Score& s, const std::vector<std::vector<std::uint64_t>>& src, bool same) {
            if (src.empty())
              return;
            s.n += src[r][k];
            s.ok += same ? src[r][k] : 0;
          };
          add(exact1, m.nphys1, m.rows[r] == m.cols[k]);
          add(fam1, m.nphys1, rgrp(r, m.row_group) == cgrp(k, m.col_group));
          add(fam, m.nphys, rgrp(r, m.row_group) == cgrp(k, m.col_group));
          if (!m.row_coarse.empty()) {
            add(co1, m.nphys1, rgrp(r, m.row_coarse) == cgrp(k, m.col_coarse));
            add(co, m.nphys, rgrp(r, m.row_coarse) == cgrp(k, m.col_coarse));
          }
        }
      }
      sc = {fake_ok, real_fake, exact, exact1};
      if (families)
        sc.insert(sc.end(), {fam1, fam});
      if (!m.row_coarse.empty())
        sc.insert(sc.end(), {co1, co});
      std::vector<std::string> lines;
      lines.push_back(Form("%-46s %llu (%llu / %llu)", "candidates (real / fake)",
                           static_cast<unsigned long long>(n_real + n_fake),
                           static_cast<unsigned long long>(n_real), static_cast<unsigned long long>(n_fake)));
      for (const auto& s : sc) {
        if (s.n == 0)
          continue;
        const double p = static_cast<double>(s.ok) / s.n, e = std::sqrt(p * (1.0 - p) / s.n);
        lines.push_back(Form("%-46s %5.1f +/- %.1f %%  (%llu)", s.name.c_str(), 100.0 * p, 100.0 * e,
                             static_cast<unsigned long long>(s.n)));
      }
      lines.push_back("");
      lines.push_back("1 collision: best non-fake class of the");
      lines.push_back("candidates with one true collision");
      c.cd();
      drawLines(lines, families ? 0.555 : 0.10, 0.29, 0.019, 0.0095);
    }
    c.cd();
    c.Print(path.c_str(), "pdf");
    gStyle->SetPalette(kBird);
  }

  // Curves: grouped by page, then by plot (shared axes), up to six plots a page.
  {
    std::vector<std::string> pages;
    for (const auto& cv : ctx.curves)
      if (std::find(pages.begin(), pages.end(), cv.page) == pages.end())
        pages.push_back(cv.page);
    const Color_t series_col[] = {kAzure + 2, kOrange + 7, kGreen + 2, kMagenta + 1, kGray + 2};
    for (const auto& pg : pages) {
      std::vector<std::string> plots;
      for (const auto& cv : ctx.curves)
        if (cv.page == pg && std::find(plots.begin(), plots.end(), cv.plot) == plots.end())
          plots.push_back(cv.plot);
      constexpr std::size_t kPerPage = 6;
      for (std::size_t p0 = 0; p0 < plots.size(); p0 += kPerPage) {
        c.Clear();
        c.cd();
        const double y0 = pageTitle(pg, plots.size() > kPerPage
                                            ? "continued (" + std::to_string(p0 / kPerPage + 1) + ")"
                                            : "");
        const double x0 = 0.04, x1 = 0.98, yb = 0.03;
        const double pw = (x1 - x0) / 2.0, ph = (y0 + 0.02 - yb) / 3.0;
        for (std::size_t i = 0; i < kPerPage && p0 + i < plots.size(); ++i) {
          c.cd();
          const double px = x0 + pw * (i % 2), py = y0 + 0.02 - ph * (i / 2);
          auto* pad = new TPad(("crv" + std::to_string(p0 + i)).c_str(), "", px, py - ph, px + pw, py);
          pad->SetLeftMargin(0.16);
          pad->SetRightMargin(0.04);
          pad->SetBottomMargin(0.15);
          pad->SetTopMargin(0.12);
          pad->SetGrid();
          pad->Draw();
          pad->cd();
          std::vector<const eicrecon::ReportItems_service::Curve*> ser;
          for (const auto& cv : ctx.curves)
            if (cv.page == pg && cv.plot == plots[p0 + i] && !cv.x.empty())
              ser.push_back(&cv);
          if (ser.empty())
            continue;
          double xl = 1e300, xh = -1e300, yl = 1e300, yh = -1e300;
          for (const auto* s : ser)
            for (std::size_t j = 0; j < s->x.size(); ++j) {
              xl = std::min(xl, s->x[j]);
              xh = std::max(xh, s->x[j]);
              yl = std::min(yl, s->y[j]);
              yh = std::max(yh, s->y[j]);
            }
          const bool logy = ser[0]->logy && yl > 0.0;
          const double my = logy ? 0.0 : 0.08 * std::max(yh - yl, 1e-9);
          auto* fr = pad->DrawFrame(xl, logy ? yl / 1.5 : yl - my, xh + 1e-9, logy ? yh * 1.5 : yh + my);
          fr->SetTitle((plots[p0 + i] + ";" + ser[0]->xlabel + ";" + ser[0]->ylabel).c_str());
          fr->GetXaxis()->SetLabelSize(0.05);
          fr->GetYaxis()->SetLabelSize(0.05);
          fr->GetXaxis()->SetTitleSize(0.055);
          fr->GetYaxis()->SetTitleSize(0.055);
          fr->GetYaxis()->SetTitleOffset(1.4);
          if (logy)
            pad->SetLogy();
          auto* leg = new TLegend(0.60, 0.72, 0.95, 0.86);
          leg->SetBorderSize(0);
          leg->SetFillStyle(0);
          leg->SetTextFont(kFont);
          leg->SetTextSize(0.05);
          leg->SetBit(kCanDelete);
          for (std::size_t j = 0; j < ser.size(); ++j) {
            auto* g = new TGraph(static_cast<int>(ser[j]->x.size()), ser[j]->x.data(), ser[j]->y.data());
            g->SetBit(kCanDelete);
            g->SetLineColor(series_col[j % 5]);
            g->SetLineWidth(2);
            g->Draw("L SAME");
            leg->AddEntry(g, ser[j]->series.c_str(), "l");
          }
          leg->Draw();
          // the last value of each series, which is what the model was exported at
          TLatex t;
          t.SetNDC();
          t.SetTextFont(kFont);
          t.SetTextSize(0.045);
          t.SetTextAlign(11);
          std::ostringstream os;
          for (std::size_t j = 0; j < ser.size(); ++j)
            os << (j ? ",  " : "last: ") << ser[j]->series << " " << std::setprecision(3) << ser[j]->y.back();
          t.DrawLatex(0.18, 0.17, os.str().c_str());
        }
        c.cd();
        c.Print(path.c_str(), "pdf");
      }
    }
  }

  // "]" closes the document WITHOUT emitting a page; ")" also prints the
  // current canvas, which on a cleared canvas was one blank sheet at the end
  // of every report.
  c.Print((path + "]").c_str(), "pdf");
  gROOT->SetBatch(batch_before);
  return true;
}

} // namespace eicrecon::eb
