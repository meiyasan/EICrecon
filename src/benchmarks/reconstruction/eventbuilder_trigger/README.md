# `eventbuilder_trigger` — trigger performance benchmark

Measures what the software trigger actually achieved, in-process, and prints a
per-physics-class table while the job runs.

```sh
eicrecon -Peventbuilder=true \
         -Pplugins=eventbuilder,eventbuilder_trigger \
         -Peventbuilder:benchmark:report_every=250 \
         -Ppodio:output_collections="EventHeader,EventBuilderInfo,..." \
         frames.edm4hep.root
```

## Why in-process

The equivalent numbers used to come from re-reading the finished
`*.eicrecon.root` offline. That view has a structural blind spot: a frame whose
collisions the trigger missed entirely produces **no child event**, so it is
absent from the file and absent from the denominator. Efficiency measured that
way is biased high.

This plugin taps the Timeslice level, where every frame is visible — missed or
not — so the injected collisions of a zero-candidate frame still count against
the trigger.

## The two taps

| tap | level | supplies |
|---|---|---|
| `FrameBenchmark_processor` | `Timeslice` | every frame; per-class injected collisions; all STAGE 1 counters; the STAGE 2 GNN decision; the FAR numerator |
| `EventBenchmark_processor` | `PhysicsEvent` | STAGE 3 — ACTS tracks and calo clusters vs truth, per class |

Neither level can reach the other, so both fold into
`TriggerBenchmark_service`, which owns the table. Each tap registers at
`Init()` and reports at `Finish()`; the final table prints when the last one
finishes, so `Finish()` ordering does not matter.

Both use `CallbackStyle::ExpertMode` with `ProcessSequential` and
`EnableOrdering(true)`. Ordering is not needed for the totals — they are
order-free sums — but it *is* needed for the interim reports: without it,
"after 250 frames" would mean a different 250 frames at every thread count.

## Columns

Every stage prints one `%eff / %pur` cell, in percent. With a per-candidate GNN
model, `acts-trk` and `calo-island` print `XX(YY) / ZZ(WW)`: all candidates, and
in brackets the candidates the GNN accepts (see "GNN gate and veto" below).

| column | efficiency | purity |
|---|---|---|
| `time` | collisions recovered / collisions injected | real candidates / all candidates |
| `track` | real candidates passing `trk_pass` / real | `trk_pass` real / (`trk_pass` real + fake) |
| `calo` | real candidates passing `cal_pass` / real | same shape, `cal_pass` |
| `trigger` | **composed**: collisions recovered AND passing `trk_pass \|\| cal_pass`, / injected -- `TIME && (TRACK \|\| CALO)` | `trk_pass\|\|cal_pass` real / (same + fake) |
| `gnn` | **composed after the trigger**: collisions recovered by a candidate that passes the trigger AND the GNN, / injected -- `TIME && (TRACK \|\| CALO) && GNN`, so at most `trigger` | accepted real / all accepted candidates |
| `acts-trk` | majority-matched truth / in-acceptance truth | matched tracks / all tracks (ghost rate) |
| `calo-island` | matched truth groups / truth groups | matched clusters / all clusters |

`gnn` is the per-candidate gate of `CandidateGNN_factory`
(`-Peventbuilder:candidate_gnn:onnx_model=<self-contained sro-gnn ONNX>`). The
GNN cleans the trigger's output: it scores only the candidates that pass the
trigger (`trk_pass || cal_pass`; `eventbuilder:candidate_gnn:after_trigger=1`,
the default), and a trigger-rejected candidate counts as rejected. A candidate
is accepted when it passes the trigger and `P(fake) = probs[0]` is below
`eventbuilder:candidate_gnn:threshold` (default 0.5). With the veto off (the
default), the benchmark applies the gate itself, so rejected candidates are
still reconstructed and scored. Without a per-candidate
model the column falls back to the frame-level prefilter: frames not vetoed /
frames scored, and not-vetoed real / (real + false accepts).

`track`/`calo`/`trigger` are the **fast primitives** the trigger definition
specifies — `n_tracklets` and `E_calo` thresholded — not ACTS or CaloIsland
output. Those are the separate `acts-*` columns.

### Three independent columns, one composed one

`time`, `track` and `calo` are INDEPENDENT measurements, each denominated in
the population its own stage judged. `time` divides by injected collisions --
the clustering decides whether a collision is recovered at all. `track` and
`calo` divide by real candidates, because `n_tracklets` and `E_calo` are
per-candidate quantities: a collision the clustering never recovered has no
candidate, hence nothing to pass or fail. None of the three is conditioned on
another, which is what makes each one the right number to tune its own
threshold against.

`trigger` is the one COMPOSED column:

```
trigger  =  TIME && (TRACK || CALO)
         =  distinct injected collisions recovered by a candidate that also
            cleared trk_pass || cal_pass,  over collisions injected
```

so `trigger <= time` holds by construction, and the terms are OR-ed across
every candidate that recovered a given collision -- a collision is
track-triggered if ANY candidate that found it cleared the threshold, not just
the first one seen.

### Per-class rows

Every stage column carries an efficiency for each class, under the same
per-stage rule as the totals — `time` over the class's injected collisions, the
rest over the class's own real candidates:

| column | per-class efficiency |
|---|---|
| `time` | collisions of this class recovered / injected |
| `track` `calo` | real candidates carrying this class that passed `trk_pass` / `cal_pass` |
| `trigger` | collisions of this class recovered by a candidate passing either primitive, / injected -- the composed chain |
| `gnn` | collisions of this class recovered by a GNN-accepted candidate / injected |
| `acts-trk` `calo-island` | majority-matched truth of this class / in-acceptance truth of this class |

### Per-class purity

Fakes and ghosts carry no class, so the usual real/(real+fake) purity has no
per-class form. But two contaminations ARE class-attributable, and those are
what the per-class purity halves report:

| column | per-class purity | the shortfall is |
|---|---|---|
| `time` | `found / real_cands` | duplicate candidates claiming the same collision |
| `track` `calo` `trigger` | `found_x / x_ok` | the same duplicates, restricted to candidates passing that term |
| `gnn` | accepted candidates the GNN labels as this class whose window really holds this class / accepted candidates labelled as this class | class-ID errors: the GNN named a class absent from the candidate's window |
| `acts-trk` `calo-island` | `owned_by_credited / all_reconstructed` | tracks and clusters whose majority owner is NOT credited in-acceptance truth: another collision in the gate, a secondary, or a particle outside acceptance |

> Note what this purity is **not**. Every association carries a normalized
> hit fraction and one row per contributing particle, so "has an owner with
> weight > 0.5" is satisfied by essentially every track in a gated child
> event -- that ratio is 100% by construction and measures nothing. The
> denominator here is therefore ALL reconstructed objects, and the numerator
> only those owned by truth the candidate is credited with.
>
> Before per-child cluster gating (2026-10), every child carried the clusters
> of ALL the frame's candidates -- the coincidence filter's union over ~40
> candidates per 2 us frame, ~95% of them more than 50 ns from the child's own
> t0 -- which put this purity near 1%. Each child now keeps only the clusters
> in its own window, so the figure reads as genuine cluster contamination.
>
> The calo-island efficiency, in turn, is limited by cluster timing. On one
> held-out gold-coating file, scanning the cluster window
> (`eventbuilder:calcoincidence:nsigma`) gives efficiency/purity 12.7/8.6 %
> at 3 sigma (the default), 15.7/4.7 % at 10 sigma, and 45.3/0.9 % with every
> cluster of the frame kept: most clusters of a credited collision lie more
> than 10 sigma from the candidate t0. That points at the cluster time or its
> timeError, not at the gate.

The `TOTAL` row instead uses the conventional definitions -- real/(real+fake)
for the trigger stages, majority/all for ACTS -- because at that level fakes
and ghosts do count. The two are different quantities; do not read a class row
and the TOTAL row as the same measurement.

### GNN gate and veto

The bracketed values of `acts-trk` and `calo-island` are what reconstruction
keeps after the gate. Fake candidates and their tracks and clusters leave the
purity denominator, so purity rises; truth carried only by a rejected
candidate is lost, so efficiency can only fall (the denominator stays all
in-acceptance truth). Without a per-candidate model the cells are plain pairs.

`-Peventbuilder:candidate_gnn:veto=1` makes the gate act: a candidate the GNN
rejects is neither written by the PODIO writer nor reconstructed by the
benchmark, so no tracking or clustering factory runs for it. Its truth still
counts in the efficiency denominators. The `acts-trk` / `calo-island` cells
then hold the accepted candidates only, without brackets, and the footer's
`gnn gate` row says `veto on`. The veto cannot be undone without rerunning;
with it off, the same numbers come out of one run, in brackets.

Measured on the 10 held-out gold-coating files (42,735 candidates, 24 threads,
profiler on, candidate-gnn-20261009-gated-slot3): wall time 1044 s with the
veto off and 965 s with it on; 15,170 of the 42,735 children written. The GNN
itself is 89-90 % of the CPU time (about 170 ms per candidate), ACTS tracking
about 4 ms per candidate, so the veto saves 8 % here. It pays off more when the
downstream reconstruction per candidate costs more than the GNN.

### GNN rows under the table

In the `FAKE-ACCEPT` row, the `gnn` cell is accepted fakes / fake candidates
(lower is better). The PDF footer then adds the gate's own decision and what
the model says about each accepted candidate. The class argmax is taken over
the physics classes only (`probs[1..]`).

| row | value | definition |
|---|---|---|
| `gnn gate` | `P(fake) < threshold` | share of real candidates accepted, and share of fake candidates accepted |
| `gnn real/fake` | accuracy | (real accepted + fakes rejected) / all scored candidates |
| `gnn class ID` | accuracy | accepted real candidates whose predicted class is the candidate's primary class (its own, earliest collision) |
| `seg reject` | recall, purity | per-hit `reject` label: machine background, secondaries, and hits of collisions the candidate is not credited with |
| `seg slot` | pooled recall | hits of credited collisions assigned their own slot; slots are numbered by time rank within the candidate |
| `seg pile-up` | fraction | candidates with two or more credited collisions in which every collision's hits are mostly on its own slot |

The per-hit truth follows sro-gnn's training labels: a calorimeter cell with
several contributions takes the majority, ties go to a slot and then to the
earlier one, and corrupt statuses are not scored. `seg` rows cover only accepted
candidates whose hit count matches the model's output.


## Denominators## Denominators

- **Tracking** — stable charged MC with `pt > eventbuilder:findable:pt_min` and
  `|eta| < eventbuilder:findable:eta_abs`, mirroring the eventbuilder's own
  "findable" definition so the two agree.
- **Calorimetry** — stable neutral MC (neutrinos excluded), `|eta| < 4.0`, and
  `E > 50 MeV` for `|eta| < 1` else `30 MeV` — the Yellow Report coverage and
  minimum detectable photon energy. Targets are **angularly grouped** by
  union-find at `dR < eventbuilder:benchmark:calo_dr`: two photons merged into
  one shower cannot be resolved separately by any clustering algorithm, so
  counting them as two targets would cap efficiency below 100% even for
  perfect reconstruction.
- **Injected collisions** — frame `MCParticles` with a stable physics status,
  deduplicated by `(class, time)` within the frame's own `dt`, the same rule
  `EventBuilder_factory`'s `collision_times` loop uses.

## Standalone mode

Pointing the plugin at an already-written file works:

```sh
eicrecon -Pplugins=eventbuilder_trigger existing.eicrecon.root
```

`JEventSourcePODIO` inserts every stored collection, and JANA reuses the
matching factory's empty databundle rather than clashing, so the written
children replay as PhysicsEvents. The plugin detects the absence of a
Timeslice parent and stamps the header **`standalone (reduced denominators)`** —
in this mode the blind spot described above returns, because zero-candidate
frames were never written. STAGE 3 columns render `--` for any association
collection that was not in `podio:output_collections`.

## Why the position residual is decomposed

Do NOT use the 3D `|rec - sim|` magnitude as a tracker position resolution.
The barrel readout is a `CylindricalGridPhiZ` pinned to a FIXED radius per
segmentation -- and a module stacks several of them (`InnerPhi` at
`R - MMThinGap`, `InnerZ` at `R + MMThinGap`, `BotRad`/`TopRad` further out).
Every rec hit is therefore projected onto one of those cylinders while its sim
hit sits at its true radius, so the radial residual is QUANTIZED: measured on
both barrel MPGDs it is three discrete spikes at -1.5, 0 and +1.5 mm.

Folded into a 3D magnitude that geometry masquerades as a resolution tail. It
inflated `MPGDBarrel` to 0.32 mm and `OuterMPGDBarrel` to 0.54 mm -- a 1.7x
disagreement between two layers that are built the same way. Split out, both
read 0.26 mm and agree to better than 1%.

So `space_*` is the in-plane component (the reconstruction resolution) and
`radial_*` is kept as its own histogram, where the quantization is visible for
what it is.

## Resolutions

With `-Phistsfile=<file>` the plugin also books per-detector, per-class
residuals under `benchmark_eventbuilder/`. Each is a TH2 with the physics class
on the y axis (labelled bins), so a 19-detector x 26-class breakdown is 19
objects, and one class is a `ProjectionX` on a named bin.

| histogram | quantity | detectors |
|---|---|---|
| `time_<det>` | `t_hit - t0` [ns] | 10 trackers + 9 calo systems |
| `space_<det>` | `\|rec - sim\|` [mm] | trackers (needs `truth:simhits=1`, the default) |
| `space_<calo>` | `dR(cluster, MC)` | calo — angular, not metric |
| `energy_<calo>` | `(E_rec - E_MC) / E_MC` | calo |

### Reproducibility

The table is deterministic across thread counts, and the event builder now
enforces that rather than merely aspiring to it. Three mechanisms, all in the
eventbuilder plugin (not this benchmark):

1. **The STAGE 3 tap tracks frames as a set.** Children of different frames
   interleave across workers, and guarding per-frame work with "is this the
   frame I saw last?" both double-processed frames whose children arrived in
   two bursts and fabricated the old BLIND count from arrival-order gaps
   (20 and 26 on two identical 4-thread runs; 0 is the truth).

2. **Cross-frame recovery resolves on facts, never on a clock.**
   TimesliceBuffer_service::fetch distinguishes Present / Absent / Timeout.
   Absent is a fact (frame evicted, or a new input file began -- the
   generation counter). Timeout mid-stream is a HARD ERROR: rather than
   silently emitting a candidate whose recovered hits depend on machine load,
   the job dies with an explicit message. At the old silent 2 s timeout the
   MCParticle content of 109 of 391 child events changed between a 1-thread
   and a 4-thread run of identical input.

3. **Configurations that cannot satisfy the above refuse to run.**
   forward_frames > 0 requires enough workers that the next frame's
   time-alignment (which produces the deposit) reliably leads the unfold that
   consumes it; below that, the job errors out at configuration time instead
   of quietly computing different physics. Set
   eventbuilder:unfolder:forward_frames=0 explicitly if single-threaded
   running matters more than late-tail recovery.

With jana:nevents set, fetches beyond the limit are skipped by configuration,
so the stream tail never rides a timeout either.

### The `time` column is a SENSOR resolution

`time` fits `t_rec + |r|/c - t_sim`: the reconstructed hit time with the
event builder's propagation correction undone, against the sim hit's own time.
Both corrections are needed, and getting either wrong is what made this column
read `--` for TOF for a long time.

**Why undo `|r|/c`.** The rec hits reaching the child are TIME-ALIGNED --
`TimeAlignment_factory::correct()` subtracts `|r|/c`, the straight-line beta=1
propagation time, so hits of one collision share a common time. Comparing an
aligned hit with an unaligned sim hit measures that correction, not the sensor:
-2.95 ns on TOFBarrel, -6.35 ns on TOFEndcap, tracking flight path exactly
(tight at the fixed-z endcap, spread across the barrel's z range).

**Why not reference the collision time.** `t_hit - t_MC` on an aligned hit is
`TOF - |r|/c` -- how well the straight-line beta=1 assumption recovers t0. That
is a real quantity, but it is one-sided and a few ns wide, dominated by track
curvature in the 1.7 T field and by beta<1. There is no Gaussian core, and the
fit correctly declines rather than reporting that spread as a resolution.

Verified from the digitiser's own debug output
(`-PBTOF:TOFBarrelRawHitFrame:LogLevel=debug`), per cellID:

| check | result |
|---|---|
| `hit_time_stamp - sim_time*1000` | median **1.6 ps**, p16/p84 -20.7/+27.2 ps -- exactly the configured 25 ps smear |
| child `SimHits.time` vs the time the digitiser saw | **0.0000 ns** -- exact |
| child `RecHits.time` vs the raw timestamp | **-2.53 ns** -- the alignment correction |

So the digitisation is faithful and the sim hits are copied exactly; the whole
discrepancy was the propagation correction.

**Cost:** the residual needs a sim hit, and only hits whose MCParticle passes
the `mc_time_window` gate carry one (~12% for TOF, by design -- see
`eventbuilder.cc`). So the `entries` count for a tracker row is that subset,
not every labelled hit.

**The fit is validated against a known answer.** TOFBarrel's residual is a
pure digitisation smear of a configured 25 ps, so that row has ground truth,
and `fitCore` returns **22.5 ps** on 469 entries. It is the only row in this
table whose correct value is known independently, which makes it the one worth
re-checking after any change to the fit.

Getting there needed a fix to `fitCore` itself: it used to fit `gaus(0)+gaus(3)`
over the full axis and report whichever component came out narrower. On a clean
single Gaussian those two are degenerate -- the fit parks a narrow spike on the
top bins, lets the broad one absorb the rest, and reports the spike (TOFBarrel
came back as 9.78 ps, B0Tracker as 0.825 ns, ten times better than its silicon
siblings). It is now a single Gaussian iterated over +-2.5 sigma of the peak,
which rejects the coincidence-gate tails by not fitting them rather than by
absorbing them into a second component.

TOFEndcap still reads `--`: 179 entries against fitCore's 200 minimum.

### Time reference

Residuals are measured against **`weights[MC_T]`, the true collision time**, not
against `t0`. `t0` is the inverse-variance weighted mean of the very TOF/MPGD
hits being measured, so a `t0`-referenced residual is correlated with its own
reference and collapses toward zero when one precise hit dominates the
weighting. Fakes matched no collision and have no truth time, so they are
skipped. Note this makes the width a *system* resolution: it includes
flight-path spread and any per-layer offset the r/c alignment left behind, not
sensor jitter alone.

### TOF: two chains, two rows

TOF is digitized twice, and the table reports both:

| row | collections | what it measures |
|---|---|---|
| `TOFBarrel` / `TOFEndcap` | `*RecHits` + `*RawHitLinks` | the plain one-hit-per-deposit chain — the GNN's per-hit truth |
| `TOFBarrelShared` / `TOFEndcapShared` | `*ClusterHits` (Measurement2D) + `*SharedRawHitLinks` | the charge-sharing chain ACTS consumes, via `SiliconChargeSharing` -> `LGADHitClustering` |

They are not interchangeable: measured on the same data the plain chain gives a
3.5 mm position residual (deposit-to-rechit along the strip) and the Shared
chain 14 um (the pad resolution). `tracking.cc` makes the same distinction --
its `CentralTrackingRawHitLinks` collector takes `*SharedRawHitLinks` for TOF
and `*RawHitLinks` for everything else.

The class label is taken **per hit** on the tracker side, from the
`RawHitLinks` weight (`generatorStatus + slot*1e6`), so a hit is attributed to
the collision that produced it rather than to whatever mix its candidate was
credited with. On the calo side it comes from the matched MC particle's own
status.

> Read the time widths with care: the gated hits only span the candidate's own
> window (`dt = nsigma*sqrt(2)*max sigma`, tens of ns), so the RMS is
> gate-limited and is **not** the intrinsic detector resolution. Fit the core
> peak for that. Likewise the calo energy residual compares cluster energy
> against the full MC particle energy, with no sampling-fraction or
> containment correction applied.

Nothing is booked unless `histsfile` is set, so the default run pays nothing.

## PDF report

`-Peventbuilder:benchmark:pdf=<file>` writes a multi-page report:

1. title, headline efficiency/purity, run summary, generation time
2. software provenance (ROOT, JANA2, podio, EDM4eic, compiler) and detector config
3. per-class efficiency as a traffic-light bar chart, annotated with `(found/injected)`
4. fitted resolution per subsystem
5. the statistical table verbatim
6. residual plots, grouped by detector, four per page
7. pages contributed by factories (below)

The plots are booked in memory when only a PDF is asked for, so no ROOT file
is written unless `-Phistsfile` is also given.

### Pages contributed by factories

A factory can put its own plots in the report without the benchmark knowing
anything about it. The contract is `services/eventbuilder/ReportItems_service.h`:
plain data, provided by both the `eventbuilder` and this plugin. The factory
publishes; the benchmark draws whatever it finds.

- **Curve**: a named series y(x), with page, plot title, axis titles and
  legend entry. Curves with the same page share a page (six plots a page);
  curves with the same plot share axes.
- **Classifier**: a per-candidate categorical output, given as a collection
  name (`edm4hep::EventHeader`, first element's weights), the offset of the
  first score and the label names. For every scored candidate the benchmark
  adds its own truth label against the argmax of the declared scores. That
  truth label is `fake` for a candidate credited with no collision, and the
  class of the candidate's own collision otherwise. The result is drawn as a
  row-normalised migration matrix. Labels are matched by name, so a
  classifier whose labels are the `TruthClassLabels.h` class names plus
  `fake` gets a square matrix.

`CandidateGNN_factory` uses both. It declares `CandidateGNNScores` as a
classifier over `fake` and the 26 classes. It also publishes six training
curves from its sro-gnn `history.json`: loss, class accuracy, class macro F1,
segmentation accuracy, segmentation macro F1 and multiplicity MAE. The
history file is set with `eventbuilder:candidate_gnn:history`; by default it
is the model path with `.onnx` replaced by `.history.json`, if that file
exists.

## Parameters

| parameter | default | meaning |
|---|---|---|
| `eventbuilder:benchmark:report_every` | `250` | interim table every N frames; `0` = final only |
| `eventbuilder:benchmark:stage3` | `1` | score ACTS + calo |
| `eventbuilder:benchmark:frame_ns` | `2000` | frame length, for fakes/frame → Hz |
| `eventbuilder:benchmark:calo_dr` | `0.05` | neutral truth-group merge radius |
| `eventbuilder:benchmark:csv` | *(empty)* | write the final table as CSV |
| `eventbuilder:benchmark:pdf` | *(empty)* | write the PDF report to this path |
| `eventbuilder:benchmark:profile` | `0` | per-factory and per-class timing pages |

`profile` is off by default because it needs JANA's `RECORD_CALL_STACK`, which
slows reconstruction enough to distort the very `processing` row it sits next
to (642 -> 890 ms/frame on the reference sample). Turn it on when the question
is *which factory is slow*, not *how fast is the job*.

## The residual pages

One pad per detector and quantity, real candidates filled and fake candidates
overlaid as a dashed outline. The two are **disjoint** samples of very
different size -- fakes outnumber real candidates about two to one -- so the
fake is scaled to the real's area over the visible window and only the
*shapes* are comparable.

The fit follows the shape rather than being assumed:

| shape | test | reported |
|---|---|---|
| peaked, symmetric | default | double Gaussian; `mu`, `sigma` of the core |
| flat-topped | excess kurtosis < -0.4 | `RMS`, and the half-width `sqrt(3)*RMS` a uniform implies |
| one-sided tail (calorimeter t, E) | column model `c` | Crystal Ball |
| positive definite (`dR`) | axis starts at 0 | 68% containment radius |

The flat-top branch exists because a segmented sensor with centroid readout
gives a residual **uniform over the pitch**, not Gaussian: a uniform has
excess kurtosis exactly -1.2, and TOFEndcap `dx`/`dy` measure -1.16 and -1.24.
Fitting a Gaussian core to a box reports a number that means nothing.

## Conventions

Class table, `generatorStatus` decode, and all weight indices come from
[`TruthClassLabels.h`](../../../factories/eventbuilder/TruthClassLabels.h) —
the single in-repo source, so this plugin cannot drift from the factory that
writes the weights. See `src/factories/eventbuilder/README.md` for the prose.
