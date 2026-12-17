# Know when to stop: carbide area fraction with a calibrated stop rule

Microscopy Hackathon 3, challenge 3.19 ("Know when to stop"). For each region of a
high-chromium cast iron, the method measures the eutectic-carbide area fraction,
attaches an error bound, and decides whether to **accept**, **request another view**
(BSE high dwell, SE low dwell, SE high dwell) or **abstain**. Evaluation uses the
starter's three specimen-held-out folds and its label-free observation replay.

All methods are trained and tested on the starter's 48-image subset (12 regions × 4
views, Helios NanoLab, 10 kV), except the v3 check, which also trains on the rest of the
full dataset (listed in `solution/results_v3/extras_index.json`).

## Recommended method (v4) and headline result

**Measurement.** A U-Net whose ResNet-50 encoder was pretrained on 110k microscopy
images (MicroNet; Stuckner et al., npj Comput Mater 2022; weights MIT licence), taking
all acquired views plus "acquired" flags, trained with random view dropout, intensity
augmentation, random convolutions (RandConv) and random rescaling. Five seeds; the
estimate is their mean and their disagreement u is the uncertainty signal.
**Decision.** A specimen-aware error model, e = specimen bias + s·u·noise, fitted only on
training specimens (a model trained on one training specimen measuring the other), gives
P(|error| ≤ tolerance) on a new specimen. An exact dynamic program over the 8 view
subsets decides to accept (P ≥ 0.8), buy the next view (cost-weighted), or abstain.
**Selection.** Arm C was chosen among three pretrained variants and v2 by a rule fixed
before any v4 run (`solution/V4_PLAN.md`): lowest cross-specimen error on training rows.
All of this is post-hoc (see "Honesty notes"); v1 is the pre-registered method.

12 held-out regions (3 specimen-held-out folds), MAE in percentage points, cost per
region in units of one low-dwell BSE image (dwell × pixels):

| Policy | MAE (pp) | Accepted | Wrong stops | Cost |
|---|---:|---:|---:|---:|
| Starter: training mean / Otsu always high | 14.26 / 14.41 | 12 | – | 1× / 26× |
| v4: BSE low only | 11.9 | 12 | – | 1× |
| v4: SE low for a random 2 of 4 regions per fold (20 draws) | 9.3 (7.1–12.2) | 12 | – | 1.5× |
| v4: SE low for the 2 of 4 regions the seeds disagree on most | 7.1 | 12 | – | 1.5× |
| **v4: BSE low + SE low** | **5.7** | 12 | – | **2×** |
| v4: all four views | 5.0 | 12 | – | 52× |
| **v4 stop rule, tolerance 10 pp** | **1.0 (accepted)** | **5** | **0** | **1.6×** |
| v4 stop rule, tolerance 7.5 pp | 0.9 (accepted) | 3 | 0 | 1.5× |
| v4 stop rule, tolerance 5 pp | – (abstains on all) | 0 | 0 | 1× |
| v2 stop rule as first submitted, 10 pp (for comparison) | 6.4 (accepted) | 2 | 1 over 5 pp | 44× |

- **Buy the cheap SE view, not high dwell.** SE low at 2× cost takes the error from 11.9
  to 5.7 pp; the two high-dwell views (another 50×) only reach 5.0. Giving SE low to the
  regions where the seeds disagree most beats random allocation at the same budget in
  20 of 20 draws (2 of 4 regions per fold; 17 of 20 at 3 of 4).
- **At 10 pp the rule accepts 5 of 12 regions with no wrong stop**, all on the two
  heat-treated specimens, including v2's worst region (Q980_0h_WC_Detail_Vilella, v2
  error 26 pp, now 2.3 pp). Every as-cast region is abstained on; with BSE low + SE low
  their errors range from 0.6 to 29 pp (mean 12 pp).
- **5 pp cannot be certified, and the model says why.** In two of the three folds the
  fitted spread of the bias between specimens is 4.3–4.7 pp (posterior mean). With that
  bias alone, even a perfectly repeatable measurement has less than an 80 % chance of
  landing within 5 pp on a new specimen. In the third fold (as-cast held out, 2.0 pp)
  the seeds disagree too much to accept. Seed disagreement tracks the error (Spearman
  0.71 over 96 held-out measurements), but it cannot see a bias that all seeds share.
- `solution/decision_trace.ipynb` replays every decision step (views, estimate, u,
  P(good), cost, action) from the saved results in about a minute on a CPU.

## How we got here: v1 and v2, reported in the order they were built

| | v1, pre-registered | v2, post-hoc |
|---|---|---|
| Measurement | LightGBM pixel classifier on multiscale intensity/texture features, one model per view set | U-Net on all acquired views (half resolution, 4-flip test-time augmentation), random view dropout, strong intensity augmentation incl. random BSE inversion |
| Error bound | Split-conformal (80 %) on a score from bag disagreement, boundary band and view-subset spread, cross-fitted between the two training specimens | Same idea; score = linear fit (NNLS) of novelty, TTA spread, band and subset spread; calibration rows from cross-specimen *and* spatial (top/bottom half) hold-outs |
| Stop rule | Start with BSE low dwell; accept when bound ≤ tolerance; otherwise buy the next view in a learned order (error reduction per unit cost); abstain if no view is left | Same |
| Status | Designed and frozen before any held-out result was seen | Designed **after** seeing v1's held-out results and images (see "Honesty notes") |

## Results (12 held-out regions, tolerance 5 pp unless stated)

MAE in percentage points of area fraction; cost = mean dwell µs × pixels per region
(BSE low alone = 4.2e5).

| Policy | MAE (pp) | Coverage | Cost |
|---|---:|---:|---:|
| Starter, training mean | 14.3 | 1.00 | 4.2e5 |
| Starter, Otsu always low / always high | 15.7 / 14.4 | 1.00 | 4.2e5 / 1.1e7 |
| Starter, Otsu quality gate with abstention | 35.3 | 0.33 | 5.7e6 |
| v1, BSE low only | 16.7 | 1.00 | 4.2e5 |
| v1, all four views | 13.8 | 1.00 | 2.2e7 |
| v1, stop rule at 5 pp | (abstains on all) | 0.00 | 2.2e7 |
| v1, stop rule at 10 pp | 32.1 (both accepts wrong) | 0.17 | 1.9e7 |
| **v2, BSE low + SE low** | **10.4** | 1.00 | **8.4e5** |
| v2, all four views | 10.3 | 1.00 | 2.2e7 |
| v2, BSE low only | 25.2 | 1.00 | 4.2e5 |
| v2, stop rule at 5 pp | (abstains on all) | 0.00 | 2.2e7 |
| v2, stop rule at 10 pp | 6.4 (1 of 2 accepts > 5 pp) | 0.17 | 1.8e7 |
| v2 + early abstention at 10 pp (post-hoc) | 6.4 | 0.17 | 5.6e5 |

Bound check over all 96 held-out (region, view set) measurements:

| | Within bound (nominal 80 %) | Spearman bound vs error |
|---|---:|---:|
| v1 | 79 % | 0.19 (p = 0.07) |
| v2 | 76 % | 0.28 (p = 0.005) |

### What the numbers say

1. **Nothing can be certified at 5 pp on a new specimen.** Even v2 with all four views
   misses 5 pp on 8 of 12 regions. Both stop rules abstain on every region at 5 pp, and
   that decision is correct. The bounds are roughly calibrated (76–79 % within an 80 %
   bound) but wide.
2. **The cheap SE view is the one worth buying.** In v2, adding SE low dwell (2× the
   base cost) brings MAE from 25.2 to 10.4 pp. Adding both high-dwell views on top (52×
   the base cost) brings it to 10.3. The training-only calibration rows show the same
   pattern before any held-out label is used (training cross-specimen error, BSE low
   → +SE low: 25 → 5, 23 → 11, 21 → 11 pp per fold).
3. **The original stop rule keeps buying views it cannot use.** When the bound stays
   above tolerance it walks the whole view order, so it pays the full cost and then
   abstains. A post-hoc fix (`stop_rules_v2.py`) predicts from training rows whether any
   remaining view can bring the bound under tolerance and abstains straight away if
   not. At 5 and 10 pp it makes the same decisions at 52× and 33× lower cost; at
   looser tolerances it accepts fewer regions than the original rule. A second
   post-hoc rule, picking each fold's view set with Breiman's one-standard-error rule
   on training errors, did worse (MAE 11.8 pp at 27× cost).
4. **v1's confident error is fixed, a different one remains.** v1 put AsCast_Detail_Nital
   at 4 % carbide with a bound of 7.8 pp; the reference is 62 %. It had labelled the dark
   etched boundaries as carbide. v2 gets 64 % (error 2.4 pp, accepted at 10 pp). v2's
   worst case is Q980_0h_WC_Detail_Vilella: large blocky carbides whose edges are
   traced but whose interiors are missed (all four views: error 26 pp with bound 18 pp,
   IoU 0.05).
5. **v2 trades BSE-only accuracy for cross-specimen accuracy.** Random BSE inversion
   makes BSE-only input ambiguous: on Q980_9h_AC, BSE-only error is 45 pp (77 pp with
   both BSE views), falling to 5–9 pp once any SE view is added. The bound flags this
   (BSE-only bounds 43–59 pp there). With all four views the bounds on Q980_9h_AC are too wide
   (39–49 pp at errors of 0.5–13 pp), so good measurements there are abstained on.
6. **The embedding novelty score did not help** (Spearman with error 0.07).

## Follow-up checks on a GPU (post-hoc): seeds, the full dataset, an ensemble

Run after everything above, with the plan written down first (`solution/V3_PLAN.md`).
Each variant was run with five seeds; every seed retrains the calibration models and the
final model. One v3 seed took about 16 min alone on an RTX 6000; the five v2 seeds
shared one A100 for 32 min.

- **v2, 5 seeds:** v2 exactly as above; only the random seed changes.
- **v3:** v2 unchanged, but every model trains on all labelled SE/BSE images of its two
  training specimens in the full HCCI dataset. Those are 137 acquisition groups from four
  microscopes (Helios NanoLab, Helios G4 PFIB, Zeiss Gemini, VEGA3), at 5, 10 and 20 kV, as
  full frames. Every image of the held-out specimen is excluded, from every microscope.
  The calibration targets, the novelty references and the test regions stay on the
  starter crops.
- **Ensemble:** the mean of the five seeds' fractions. The bound adds the seeds'
  disagreement (SD) as a fourth signal and is fitted on training rows only.

| MAE (pp), mean ± SD over 5 seeds | v2, 5 seeds | v3, 5 seeds | v2 ensemble | v3 ensemble |
|---|---:|---:|---:|---:|
| BSE low only | 25.8 ± 12.1 | 29.6 ± 3.6 | 21.0 | 29.4 |
| BSE low + SE low | 8.1 ± 1.3 | 9.1 ± 2.1 | 7.0 | 8.7 |
| All four views | 6.3 ± 1.8 | 9.2 ± 1.7 | 5.8 | 8.4 |
| Stop rule at 5 pp: coverage | 0 in every run | 0 in every run | 0.08 (1 region, wrong) | 0 |
| Stop rule at 10 pp: coverage (MAE) | 0.18 ± 0.20 (5.8) | 0.08 ± 0.12 (14.4) | 0.50 (5.9) | 0 |
| Within bound (nominal 80 %) | 83 ± 3 % | 80 ± 5 % | 85 % | 80 % |
| Spearman bound vs error | 0.19 ± 0.13 | 0.38 ± 0.07 | 0.47 | 0.49 |

1. **The full dataset does not help.** It turned out to hold no new regions. Every
   acquisition of a region, on every microscope and at every voltage, is registered onto
   the same frame as the starter's Helios NanoLab images and shares one mask. So v3 adds
   microscopes, voltages and the area around the starter's central crop, but each fold
   still learns from the same 8 regions of 2 specimens. v3 is less accurate with all four
   views (9.2 vs 6.3 pp). Its bound ranks errors better (0.38 vs 0.19) but is so wide that
   v3 rarely accepts anything. v2's errors come from differences between specimens, not
   from a lack of imaging conditions.
2. **v2's conclusions hold, but its single-run numbers depend on the seed.** All 10 runs
   abstain on every region at 5 pp. The fixed-view errors move with the seed: BSE low
   only 14–43 pp, BSE low + SE low 6.7–10.1 pp, all four views 3.4–8.3 pp. The run
   reported above (10.4 and 10.3 pp, on an M1) sits at the high end. Seed 0 on CUDA does
   not reproduce it exactly, because GPU arithmetic differs.
3. **Seed disagreement is the most useful warning signal found.** Across the 96
   held-out v2 measurements, the SD of the five seeds' fractions has a Spearman
   correlation of 0.52 with the error. For v3 it is only 0.09. The v2 ensemble's stop rule at 10 pp accepts
   6 of 12 regions (MAE 5.9 pp), where a single seed accepts 18 % on average. It is not
   safe yet. Two of the six accepted regions miss 10 pp: AsCast_Overview_Nital by 13.3 pp
   and AsCast_Overview_Vilella by 10.8 pp. At 5 pp the only region it accepts is
   AsCast_Overview_Nital, which is a wrong stop.

## v4: a microscopy-pretrained encoder and a specimen-aware stop rule (post-hoc)

Planned in `solution/V4_PLAN.md` before any v4 run (amendments, made before any v4
result, are listed there). Three arms, five seeds each, everything else as v2: A,
MicroNet ResNet-50; B, ImageNet→MicroNet ResNet-50; C, A plus RandConv and random
rescaling. Full table: `solution/results_v4/table_v4.md`.

| | Selection score (training only) | BSE low | BSE low + SE low | All four | Ensemble stop rule at 10 pp |
|---|---:|---:|---:|---:|---|
| v2 | 11.09 | 25.8 ± 12.1 | 8.1 ± 1.3 | 6.3 ± 1.8 | 2/12 accepted, 1 wrong |
| A | 10.09 | 10.2 ± 2.7 | 8.0 ± 1.2 | 7.8 ± 1.7 | 5/12, 0 wrong |
| B | 9.26 | 5.1 ± 0.7 | 7.5 ± 1.1 | 13.8 ± 3.6 | 9/12, 0 wrong |
| **C (selected)** | **9.14** | 12.7 ± 4.7 | 6.5 ± 1.4 | 5.6 ± 1.8 | 5/12, 0 wrong |

Held-out MAE in pp, mean ± SD over 5 seeds; the last column uses the 5-seed ensemble
and the v4 decision layer.

1. **Pretraining fixes the two heat-treated specimens, not the as-cast one.** Held out,
   Q980_0h_WC drops from 9.4 pp (v2, BSE low + SE low) to 1.5–2.4 pp with any pretrained
   arm. AsCast gets worse once SE views are added (all four views: 11–31 pp). Held out,
   it is learned from the two heat-treated specimens only, whose SE contrast apparently
   does not carry over to the as-cast structure.
2. **B looks better than the selected C on held-out data, but was not selected.** B is
   the most accurate with BSE low alone (5.1 pp) and accepts 9 of 12 regions at 10 pp
   without a wrong stop. It is also the worst with all four views (13.8 pp, AsCast
   31 pp). The training-only scores of B and C differ by 0.12 pp, well inside seed noise,
   so picking B now would be choosing on the test set. B needs a new specimen to confirm.
3. **The new decision layer removes most wrong stops.** On the ensembles, the
   specimen-aware rule makes no wrong stop at 10 pp for any pretrained arm and one at
   7.5 pp (arm A). The per-seed v2 rule run on the same models makes more (C: 3 wrong in
   38 accepts at 10 pp over 5 seeds; A: 9 in 38).
4. **What failed.** Conformal selection (Benjamini–Hochberg on conformal p-values, Jin &
   Candès 2023) picked wrong regions under specimen shift (C, BSE low + SE low, 5 pp:
   3 of 4 selections wrong): its guarantee assumes calibration and test specimens are
   exchangeable. The specimen-level conformal bound covers every held-out measurement
   but is too wide to act on.

## Honesty notes

- v1 is the pre-registered method; its result is negative and is reported unchanged.
- v2 was designed after looking at v1's held-out errors and images. The BSE inversion
  came from seeing v1 label etched boundaries as carbide in AsCast, and the two-source
  calibration from seeing that v1's training signals ranked held-out errors poorly. No
  held-out *label* is used for training or calibration in any fold, but the design
  choices saw the test set. v2 and the early-abstention rule are therefore post-hoc
  and would need a fresh specimen to confirm.
- A first explanation for the inversion ("BSE contrast flips between specimens") was
  checked and is wrong: carbide is darker than the matrix in BSE in all 12 regions
  (mean normalized difference −0.18 to −0.34). The inversion is an augmentation choice.
- Three specimens and 12 regions are very little. One region changes coverage by 0.08.
- The reference masks are approximate. Cost is the starter's dwell × pixels proxy, not
  instrument time or dose.
- v2 IoU is computed at half resolution, so it is not comparable with v1 IoU.
- The follow-up checks (seeds, v3, ensemble) are post-hoc too. One change was made to
  the v3 plan before any v3 result existed. The first data preparation rescaled the
  other microscopes' images by their metadata pixel size; that was removed once the
  frames turned out to be registered. A v3 job started on the first data was cancelled
  before it produced results (see the amendment in `V3_PLAN.md`).
- v4 is post-hoc as well. Its arms, the selection rule and the decision-layer defaults
  were committed before any v4 run; the decision layer was built on the v2 ensemble,
  whose held-out numbers were known, and two changes made then are listed in
  `V4_PLAN.md`. The decision rule replays from per-view-set tables and reads only the
  views already bought.
- The equal-budget random control in `summary.json` of v1–v3 shuffles all-four-view plans
  and is degenerate (all 20 seeds equal). `controls_v4.py` replaces it with partial-budget
  random upgrades.
- The training mean is quoted as the starter's 14.26 pp; v2's own table shows 14.29 pp
  because it averages half-resolution labels.

## Reproduce

Python 3.10+. Runs on an 8 GB laptop: v1 took 87 min on CPU, v2 106 min on an Apple
M1 GPU (MPS; CUDA or CPU also work, CPU is slower).

```bash
git clone https://github.com/hendrosetyawan/michack3-know-when-to-stop.git
cd michack3-know-when-to-stop
git clone https://github.com/DL4EM/michack3-reliable-sem.git starter
git -C starter checkout 9521d94
python -m pip install -r requirements.txt
(cd starter && PYTHONPATH=src python scripts/download_data.py)   # ~290 MiB
cd solution
python evaluate.py          # v1 -> results/
python evaluate_v2.py       # v2 -> results_v2/
python stop_rules_v2.py     # post-hoc stop rules on the saved v2 tables
python make_figures.py              # figures for v1
python make_figures.py results_v2   # figures for v2
```

The code expects the starter clone in `starter/` next to `solution/`.

Follow-up checks (GPU recommended; the full archive is 4.3 GB):

```bash
cd solution
curl -L -o HCCI.zip "https://zenodo.org/api/records/21931379/files/HCCI%20Dataset%20.zip/content"
python prepare_full.py HCCI.zip extras            # 137 extra regions, checks registration
for s in 0 1 2 3 4; do
  python evaluate_v3.py --variant v2 --seed $s --out results_v3/runs/v2_s$s
  python evaluate_v3.py --variant v3 --seed $s --extras extras --out results_v3/runs/v3_s$s
done
python aggregate_v3.py results_v3/runs results_v3  # seed mean ± SD and the ensembles
```

v4 (GPU; weights from huggingface.co/jstuckner, MIT licence):

```bash
cd solution
curl -L -o resnet50_micronet.pth https://huggingface.co/jstuckner/microscopy-resnet50-micronet/resolve/main/resnet50_micronet_weights.pth
for s in 0 1 2 3 4; do
  python evaluate_v3.py --variant v2 --seed $s --arch resnet50 --weights resnet50_micronet.pth --shift --out results_v4/runs/v4C_s$s
done
python decision_v4.py results_v4/runs/v4C_s[0-4] --out results_v4/decision_v4C_ensemble --tag v4C
python controls_v4.py results_v4/runs/v4C_s[0-4] --out results_v4/controls_v4C_ensemble
python table_v4.py
```

`solution/hprc/` has the Slurm scripts used on a GPU cluster (`run_v4.slurm` runs all
three arms as an array job). Set the account and the
Python environment in them before use.

## Files

| File | Purpose |
|---|---|
| `solution/know_when_to_stop.py` | v1 measurement, bound, calibration and stop rule |
| `solution/evaluate.py` | v1 evaluation over the three folds, controls, outputs |
| `solution/v2_unet.py` | v2 U-Net, augmentation, novelty, calibration, stop rule |
| `solution/evaluate_v2.py` | v2 evaluation (same protocol and outputs) |
| `solution/stop_rules_v2.py` | post-hoc early-abstention and one-standard-error rules |
| `solution/make_figures.py` | error–cost, error–coverage, bound–error and example figures |
| `solution/V3_PLAN.md` | plan for the follow-up checks, written before the runs |
| `solution/prepare_full.py` | full HCCI archive → extra training regions for v3 |
| `solution/evaluate_v3.py` | one seed of v2 or v3 (same protocol and outputs as v2) |
| `solution/aggregate_v3.py` | seed mean ± SD, ensembles, per-region table |
| `solution/hprc/` | Slurm job scripts for the follow-up checks |
| `solution/V4_PLAN.md` | v4 arms, selection rule and decision-layer defaults, written before the runs |
| `solution/v4_encoders.py` | MicroNet-pretrained ResNet-50 U-Net, RandConv and rescaling |
| `solution/decision_v4.py` | specimen-aware error model, exact dynamic program, conformal checks |
| `solution/controls_v4.py` | equal-budget random and informed upgrade controls |
| `solution/table_v4.py` | per-arm table (`results_v4/table_v4.md`) |
| `solution/decision_trace.ipynb` | replays the decision trace and the error–cost plot (CPU) |
| `solution/results*/` | `summary.json`, `roi_results.csv`, per-view-set tables, figures |
| `solution/results_v4/` | per-seed runs of arms A–C, decision layer and controls per arm |
| `solution/results_v3/` | `table_v3.md`, `summary_v3.json`, `per_region_v2_v3.csv`, one folder and log per seed run |

## Data and licences

Data: HCCI SEM dataset v1, Zenodo record 21931379 (Bachmann, Stiefel, Müller,
Mücklich), CC BY 4.0, via the starter's 48-image subset and central 1024 × 1024 crop;
the v3 check also reads the other images of the original archive.
No image or label files are stored in this repository; the example figures show
crops of the dataset images under the same licence. Starter code:
DL4EM/michack3-reliable-sem (MIT), used unmodified as a dependency.

Pretrained encoder weights: MicroNet ResNet-50 models from NASA's
pretrained-microscopy-models (Stuckner, Harder & Smith, npj Comput Mater 2022), MIT
licence, downloaded from huggingface.co/jstuckner; not stored here.

Code in this repository: MIT licence, see `LICENSE`.
