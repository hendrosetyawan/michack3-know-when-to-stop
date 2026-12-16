# Know when to stop: carbide area fraction with a calibrated stop rule

Microscopy Hackathon 3, challenge 3.19 ("Know when to stop"). For each region of a
high-chromium cast iron, the method measures the eutectic-carbide area fraction,
attaches an error bound, and decides whether to **accept**, **request another view**
(BSE high dwell, SE low dwell, SE high dwell) or **abstain**. Evaluation uses the
starter's three specimen-held-out folds and its label-free observation replay.

Only the starter's 48-image subset is used (12 regions × 4 views, Helios NanoLab,
10 kV). No other images from the full dataset were added.

## Two methods, reported in the order they were built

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

## Files

| File | Purpose |
|---|---|
| `solution/know_when_to_stop.py` | v1 measurement, bound, calibration and stop rule |
| `solution/evaluate.py` | v1 evaluation over the three folds, controls, outputs |
| `solution/v2_unet.py` | v2 U-Net, augmentation, novelty, calibration, stop rule |
| `solution/evaluate_v2.py` | v2 evaluation (same protocol and outputs) |
| `solution/stop_rules_v2.py` | post-hoc early-abstention and one-standard-error rules |
| `solution/make_figures.py` | error–cost, error–coverage, bound–error and example figures |
| `solution/results*/` | `summary.json`, `roi_results.csv`, per-view-set tables, figures |

## Data and licences

Data: HCCI SEM dataset v1, Zenodo record 21931379 (Bachmann, Stiefel, Müller,
Mücklich), CC BY 4.0, via the starter's 48-image subset and central 1024 × 1024 crop.
No image or label files are stored in this repository; the example figures show
crops of the dataset images under the same licence. Starter code:
DL4EM/michack3-reliable-sem (MIT), used unmodified as a dependency.

Code in this repository: MIT licence, see `LICENSE`.
