# Know when to stop: a calibrated stop rule for carbide area fraction

*Microscopy Hackathon 3, challenge 3.19. Starter 48-image subset, three specimen-held-out folds; one follow-up check also uses the full dataset.*

## Question

For each region of a high-chromium cast iron, measure the eutectic-carbide area
fraction from a low-dwell BSE image, attach an error bound, then accept, buy another
recorded view (BSE high dwell, SE low dwell, SE high dwell) or abstain. The bound has
to hold on a specimen the method has never seen.

## Method

Both versions share one decision rule: start with BSE low dwell, accept if the bound
is within tolerance, otherwise buy the next view in an order learned on the training
specimens (error reduction per unit cost), and abstain when no view is left. The bound
is a split-conformal 80 % quantile of |error| / score, where the score combines
label-free uncertainty signals. It is cross-fitted between the two training
specimens, so it measures error under specimen shift, not just pixel noise. Decisions
run through the starter's label-free `Replay`; held-out labels are used only for
scoring.

- **v1 (pre-registered).** LightGBM pixel classifier on multiscale intensity and texture
  features, one model per view set. Score = bag disagreement + boundary band +
  spread over view subsets.
- **v2 (post-hoc).** A U-Net that takes all acquired views (with "view acquired" flags),
  trained with random view dropout and strong intensity augmentation, including random
  inversion of the BSE channels. Score = NNLS fit of TTA spread, band, subset spread
  and an embedding novelty distance. Calibration rows from both cross-specimen and
  top/bottom-half spatial hold-outs.

## Results (12 held-out regions, MAE in percentage points)

| Policy | MAE | Coverage | Cost (×BSE low) |
|---|---:|---:|---:|
| Starter: training mean / Otsu always high | 14.3 / 14.4 | 1.00 | 1 / 26 |
| v1: all four views | 13.8 | 1.00 | 52 |
| v1: stop rule at 10 pp | 32.1 | 0.17 | 46 |
| v2: BSE low + SE low | **10.4** | 1.00 | **2** |
| v2: all four views | 10.3 | 1.00 | 52 |
| v2: stop rule at 10 pp | 6.4 | 0.17 | 44 |
| v2 + early abstention at 10 pp | 6.4 | 0.17 | 1.3 |

At the 5 pp tolerance both stop rules abstain on all 12 regions. Bounds held for 79 %
(v1) and 76 % (v2) of the 96 held-out measurements against 80 % nominal. Spearman
correlation between bound and error was 0.19 (v1, p = 0.07) and 0.28 (v2, p = 0.005).

![Error vs acquisition cost, v2](solution/results_v2/figures/error_vs_cost.png)

## Findings

1. **Abstaining at 5 pp is the right answer here.** The best v2 view set still misses
   5 pp on 8 of 12 new-specimen regions. The bounds are close to calibrated but wide,
   so both rules refuse. A rule that accepted at 5 pp would be wrong most of the time.
2. **Buy the cheap SE view, skip the high-dwell ones.** In v2, SE low dwell at 2× the
   base cost cuts MAE from 25.2 to 10.4 pp; both high-dwell views together (52×) reach
   10.3. The training cross-fit rows show the same thing before any held-out label is
   read (training error 25 → 5, 23 → 11, 21 → 11 pp per fold when SE low is added).
3. **The stop rule must also know when more views are hopeless.** As built, it paid
   52× and then abstained whenever the bound stayed high. Abstaining at once when the
   training rows predict that no remaining view can bring the bound under tolerance
   (post-hoc) gives the same decisions at 5 and 10 pp for 52× and 33× less cost, but
   accepts fewer regions at looser tolerances.
4. **Confident errors.** v1 reported 4 % carbide with a 7.8 pp bound on
   AsCast_Detail_Nital, where the reference is 62 %; it had labelled the dark etched
   boundaries as carbide. v2 gets 64 % there and accepts it at 10 pp. v2's worst region
   is Q980_0h_WC_Detail_Vilella: it traces the edges of large blocky carbides and misses
   their interiors (26 pp error, 18 pp bound).
5. **What did not work.** BSE inversion makes BSE-only input ambiguous: on Q980_9h_AC,
   BSE-only error is 45 pp (bound 43–59 pp, so it was flagged) until an SE view is
   added (5–9 pp). With all views, bounds there are too wide (39–49 pp at 0.5–13 pp
   error), so good measurements were rejected. The novelty score did not track error
   (Spearman 0.07).
6. **Follow-up (post-hoc, 5 seeds each, GPU).** All runs still abstain at 5 pp; v2's
   error varies by seed (all views 6.3 ± 1.8 pp). The full dataset (v3) did not help
   (9.2 ± 1.7 pp): its other images are the same 12 regions on other microscopes. Seed
   disagreement is the best warning signal (Spearman 0.52): a 5-seed ensemble accepts 6
   of 12 regions at 10 pp (MAE 5.9 pp), but 2 of the 6 miss 10 pp.

## Limits and honesty

v1 was frozen before any held-out result and is reported unchanged; it is barely
better than the training mean (13.8 vs 14.3 pp). v2 and early abstention were designed after seeing v1's held-out
errors and images. No held-out label enters their training or calibration, but they
need a new specimen to confirm. An early idea, that BSE contrast changes sign between
specimens, was tested and is false: carbide is darker than the matrix in BSE in all 12
regions. Three specimens and 12 regions is a small sample (one region moves coverage
by 0.08), the masks are approximate, and cost is the starter's dwell × pixels proxy.
Data: HCCI SEM dataset (Zenodo 21931379, CC BY 4.0); code and per-region results are
in the repository.
