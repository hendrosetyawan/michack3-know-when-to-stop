# Know when to stop: a specimen-aware stop rule for carbide area fraction

*Microscopy Hackathon 3, challenge 3.19. Starter 48-image subset, three specimen-held-out folds.*

## Question

For each region of a high-chromium cast iron, measure the eutectic-carbide area
fraction from a low-dwell BSE image, attach a confidence, then accept, buy another
recorded view (SE low dwell, BSE or SE high dwell) or abstain. The confidence has to hold
on a specimen the method has never seen, and every view costs beam time (dwell × pixels).

## Recommended method

**Measurement.** A U-Net whose ResNet-50 encoder was pretrained on 110k microscopy
images (MicroNet, Stuckner et al. 2022), fed all acquired views plus "acquired" flags,
trained with view dropout, intensity augmentation, random convolutions and rescaling.
Five seeds: the estimate is their mean, their disagreement u is the uncertainty.
**Decision.** Error = specimen bias + s·u·noise, fitted only on the training specimens
(a model trained on one measures the other). This gives P(|error| ≤ tolerance) for a
new specimen. An exact dynamic program over the 8 view subsets accepts when P ≥ 0.8,
buys the next view when it is worth its cost, and otherwise abstains.
**How we got here.** v1 (LightGBM, pre-registered) was barely better than the training
mean (13.8 vs 14.3 pp). v2 (U-Net from scratch) reached 10.4 pp; training it on the full
dataset (v3) did not help, because those images show the same 12 regions. v4 has three
pretrained arms; the one used was picked by a training-only rule fixed before the runs.

## Results (12 held-out regions, MAE in percentage points)

| Policy | MAE | Accepted | Wrong stops | Cost (× BSE low) |
|---|---:|---:|---:|---:|
| Starter: training mean / Otsu always high | 14.26 / 14.41 | 12 | – | 1 / 26 |
| v4: BSE low only | 11.9 | 12 | – | 1 |
| v4: SE low for a random 2 of 4 regions (20 draws) | 9.3 (7.1–12.2) | 12 | – | 1.5 |
| v4: SE low for the 2 of 4 the seeds disagree on most | 7.1 | 12 | – | 1.5 |
| v4: BSE low + SE low | **5.7** | 12 | – | **2** |
| v4: all four views | 5.0 | 12 | – | 52 |
| **v4 stop rule at 10 pp** | **1.0** (accepted) | **5** | **0** | **1.6** |
| v4 stop rule at 7.5 pp / 5 pp | 0.9 / – | 3 / 0 | 0 / 0 | 1.5 / 1 |

![Error vs acquisition cost, v4](solution/results_v4/figures/error_vs_cost_v4C.png)

## Findings

1. **Buy the cheap SE view, skip high dwell.** SE low (2× cost) takes the error from
   11.9 to 5.7 pp; both high-dwell views (another 50×) only reach 5.0. Sending SE low
   to the regions the seeds disagree on most beats random allocation at the same budget
   in 20 of 20 draws.
2. **At 10 pp the rule accepts 5 of 12 regions with no wrong stop** (error of the
   accepted 1.0 pp, 1.6× cost). They include v2's worst region (Q980_0h_WC_Detail_Vilella,
   26 → 2.3 pp). Every as-cast region is abstained on (errors 0.6–29 pp).
3. **5 pp cannot be certified on a new specimen, and the model says why.** In two folds
   the fitted spread of the bias between specimens is 4.3–4.7 pp. With that bias alone,
   even a perfectly repeatable measurement lands within 5 pp less than 80 % of the time.
   Seed disagreement tracks the error (Spearman 0.71) but cannot see a shared bias.
4. **Pretraining fixes the heat-treated specimens, not the as-cast one.** Q980_0h_WC
   falls from 9.4 to 1.5–2.4 pp in every pretrained arm. The as-cast specimen, learned
   from the two heat-treated ones, gets worse once SE views are added. More specimens,
   not more images, is what this needs.
5. **What did not work.** Conformal selection (Jin & Candès 2023) chose wrong regions
   under specimen shift (3 of 4 wrong at 5 pp): its guarantee assumes exchangeable
   specimens. The unselected arm B was better with BSE low alone (5.1 pp) but worst with
   all views (13.8 pp); its training score was within 0.12 pp of C's.

## Limits and honesty

v1 was frozen before any held-out result and is reported unchanged. v2–v4, the decision
layer and the controls were designed after seeing held-out results; v4's arms, selection
rule and decision defaults were committed before the v4 runs, and every arm is
reported. No held-out label enters training, calibration or selection. Three specimens
and 12 regions is a small sample (one region moves coverage by 0.08). The masks are
approximate and cost is the starter's dwell × pixels proxy. Data: HCCI SEM dataset
(Zenodo 21931379, CC BY 4.0); encoder weights: NASA pretrained-microscopy-models (MIT).
Code, per-seed results and a decision-trace notebook are in the repository.
