# Off-site canopy vs row-to-row shading in an autumn PV acceptance test (Meta/WRI 1 m canopy height map, IEC 61724-1 PR)

[![tests](https://github.com/kwwaleszczynski-del/pv-canopy-pac-verification/actions/workflows/ci.yml/badge.svg)](https://github.com/kwwaleszczynski-del/pv-canopy-pac-verification/actions/workflows/ci.yml)

A Provisional Acceptance (PAC) performance-ratio test run in September instead of midsummer sees low morning sun. Two
geometric losses then show up that a June test hides:

1. **Off-site canopy**: trees outside the fence shade the eastern tracker rows in the morning and can push strings
   below the MPPT operating point of their parallel string (string dropouts).
2. **Row-to-row shading on cross-slopes**: a tracker controller that backtracks as if the terrain were flat lets the
   higher neighbour row shade the bottom cell row of the lower one. With 1P portrait half-cut modules a shadow on the
   bottom half-cell row cuts the current of the whole lower half of every module in the row.

This repository quantifies the two on a **hypothetical 10 MWp tracker plant placed next to a real forest edge in central
Poland**, using a real canopy height window, real ERA5 weather for a two-week September 2025 campaign, and a synthetic
plant whose SCADA data come from a separate simulator. The analysis model predicts each loss from geometry and weather;
it does not split the measured (SCADA) energy into the two. It also shows how a PAC exclusion rule written for off-site
canopy removes row-shading loss along with it, because both happen on the same low-sun mornings.

**The simulator is not independent of the analysis.** It calls the same canopy ray test and the same row-to-row shading
geometry. It differs in the canopy it sees (CHM plus a height error field, partly transparent crowns), the points it
tests (both collector edges of every module), the tube heights (as-built pile tops, not the fitted axis) and the
electrical model (single-diode I-V curves with a global MPPT). The model-vs-SCADA agreement reported below checks these
differences, not the shading geometry itself (Method 5).

**Interactive dashboard:** https://kwwaleszczynski-del.github.io/pv-canopy-pac-verification/

> **What is real and what is not.** Real: the canopy height window (Meta/WRI High Resolution Canopy Height Maps, CC BY 4.0)
> and the ERA5 weather (Open-Meteo archive API). Synthetic: the plant layout, its terrain and pile survey, its 15-minute
> SCADA data, and the contract terms. No PV plant exists at these coordinates. The canopy map is **not a lidar
> measurement**: it is predicted from Maxar satellite RGB imagery by a model trained on aerial lidar (Tolan et al. 2024),
> so it carries model error and the imagery date, not 2025 tree heights.

## Results

All numbers in this section are generated from `results/` by `src/pv_canopy_pac/report.py`.

<!-- BEGIN headline -->
- Site: hypothetical layout at `52.3575 N, 19.3410 E` (EPSG:2180 `523215 / 499110`), `10.35 MWp` DC in `6` blocks, `336` trackers, `672` strings, `3,696` piles, GCR `0.367`.
- Canopy: Meta/WRI CHM tile `120213011`, a `1494 m x 1494 m` window at `0.73 m` ground pixels, read with `10.6 MB` of range requests from a `225 MB` tile.
- Campaign: `2025-09-08` to `2025-09-22` (exclusive), ERA5 weather, `600` valid 15-minute intervals (G_POA >= `50 W/m2`); days by tracker-plane beam share: `12` mostly clear, `1` mixed, `1` overcast.
- Plant PR (temperature-corrected), PAC threshold = expected PR x (1 − `2 %`): raw **`90.77 %`** vs expected `92.99 %` (`−2.23 pp`), threshold `91.13 %` -> **fail**; after excluding canopy-shaded intervals **`91.63 %`** vs expected `93.04 %` (`−1.40 pp`), threshold `91.17 %` -> **pass**.
- **Raw PR corrected only for the canopy loss** (no exclusion): `90.94 %` with the true canopy loss (`90.99 %` with the analysis estimate) vs threshold `91.13 %` -> **fail** (fail with the estimate). The exclusion narrows the gap to the expected PR by `0.83 pp`: `0.17 pp` of canopy loss and `0.66 pp` of row-shading loss drop out with the excluded intervals. The pass after exclusion therefore comes mostly from cutting morning intervals with row shading, not from removing the canopy loss. Per block, corrected for canopy only: `INV-3`, `INV-6` fail; the exclusion turns `INV-6` into a pass.
- Why the two overlap: every block's ground rises towards the east (fitted E-W slopes `0.50` to `0.67 %`, `INV-3` `4.37 %`), so under flat-terrain backtracking the higher neighbour row is on the sun side in the morning: `99.9 %` of the true row-shading loss falls before solar noon, in the same low-sun intervals in which the forest east of the plant casts shade.
- Plant losses vs the design model: injected by the synthetic plant (true), off-site canopy `0.18 pp` (measured with row shading present) and row-to-row shading under flat-terrain backtracking `2.05 pp` (measured without canopy), together exactly the raw gap of `2.23 pp`. The analysis model predicts the two from geometry and weather, not from the SCADA energy: `0.22` + `1.78` = `2.00 pp`. Both sides use the same shading geometry (Method 5).
- Canopy exclusion removes `17.2 %` of the plant's valid block-intervals; on `INV-6` it removes `440` of `600` intervals (nearest canopy `5 m` from its trackers), so each block's PR after exclusion covers a different set of intervals. Blocks failing after exclusion: `INV-3`; the plant passes.
- Verdict margins after exclusion: plant `+0.46 pp` (`+0.50 %` of the threshold); `6` of `7` verdicts (blocks and plant) lie within an illustrative ±`2 %` of their threshold. The verdicts assume a POA sensor without calibration bias and an expected-PR model identical to the synthetic plant apart from the two shading losses.
- Dropout check (analysis raycaster vs synthetic SCADA from the same raycaster on a perturbed canopy, not an independent check; all blocks, `3600` block-intervals): R² **`0.12`**, interval F1 **`0.82`** (precision `0.76`, recall `0.89`), MAE `0.46` strings. The simulator's own dropouts vs its noisy SCADA: R² `0.999`.
- Dropout baseline without ray tracing: on the forest-edge blocks (`INV-2`, `INV-4`, `INV-6`), predict a dropout whenever the sun is east of south and below `20°` and the beam share of POA is above `0.5`: interval F1 **`0.83`** (precision `0.73`, recall `0.96`); `0.67` to `0.86` over elevation cuts `15` to `25°` and beam-share cuts `0.4` to `0.6`. The raycaster's interval F1 is **not higher** than this baseline.
<!-- END headline -->

### 1. PAC reconciliation by block (`results/block_pac_summary.csv`)

"Expected PR" is the design model (same weather, no off-site canopy, no row shading). "PR after excl." drops every
15-minute interval in which the analysis raycaster puts any string of that block behind off-site canopy, from both the
measured and the expected PR. "True" losses are the ones the synthetic plant injected (known only because the plant is
synthetic); the analysis predictions, made from geometry and weather and not from the SCADA energy, are in brackets. The
slope-aware gain is the analysis estimate of what a controller that knows the block's mean cross-slope would recover.

<!-- BEGIN block_table -->
| Block | Nearest canopy [m] | Fitted E-W slope [%] | Expected PR [%] | Raw PR [%] | Raw vs exp. [pp] | Excluded intervals | PR after excl. [%] | vs exp. after excl. [pp] | PAC | Canopy loss true (model) [pp] | Row-shading loss true (model) [pp] | Slope-aware gain, model [pp] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| **INV-1** | 56 | 0.57 | 92.99 | 91.27 | −1.72 | 1 / 600 | 91.28 | −1.72 | pass | 0.00 (0.00) | 1.72 (1.46) | 1.07 |
| **INV-2** | 5 | 0.62 | 92.99 | 90.74 | −2.26 | 79 / 600 | 93.05 | −0.02 | pass | 0.42 (0.46) | 1.83 (1.58) | 1.18 |
| **INV-3** | 54 | 4.37 | 92.99 | 89.39 | −3.60 | 24 / 600 | 89.41 | −3.64 | **fail** | 0.00 (0.01) | 3.60 (3.27) | 2.41 |
| **INV-4** | 30 | 0.54 | 92.99 | 91.05 | −1.95 | 75 / 600 | 92.99 | −0.08 | pass | 0.32 (0.42) | 1.63 (1.39) | 1.00 |
| **INV-5** | 14 | 0.50 | 92.99 | 91.42 | −1.57 | 0 / 600 | 91.42 | −1.57 | pass | 0.01 (0.00) | 1.57 (1.30) | 0.91 |
| **INV-6** | 5 | 0.67 | 92.99 | 90.72 | −2.27 | 440 / 600 | 92.59 | −0.45 | pass | 0.32 (0.47) | 1.96 (1.69) | 1.30 |
| **Plant** |  |  | 92.99 | 90.77 | −2.23 | 17.2 % | 91.63 | −1.40 | pass | 0.18 (0.22) | 2.05 (1.78) |  |
<!-- END block_table -->

![CHM around the plant and the analysis raycast on the clearest morning](docs/img/chm_site_map.png)

![PAC PR by block and loss attribution](docs/img/pac_pr_reconciliation.png)

What the table shows:

- **In this setup row-to-row shading, not the forest, causes most of the shortfall.** That ranking follows from two
  synthetic assumptions: the ground of every block rises slightly towards the east (fitted slopes in section 4), and the
  controller backtracks as if the ground were flat, without a margin. With 1P half-cut modules a shadow a few centimetres
  deep on the bottom half-cell row then limits the lower half of every module in the row, so even a cross-slope well
  under 1 % costs more PR than the forest. On flat ground, with a backtracking margin or with slope-aware backtracking the
  row-shading loss would be much smaller (the last column is the analysis estimate of what slope-aware backtracking
  recovers). The moraine block (INV-3) fails on row shading alone, with no canopy involved.
- **The analysis numbers are predictions, not a split of the measured energy.** The analysis applies its raycast power
  ratio to the design energy (no row shading) and its half-cut row factor to the expected PR (no canopy); it never
  decomposes the SCADA energy, and its two predictions need not add up to the observed gap (headline). The true losses
  are differences between simulator runs taken in a fixed order: the canopy loss with row shading present, the row loss
  without canopy, so their sum is exactly the raw gap. Part of the agreement between true and predicted losses is built
  in, because the synthetic plant uses the same ray test and row-shading geometry (Method 5). The differences come from
  what is not shared: the analysis takes the CHM at face value, treats crowns as opaque, samples the fitted torque-tube
  axis only and uses a closed-form string rule (canopy) or a linear average of the half-cut factor (rows) instead of I-V
  curves.

### 2. What the canopy exclusion does to the verdict (`results/block_pac_summary.csv`)

"Raw PR + canopy loss only" adds the true canopy loss (analysis prediction in brackets) back to the raw PR, without
excluding any interval, and compares it with the threshold over all valid intervals. "Gap closed by exclusion" is how
much closer the PR gets to the expected PR once canopy-shaded intervals are dropped; it splits exactly into the canopy
loss and the row-shading loss that disappear with those intervals (Method 6). The margin is the PR after exclusion minus
its threshold.

<!-- BEGIN exclusion_table -->
| Block | Raw PR + canopy loss only, true (model) [%] | Threshold, all intervals [%] | Verdict without exclusion | Gap closed by exclusion [pp] | of which canopy [pp] | of which row shading [pp] | Verdict after excl. | Margin after excl. [pp] | Margin [% of threshold] | Within ±2 % |
| --- | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| **INV-1** | 91.27 (91.27) | 91.13 | pass | +0.00 | +0.00 | +0.00 | pass | +0.14 | +0.15 | yes |
| **INV-2** | 91.16 (91.20) | 91.13 | pass | +2.23 | +0.40 | +1.83 | pass | +1.84 | +2.02 | no |
| **INV-3** | 89.40 (89.40) | 91.13 | **fail** | −0.04 | +0.00 | −0.04 | **fail** | −1.78 | −1.95 | yes |
| **INV-4** | 91.37 (91.46) | 91.13 | pass | +1.86 | +0.31 | +1.55 | pass | +1.78 | +1.95 | yes |
| **INV-5** | 91.43 (91.42) | 91.13 | pass | +0.00 | +0.00 | +0.00 | pass | +0.29 | +0.31 | yes |
| **INV-6** | 91.04 (91.19) | 91.13 | **fail** | +1.83 | +0.24 | +1.58 | pass | +1.41 | +1.55 | yes |
| **Plant** | 90.94 (90.99) | 91.13 | **fail** | +0.83 | +0.17 | +0.66 | pass | +0.46 | +0.50 | yes |
<!-- END exclusion_table -->

- **The pass after exclusion is mostly not a canopy correction.** Corrected for the canopy loss alone the plant stays
  below its threshold. The exclusion rule removes the same low-sun mornings in which the higher eastern neighbour row
  shades the lower one, so on the forest-edge blocks it drops much more row-shading loss than canopy loss and turns a
  block that fails on row shading into a pass. Row shading comes from things under the EPC's control (pile tolerances,
  backtracking settings), so an exclusion clause meant for off-site canopy can hide an EPC-side loss from the test. Who
  carries that loss depends on the specific contract (see the contractual note; to be verified).
- **The exclusion changes what is tested.** Each block's PR after exclusion covers its own set of intervals: one tree
  group a few metres outside the fence makes the rule remove most of a block's test data (headline), and the plant PR
  after exclusion pools blocks tested over different hours. The plant can pass while a block fails; whether a PAC is
  judged per block, per inverter or for the plant is contract-specific.
- **Most margins are small.** All verdicts assume a POA sensor without calibration bias and
  an expected-PR model that is the synthetic plant minus the two shading losses. Most verdicts lie within an illustrative
  ±2 % of their threshold, so a real test with sensor and model uncertainty could flip them (Limitations).

### 3. Analysis raycaster vs synthetic SCADA dropouts (`results/dropout_validation.csv`)

A string counts as a dropout when its current is below half of the block's 90th-percentile string current, the same
rule for the analysis prediction and for the SCADA data. The synthetic SCADA comes from the simulator described under
Method 5, which calls the same ray-marching function as the analysis, so this is not an independent check. It can fail
through what the simulator does differently (canopy height error field, crown transmittance, both collector edges of
every module on the as-built tube, I-V curves and global MPPT), but an error in the shared ray geometry or its
flat-ground assumption would affect both sides in the same way and would not show up here.

<!-- BEGIN validation_table -->
| Scope | Intervals | R² | F1 | Precision | Recall | MAE [strings] | Bias [strings] | TP / FP / FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all blocks | 3600 | 0.12 | 0.82 | 0.76 | 0.89 | 0.46 | +0.23 | 145 / 46 / 18 |
| baseline: low-sun rule, all blocks | 3600 | n/a | 0.83 | 0.73 | 0.96 | n/a | n/a | 156 / 57 / 7 |
| INV-1 | 600 | n/a | n/a | n/a | n/a | 0.00 | +0.00 | 0 / 0 / 0 |
| INV-2 | 600 | 0.18 | 0.83 | 0.82 | 0.84 | 1.11 | +0.34 | 54 / 12 / 10 |
| INV-3 | 600 | n/a | n/a | n/a | n/a | 0.00 | +0.00 | 0 / 0 / 0 |
| INV-4 | 600 | −0.09 | 0.83 | 0.80 | 0.87 | 0.91 | +0.49 | 48 / 12 / 7 |
| INV-5 | 600 | 0.00 | 0.00 | n/a | 0.00 | 0.00 | +0.00 | 0 / 0 / 1 |
| INV-6 | 600 | 0.23 | 0.80 | 0.66 | 1.00 | 0.72 | +0.53 | 43 / 22 / 0 |
| days: mixed | 234 | n/a | n/a | n/a | n/a | 0.00 | +0.00 | 0 / 0 / 0 |
| days: mostly clear | 3150 | 0.12 | 0.82 | 0.76 | 0.89 | 0.52 | +0.26 | 145 / 46 / 18 |
| days: overcast | 216 | n/a | n/a | n/a | n/a | 0.00 | +0.00 | 0 / 0 / 0 |
<!-- END validation_table -->

![Analysis dropouts vs synthetic SCADA](docs/img/dropouts_model_vs_scada.png)

The analysis gets the **timing** of dropouts mostly right (high recall, moderate precision) but not the **counts**. The
scatter separates two regimes. On clear mornings (low diffuse share) the two agree reasonably and the analysis tends to
undercount, partly because the synthetic plant tests the lower edge of the rotated collector, which sits lower
than the axis, and partly because of the canopy height error field.
On hazy mornings (diffuse share around one half) the current of a bypassed string sits right at the 50 % detection
threshold; in the synthetic plant crown transmittance and row shading of the healthy strings push it to the other side
of that threshold, so SCADA sees no dropout where the analysis predicts many. The overcast day has no beam and no
dropouts in either. As a sanity check, the simulator's noise-free dropouts reproduce its own noisy SCADA almost exactly
(headline list), so the low R² is model disagreement, not noise.

The interval F1 needs a baseline. The "baseline: low-sun rule" row uses no ray tracing at all: it flags every interval
on the blocks that border the forest when the sun is low in the east and the sky is mostly clear (rule and threshold
range in the headline list). It scores about the same F1 as the raycaster. The F1 therefore only shows that dropouts
happen on clear low-sun mornings on the forest-edge blocks; it is not evidence that the raycaster finds them better than
a sun-position rule. Where the raycaster should add information is how many strings drop out, and there the agreement is
weak (R²).

### 4. As-built pile survey (`results/pile_survey_summary.csv`)

Synthetic terrain and pile-driving errors; slopes are fitted from the survey, not copied from the inputs.

<!-- BEGIN pile_table -->
| Block | Terrain (synthetic) | Trackers | Piles | Mean N-S slope [%] | Mean E-W slope [%] | Max abs E-W slope [%] | Pile RMS [mm] | Max pile dev. [mm] | Min clearance [m] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **INV-1** | Flat outwash plain (NW block) | 56 | 616 | 0.62 | 0.57 | 0.70 | 6.0 | 21.4 | 0.465 |
| **INV-2** | Flat field next to the forest edge (NE block) | 56 | 616 | 0.74 | 0.62 | 0.77 | 6.3 | 22.8 | 0.472 |
| **INV-3** | Moraine ridge with E-W cross-slope (W-central block) | 56 | 616 | 1.85 | 4.37 | 4.78 | 20.6 | 64.1 | 0.430 |
| **INV-4** | Gentle plain next to the forest edge (E-central block) | 56 | 616 | −0.58 | 0.54 | 0.68 | 5.9 | 18.2 | 0.473 |
| **INV-5** | Gentle plain (SW block) | 56 | 616 | 0.85 | 0.50 | 0.67 | 6.4 | 19.9 | 0.476 |
| **INV-6** | Field next to the forest edge (SE block) | 56 | 616 | 0.92 | 0.67 | 0.85 | 6.8 | 21.8 | 0.472 |
<!-- END pile_table -->

### 5. Straight forest edge: setback sensitivity (`results/canopy_edge_sensitivity.csv`)

Block energy loss [%] in the September 2025 PAC window and, in brackets, over the 2024 ERA5 year, for an idealised
straight, infinitely long N-S forest edge of uniform height east of one block (analysis model). Setback is measured from
the easternmost tracker axis.

<!-- BEGIN sensitivity_table -->
| Tree height | 10 m | 15 m | 20 m | 25 m | 30 m | 40 m | 50 m | 60 m | 80 m |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **10 m** | 1.51 (1.33) | 0.97 (0.85) | 0.62 (0.55) | 0.41 (0.37) | 0.28 (0.27) | 0.14 (0.15) | 0.07 (0.09) | 0.04 (0.06) | 0.01 (0.03) |
| **12 m** | 2.12 (1.85) | 1.45 (1.28) | 1.02 (0.90) | 0.72 (0.64) | 0.52 (0.47) | 0.28 (0.27) | 0.16 (0.18) | 0.10 (0.12) | 0.03 (0.06) |
| **14 m** | 2.69 (2.38) | 2.00 (1.76) | 1.48 (1.29) | 1.11 (0.97) | 0.83 (0.73) | 0.46 (0.44) | 0.29 (0.29) | 0.18 (0.20) | 0.07 (0.11) |
| **16 m** | 3.31 (2.93) | 2.57 (2.25) | 1.97 (1.73) | 1.54 (1.34) | 1.19 (1.04) | 0.71 (0.65) | 0.46 (0.44) | 0.31 (0.31) | 0.14 (0.17) |
| **18 m** | 3.96 (3.48) | 3.13 (2.75) | 2.49 (2.19) | 1.99 (1.74) | 1.60 (1.39) | 1.01 (0.91) | 0.68 (0.62) | 0.46 (0.44) | 0.23 (0.25) |
| **20 m** | 4.54 (4.01) | 3.74 (3.27) | 3.07 (2.66) | 2.49 (2.16) | 2.04 (1.76) | 1.37 (1.19) | 0.93 (0.83) | 0.65 (0.60) | 0.34 (0.35) |
| **25 m** | 6.07 (5.35) | 5.20 (4.56) | 4.49 (3.88) | 3.83 (3.29) | 3.25 (2.78) | 2.37 (2.02) | 1.71 (1.48) | 1.27 (1.11) | 0.73 (0.67) |
<!-- END sensitivity_table -->

![Straight-edge setback sensitivity](docs/img/canopy_edge_sensitivity.png)

For close, tall edges the September window overstates the annual loss only modestly; for low trees far away it
understates it, because winter sun is lower than September sun. A September PAC result therefore does not translate
into an annual canopy loss by a fixed factor.

<details>
<summary>Campaign days (<code>results/campaign_days.csv</code>)</summary>

Days are classed by the beam share of tracker-plane irradiation: below 0.2 overcast, 0.2 to 0.5 mixed, above 0.5 mostly clear.

<!-- BEGIN days_table -->
| Date | Beam share of POA | Class | POA [kWh/m2] |
| --- | ---: | --- | ---: |
| 2025-09-08 | 0.74 | mostly clear | 4.95 |
| 2025-09-09 | 0.79 | mostly clear | 5.40 |
| 2025-09-10 | 0.76 | mostly clear | 5.11 |
| 2025-09-11 | 0.71 | mostly clear | 3.35 |
| 2025-09-12 | 0.78 | mostly clear | 5.67 |
| 2025-09-13 | 0.69 | mostly clear | 4.06 |
| 2025-09-14 | 0.06 | overcast | 0.74 |
| 2025-09-15 | 0.52 | mostly clear | 2.92 |
| 2025-09-16 | 0.74 | mostly clear | 4.37 |
| 2025-09-17 | 0.69 | mostly clear | 4.10 |
| 2025-09-18 | 0.52 | mostly clear | 2.34 |
| 2025-09-19 | 0.43 | mixed | 2.35 |
| 2025-09-20 | 0.84 | mostly clear | 5.86 |
| 2025-09-21 | 0.84 | mostly clear | 5.74 |
<!-- END days_table -->

</details>

### Inputs and assumptions (`results/verification.json`)

<!-- BEGIN assumptions_table -->
| Input | Value |
| --- | --- |
| Module | 550 Wp, Voc 49.6 V, Vmp 41.7 V, Isc 14.0 A, gamma_P -0.34 %/K, 2.384 m x 1.134 m, 24 half-cells along the length |
| Tracker / block | 1P, 2 strings x 28 modules per tracker on one MPPT, 28 columns x 2 trackers per block, pitch 6.5 m, hub 1.55 m, +/-55 deg, flat-terrain backtracking without margin |
| Loss chain (synthetic plant and design model) | soiling 1.0 %, LID/quality 1.0 %, DC wiring 1.0 %, mismatch 0.5 %, inverter 98.5 %, AC 1.0 %, albedo 0.20, ASHRAE IAM, Faiman temperature, no clipping |
| Synthetic plant only | CHM height error sigma 2.5 m (correlation 8.0 m), crown transmittance 0.10, string current noise 1 %, POA sensor noise 0.5 %, module temperature noise 0.5 K |
| Analysis model | 14 axis samples per string, canopy above 2 m opaque, rays up to 400 m |
| SCADA dropout rule | string current < 0.5 x 90th-percentile string current of the block |
| Contract (hypothetical) | G_POA >= 50 W/m2, T_ref 25 degC, tolerance 2 % on expected PR; close-verdict band +/-2 % (illustrative, not a contract term) |
<!-- END assumptions_table -->

## Contractual note

Whether off-site canopy is an Owner risk (for example because it was left out of the horizon profile agreed for the
energy model) and whether row shading from as-built piles and backtracking settings is an EPC risk **depends on the
specific EPC contract**, its PAC test procedure and its exclusion clauses. This repository only quantifies the two
mechanisms; it does not allocate them. Treat any allocation as something to verify against the contract.

The exclusion rule used here shows why the wording matters. Written to remove off-site canopy shading, it also removes
row-shading loss, because on this site both happen on the same low-sun mornings (section 2). A clause that excludes
shaded intervals instead of correcting for the shading loss would need to say how such overlapping losses are treated.

## Method

### 1. Canopy window from the Meta/WRI CHM via HTTP range requests

The global CHM tiles are zoom-9 quadkey GeoTIFFs in Web Mercator (EPSG:3857) on AWS Open Data
(`s3://dataforgood-fb-data/forests/v1/alsgedi_global_v6_float/chm/`). The tile used here is a little-endian BigTIFF of
65,536 x 65,536 one-row strips, Deflate-compressed with horizontal differencing (Predictor = 2), heights in whole metres.
`src/pv_canopy_pac/chm_cog_reader.py` reads the BigTIFF header, fetches only the needed `StripOffsets` /
`StripByteCounts` entries, checks the planned download against a cap, fetches the strips, inflates them and undoes the
predictor:

```math
\mathrm{CHM}_{r, c} = \left( \sum_{j=0}^{c} \Delta\mathrm{CHM}_{r, j} \right) \bmod 256
```

The window is cached in `inputs/` so the pipeline and the tests run offline; `python -m pv_canopy_pac --refresh-chm`
downloads it again. Local metres use the Web Mercator pixel size times $`\cos\varphi`$. Coordinates are also reported in
EPSG:2180 (PUWG 1992) with a 6th-order Krüger series. Canopy inside the plant fence is set to zero (cleared during
construction).

### 2. Plant, terrain and pile survey (synthetic)

Six blocks of 28 tracker columns x 2 trackers (1P, two strings of 28 modules per tracker on one MPPT). Pile tops are a
straight design line fitted to the synthetic ground at hub height plus an independent Gaussian driving error per pile.
Each tracker's torque-tube axis is fitted by ordinary least squares:

```math
z_{\mathrm{axis}}(y) = \bar{z}_{\mathrm{pile}} + s_{\mathrm{ns}}\,(y - \bar{y}), \qquad
\mathrm{RMS}_{\mathrm{pile}} = \sqrt{\frac{1}{N_{\mathrm{p}}} \sum_{i=1}^{N_{\mathrm{p}}} \left(z_{\mathrm{pile},i} - z_{\mathrm{axis}}(y_i)\right)^2}
```

and the E-W cross-slope is the fitted axis-height difference between neighbouring columns divided by the pitch.

### 3. Backtracking and row-to-row shading

With $`\theta'`$ the absolute transverse sun angle, $`\varphi'`$ the rotation mirrored to the sun side, $`P`$ the pitch,
$`W`$ the collector width and $`\Delta z`$ the tube height of the sun-side neighbour minus the own tube, the neighbour's
upper edge projects onto the shaded collector so that the shaded width fraction is

```math
w = \mathrm{clip}\!\left(\frac{W - \dfrac{P\cos\theta' - \Delta z \sin\theta'}{\cos(\varphi' - \theta')}}{W},\ 0,\ 1\right)
```

A rotation is shade-free on a uniform cross-slope $`\beta'`$ (rising towards the sun-side row) while

```math
\cos(\varphi' - \theta') \le \frac{\cos(\theta' + \beta')}{\mathrm{GCR}\,\cos\beta'}
```

which gives the backtracking angle; the flat-terrain controller is $`\beta' = 0`$ (the as-built case) and the slope-aware
counterfactual uses each block's mean fitted slope. A 144 half-cell module in 1P portrait has two halves in parallel,
each limited by its most shaded half-cell row, so with $`n = 24`$ half-cells along the module length and a shaded cell
receiving the share $`q`$ of the plane-of-array irradiance:

```math
m = \tfrac{1}{2}\left[1 - (1-q)\,\mathrm{clip}(n w, 0, 1)\right] + \tfrac{1}{2}\left[1 - (1-q)\,\mathrm{clip}\!\left(n\left(w - \tfrac{1}{2}\right), 0, 1\right)\right]
```

This is the 2D cross-section of the row-to-row problem. The companion repository
[pv-tracker-shading-3d](https://github.com/kwwaleszczynski-del/pv-tracker-shading-3d) treats it in 3D: shadows
projected onto the cells, bypass diodes, true tracking vs flat and slope-aware backtracking over a typical year.

### 4. Analysis model (what an engineer would run)

For every 15-minute interval with enough irradiance, 14 points on each string's torque-tube axis cast a ray towards the
sun through the cleared CHM (pixels above 2 m treated as opaque). A point is shaded when

```math
h_{\mathrm{CHM}}\left(x_s + d\sin\gamma_{\mathrm{sun}},\ y_s + d\cos\gamma_{\mathrm{sun}}\right) > z_s + d\tan\alpha_{\mathrm{sun}} \quad \text{for some } d > 0
```

A string with $`k`$ shaded modules out of $`N`$ shares an MPPT with its partner string. The analysis evaluates the
candidate voltages $`(N - j)/N`$ of the unshaded MPP voltage for $`j \in \{0, k_A, k_B\}`$; at each, a string carries full
current if $`k \le j`$ and the shaded-module current $`q`$ otherwise, and the global MPPT picks the highest power. The
same SCADA rule as above turns string currents into dropout counts. Row shading is estimated from the fitted axes with
the half-cut factor averaged linearly over modules.

### 5. Synthetic plant (the "truth" that produces SCADA)

`src/pv_canopy_pac/scada_simulator.py` is a separate simulator, but it is not independent of the analysis. It shares:

- the canopy shadow test: it calls the analysis function `raycast_canopy_hits` (with the same coarse pre-pass
  `coarse_canopy_max`, which only skips rays that cannot reach any canopy), so both march rays in one-pixel steps over
  a flat ground datum with the same canopy height threshold and ray length;
- the row-to-row geometry: it calls `row_shaded_fraction` (the 2D shaded width of Method 3) and applies the same
  half-cut module formula, written out again in the simulator;
- the SCADA dropout rule (`scada_dropouts`), by design;
- the inputs: base CHM, layout, pile survey, weather, sun position, tracker rotation and plane-of-array irradiance.

It differs from the analysis on purpose:

- canopy = CHM plus a spatially correlated height error field, crowns partially transparent;
- each module is tested at the lower and upper edge of the rotated collector, on the as-built tube interpolated
  between pile tops (not the fitted axis);
- each module follows an ideal single-diode curve with a bypass clamp,
  $`V(I) = a \ln\left((m I_L - I)/I_0 + 1\right)`$ for $`I < m I_L`$, and two strings share a global MPPT solved on the
  combined P-V curve;
- row shading uses the as-built pile tops, string currents carry measurement noise, and the POA and module temperature
  sensors carry their own noise.

The model-vs-SCADA comparisons (canopy and row-shading losses, dropout scores) are therefore a consistency check between
a simple and a more detailed treatment of the canopy and the electrics on the same shading geometry. They cannot reveal
an error in the shared ray test, the flat-ground assumption or the 2D row geometry; that would need an independent
shading model or measured data.

A rows-only run (no canopy) and a design run (neither) give the true losses by difference, in a fixed order: the canopy
loss is the rows-only run minus the full run (row shading present), the row-shading loss is the design run minus the
rows-only run (no canopy). The two add up exactly to the raw gap between the full run and the design run; another order
would assign the interaction between the two losses differently.

### 6. Temperature-corrected PR, expectation and exclusion

Over intervals with $`G_{\mathrm{POA},t} \ge 50\ \mathrm{W/m^2}`$ on the reference sensor:

```math
\mathrm{PR}_{T} = \frac{\sum_t E_{\mathrm{AC},t}}{\sum_t P_0 \left(\dfrac{G_{\mathrm{POA},t}}{1000\ \mathrm{W/m^2}}\right)\left[1 + \gamma_P\left(T_{\mathrm{mod},t} - 25\,^\circ\mathrm{C}\right)\right]\Delta t} \times 100\,\%
```

The expected PR uses the same formula on the design run. The hypothetical contract passes a block when its PR after
exclusion is at least the expected PR over the same intervals times $`(1 - \text{tolerance})`$. The IEC 61724-1
temperature-corrected PR and the use of a model-based expectation follow common practice (IEC 61724-1:2021; IEC TS
61724-2 for capacity tests); the exact definitions in a real PAC procedure are contract-specific and should be verified.

With $`L_{\mathrm{c}}`$ and $`L_{\mathrm{r}}`$ the true canopy and row-shading losses in percentage points of the
reference yield over all valid intervals, and the superscript $`\mathrm{excl}`$ for the same quantities over the
intervals kept after exclusion, the change in the gap to the expected PR splits exactly into

```math
\left(\mathrm{PR}^{\mathrm{excl}} - \mathrm{PR}_{\mathrm{exp}}^{\mathrm{excl}}\right) - \left(\mathrm{PR} - \mathrm{PR}_{\mathrm{exp}}\right)
= \left(L_{\mathrm{c}} - L_{\mathrm{c}}^{\mathrm{excl}}\right) + \left(L_{\mathrm{r}} - L_{\mathrm{r}}^{\mathrm{excl}}\right)
```

because the measured and expected PR share the reference yield and the simulator energies differ only by the two
losses. The canopy-only check compares $`\mathrm{PR} + L_{\mathrm{c}}`$ with the threshold over all valid intervals.

## Limitations

- **Canopy**: one CHM snapshot of uncertain date, whole-metre heights, model error of several metres possible, no
  seasonal leaf loss. Terrain under the canopy and the plant is treated as flat; a DTM (e.g. GUGiK NMT) would change the
  ray heights.
- **Diffuse shading** by the forest (sky-view loss) and by neighbouring rows is not modelled; only beam shading is.
- **Backtracking without margin**: real controllers often add a safety margin or use a slope-aware or diffuse-aware
  mode, which would reduce the row-shading loss shown here.
- **Verdicts without measurement or model uncertainty**: the POA sensor has 0.5 % random noise and no calibration bias,
  and the expected PR comes from the synthetic plant itself without the two shading losses, so the expectation model is
  exact. Here a POA calibration bias would even cancel, because the design-run expectation is divided by the same measured
  POA; in a real test the expected energy comes from a model driven by the measured POA, so a bias moves the measured PR
  but not the expected one. The ±2 % band used to flag close verdicts is illustrative; the real uncertainty depends on
  the irradiance sensor class and calibration (IEC 61724-1) and on the energy model, and should be verified for a given
  test. If a contract's tolerance is meant to cover measurement uncertainty, the band double-counts it.
- **One synthetic plant and one set of assumptions** (see the inputs table); the injected "true" losses are only as
  realistic as the simulator, whose shading geometry is the analysis geometry (Method 5). No inverter clipping, no
  bifacial gain; the I-V shading ratios are evaluated at reference temperature.
- **ERA5** is a 0.25 degree reanalysis disaggregated to 15 minutes with a clear-sky index; real broken-cloud mornings
  vary faster.

## Reproduce

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m pv_canopy_pac -v
```

`python -m pv_canopy_pac` (about three minutes) reads `inputs/`, writes `results/*.csv` and `results/verification.json`,
the four figures in `docs/img/`, `docs/index.html` + `docs/data.js`, and regenerates the result sections of this README.

## Changes

- **2026-10-31, revision.** An earlier version of this repository reported headline numbers (station PRs, the 9.1 pp
  forest loss, R² = 0.93 / F1 = 0.96, the 0.9 pp slope loss) that were written into the code or rescaled to target
  values, and validated the raycaster against "SCADA" data derived from the raycaster itself. That version is replaced
  entirely: every number above is produced by the pipeline and the README result sections are generated from
  `results/` (a test fails if they drift apart). The new results are less striking and some point the other way.
- **2026-10-31, wording.** The synthetic SCADA was described as coming from "a different, more detailed model". The
  simulator shares the shading geometry with the analysis, so the comparisons are now described as a consistency check,
  not an independent validation (Method 5). No numbers changed.
- **2026-12-03, verdict and attribution.** The headline gave "raw fail, after exclusion pass" without saying why. It now
  also reports the raw PR corrected for the canopy loss alone (fail), splits the gap closed by the exclusion into canopy
  and row-shading loss, gives the morning share of the row-shading loss, the verdict margins and an illustrative ±2 %
  band, and a dropout baseline without ray tracing. The analysis losses are described as model predictions, and the
  dominance of row shading as conditional on the synthetic slopes and the backtracking setting. Previous numbers are
  unchanged, except the east-side canopy columns in `results/block_pac_summary.csv`, which now measure the 100 m band
  east of each block instead of east of the plant fence.

## Data and references

- Meta and World Resources Institute (2024). High Resolution Canopy Height Maps. AWS Open Data, CC BY 4.0. Source imagery (c) Maxar.
- Tolan, J. et al. (2024). Very high resolution canopy height maps from RGB imagery using self-supervised vision
  transformer and convolutional decoder trained on aerial lidar. *Remote Sensing of Environment*, 300, 113888.
- Hersbach, H. et al. (2020). The ERA5 global reanalysis. *Quarterly Journal of the Royal Meteorological Society*, 146, 1999-2049. Accessed via the Open-Meteo archive API.
- Anderson, K. and Mikofski, M. (2020). *Slope-Aware Backtracking for Single-Axis Trackers*. NREL/TP-5K00-76626.
- Faiman, D. (2008). Assessing the outdoor operating temperature of photovoltaic modules. *Progress in Photovoltaics*, 16(4), 307-315.
- Haurwitz, B. (1945). Insolation in relation to cloudiness and cloud density. *Journal of Meteorology*, 2, 154-166.
- Spencer, J. W. (1971). Fourier series representation of the position of the sun. *Search*, 2(5), 172.
- IEC 61724-1:2021, *Photovoltaic system performance - Part 1: Monitoring*; IEC TS 61724-2:2016, *Capacity evaluation method* (to be verified against the edition used in a given contract).

MIT licence for the code.
