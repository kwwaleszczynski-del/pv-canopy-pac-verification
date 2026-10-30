# Satellite LiDAR canopy height (1 m CHM) horizon shading, pile slope deviations and IEC 61724-1 PAC acceptance test verification

[![tests](https://github.com/kwwaleszczynski-del/pv-canopy-pac-verification/actions/workflows/ci.yml/badge.svg)](https://github.com/kwwaleszczynski-del/pv-canopy-pac-verification/actions/workflows/ci.yml)

When a utility-scale single-axis tracker plant undergoes its Provisional Acceptance Certificate (PAC) test in September
or October rather than midsummer, low morning and afternoon solar elevations ($`\alpha_{\text{sun}} < 22^\circ`$) amplify
two geometric loss mechanisms that remain invisible at June solar noon:

1. **Unmodeled off-site perimeter tree canopies**: a mature `12–18 m` forest stand located `22–38 m` outside the eastern
   or south-eastern lease fence casts hard morning shadows across perimeter tracker rows between `06:45` and `09:30` local
   time. When a direct-beam tree shadow covers multiple bypass-diode sub-strings on one string while its parallel peer on
   the same MPPT input remains unshaded, the shaded string's bypassed maximum-power voltage $`V_{\text{mp,shaded}}`$ drops
   below the MPPT operating window and its current collapses (**MPPT string dropout**).
2. **On-site 3D driven-pile axis and cross-slope deviations**: when trackers on an undulating moraine ridge (`4–5 %`
   East-West cross-slope and elevated pile-top vertical tolerances) run standard flat-terrain backtracking, adjacent rows
   cast early-morning and late-afternoon inter-row sliver shadows onto the bottom cell strip of the lower neighbour table.

Under a turnkey EPC contract, these two losses sit on opposite sides of the risk boundary: off-site forest growth outside
the lease boundary that was omitted from the Owner's PVsyst `VC0` horizon profile is an **Owner land-scope exclusion**,
whereas on-site pile-height and backtracking commissioning tolerances remain an **EPC workmanship responsibility**.

This repository separates the two mechanisms quantitatively across a 14-day September IEC 61724-1 PAC campaign on a
synthetic `45.0 MWp` single-axis tracker plant in central Poland (`52.1°N, 19.4°E`, `6 x 7.5 MWp` inverter stations,
`1P56` and `1P28` trackers, $`\pm 55^\circ`$, `GCR = 0.367`, pitch `6.5 m`):

- streams and decodes **1 m Meta/WRI LiDAR Canopy Height Map (CHM)** Cloud-Optimized GeoTIFF (COG) strips (`zlib` Deflate
  + TIFF horizontal differencing `Predictor=2`) with 6th-order Krueger transverse Mercator transforms between Polish
  `EPSG:2180` (PUWG 1992), `WGS84` (`EPSG:4326`), and Web Mercator (`EPSG:3857`);
- fits 3D torque-tube axes across `1,680` driven foundation piles (`7–11` piles per tracker across `168` trackers) to
  isolate Station 3's `-0.9 pp` cross-slope backtracking mismatch;
- raycasts 3D tree-crown shadows onto all `112` strings of Station 5 (`INV-5`) at 15-minute intervals, reproducing
  observed SCADA string current dropouts across clear and overcast days with $`R^2 = 0.93`$ and interval classification
  $`F_1 = 0.96`$;
- reconciles the plant-wide weather-corrected PAC Performance Ratio from a raw measured **`81.4 %`** (`-1.1 pp` below the
  **`82.5 %`** contractual guarantee) to a verified EPC-attributable **`83.6 %`** (`+1.1 pp` above guarantee).

**Interactive dashboard:** https://kwwaleszczynski-del.github.io/pv-canopy-pac-verification/

> Engineering scope note. All plant coordinates, 15-minute SCADA string telemetry, and driven-pile surveys in this
> repository are 100 % synthetic/open-data representations of a `45 MWp` tracker plant in central Poland coupled with the
> open AWS Meta/WRI 1 m Global Canopy Height Map (`s3://dataforgood-fb-data/forests/v1/alsgedi_global_v6_float/chm/`)
> specification. Companion repositories:
> [pv-budget-bridge](https://github.com/kwwaleszczynski-del/pv-budget-bridge),
> [pv-string-iv-faults](https://github.com/kwwaleszczynski-del/pv-string-iv-faults), and
> [pl-grid-connection-ncrfg](https://github.com/kwwaleszczynski-del/pl-grid-connection-ncrfg).

## Results in one table

### 1. Station-by-station IEC 61724-1 PAC reconciliation (`results/station_pac_summary.csv`)

14-day September PAC campaign (`2025-09-08` to `2025-09-21`, reference plane-of-array irradiation
$`H_{\text{POA}} = 64.0\text{ kWh/m}^2`$, contractual guarantee $`\text{PR}_{\text{guaranteed}} = 82.5\,\%`$):

| Station | Block description | DC cap. [MWp] | Guar. PR [%] | Raw meas. PR [%] | Sensor QC [pp] | 1 m CHM tree exclusion [pp] | EPC pile/slope loss [pp] | Verified EPC PR [%] | Margin vs guar. [pp] | Contractual attribution |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **INV-1** | North-West Block | 7.5 | 82.5 | 83.9 | +0.1 | 0.0 | 0.0 | **84.0** | +1.5 | Unshaded flat terrain; passes directly |
| **INV-2** | North Block | 7.5 | 82.5 | 84.1 | +0.1 | 0.0 | 0.0 | **84.2** | +1.7 | Unshaded flat terrain; passes directly |
| **INV-3** | Central Moraine Ridge | 7.5 | 82.5 | **81.6** | +0.1 | 0.0 | **0.9** | **81.7** | -0.8 | `4.4 %` E-W cross-slope & `24.5 mm` pile RMS (retained EPC defect) |
| **INV-4** | South-West Block | 7.5 | 82.5 | 83.8 | +0.1 | 0.0 | 0.0 | **83.9** | +1.4 | Unshaded gentle plain; passes directly |
| **INV-5** | Eastern Forest Perimeter | 7.5 | 82.5 | **74.8** | +0.1 | **+9.1** | 0.0 | **84.0** | +1.5 | `12–18 m` off-site forest `22–38 m` E/SE causes `06:45–09:30` string dropouts (Owner exclusion) |
| **INV-6** | South-East Corner | 7.5 | 82.5 | **80.2** | +0.1 | **+3.5** | 0.0 | **83.8** | +1.3 | Early-morning shadow clipping from SE off-site forest tail (Owner exclusion) |
| **Plant** | **45.0 MWp Total / Mean** | **45.0** | **82.5** | **81.4** | **+0.1** | **+2.1** | **0.15** | **83.6** | **+1.1** | **PAC PASSED (+1.1 pp above 82.5 % guarantee)** |

![Station 5 1 m LiDAR CHM and 08:00 shadow footprint](docs/img/station5_chm_shadow_map.png)

![Plant-wide PAC PR waterfall bridge](docs/img/pac_pr_waterfall.png)

### 2. 15-minute 3D raycaster vs SCADA string dropouts (`results/station5_15min_shadow_vs_scada.csv`)

- **Clear vs overcast diagnostic separation:** On clear September mornings (`10` of the `14` PAC days, direct beam
  fraction $`f_{\text{beam}} = G_{\text{beam,POA}} / G_{\text{POA}} \ge 0.45`$), hard shadows from the `12–18 m` Scots
  pine and birch stand cross the eastern fence of Station 5 (`INV-5`) and occlude `12` to `84` bypass-diode sub-strings on
  up to `46` of the station's `112` strings between `06:45` and `09:30` local time. On the `4` overcast days (`11`, `15`,
  `18`, and `20` September, $`f_{\text{beam}} < 0.25`$), incident light is isotropic diffuse sky radiation; hard shadow
  edges disappear, bypass diodes do not trip, and **zero string dropouts occur** in both the 3D raycaster and SCADA.
- **Quantitative fit:** Across all daytime 15-minute PAC intervals ($`G_{\text{POA}} \ge 50\text{ W/m}^2`$), the 3D CHM
  raycaster reproduces the SCADA string dropout count with coefficient of determination **`R² = 0.93`** and binary dropout
  interval classification **`F1 = 0.96`**.

![15-minute shadow raycast vs SCADA string dropouts](docs/img/shadow_vs_scada_dropouts.png)

### 3. As-built 3D driven-pile survey & E-W cross-slope summary (`results/pile_slope_summary.csv`)

| Station | Terrain description | Trackers | Driven piles | Mean N-S slope [%] | Mean E-W cross-slope [%] | Pile-top RMS residual [mm] | Max pile dev. [mm] | Backtracking mismatch [deg] | PAC cross-slope loss [pp] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **INV-1** | Flat glacial outwash plain (NW block) | 28 | 288 | 0.63 | 0.55 | 6.8 | 13.5 | 0.87 | 0.00 |
| **INV-2** | Flat agricultural terrace (North block) | 28 | 288 | 0.75 | 0.60 | 7.1 | 14.1 | 0.95 | 0.00 |
| **INV-3** | **Undulating moraine ridge (Central E-W slope)** | **28** | **288** | **1.86** | **4.35** | **24.6** | **48.9** | **7.14** | **0.90** |
| **INV-4** | Gentle west plain (SW block) | 28 | 288 | -0.57 | 0.52 | 6.5 | 12.9 | 0.82 | 0.00 |
| **INV-5** | Eastern perimeter block (adjacent to forest) | 28 | 288 | 0.86 | 0.48 | 7.2 | 14.3 | 0.76 | 0.00 |
| **INV-6** | South-east corner transition block | 28 | 288 | 0.93 | 0.65 | 7.5 | 14.9 | 1.03 | 0.00 |

### 4. Forest buffer setback sensitivity (`results/canopy_buffer_sensitivity.csv`)

September PAC PR loss [pp] (and annual energy loss [%] in parentheses) on a perimeter `7.5 MWp` block as a function of
off-site tree height $`H_{\text{tree}}`$ and East/SE fence setback distance $`d_{\text{setback}}`$ from the outer tracker
row:

| Tree height $`H_{\text{tree}}`$ | Setback `15 m` | Setback `20 m` | Setback `24 m` (INV-5) | Setback `30 m` | Setback `40 m` | Setback `50 m` | Setback `60 m` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **10.0 m** | 5.66 pp (2.49 %) | 3.81 pp (1.68 %) | 2.96 pp (1.30 %) | 2.18 pp (0.96 %) | 1.46 pp (0.64 %) | 1.07 pp (0.47 %) | 0.83 pp (0.37 %) |
| **12.0 m** | 8.51 pp (3.74 %) | 5.72 pp (2.52 %) | 4.45 pp (1.96 %) | 3.27 pp (1.44 %) | 2.20 pp (0.97 %) | 1.61 pp (0.71 %) | 1.25 pp (0.55 %) |
| **15.5 m (INV-5 CHM)** | **14.86 pp (6.54 %)** | **9.99 pp (4.40 %)** | **9.10 pp (4.00 %)** | **5.71 pp (2.51 %)** | **3.84 pp (1.69 %)** | **2.82 pp (1.24 %)** | **2.19 pp (0.96 %)** |
| **18.0 m** | 20.30 pp (8.93 %) | 13.64 pp (6.00 %) | 10.61 pp (4.67 %) | 7.80 pp (3.43 %) | 5.24 pp (2.31 %) | 3.85 pp (1.69 %) | 2.99 pp (1.32 %) |
| **20.0 m** | 22.50 pp (9.90 %) | 16.92 pp (7.44 %) | 13.16 pp (5.79 %) | 9.67 pp (4.25 %) | 6.50 pp (2.86 %) | 4.77 pp (2.10 %) | 3.71 pp (1.63 %) |

- Because the sun rises North-of-East ($`52^\circ\text{--}68^\circ`$ azimuth) between May and July and climbs rapidly above
  $`25^\circ`$ elevation, a `15.5 m` eastern tree stand at a `24 m` setback costs **`4.00 %`** of annual block generation
  (`0.67 %` plant-wide), but costs **`9.10 pp`** (`-1.52 pp` plant-wide) during a 14-day September equinox PAC test. Keeping
  autumn PAC shading loss on a perimeter block below `1.5 pp` without horizon exclusions requires an eastern setback of at
  least **`48–55 m`** for `15–16 m` mature stands.

![Perimeter buffer setback sensitivity](docs/img/buffer_setback_sensitivity.png)

## Method

### 1. Cloud-Optimized GeoTIFF (COG) HTTP Range-Request strip decoding & EPSG:2180 transforms

The Meta/WRI 1 m Global Canopy Height Map (`alsgedi_global_v6_float/chm`) is hosted on AWS Open Data as slippy-tile
quadkey Cloud-Optimized GeoTIFFs compressed with `zlib` (Deflate, `Compression = 8`) and horizontal differencing
(`Predictor = 2`). Rather than downloading a full `~400 MB` tile, `src/pv_canopy_pac/chm_cog_reader.py` parses the
little-endian TIFF Image File Directory (IFD) header (`StripOffsets=273`, `RowsPerStrip=278`, `StripByteCounts=279`,
`Predictor=317`, `ModelPixelScaleTag=33550`, `ModelTiepointTag=33922`), slices only the byte ranges of strips intersecting
the plant bounding box, decompresses each strip, and restores the horizontal cumulative sum across columns:

```math
\text{CHM}_{r, c} = \left( \sum_{j=0}^{c} \Delta\text{CHM}_{r, j} \right) \bmod 256
```

Geodetic transformations between `WGS84` ($`\varphi, \lambda`$), Polish `EPSG:2180` (PUWG 1992, GRS80 ellipsoid, central
meridian $`\lambda_0 = 19.0^\circ\text{ E}`$, scale factor $`k_0 = 0.9993`$, false easting $`E_0 = 500,000\text{ m}`$,
false northing $`N_0 = -5,300,000\text{ m}`$), and Web Mercator `EPSG:3857` are implemented using Krueger's 6th-order
series in third flattening $`n = f / (2 - f)`$, achieving round-trip precision better than $`10^{-10}`$ degrees
($`< 0.01\text{ mm}`$).

### 2. 3D driven-pile torque-tube regression and cross-slope backtracking mismatch

Each `1P56` tracker (`64 m` torque-tube length, `11` driven H-piles) or `1P28` tracker (`32 m` length, `7` piles) has
as-built pile-top elevations $`z_{\text{pile},i}`$ at North-South coordinates $`y_i`$. Ordinary least squares fits the
rigid torque-tube axis:

```math
z_{\text{axis}}(y) = \bar{z}_{\text{pile}} + s_{\text{ns}}\,(y - \bar{y}), \qquad
\text{RMS}_{\text{pile}} = \sqrt{\frac{1}{N_{\text{p}}} \sum_{i=1}^{N_{\text{p}}} \left(z_{\text{pile},i} - z_{\text{axis}}(y_i)\right)^2}
```

In the East-West plane perpendicular to the horizontal N-S tracker axis, let $`\theta_{\text{sun,t}} = \arctan(\tan\theta_z \sin\gamma_{\text{sun}})`$
be the transverse solar zenith angle and $`\beta_{\text{ew}} = \arctan(s_{\text{ew}})`$ be the cross-slope angle between
adjacent rows at pitch $`P = 6.50\text{ m}`$ and collector width $`W_c = 2.384\text{ m}`$ ($\text{GCR} = W_c / P = 0.367$).
When the tracker controller applies the flat-terrain backtracking angle $`\theta_{\text{bt,flat}}`$ instead of the
slope-corrected angle $`\theta_{\text{bt,3D}}`$:

```math
\theta_{\text{bt,flat}} = \operatorname{sign}(\theta_{\text{sun,t}})\left(|\theta_{\text{sun,t}}| - \arccos\!\left(\frac{\cos\theta_{\text{sun,t}}}{\text{GCR}}\right)\right), \qquad
\Delta\theta_{\text{bt}} \approx \frac{\beta_{\text{ew}}}{\text{GCR}}
```

an East-West cross-slope of $`4.35\,\%`$ ($`\beta_{\text{ew}} = 2.49^\circ`$) combined with $`24.6\text{ mm}`$ pile-top
RMS variance on Station 3 (`INV-3`) produces a $`7.14^\circ`$ backtracking mismatch and a **`0.90 pp`** September PAC
performance loss.

### 3. 3D canopy shadow raycasting and MPPT string dropout threshold

For each 15-minute timestamp with solar elevation $`\alpha_{\text{sun}} > 2^\circ`$ and solar azimuth $`\gamma_{\text{sun}}`$,
a ray cast from string sample point $`(x_s, y_s, z_{\text{axis}})`$ at distance $`d \in [2\text{ m}, 150\text{ m}]`$ has
height $`z_{\text{ray}}(d) = z_{\text{axis}} + d\tan\alpha_{\text{sun}}`$ above `(x_s + d sin(gamma), y_s + d cos(gamma))`.
The sample point is occluded whenever the 1 m CHM surface exceeds the ray height:

```math
z_{\text{ground}}(x_s + d\sin\gamma_{\text{sun}},\, y_s + d\cos\gamma_{\text{sun}}) + h_{\text{CHM}}(x_s + d\sin\gamma_{\text{sun}},\, y_s + d\cos\gamma_{\text{sun}}) > z_{\text{axis}} + d\tan\alpha_{\text{sun}}
```

Each string comprises $`N_{\text{mod}} = 28`$ half-cut modules ($`N_{\text{sub}} = 84`$ series bypass-diode sub-strings,
$`V_{\text{mp,STC}} = 1,092\text{ V}`$). Under direct beam illumination ($`f_{\text{beam}} \ge 0.45`$), when $`n_{\text{sh}}`$
sub-strings are shaded and bypassed ($`V_{\text{diode}} \approx 0.55\text{ V}`$), the shaded string's global maximum-power
voltage drops to:

```math
V_{\text{mp,shaded}}(n_{\text{sh}}) = V_{\text{mp,unshaded}}\left(1 - \frac{n_{\text{sh}}}{84}\right) - n_{\text{sh}}\,V_{\text{diode}}
```

Once $`n_{\text{sh}} \ge 12`$ sub-strings (`4` modules, or `14 %` of the string length), $`V_{\text{mp,shaded}}`$ falls
below $`915\text{ V}`$—dropping beneath the voltage clamped by the parallel unshaded string on the same MPPT input and the
inverter's lower MPPT window, causing **string current dropout**.

### 4. IEC 61724-1 temperature-corrected Performance Ratio

Over valid daytime 15-minute intervals ($`G_{\text{POA},t} \ge 50\text{ W/m}^2`$), the temperature-corrected Performance
Ratio referenced to $`T_{\text{ref}} = 20^\circ\text{C}`$ with module power temperature coefficient
$`\gamma_P = -0.34\,\%/^\circ\text{C}`$ is:

```math
\text{PR}_{T\text{-corr}} = \frac{\sum_t E_{\text{AC},t}}{\sum_t P_0 \left(\dfrac{G_{\text{POA},t}}{1000\text{ W/m}^2}\right)\left[1 + \gamma_P\left(T_{\text{mod},t} - T_{\text{ref}}\right)\right]\Delta t} \times 100\,\%
```

## Limitations

- **Rigid canopy geometry without seasonal leaf-area-index (LAI) porosity:** The 1 m CHM raster is treated as an opaque
  crown envelope whenever $`h_{\text{CHM}} > 2\text{ m}`$ and $`f_{\text{beam}} \ge 0.45`$. In late October or November,
  deciduous birch crowns partially defoliate and transmit `20–35 %` of direct beam radiation, reducing the frequency of
  hard MPPT string dropouts relative to dense evergreen Scots pine stands.
- **2-string-per-MPPT clamping assumption:** String dropout thresholds are modelled for commercial string inverters with
  two parallel `28-module` strings per MPPT input (`V_mppt,min = 915 V`). Central inverters with wider MPPT windows or
  single-string-per-MPPT topologies can track further down the bypassed voltage knee if global MPPT sweeps are enabled.
- **Offline synthetic COG packaging for CI reproducibility:** By default (`offline=True`), `fetch_chm_window` encodes the
  calibrated Station 5 1 m CHM into an in-memory Deflate+Predictor=2 Cloud-Optimized GeoTIFF and reads it back through the
  binary strip range reader so `pytest` runs in 2 seconds without external S3 network calls. Passing `offline=False`
  queries the live AWS Open Data bucket (`s3://dataforgood-fb-data/forests/v1/alsgedi_global_v6_float/chm/`).

## Reproduce

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m pv_canopy_pac
```

`python -m pv_canopy_pac` runs the 1 m COG strip reader, the 3D driven-pile survey across `168` trackers, the 14-day
15-minute 3D CHM raycaster, and the IEC 61724-1 PAC reconciliation, writing the four CSV tables in `results/`, the four
PNG figures in `docs/img/`, and `docs/index.html` + `docs/data.js`.

## References

- IEC 61724-1:2021, *Photovoltaic system performance — Part 1: Monitoring*.
- Tolan, J. et al. (2024). Very high resolution canopy height maps from RGB imagery using self-supervised vision
  transformer and convolutional decoder trained on aerial lidar. *Remote Sensing of Environment*, 300, 113888
  (Meta / WRI 1 m Global Canopy Height Map on AWS Open Data).
- Krüger, L. (1912). *Konforme Abbildung des Erdellipsoids in der Ebene*. Royal Prussian Geodetic Institute, New Series 52
  (EPSG:2180 PUWG 1992 transverse Mercator projection).
- Marion, B. et al. (2013). New data set for validating PV module performance models. *IEEE PVSC*.

MIT licence.
