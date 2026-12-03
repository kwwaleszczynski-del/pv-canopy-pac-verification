"""Synthetic single-axis tracker plant: module and layout assumptions, block terrain and string / pile geometry.

Everything in this module is a stated design assumption of a hypothetical plant. Only the canopy around it is real.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ModuleSpec:
    """Representative 144 half-cell, 3-bypass-diode module datasheet values (not a specific product)."""

    p_stc_w: float = 550.0
    v_oc_v: float = 49.6
    v_mp_v: float = 41.7
    i_sc_a: float = 14.0
    i_mp_a: float = 13.2
    gamma_p_per_c: float = -0.0034
    length_m: float = 2.384             # across the tracker (1P portrait), i.e. the collector width
    width_m: float = 1.134              # along the torque tube
    half_cells_along_length: int = 24   # 2 x 12 half-cell rows; the two halves are wired in parallel
    v_bypass_module_v: float = 1.5      # 3 bypass diodes x ~0.5 V forward drop


@dataclass(frozen=True)
class LayoutSpec:
    """1P horizontal single-axis tracker block layout."""

    modules_per_string: int = 28
    strings_per_tracker: int = 2
    tracker_columns_per_block: int = 28
    trackers_per_column: int = 2
    row_pitch_m: float = 6.5
    module_pitch_m: float = 1.154       # along the torque tube, including inter-module gaps
    gap_between_trackers_m: float = 4.0
    piles_per_tracker: int = 11
    hub_height_m: float = 1.55
    max_rotation_deg: float = 55.0
    block_road_ew_m: float = 8.0        # extra spacing between block columns (on top of one row pitch)
    block_road_ns_m: float = 10.0
    block_columns: int = 2
    block_rows: int = 3
    fence_margin_m: float = 5.0

    @property
    def tracker_length_m(self) -> float:
        return self.strings_per_tracker * self.modules_per_string * self.module_pitch_m


@dataclass(frozen=True)
class TerrainSpec:
    """Synthetic as-built terrain of one block: planar slopes plus a gentle undulation, and pile driving tolerance."""

    block_id: str
    description: str
    ns_slope_pct: float        # rising towards North
    ew_slope_pct: float        # rising towards East
    pile_sigma_mm: float       # 1-sigma vertical pile-top driving error
    undulation_m: float = 0.10


DEFAULT_TERRAIN: tuple[TerrainSpec, ...] = (
    TerrainSpec("INV-1", "Flat outwash plain (NW block)", 0.62, 0.55, 6.8),
    TerrainSpec("INV-2", "Flat field next to the forest edge (NE block)", 0.74, 0.60, 7.1),
    TerrainSpec("INV-3", "Moraine ridge with E-W cross-slope (W-central block)", 1.85, 4.35, 24.5),
    TerrainSpec("INV-4", "Gentle plain next to the forest edge (E-central block)", -0.58, 0.52, 6.5),
    TerrainSpec("INV-5", "Gentle plain (SW block)", 0.85, 0.48, 7.2),
    TerrainSpec("INV-6", "Field next to the forest edge (SE block)", 0.92, 0.65, 7.5),
)


def gcr(layout: LayoutSpec = LayoutSpec(), module: ModuleSpec = ModuleSpec()) -> float:
    """Ground coverage ratio = collector width / row pitch."""
    return module.length_m / layout.row_pitch_m


def block_ground_z(terrain: TerrainSpec, x_m: np.ndarray, y_m: np.ndarray, xc: float, yc: float) -> np.ndarray:
    """Ground elevation [m] relative to the block centre."""
    dx = np.asarray(x_m, dtype=float) - xc
    dy = np.asarray(y_m, dtype=float) - yc
    return (
        terrain.ew_slope_pct / 100.0 * dx
        + terrain.ns_slope_pct / 100.0 * dy
        + terrain.undulation_m * np.sin(2.0 * math.pi * dx / 120.0) * np.cos(2.0 * math.pi * dy / 90.0)
    )


def build_layout(
    origin_x_m: float,
    origin_y_m: float,
    layout: LayoutSpec = LayoutSpec(),
    module: ModuleSpec = ModuleSpec(),
) -> dict[str, pd.DataFrame]:
    """
    Place `block_rows x block_columns` blocks with their south-west tracker axis end at (origin_x_m, origin_y_m).

    Blocks are numbered row by row from the north-west: INV-1 (NW), INV-2 (NE), INV-3, INV-4, INV-5 (SW), INV-6 (SE).
    Each tracker carries `strings_per_tracker` strings wired to one MPPT input.
    """
    l_t = layout.tracker_length_m
    block_w = (layout.tracker_columns_per_block - 1) * layout.row_pitch_m
    block_l = layout.trackers_per_column * l_t + (layout.trackers_per_column - 1) * layout.gap_between_trackers_m
    p_block_kwp = (
        layout.tracker_columns_per_block * layout.trackers_per_column * layout.strings_per_tracker
        * layout.modules_per_string * module.p_stc_w / 1000.0
    )

    blocks, trackers, strings = [], [], []
    b = 0
    for r in range(layout.block_rows):
        for c in range(layout.block_columns):
            b += 1
            block_id = f"INV-{b}"
            x0 = origin_x_m + c * (block_w + layout.row_pitch_m + layout.block_road_ew_m)
            y0 = origin_y_m + (layout.block_rows - 1 - r) * (block_l + layout.block_road_ns_m)
            blocks.append(
                {
                    "block_id": block_id,
                    "block_row": r,
                    "block_col": c,
                    "x_first_axis_m": x0,
                    "x_last_axis_m": x0 + block_w,
                    "y_south_m": y0,
                    "y_north_m": y0 + block_l,
                    "x_centre_m": x0 + 0.5 * block_w,
                    "y_centre_m": y0 + 0.5 * block_l,
                    "p_dc_kwp": p_block_kwp,
                }
            )
            for j in range(layout.tracker_columns_per_block):
                x_axis = x0 + j * layout.row_pitch_m
                for k in range(layout.trackers_per_column):
                    ys = y0 + k * (l_t + layout.gap_between_trackers_m)
                    tracker_id = f"{block_id}-C{j + 1:02d}-T{k + 1}"
                    trackers.append(
                        {
                            "block_id": block_id,
                            "tracker_id": tracker_id,
                            "column_idx": j,
                            "tracker_idx": k,
                            "x_axis_m": x_axis,
                            "y_start_m": ys,
                            "y_end_m": ys + l_t,
                        }
                    )
                    for s in range(layout.strings_per_tracker):
                        y_s = ys + s * layout.modules_per_string * layout.module_pitch_m
                        strings.append(
                            {
                                "block_id": block_id,
                                "tracker_id": tracker_id,
                                "string_id": f"{tracker_id}-S{s + 1}",
                                "mppt_id": f"{tracker_id}-MPPT",
                                "column_idx": j,
                                "x_axis_m": x_axis,
                                "y_start_m": y_s,
                                "y_end_m": y_s + layout.modules_per_string * layout.module_pitch_m,
                            }
                        )
    df_blocks = pd.DataFrame(blocks)
    fence = {
        "x_min_m": df_blocks["x_first_axis_m"].min() - 0.5 * module.length_m - layout.fence_margin_m,
        "x_max_m": df_blocks["x_last_axis_m"].max() + 0.5 * module.length_m + layout.fence_margin_m,
        "y_min_m": df_blocks["y_south_m"].min() - layout.fence_margin_m,
        "y_max_m": df_blocks["y_north_m"].max() + layout.fence_margin_m,
    }
    return {
        "blocks": df_blocks,
        "trackers": pd.DataFrame(trackers),
        "strings": pd.DataFrame(strings).reset_index(drop=True),
        "fence": pd.DataFrame([fence]),
    }


def module_centres_y(strings: pd.DataFrame, layout: LayoutSpec = LayoutSpec()) -> np.ndarray:
    """(n_strings, modules_per_string) array of module centre y-coordinates along each string."""
    offs = (np.arange(layout.modules_per_string) + 0.5) * layout.module_pitch_m
    return strings["y_start_m"].to_numpy()[:, None] + offs[None, :]
