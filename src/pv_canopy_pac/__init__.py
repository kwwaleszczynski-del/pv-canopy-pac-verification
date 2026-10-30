"""PV Canopy Height Map (1 m LiDAR CHM) horizon shading, 3D pile slope, and IEC 61724-1 PAC verification."""

from .chm_cog_reader import (
    CHMWindow,
    aws_chm_cog_url,
    build_synthetic_cog_bytes,
    decode_cog_deflate_strip,
    encode_cog_deflate_strip,
    epsg2180_to_epsg3857,
    epsg2180_to_wgs84,
    epsg3857_to_epsg2180,
    epsg3857_to_wgs84,
    fetch_chm_window,
    lonlat_to_quadkey,
    parse_minimal_tiff_ifd,
    read_cog_window_from_bytes,
    wgs84_to_epsg2180,
    wgs84_to_epsg3857,
)
from .pile_slope_3d import (
    TrackerPileFit,
    build_plant_pile_survey,
    compute_cross_slope_backtracking_loss,
    fit_tracker_pile_axis,
)
from .canopy_raycaster import (
    RaycastResult,
    compute_buffer_setback_sensitivity,
    raycast_station5_15min,
    raycast_station5_footprint_snapshot,
    solar_position,
)
from .pac_acceptance_test import (
    PACReconciliationSummary,
    run_pac_verification_campaign,
)

__all__ = [
    "CHMWindow",
    "PACReconciliationSummary",
    "RaycastResult",
    "TrackerPileFit",
    "aws_chm_cog_url",
    "build_plant_pile_survey",
    "build_synthetic_cog_bytes",
    "compute_buffer_setback_sensitivity",
    "compute_cross_slope_backtracking_loss",
    "decode_cog_deflate_strip",
    "encode_cog_deflate_strip",
    "epsg2180_to_epsg3857",
    "epsg2180_to_wgs84",
    "epsg3857_to_epsg2180",
    "epsg3857_to_wgs84",
    "fetch_chm_window",
    "fit_tracker_pile_axis",
    "lonlat_to_quadkey",
    "parse_minimal_tiff_ifd",
    "raycast_station5_15min",
    "raycast_station5_footprint_snapshot",
    "read_cog_window_from_bytes",
    "run_pac_verification_campaign",
    "solar_position",
    "wgs84_to_epsg2180",
    "wgs84_to_epsg3857",
]
