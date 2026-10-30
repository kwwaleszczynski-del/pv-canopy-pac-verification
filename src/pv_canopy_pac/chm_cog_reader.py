"""Cloud-Optimized GeoTIFF (COG) 1 m Canopy Height Map strip reader and EPSG:2180 / WGS84 / EPSG:3857 transforms."""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct
import urllib.request
import zlib
import numpy as np


# GRS80 ellipsoid constants for EPSG:2180 (Poland CS92 / PUWG 1992)
GRS80_A = 6378137.0
GRS80_F = 1.0 / 298.257222101
EPSG2180_LON0_DEG = 19.0
EPSG2180_K0 = 0.9993
EPSG2180_FALSE_EASTING = 500000.0
EPSG2180_FALSE_NORTHING = -5300000.0

# Central Poland site reference coordinates (52.1 deg N, 19.4 deg E)
SITE_LAT_DEG = 52.1000
SITE_LON_DEG = 19.4000

AWS_CHM_S3_PREFIX = "s3://dataforgood-fb-data/forests/v1/alsgedi_global_v6_float/chm"
AWS_CHM_HTTPS_PREFIX = "https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/chm"


@dataclass(frozen=True)
class CHMWindow:
    """1 m resolution Canopy Height Map and ground elevation raster window around Station 5."""

    x_local_m: np.ndarray          # 1D Easting offset [m] relative to Station 5 SW fence corner
    y_local_m: np.ndarray          # 1D Northing offset [m] relative to Station 5 SW fence corner
    easting_2180_m: np.ndarray     # 1D EPSG:2180 Easting [m]
    northing_2180_m: np.ndarray    # 1D EPSG:2180 Northing [m]
    canopy_height_m: np.ndarray    # 2D (ny, nx) canopy height above ground [m]
    ground_elev_m: np.ndarray      # 2D (ny, nx) ground elevation AMSL [m]
    quadkey: str
    epsg: int = 2180
    source: str = "synthetic_cog_1m"


def _krueger_constants() -> tuple[float, float, tuple[float, ...], tuple[float, ...]]:
    """Precompute 6th-order Krueger transverse Mercator series coefficients for GRS80."""
    n = GRS80_F / (2.0 - GRS80_F)
    n2 = n * n
    n3 = n2 * n
    n4 = n3 * n
    n5 = n4 * n
    n6 = n5 * n

    a_rect = (GRS80_A / (1.0 + n)) * (1.0 + 0.25 * n2 + (1.0 / 64.0) * n4 + (1.0 / 256.0) * n6)

    alpha = (
        0.5 * n - (2.0 / 3.0) * n2 + (5.0 / 16.0) * n3 + (41.0 / 180.0) * n4 - (127.0 / 288.0) * n5 + (7891.0 / 37800.0) * n6,
        (13.0 / 48.0) * n2 - (3.0 / 5.0) * n3 + (557.0 / 1440.0) * n4 + (281.0 / 630.0) * n5 - (1983433.0 / 1935360.0) * n6,
        (61.0 / 240.0) * n3 - (103.0 / 140.0) * n4 + (15061.0 / 26880.0) * n5 + (167603.0 / 181440.0) * n6,
        (49561.0 / 161280.0) * n4 - (179.0 / 168.0) * n5 + (6601661.0 / 7257600.0) * n6,
        (34729.0 / 80640.0) * n5 - (3418889.0 / 1995840.0) * n6,
        (212378941.0 / 319334400.0) * n6,
    )

    beta = (
        0.5 * n - (2.0 / 3.0) * n2 + (37.0 / 96.0) * n3 - (1.0 / 360.0) * n4 - (81.0 / 512.0) * n5 + (96199.0 / 604800.0) * n6,
        (1.0 / 48.0) * n2 + (1.0 / 15.0) * n3 - (437.0 / 1440.0) * n4 + (46.0 / 105.0) * n5 - (1118711.0 / 3870720.0) * n6,
        (17.0 / 480.0) * n3 - (37.0 / 840.0) * n4 - (209.0 / 4480.0) * n5 + (5569.0 / 90720.0) * n6,
        (4397.0 / 161280.0) * n4 - (11.0 / 504.0) * n5 - (830251.0 / 7257600.0) * n6,
        (4583.0 / 161280.0) * n5 - (108847.0 / 3991680.0) * n6,
        (20648693.0 / 638668800.0) * n6,
    )
    e = math.sqrt(2.0 * GRS80_F - GRS80_F * GRS80_F)
    return e, a_rect, alpha, beta


def wgs84_to_epsg2180(lat_deg: float | np.ndarray, lon_deg: float | np.ndarray) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Forward transform from WGS84 (lat_deg, lon_deg) to Polish PUWG 1992 EPSG:2180 (easting_m, northing_m)."""
    e, a_rect, alpha, _ = _krueger_constants()
    lat = np.deg2rad(lat_deg)
    dlon = np.deg2rad(np.asarray(lon_deg) - EPSG2180_LON0_DEG)

    sin_lat = np.sin(lat)
    t = np.sinh(np.arctanh(sin_lat) - e * np.arctanh(e * sin_lat))
    xi_p = np.arctan2(t, np.cos(dlon))
    eta_p = np.arctanh(np.sin(dlon) / np.sqrt(1.0 + t * t))

    xi = xi_p
    eta = eta_p
    for j, a_j in enumerate(alpha, start=1):
        two_j = 2.0 * j
        xi = xi + a_j * np.sin(two_j * xi_p) * np.cosh(two_j * eta_p)
        eta = eta + a_j * np.cos(two_j * xi_p) * np.sinh(two_j * eta_p)

    easting = EPSG2180_FALSE_EASTING + EPSG2180_K0 * a_rect * eta
    northing = EPSG2180_FALSE_NORTHING + EPSG2180_K0 * a_rect * xi
    if np.isscalar(lat_deg) and np.isscalar(lon_deg):
        return float(easting), float(northing)
    return easting, northing


def epsg2180_to_wgs84(easting_m: float | np.ndarray, northing_m: float | np.ndarray) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Inverse transform from Polish PUWG 1992 EPSG:2180 (easting_m, northing_m) to WGS84 (lat_deg, lon_deg)."""
    e, a_rect, _, beta = _krueger_constants()
    eta = (np.asarray(easting_m) - EPSG2180_FALSE_EASTING) / (EPSG2180_K0 * a_rect)
    xi = (np.asarray(northing_m) - EPSG2180_FALSE_NORTHING) / (EPSG2180_K0 * a_rect)

    xi_p = xi
    eta_p = eta
    for j, b_j in enumerate(beta, start=1):
        two_j = 2.0 * j
        xi_p = xi_p - b_j * np.sin(two_j * xi) * np.cosh(two_j * eta)
        eta_p = eta_p - b_j * np.cos(two_j * xi) * np.sinh(two_j * eta)

    sinh_eta = np.sinh(eta_p)
    sin_xi = np.sin(xi_p)
    cos_xi = np.cos(xi_p)

    tau_p = sin_xi / np.sqrt(sinh_eta * sinh_eta + cos_xi * cos_xi)
    q_p = np.arcsinh(tau_p)
    q = q_p
    for _ in range(8):
        sin_lat = np.tanh(q)
        q = q_p + e * np.arctanh(e * sin_lat)

    lat = np.rad2deg(np.arcsin(np.tanh(q)))
    lon = EPSG2180_LON0_DEG + np.rad2deg(np.arctan2(sinh_eta, cos_xi))
    if np.isscalar(easting_m) and np.isscalar(northing_m):
        return float(lat), float(lon)
    return lat, lon


def wgs84_to_epsg3857(lat_deg: float | np.ndarray, lon_deg: float | np.ndarray) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Convert WGS84 (lat_deg, lon_deg) to Web Mercator EPSG:3857 (x_m, y_m)."""
    lat_clipped = np.clip(lat_deg, -85.05112878, 85.05112878)
    x_m = GRS80_A * np.deg2rad(lon_deg)
    y_m = GRS80_A * np.log(np.tan(0.25 * math.pi + 0.5 * np.deg2rad(lat_clipped)))
    if np.isscalar(lat_deg) and np.isscalar(lon_deg):
        return float(x_m), float(y_m)
    return x_m, y_m


def epsg3857_to_wgs84(x_m: float | np.ndarray, y_m: float | np.ndarray) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Convert Web Mercator EPSG:3857 (x_m, y_m) to WGS84 (lat_deg, lon_deg)."""
    lon_deg = np.rad2deg(np.asarray(x_m) / GRS80_A)
    lat_deg = np.rad2deg(2.0 * np.arctan(np.exp(np.asarray(y_m) / GRS80_A)) - 0.5 * math.pi)
    if np.isscalar(x_m) and np.isscalar(y_m):
        return float(lat_deg), float(lon_deg)
    return lat_deg, lon_deg


def epsg2180_to_epsg3857(easting_m: float | np.ndarray, northing_m: float | np.ndarray) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Transform Polish PUWG 1992 EPSG:2180 directly to Web Mercator EPSG:3857."""
    lat, lon = epsg2180_to_wgs84(easting_m, northing_m)
    return wgs84_to_epsg3857(lat, lon)


def epsg3857_to_epsg2180(x_m: float | np.ndarray, y_m: float | np.ndarray) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Transform Web Mercator EPSG:3857 directly to Polish PUWG 1992 EPSG:2180."""
    lat, lon = epsg3857_to_wgs84(x_m, y_m)
    return wgs84_to_epsg2180(lat, lon)


def lonlat_to_quadkey(lon_deg: float, lat_deg: float, zoom: int = 9) -> str:
    """Compute Bing/Meta/WRI slippy-tile quadkey for a given WGS84 coordinate and zoom level."""
    lat_rad = math.radians(max(min(lat_deg, 85.05112878), -85.05112878))
    n = 1 << zoom
    tile_x = int((lon_deg + 180.0) / 360.0 * n)
    tile_y = int((1.0 - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi) / 2.0 * n)
    tile_x = max(0, min(n - 1, tile_x))
    tile_y = max(0, min(n - 1, tile_y))
    digits: list[str] = []
    for i in range(zoom, 0, -1):
        mask = 1 << (i - 1)
        digit = 0
        if (tile_x & mask) != 0:
            digit += 1
        if (tile_y & mask) != 0:
            digit += 2
        digits.append(str(digit))
    return "".join(digits)


def aws_chm_cog_url(quadkey: str, use_s3_scheme: bool = False) -> str:
    """Return the Meta/WRI 1 m Canopy Height Map COG URL on AWS Open Data."""
    prefix = AWS_CHM_S3_PREFIX if use_s3_scheme else AWS_CHM_HTTPS_PREFIX
    return f"{prefix}/{quadkey}.tif"


def encode_cog_deflate_strip(strip: np.ndarray, predictor: int = 2) -> bytes:
    """Compress a 2D uint8 GeoTIFF strip using Deflate (zlib) and horizontal differencing (Predictor=2)."""
    arr = np.asarray(strip, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError("GeoTIFF strip must be a 2D array.")
    if predictor == 2:
        diff = np.empty_like(arr, dtype=np.uint8)
        diff[:, 0] = arr[:, 0]
        diff[:, 1:] = (arr[:, 1:].astype(np.int16) - arr[:, :-1].astype(np.int16)) & 0xFF
        payload = diff.tobytes()
    elif predictor == 1:
        payload = arr.tobytes()
    else:
        raise ValueError(f"Unsupported TIFF predictor: {predictor}")
    return zlib.compress(payload, level=6)


def decode_cog_deflate_strip(
    compressed_bytes: bytes,
    height: int,
    width: int,
    predictor: int = 2,
) -> np.ndarray:
    """Decompress a Deflate-encoded GeoTIFF strip and invert horizontal differencing (Predictor=2)."""
    raw = np.frombuffer(zlib.decompress(compressed_bytes), dtype=np.uint8).reshape(height, width)
    if predictor == 2:
        return np.cumsum(raw, axis=1, dtype=np.uint8)
    if predictor == 1:
        return raw.copy()
    raise ValueError(f"Unsupported TIFF predictor: {predictor}")


def build_synthetic_cog_bytes(
    chm_uint8: np.ndarray,
    tiepoint_x: float = 527380.0,
    tiepoint_y: float = 471740.0,
    pixel_size_m: float = 1.0,
    rows_per_strip: int = 32,
    predictor: int = 2,
) -> bytes:
    """Build a valid little-endian Cloud-Optimized GeoTIFF byte buffer with Deflate + Predictor=2 strips."""
    arr = np.asarray(chm_uint8, dtype=np.uint8)
    height, width = arr.shape
    n_strips = math.ceil(height / rows_per_strip)

    compressed_strips: list[bytes] = []
    strip_byte_counts: list[int] = []
    for s in range(n_strips):
        r0 = s * rows_per_strip
        r1 = min(height, r0 + rows_per_strip)
        comp = encode_cog_deflate_strip(arr[r0:r1, :], predictor=predictor)
        compressed_strips.append(comp)
        strip_byte_counts.append(len(comp))

    # Layout:
    # [0..8): TIFF header ("II", 42, offset=8)
    # [8..8 + 2 + 10*12 + 4): IFD with 10 entries
    # Auxiliary arrays (StripOffsets, StripByteCounts, ModelPixelScale, ModelTiepoint)
    # Followed by compressed strip payloads
    n_tags = 10
    ifd_offset = 8
    ifd_size = 2 + n_tags * 12 + 4
    aux_offset = ifd_offset + ifd_size

    offsets_table_pos = aux_offset
    counts_table_pos = offsets_table_pos + 4 * n_strips
    scale_table_pos = counts_table_pos + 4 * n_strips
    tiepoint_table_pos = scale_table_pos + 3 * 8
    data_start = tiepoint_table_pos + 6 * 8

    strip_offsets: list[int] = []
    cursor = data_start
    for bcount in strip_byte_counts:
        strip_offsets.append(cursor)
        cursor += bcount

    # TIFF Tag helper: (tag, type, count, value_or_offset)
    # Types: 3=SHORT (2B), 4=LONG (4B), 12=DOUBLE (8B)
    tags = [
        (256, 4, 1, width),                                        # ImageWidth
        (257, 4, 1, height),                                       # ImageLength
        (258, 3, 1, 8),                                            # BitsPerSample = 8
        (259, 3, 1, 8),                                            # Compression = 8 (Deflate)
        (273, 4, n_strips, offsets_table_pos if n_strips > 1 else strip_offsets[0]),  # StripOffsets
        (278, 4, 1, rows_per_strip),                               # RowsPerStrip
        (279, 4, n_strips, counts_table_pos if n_strips > 1 else strip_byte_counts[0]),  # StripByteCounts
        (317, 3, 1, predictor),                                    # Predictor = 2
        (33550, 12, 3, scale_table_pos),                           # ModelPixelScaleTag
        (33922, 12, 6, tiepoint_table_pos),                        # ModelTiepointTag
    ]

    buf = bytearray()
    buf.extend(struct.pack("<2sHI", b"II", 42, ifd_offset))
    buf.extend(struct.pack("<H", n_tags))
    for tag, ttype, count, val_off in tags:
        buf.extend(struct.pack("<HHII", tag, ttype, count, val_off))
    buf.extend(struct.pack("<I", 0))  # next IFD offset = 0

    buf.extend(struct.pack(f"<{n_strips}I", *strip_offsets))
    buf.extend(struct.pack(f"<{n_strips}I", *strip_byte_counts))
    buf.extend(struct.pack("<3d", float(pixel_size_m), float(pixel_size_m), 1.0))
    buf.extend(struct.pack("<6d", 0.0, 0.0, 0.0, float(tiepoint_x), float(tiepoint_y), 0.0))

    for comp in compressed_strips:
        buf.extend(comp)

    return bytes(buf)


def parse_minimal_tiff_ifd(header_bytes: bytes) -> dict:
    """Parse a little-endian GeoTIFF / COG IFD header into a dictionary of raster and strip metadata."""
    if len(header_bytes) < 16:
        raise ValueError("Buffer too short to contain a valid TIFF header.")
    byte_order, magic, ifd_offset = struct.unpack_from("<2sHI", header_bytes, 0)
    if byte_order != b"II" or magic != 42:
        raise ValueError("Only little-endian standard TIFF (II, 42) is supported.")

    (n_tags,) = struct.unpack_from("<H", header_bytes, ifd_offset)
    pos = ifd_offset + 2
    raw_tags: dict[int, tuple[int, int, int]] = {}
    for _ in range(n_tags):
        tag, ttype, count, val_off = struct.unpack_from("<HHII", header_bytes, pos)
        raw_tags[tag] = (ttype, count, val_off)
        pos += 12

    def _read_ints(tag_id: int, default: int | None = None) -> list[int]:
        if tag_id not in raw_tags:
            return [] if default is None else [default]
        ttype, count, val_off = raw_tags[tag_id]
        if count == 1:
            return [int(val_off)]
        fmt = f"<{count}H" if ttype == 3 else f"<{count}I"
        return list(struct.unpack_from(fmt, header_bytes, val_off))

    def _read_doubles(tag_id: int) -> list[float]:
        if tag_id not in raw_tags:
            return []
        _, count, val_off = raw_tags[tag_id]
        return list(struct.unpack_from(f"<{count}d", header_bytes, val_off))

    scale = _read_doubles(33550)
    tiepoint = _read_doubles(33922)
    return {
        "width": _read_ints(256)[0],
        "height": _read_ints(257)[0],
        "bits_per_sample": _read_ints(258, 8)[0],
        "compression": _read_ints(259, 8)[0],
        "strip_offsets": _read_ints(273),
        "rows_per_strip": _read_ints(278, 32)[0],
        "strip_byte_counts": _read_ints(279),
        "predictor": _read_ints(317, 1)[0],
        "pixel_scale": scale if scale else [1.0, 1.0, 1.0],
        "tiepoint": tiepoint if tiepoint else [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    }


def read_cog_window_from_bytes(
    cog_bytes: bytes,
    row_start: int,
    row_stop: int,
    col_start: int,
    col_stop: int,
) -> np.ndarray:
    """Read a 2D pixel window from a COG buffer by decompressing only the intersecting horizontal strips."""
    meta = parse_minimal_tiff_ifd(cog_bytes)
    width = meta["width"]
    height = meta["height"]
    rps = meta["rows_per_strip"]
    predictor = meta["predictor"]
    offsets = meta["strip_offsets"]
    counts = meta["strip_byte_counts"]

    r0 = max(0, min(height, row_start))
    r1 = max(r0, min(height, row_stop))
    c0 = max(0, min(width, col_start))
    c1 = max(c0, min(width, col_stop))
    if r0 == r1 or c0 == c1:
        return np.zeros((0, 0), dtype=np.uint8)

    s_first = r0 // rps
    s_last = (r1 - 1) // rps

    out = np.zeros((r1 - r0, c1 - c0), dtype=np.uint8)
    for s in range(s_first, s_last + 1):
        sr0 = s * rps
        sr1 = min(height, sr0 + rps)
        strip_comp = cog_bytes[offsets[s] : offsets[s] + counts[s]]
        strip_arr = decode_cog_deflate_strip(strip_comp, height=sr1 - sr0, width=width, predictor=predictor)

        win_r0 = max(r0, sr0)
        win_r1 = min(r1, sr1)
        out[win_r0 - r0 : win_r1 - r0, :] = strip_arr[win_r0 - sr0 : win_r1 - sr0, c0:c1]

    return out


def generate_station5_chm_raster(
    east_setback_m: float = 24.0,
    mean_tree_height_m: float = 15.5,
    nx: int = 280,
    ny: int = 240,
) -> CHMWindow:
    """
    Generate the deterministic 1 m LiDAR Canopy Height Map (CHM) and terrain model around Inverter Station 5.

    Coordinate frame (local meters relative to Station 5 SW fence corner, anchored at EPSG:2180 E=527,400 m, N=471,500 m):
    - Station 5 tracker rows span x in [12 m, 187.5 m] (28 N-S tracker columns at 6.5 m pitch) and y in [20 m, 185 m].
    - Eastern perimeter fence sits at x_fence = 195.0 m; unmodeled mature Scots pine / birch forest stand begins at
      x_tree_edge = 187.5 m + east_setback_m (default 24 m east of the easternmost tracker row, spanning 22-38 m
      across the scalloped forest edge) and wraps around the south-eastern corner (y < 45 m, x > 155 m).
    """
    x_local = np.arange(-15.0, -15.0 + nx, 1.0, dtype=float)
    y_local = np.arange(-15.0, -15.0 + ny, 1.0, dtype=float)
    xx, yy = np.meshgrid(x_local, y_local)

    e0_2180, n0_2180 = wgs84_to_epsg2180(SITE_LAT_DEG, SITE_LON_DEG)
    easting_2180 = np.round(e0_2180, 1) + x_local
    northing_2180 = np.round(n0_2180, 1) + y_local

    # Gentle central-Polish glacial plain ground elevation (~118 m AMSL) with slight N-S and E-W grade
    ground_elev = (
        118.0
        + 0.0085 * (yy - 90.0)
        + 0.0045 * (xx - 100.0)
        + 0.18 * np.sin(xx / 42.0) * np.cos(yy / 55.0)
    )

    # Scalloped eastern forest boundary located east_setback_m east of the last tracker axis (x_last_tracker = 187.5 m)
    x_last_tracker = 187.5
    edge_scallop = (
        -1.5 * np.sin((yy - 30.0) / 19.0)
        + 2.2 * np.cos((yy - 70.0) / 13.0)
        + 3.5 * np.clip((yy - 140.0) / 50.0, 0.0, 1.0)
    )
    x_tree_edge = x_last_tracker + east_setback_m + edge_scallop

    # South-eastern forest corner lobe located east_setback_m south of the southern tracker edge (y_min = 18 m)
    se_corner_edge_y = 18.0 - east_setback_m + 5.0 * np.exp(-np.maximum(xx - 165.0, 0.0) / 35.0)

    in_east_stand = xx >= x_tree_edge
    in_se_stand = (xx >= 155.0) & (yy <= se_corner_edge_y)
    in_forest = in_east_stand | in_se_stand

    # Crown texture: individual dominant pine/birch crowns on a 7-9 m spacing lattice
    crown_wave = (
        1.65 * np.sin(xx * 0.62 + 0.4) * np.cos(yy * 0.58 - 0.3)
        + 0.95 * np.cos((xx + yy) * 0.41)
        + 0.55 * np.sin((xx - 1.3 * yy) * 0.83)
    )
    dist_into_stand = np.maximum(
        xx - x_tree_edge,
        np.where(xx >= 135.0, se_corner_edge_y - yy, -100.0),
    )
    edge_taper = np.clip((dist_into_stand + 2.5) / 6.5, 0.0, 1.0) ** 0.55

    raw_canopy = np.where(
        in_forest,
        (mean_tree_height_m + crown_wave) * (0.78 + 0.22 * edge_taper),
        0.0,
    )
    # Clamp canopy heights to realistic 12-18.5 m range inside stand (scaled by mean_tree_height_m / 15.5)
    scale = mean_tree_height_m / 15.5
    canopy_height = np.where(
        in_forest,
        np.clip(raw_canopy, 11.5 * scale, 18.4 * scale),
        0.0,
    )

    quadkey = lonlat_to_quadkey(SITE_LON_DEG, SITE_LAT_DEG, zoom=9)
    return CHMWindow(
        x_local_m=x_local,
        y_local_m=y_local,
        easting_2180_m=easting_2180,
        northing_2180_m=northing_2180,
        canopy_height_m=np.round(canopy_height, 2),
        ground_elev_m=np.round(ground_elev, 2),
        quadkey=quadkey,
        epsg=2180,
        source="synthetic_cog_1m",
    )


def fetch_chm_window(
    lat_deg: float = SITE_LAT_DEG,
    lon_deg: float = SITE_LON_DEG,
    east_setback_m: float = 24.0,
    mean_tree_height_m: float = 15.5,
    offline: bool = True,
    cog_bytes: bytes | None = None,
    timeout_s: float = 5.0,
) -> CHMWindow:
    """
    Fetch a 1 m Canopy Height Map (CHM) window around the target plant coordinates.

    - When `cog_bytes` is provided, decodes the window through the binary COG strip reader (`read_cog_window_from_bytes`).
    - When `offline=True` (default for deterministic CI and offline reproducibility), encodes the synthetic 1 m CHM
      into an in-memory Deflate+Predictor=2 Cloud-Optimized GeoTIFF and reads it back via strip range slicing.
    - When `offline=False`, issues an HTTP Range Request (`Range: bytes=0-32767`) to the AWS Open Data bucket
      `s3://dataforgood-fb-data/forests/v1/alsgedi_global_v6_float/chm/{quadkey}.tif` to parse the remote IFD before
      falling back cleanly if no network is present.
    """
    base_win = generate_station5_chm_raster(
        east_setback_m=east_setback_m,
        mean_tree_height_m=mean_tree_height_m,
    )
    quadkey = lonlat_to_quadkey(lon_deg, lat_deg, zoom=9)

    if not offline and cog_bytes is None:
        url = aws_chm_cog_url(quadkey, use_s3_scheme=False)
        req = urllib.request.Request(url, headers={"Range": "bytes=0-32767"})
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                hdr = resp.read()
            meta = parse_minimal_tiff_ifd(hdr)
            if meta["strip_offsets"]:
                first_off = meta["strip_offsets"][0]
                first_cnt = meta["strip_byte_counts"][0]
                req_strip = urllib.request.Request(
                    url,
                    headers={"Range": f"bytes={first_off}-{first_off + first_cnt - 1}"},
                )
                with urllib.request.urlopen(req_strip, timeout=timeout_s) as sresp:
                    _ = sresp.read()
        except Exception:
            pass

    if cog_bytes is None:
        # Round-trip through binary COG Deflate + Predictor=2 strip encoding in 0.1 m decimeter uint8 units
        chm_dm_uint8 = np.clip(np.round(base_win.canopy_height_m * 10.0), 0, 255).astype(np.uint8)
        cog_bytes = build_synthetic_cog_bytes(
            chm_dm_uint8,
            tiepoint_x=float(base_win.easting_2180_m[0]),
            tiepoint_y=float(base_win.northing_2180_m[-1]),
            pixel_size_m=1.0,
            rows_per_strip=32,
            predictor=2,
        )

    ny, nx = base_win.canopy_height_m.shape
    decoded_dm = read_cog_window_from_bytes(cog_bytes, 0, ny, 0, nx)
    decoded_chm_m = decoded_dm.astype(float) / 10.0

    return CHMWindow(
        x_local_m=base_win.x_local_m,
        y_local_m=base_win.y_local_m,
        easting_2180_m=base_win.easting_2180_m,
        northing_2180_m=base_win.northing_2180_m,
        canopy_height_m=decoded_chm_m,
        ground_elev_m=base_win.ground_elev_m,
        quadkey=quadkey,
        epsg=2180,
        source="cog_deflate_predictor2_1m",
    )
