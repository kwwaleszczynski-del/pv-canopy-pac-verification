"""Meta/WRI 1 m Canopy Height Map (CHM) GeoTIFF strip reader and EPSG:2180 / WGS84 / EPSG:3857 transforms.

The global CHM tiles (Tolan et al. 2024) are published on AWS Open Data as zoom-9 quadkey GeoTIFFs in Web Mercator
(EPSG:3857). Each tile is a 65,536 x 65,536 px little-endian BigTIFF with one-row Deflate strips and horizontal
differencing (Predictor = 2). `read_remote_strip_window` fetches only the strip-offset entries and the strips that
intersect a requested window through HTTP range requests, so a ~1.5 km window costs ~10 MB instead of the ~225 MB tile.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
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

AWS_CHM_S3_PREFIX = "s3://dataforgood-fb-data/forests/v1/alsgedi_global_v6_float/chm"
AWS_CHM_HTTPS_PREFIX = "https://dataforgood-fb-data.s3.amazonaws.com/forests/v1/alsgedi_global_v6_float/chm"
CHM_LICENCE = "CC BY 4.0 (Meta and WRI 2024, High Resolution Canopy Height Maps; source imagery (c) Maxar)"


@dataclass(frozen=True)
class CHMWindow:
    """Canopy height window in a local metric frame (x east, y north, origin at the window's south-west corner)."""

    canopy_height_m: np.ndarray    # 2D (ny, nx) canopy height above ground [m]; row 0 is the southern edge
    pixel_size_m: float            # ground pixel size [m] (Web Mercator pixel x cos(latitude))
    origin_lat_deg: float          # WGS84 latitude of the south-west window corner
    origin_lon_deg: float          # WGS84 longitude of the south-west window corner
    source: dict = field(default_factory=dict)

    @property
    def x_local_m(self) -> np.ndarray:
        return (np.arange(self.canopy_height_m.shape[1]) + 0.5) * self.pixel_size_m

    @property
    def y_local_m(self) -> np.ndarray:
        return (np.arange(self.canopy_height_m.shape[0]) + 0.5) * self.pixel_size_m

    def local_to_wgs84(self, x_m: float, y_m: float) -> tuple[float, float]:
        """Convert local metres (x east, y north from the SW corner) to WGS84 (lat_deg, lon_deg)."""
        scale = math.cos(math.radians(self.origin_lat_deg))
        mx0, my0 = wgs84_to_epsg3857(self.origin_lat_deg, self.origin_lon_deg)
        return epsg3857_to_wgs84(mx0 + x_m / scale, my0 + y_m / scale)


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
    tiepoint_x: float = 0.0,
    tiepoint_y: float = 0.0,
    pixel_size_m: float = 1.0,
    rows_per_strip: int = 32,
    predictor: int = 2,
    bigtiff: bool = False,
) -> bytes:
    """Build a little-endian (Big)TIFF byte buffer with Deflate + Predictor strips (used to test the reader)."""
    arr = np.asarray(chm_uint8, dtype=np.uint8)
    height, width = arr.shape
    n_strips = math.ceil(height / rows_per_strip)

    compressed_strips: list[bytes] = []
    for s in range(n_strips):
        r0 = s * rows_per_strip
        r1 = min(height, r0 + rows_per_strip)
        compressed_strips.append(encode_cog_deflate_strip(arr[r0:r1, :], predictor=predictor))
    strip_byte_counts = [len(c) for c in compressed_strips]

    n_tags = 10
    if bigtiff:
        header_size, entry_size, count_size, off_fmt, off_size = 16, 20, 8, "Q", 8
    else:
        header_size, entry_size, count_size, off_fmt, off_size = 8, 12, 2, "I", 4
    ifd_offset = header_size
    ifd_size = count_size + n_tags * entry_size + off_size
    offsets_table_pos = ifd_offset + ifd_size
    counts_table_pos = offsets_table_pos + off_size * n_strips
    scale_table_pos = counts_table_pos + off_size * n_strips
    tiepoint_table_pos = scale_table_pos + 3 * 8
    data_start = tiepoint_table_pos + 6 * 8

    strip_offsets: list[int] = []
    cursor = data_start
    for bcount in strip_byte_counts:
        strip_offsets.append(cursor)
        cursor += bcount

    long_type = 16 if bigtiff else 4  # LONG8 in BigTIFF, LONG in classic TIFF
    tags = [
        (256, 4, 1, width),                                        # ImageWidth
        (257, 4, 1, height),                                       # ImageLength
        (258, 3, 1, 8),                                            # BitsPerSample = 8
        (259, 3, 1, 8),                                            # Compression = 8 (Deflate)
        (273, long_type, n_strips, offsets_table_pos if n_strips > 1 else strip_offsets[0]),  # StripOffsets
        (278, 4, 1, rows_per_strip),                               # RowsPerStrip
        (279, long_type, n_strips, counts_table_pos if n_strips > 1 else strip_byte_counts[0]),  # StripByteCounts
        (317, 3, 1, predictor),                                    # Predictor
        (33550, 12, 3, scale_table_pos),                           # ModelPixelScaleTag
        (33922, 12, 6, tiepoint_table_pos),                        # ModelTiepointTag
    ]

    buf = bytearray()
    if bigtiff:
        buf.extend(struct.pack("<2sHHHQ", b"II", 43, 8, 0, ifd_offset))
        buf.extend(struct.pack("<Q", n_tags))
        for tag, ttype, count, val_off in tags:
            buf.extend(struct.pack("<HHQQ", tag, ttype, count, val_off))
        buf.extend(struct.pack("<Q", 0))
    else:
        buf.extend(struct.pack("<2sHI", b"II", 42, ifd_offset))
        buf.extend(struct.pack("<H", n_tags))
        for tag, ttype, count, val_off in tags:
            buf.extend(struct.pack("<HHII", tag, ttype, count, val_off))
        buf.extend(struct.pack("<I", 0))

    buf.extend(struct.pack(f"<{n_strips}{off_fmt}", *strip_offsets))
    buf.extend(struct.pack(f"<{n_strips}{off_fmt}", *strip_byte_counts))
    buf.extend(struct.pack("<3d", float(pixel_size_m), float(pixel_size_m), 0.0))
    buf.extend(struct.pack("<6d", 0.0, 0.0, 0.0, float(tiepoint_x), float(tiepoint_y), 0.0))
    for comp in compressed_strips:
        buf.extend(comp)
    return bytes(buf)


_TIFF_TYPE_FMT = {1: ("B", 1), 2: ("s", 1), 3: ("H", 2), 4: ("I", 4), 12: ("d", 8), 16: ("Q", 8)}


def _read_ifd_entries(header_bytes: bytes) -> tuple[bool, dict[int, tuple[int, int, bytes]]]:
    """Return (is_bigtiff, {tag: (type, count, raw value/offset field)}) for the first IFD."""
    if len(header_bytes) < 16:
        raise ValueError("Buffer too short to contain a valid TIFF header.")
    byte_order, magic = struct.unpack_from("<2sH", header_bytes, 0)
    if byte_order != b"II" or magic not in (42, 43):
        raise ValueError("Only little-endian TIFF (II, 42) and BigTIFF (II, 43) are supported.")
    big = magic == 43
    if big:
        (ifd_offset,) = struct.unpack_from("<Q", header_bytes, 8)
        (n_tags,) = struct.unpack_from("<Q", header_bytes, ifd_offset)
        pos, entry, raw_len = ifd_offset + 8, 20, 8
    else:
        (ifd_offset,) = struct.unpack_from("<I", header_bytes, 4)
        (n_tags,) = struct.unpack_from("<H", header_bytes, ifd_offset)
        pos, entry, raw_len = ifd_offset + 2, 12, 4
    entries: dict[int, tuple[int, int, bytes]] = {}
    for _ in range(n_tags):
        if big:
            tag, ttype, count = struct.unpack_from("<HHQ", header_bytes, pos)
            raw = header_bytes[pos + 12 : pos + 20]
        else:
            tag, ttype, count = struct.unpack_from("<HHI", header_bytes, pos)
            raw = header_bytes[pos + 8 : pos + 12]
        entries[tag] = (ttype, count, raw[:raw_len])
        pos += entry
    return big, entries


def _tag_array_location(big: bool, entry: tuple[int, int, bytes]) -> tuple[str, int, int, int | None]:
    """Return (struct format char, item size, count, file offset or None when the values are inline)."""
    ttype, count, raw = entry
    fmt, size = _TIFF_TYPE_FMT[ttype]
    if size * count <= len(raw):
        return fmt, size, count, None
    (offset,) = struct.unpack("<Q" if big else "<I", raw)
    return fmt, size, count, int(offset)


def _tag_values(big: bool, entry: tuple[int, int, bytes], read_at) -> list:
    fmt, size, count, offset = _tag_array_location(big, entry)
    data = entry[2][: size * count] if offset is None else read_at(offset, size * count)
    if fmt == "s":
        return [data.rstrip(b"\x00").decode("ascii", errors="replace")]
    return list(struct.unpack(f"<{count}{fmt}", data))


def parse_minimal_tiff_ifd(header_bytes: bytes) -> dict:
    """Parse an in-memory little-endian GeoTIFF / BigTIFF IFD into raster and strip metadata."""
    big, entries = _read_ifd_entries(header_bytes)

    def read_at(offset: int, n: int) -> bytes:
        return header_bytes[offset : offset + n]

    def ints(tag_id: int, default: int | None = None) -> list[int]:
        if tag_id not in entries:
            return [] if default is None else [default]
        return [int(v) for v in _tag_values(big, entries[tag_id], read_at)]

    def doubles(tag_id: int) -> list[float]:
        return [float(v) for v in _tag_values(big, entries[tag_id], read_at)] if tag_id in entries else []

    scale = doubles(33550)
    tiepoint = doubles(33922)
    return {
        "bigtiff": big,
        "width": ints(256)[0],
        "height": ints(257)[0],
        "bits_per_sample": ints(258, 8)[0],
        "compression": ints(259, 8)[0],
        "strip_offsets": ints(273),
        "rows_per_strip": ints(278, 32)[0],
        "strip_byte_counts": ints(279),
        "predictor": ints(317, 1)[0],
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
    """Read a 2D pixel window from an in-memory (Big)TIFF by decompressing only the intersecting strips."""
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

    out = np.zeros((r1 - r0, c1 - c0), dtype=np.uint8)
    for s in range(r0 // rps, (r1 - 1) // rps + 1):
        sr0 = s * rps
        sr1 = min(height, sr0 + rps)
        strip_comp = cog_bytes[offsets[s] : offsets[s] + counts[s]]
        strip_arr = decode_cog_deflate_strip(strip_comp, height=sr1 - sr0, width=width, predictor=predictor)
        win_r0 = max(r0, sr0)
        win_r1 = min(r1, sr1)
        out[win_r0 - r0 : win_r1 - r0, :] = strip_arr[win_r0 - sr0 : win_r1 - sr0, c0:c1]
    return out


class HTTPRangeReader:
    """Minimal HTTP range-request reader that counts the bytes it downloads."""

    def __init__(self, url: str, timeout_s: float = 60.0) -> None:
        self.url = url
        self.timeout_s = timeout_s
        self.bytes_downloaded = 0

    def content_length(self) -> int:
        req = urllib.request.Request(self.url, method="HEAD")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return int(resp.headers["Content-Length"])

    def read(self, offset: int, n: int) -> bytes:
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={offset}-{offset + n - 1}"})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = resp.read()
        if len(data) != n:
            raise IOError(f"Range request returned {len(data)} bytes, expected {n}.")
        self.bytes_downloaded += len(data)
        return data


def read_remote_strip_window(
    reader: HTTPRangeReader,
    row_start: int,
    row_stop: int,
    col_start: int,
    col_stop: int,
    max_download_bytes: int = 40_000_000,
    header_bytes: int = 65_536,
) -> tuple[np.ndarray, dict]:
    """
    Read rows [row_start, row_stop) x cols [col_start, col_stop) of a remote strip-organised (Big)TIFF.

    Only the IFD, the needed StripOffsets / StripByteCounts entries and the intersecting strips are downloaded. The
    planned strip download is checked against `max_download_bytes` before any strip is requested.
    """
    head = reader.read(0, header_bytes)
    big, entries = _read_ifd_entries(head)

    def read_at(offset: int, n: int) -> bytes:
        if offset + n <= len(head):
            return head[offset : offset + n]
        return reader.read(offset, n)

    def scalar(tag_id: int, default: int) -> int:
        return int(_tag_values(big, entries[tag_id], read_at)[0]) if tag_id in entries else default

    width, height = scalar(256, 0), scalar(257, 0)
    rps, predictor, compression = scalar(278, 1), scalar(317, 1), scalar(259, 1)
    if compression != 8 or scalar(258, 8) != 8:
        raise ValueError("Only 8-bit Deflate-compressed strips are supported.")
    if 322 in entries:
        raise ValueError("Tiled TIFFs are not supported by this strip reader.")

    s0 = max(0, row_start) // rps
    s1 = (min(height, row_stop) - 1) // rps + 1
    fmt_o, size_o, _, pos_o = _tag_array_location(big, entries[273])
    fmt_c, size_c, _, pos_c = _tag_array_location(big, entries[279])
    n_s = s1 - s0
    offsets = np.array(struct.unpack(f"<{n_s}{fmt_o}", read_at(pos_o + size_o * s0, size_o * n_s)), dtype=np.int64)
    counts = np.array(struct.unpack(f"<{n_s}{fmt_c}", read_at(pos_c + size_c * s0, size_c * n_s)), dtype=np.int64)
    planned = int(counts.sum())
    if planned > max_download_bytes:
        raise ValueError(f"Window needs {planned / 1e6:.1f} MB of strips, above the {max_download_bytes / 1e6:.1f} MB cap.")

    contiguous = bool(np.all(offsets[1:] == offsets[:-1] + counts[:-1]))
    if contiguous:
        blob = reader.read(int(offsets[0]), planned)
        strips = [blob[o - offsets[0] : o - offsets[0] + c] for o, c in zip(offsets, counts)]
    else:
        strips = [reader.read(int(o), int(c)) for o, c in zip(offsets, counts)]

    r0, r1 = max(0, row_start), min(height, row_stop)
    c0, c1 = max(0, col_start), min(width, col_stop)
    out = np.zeros((r1 - r0, c1 - c0), dtype=np.uint8)
    for k, comp in enumerate(strips):
        sr0 = (s0 + k) * rps
        sr1 = min(height, sr0 + rps)
        arr = decode_cog_deflate_strip(comp, height=sr1 - sr0, width=width, predictor=predictor)
        w0, w1 = max(r0, sr0), min(r1, sr1)
        out[w0 - r0 : w1 - r0, :] = arr[w0 - sr0 : w1 - sr0, c0:c1]

    meta = {
        "bigtiff": big,
        "width": width,
        "height": height,
        "rows_per_strip": rps,
        "predictor": predictor,
        "pixel_scale": _tag_values(big, entries[33550], read_at),
        "tiepoint": _tag_values(big, entries[33922], read_at),
        "geokeys": _tag_values(big, entries[34735], read_at) if 34735 in entries else [],
        "strip_bytes": planned,
        "bytes_downloaded": reader.bytes_downloaded,
    }
    return out, meta


def chm_window_from_raster(north_up_uint8: np.ndarray, row0: int, col0: int, meta: dict, source: dict) -> CHMWindow:
    """Wrap a north-up EPSG:3857 CHM pixel window into a local metric `CHMWindow`."""
    px_x, px_y = float(meta["pixel_scale"][0]), float(meta["pixel_scale"][1])
    tie_x, tie_y = float(meta["tiepoint"][3]), float(meta["tiepoint"][4])
    n_rows = north_up_uint8.shape[0]
    # South-west corner of the window (outer pixel edge) in EPSG:3857
    sw_x = tie_x + col0 * px_x
    sw_y = tie_y - (row0 + n_rows) * px_y
    lat0, lon0 = epsg3857_to_wgs84(sw_x, sw_y)
    centre_lat, _ = epsg3857_to_wgs84(sw_x, sw_y + 0.5 * n_rows * px_y)
    ground_px = px_x * math.cos(math.radians(centre_lat))
    return CHMWindow(
        canopy_height_m=np.flipud(north_up_uint8).astype(float),
        pixel_size_m=ground_px,
        origin_lat_deg=float(lat0),
        origin_lon_deg=float(lon0),
        source=source,
    )


def save_chm_window(path: Path, north_up_uint8: np.ndarray, row0: int, col0: int, meta: dict, source: dict) -> None:
    """Store a fetched window (north-up uint8 metres, as in the tile) with its georeferencing as compressed .npz."""
    path.parent.mkdir(parents=True, exist_ok=True)
    info = {"row0": row0, "col0": col0, "pixel_scale": meta["pixel_scale"], "tiepoint": meta["tiepoint"], "source": source}
    np.savez_compressed(path, chm_uint8=np.asarray(north_up_uint8, dtype=np.uint8), info=np.array(json.dumps(info)))


def load_chm_window(path: Path) -> CHMWindow:
    """Load a cached CHM window written by `save_chm_window`."""
    with np.load(path) as z:
        raster = z["chm_uint8"]
        info = json.loads(str(z["info"]))
    meta = {"pixel_scale": info["pixel_scale"], "tiepoint": info["tiepoint"]}
    return chm_window_from_raster(raster, info["row0"], info["col0"], meta, info["source"])


def fetch_chm_window(
    quadkey: str,
    row_start: int,
    row_stop: int,
    col_start: int,
    col_stop: int,
    cache_path: Path,
    refresh: bool = False,
    max_download_bytes: int = 40_000_000,
) -> CHMWindow:
    """
    Return the CHM window for tile `quadkey`, reading the cached .npz unless `refresh` is set.

    With `refresh=True` the window is downloaded from the AWS Open Data bucket via HTTP range requests (the planned
    strip download is checked against `max_download_bytes` first) and the cache is rewritten.
    """
    if cache_path.exists() and not refresh:
        return load_chm_window(cache_path)
    url = aws_chm_cog_url(quadkey)
    reader = HTTPRangeReader(url)
    tile_bytes = reader.content_length()
    raster, meta = read_remote_strip_window(reader, row_start, row_stop, col_start, col_stop, max_download_bytes)
    source = {
        "dataset": "Meta/WRI High Resolution Canopy Height Maps v1 (alsgedi_global_v6_float)",
        "url": url,
        "quadkey": quadkey,
        "tile_bytes": tile_bytes,
        "window_rows": [row_start, row_stop],
        "window_cols": [col_start, col_stop],
        "bytes_downloaded": meta["bytes_downloaded"],
        "licence": CHM_LICENCE,
    }
    save_chm_window(cache_path, raster, row_start, col_start, meta, source)
    return load_chm_window(cache_path)
