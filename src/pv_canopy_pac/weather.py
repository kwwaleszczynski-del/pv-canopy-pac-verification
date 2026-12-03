"""ERA5 hourly weather (via Open-Meteo) to 15-minute irradiance, solar geometry and tracker plane-of-array components."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd


def solar_position(timestamps_utc: pd.DatetimeIndex, lat_deg: float, lon_deg: float) -> pd.DataFrame:
    """
    Solar elevation, azimuth (clockwise from North) and zenith [deg] for UTC timestamps.

    NOAA-style Fourier series for the equation of time and declination (Spencer 1971); no refraction correction.
    """
    ts = pd.DatetimeIndex(timestamps_utc)
    if ts.tz is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    doy = ts.day_of_year.to_numpy(dtype=float)
    hour = ts.hour.to_numpy(dtype=float) + ts.minute.to_numpy(dtype=float) / 60.0 + ts.second.to_numpy(dtype=float) / 3600.0

    gamma = 2.0 * math.pi / 365.0 * (doy - 1.0 + (hour - 12.0) / 24.0)
    eot_min = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2.0 * gamma)
        - 0.040849 * np.sin(2.0 * gamma)
    )
    decl_rad = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2.0 * gamma)
        + 0.000907 * np.sin(2.0 * gamma)
        - 0.002697 * np.cos(3.0 * gamma)
        + 0.001480 * np.sin(3.0 * gamma)
    )

    true_solar_time_min = hour * 60.0 + eot_min + 4.0 * lon_deg
    ha_deg = true_solar_time_min / 4.0 - 180.0
    ha_rad = np.deg2rad(ha_deg)
    lat_rad = math.radians(lat_deg)

    sin_elev = np.clip(np.sin(lat_rad) * np.sin(decl_rad) + np.cos(lat_rad) * np.cos(decl_rad) * np.cos(ha_rad), -1.0, 1.0)
    elev_rad = np.arcsin(sin_elev)
    cos_az = (np.sin(decl_rad) - np.sin(lat_rad) * sin_elev) / np.maximum(np.cos(lat_rad) * np.cos(elev_rad), 1e-6)
    az_deg = np.rad2deg(np.arccos(np.clip(cos_az, -1.0, 1.0)))
    az_deg = np.where(ha_deg > 0.0, 360.0 - az_deg, az_deg)

    elev_deg = np.rad2deg(elev_rad)
    return pd.DataFrame(
        {"solar_elev_deg": elev_deg, "solar_azim_deg": az_deg, "solar_zenith_deg": 90.0 - elev_deg},
        index=pd.DatetimeIndex(timestamps_utc),
    )


def haurwitz_clearsky_ghi(zenith_deg: np.ndarray) -> np.ndarray:
    """Haurwitz (1945) clear-sky global horizontal irradiance [W/m^2]."""
    cos_z = np.cos(np.deg2rad(np.asarray(zenith_deg, dtype=float)))
    out = np.zeros_like(cos_z)
    up = cos_z > 0.0
    out[up] = 1098.0 * cos_z[up] * np.exp(-0.057 / cos_z[up])
    return out


def load_era5_hourly(path: Path) -> pd.DataFrame:
    """Load the cached Open-Meteo ERA5 hourly CSV (radiation = mean of the preceding hour, UTC labels)."""
    df = pd.read_csv(path)
    df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("time_utc")), name="time_utc").tz_localize("UTC")
    return df.astype(float)


def era5_to_15min(df_hourly: pd.DataFrame, lat_deg: float, lon_deg: float, start: str, end: str) -> pd.DataFrame:
    """
    Disaggregate ERA5 hourly means to 15-minute intervals [start, end) (UTC, labelled by interval start).

    Each hour keeps its ERA5 mean GHI: the hourly clear-sky index k = GHI / mean(GHI_clear) is applied to the Haurwitz
    clear-sky GHI at the four quarter-hour centres. The hourly ERA5 diffuse fraction splits GHI into DHI, and
    DNI = (GHI - DHI) / cos(zenith). Air temperature and wind speed (instantaneous values) are linearly interpolated.
    """
    idx = pd.date_range(start, end, freq="15min", inclusive="left", tz="UTC")
    centres = idx + pd.Timedelta(minutes=7.5)
    sol = solar_position(centres, lat_deg, lon_deg)
    ghi_cs = haurwitz_clearsky_ghi(sol["solar_zenith_deg"].to_numpy())

    # ERA5 label t covers (t - 1 h, t]; quarter starting at q belongs to hour label ceil(q + 1 min, 'h')
    hour_label = (idx + pd.Timedelta(minutes=1)).ceil("h")
    cs_mean = pd.Series(ghi_cs, index=idx).groupby(hour_label).transform("mean").to_numpy()
    h = df_hourly.reindex(hour_label)
    ghi_h = h["ghi_wm2"].to_numpy()
    dhi_h = h["dhi_wm2"].to_numpy()
    k = np.where(cs_mean > 5.0, ghi_h / np.maximum(cs_mean, 5.0), 0.0)
    ghi = np.clip(k * ghi_cs, 0.0, None)
    kd = np.where(ghi_h > 1.0, np.clip(dhi_h / np.maximum(ghi_h, 1.0), 0.0, 1.0), 1.0)
    dhi = kd * ghi
    cos_z = np.cos(np.deg2rad(sol["solar_zenith_deg"].to_numpy()))
    dni = np.where(cos_z > 0.035, (ghi - dhi) / np.maximum(cos_z, 0.035), 0.0)
    dni = np.clip(dni, 0.0, 1100.0)

    inst = df_hourly[["t_air_c", "wind_ms"]]
    union = inst.index.union(centres)
    interp = inst.reindex(union).interpolate(method="time", limit_direction="both").reindex(centres)

    return pd.DataFrame(
        {
            "ghi_wm2": ghi,
            "dhi_wm2": dhi,
            "dni_wm2": dni,
            "t_air_c": interp["t_air_c"].to_numpy(),
            "wind_ms": interp["wind_ms"].to_numpy(),
            "solar_elev_deg": sol["solar_elev_deg"].to_numpy(),
            "solar_azim_deg": sol["solar_azim_deg"].to_numpy(),
            "solar_zenith_deg": sol["solar_zenith_deg"].to_numpy(),
        },
        index=pd.DatetimeIndex(idx, name="interval_start_utc"),
    )


def transverse_sun_angle_deg(zenith_deg: np.ndarray, azim_deg: np.ndarray) -> np.ndarray:
    """Sun angle in the East-West plane of a horizontal N-S tracker axis [deg]; positive towards East (morning)."""
    z = np.deg2rad(np.asarray(zenith_deg, dtype=float))
    a = np.deg2rad(np.asarray(azim_deg, dtype=float))
    return np.rad2deg(np.arctan2(np.sin(z) * np.sin(a), np.cos(z)))


def poa_components(
    ghi: np.ndarray,
    dhi: np.ndarray,
    dni: np.ndarray,
    zenith_deg: np.ndarray,
    azim_deg: np.ndarray,
    rotation_deg: np.ndarray,
    albedo: float = 0.20,
) -> dict[str, np.ndarray]:
    """
    Plane-of-array beam, sky-diffuse (isotropic) and ground-reflected irradiance for a horizontal N-S tracker.

    `rotation_deg` > 0 tilts the module normal towards East. Returns W/m^2 arrays and the angle of incidence [deg].
    """
    z = np.deg2rad(np.asarray(zenith_deg, dtype=float))
    a = np.deg2rad(np.asarray(azim_deg, dtype=float))
    r = np.deg2rad(np.asarray(rotation_deg, dtype=float))
    cos_aoi = np.clip(np.sin(r) * np.sin(z) * np.sin(a) + np.cos(r) * np.cos(z), -1.0, 1.0)
    beam = np.where(np.cos(z) > 0.0, np.asarray(dni) * np.maximum(cos_aoi, 0.0), 0.0)
    sky = np.asarray(dhi) * 0.5 * (1.0 + np.cos(r))
    ground = albedo * np.asarray(ghi) * 0.5 * (1.0 - np.cos(r))
    return {"beam": beam, "sky_diffuse": sky, "ground": ground, "aoi_deg": np.rad2deg(np.arccos(cos_aoi))}


def iam_ashrae(aoi_deg: np.ndarray, b0: float = 0.05) -> np.ndarray:
    """ASHRAE incidence-angle modifier for beam irradiance (zero beyond 90 deg)."""
    cos_aoi = np.cos(np.deg2rad(np.asarray(aoi_deg, dtype=float)))
    out = 1.0 - b0 * (1.0 / np.maximum(cos_aoi, 1e-3) - 1.0)
    return np.clip(np.where(cos_aoi > 0.0, out, 0.0), 0.0, 1.0)


def faiman_module_temperature(poa_wm2: np.ndarray, t_air_c: np.ndarray, wind_ms: np.ndarray, u0: float = 25.0, u1: float = 6.84) -> np.ndarray:
    """Faiman (2008) module temperature [degC] with the commonly used default coefficients U0 = 25, U1 = 6.84."""
    return np.asarray(t_air_c) + np.asarray(poa_wm2) / (u0 + u1 * np.asarray(wind_ms))
