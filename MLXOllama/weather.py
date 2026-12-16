import asyncio
from email.utils import parsedate_to_datetime
import json
import logging
import os
import re
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

from . import config

WEATHER_HEADERS = {
    "User-Agent": "Starfleet-Command-AVO-Assistant/1.0 (israel@MacStudio)",
}

CACHE_DIR = Path(__file__).parent / "Cache"
GEOCODE_CACHE_PATH = CACHE_DIR / "geocode_cache.json"
LOCAL_WEATHER_CACHE_PATH = CACHE_DIR / "local_weather_cache.json"
LEGACY_GEOCODE_DISKCACHE_DIR = CACHE_DIR / "_geocode"

LOCAL_CACHE_MAX_AGE_SECONDS = 6 * 3600
LOCAL_REFRESH_MAX_INTERVAL_SECONDS = 4200.0  # 70 min safety cap if Expires is unusually far out
LOCAL_REFRESH_PAST_EXPIRES_DELAY_SECONDS = 300.0  # 5 min floor if NWS returns an already-past Expires
REMOTE_FORECAST_TTL_SECONDS = 900
REMOTE_FORECAST_MAX_ENTRIES = 64

_MAX_AGE_RE = re.compile(r"(?:^|,)\s*max-age=(\d+)", re.IGNORECASE)
_UNSET = object()

_WMO_WEATHER_CODES: dict[int, str] = {
    0: "Clear",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Freezing fog",
    51: "Light drizzle",
    53: "Drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Freezing drizzle",
    61: "Light rain",
    63: "Rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Freezing rain",
    71: "Light snow",
    73: "Snow",
    75: "Heavy snow",
    77: "Snow grains",
    80: "Light rain showers",
    81: "Rain showers",
    82: "Heavy rain showers",
    85: "Light snow showers",
    86: "Snow showers",
    95: "Thunderstorms",
    96: "Thunderstorms with slight hail",
    99: "Thunderstorms with heavy hail",
}

_COUNTRY_ALIASES: dict[str, str] = {
    "uk": "gb",
    "u.k.": "gb",
    "united kingdom": "gb",
    "great britain": "gb",
    "england": "gb",
    "usa": "us",
    "u.s.a.": "us",
    "u.s.": "us",
    "united states": "us",
}

_COMPASS_DIRECTIONS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")

# Persistent shared HTTP client (re-created if running loop changes, e.g. across tests).
_http_client: httpx.AsyncClient | None = None
_http_client_loop: asyncio.AbstractEventLoop | None = None

# Permanent in-memory geolocation cache backed by GEOCODE_CACHE_PATH.
_geocode_cache: dict[str, dict[str, Any]] = {}
_geocode_cache_loaded = False

# In-memory local NWS forecast cache backed by LOCAL_WEATHER_CACHE_PATH.
_local_grid_url: str | None = None
_local_periods: list[dict[str, Any]] | None = None
_local_fetched_at: float | None = None
_local_updated_at: str | None = None
_local_expires_at: float | None = None
_local_cache_loaded = False
_local_refresh_lock: asyncio.Lock | None = None
_local_refresh_lock_loop: asyncio.AbstractEventLoop | None = None

# Short-TTL in-memory cache for remote Open-Meteo responses.
_remote_forecast_cache: dict[str, tuple[float, dict[str, Any]]] = {}


def _get_http_client() -> httpx.AsyncClient:
    """Return a shared persistent HTTP/2 client bound to the active event loop."""
    global _http_client, _http_client_loop
    loop = asyncio.get_running_loop()
    if _http_client is None or _http_client.is_closed or _http_client_loop is not loop:
        _http_client = httpx.AsyncClient(
            timeout=15.0,
            headers=WEATHER_HEADERS,
            http2=True,
        )
        _http_client_loop = loop
    return _http_client


async def close_http_client() -> None:
    """Close the shared weather HTTP client (called on server shutdown)."""
    global _http_client, _http_client_loop
    client = _http_client
    _http_client = None
    _http_client_loop = None
    if client is not None and not client.is_closed:
        await client.aclose()


def _get_local_refresh_lock() -> asyncio.Lock:
    """Return an asyncio.Lock bound to the active event loop."""
    global _local_refresh_lock, _local_refresh_lock_loop
    loop = asyncio.get_running_loop()
    if _local_refresh_lock is None or _local_refresh_lock_loop is not loop:
        _local_refresh_lock = asyncio.Lock()
        _local_refresh_lock_loop = loop
    return _local_refresh_lock


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_path, path)


def _normalize_location_key(location: str) -> str:
    return " ".join(location.strip().lower().split())


def is_local_coordinates(lat: float, lon: float) -> bool:
    """Return True when coordinates fall within the configured local weather sector."""
    return (
        abs(lat - config.LOCAL_WEATHER_LAT) <= config.LOCAL_WEATHER_TOLERANCE_DEG
        and abs(lon - config.LOCAL_WEATHER_LON) <= config.LOCAL_WEATHER_TOLERANCE_DEG
    )


def _migrate_legacy_geocode_cache() -> dict[str, dict[str, Any]]:
    """Best-effort one-time migration from the legacy diskcache _geocode store."""
    migrated: dict[str, dict[str, Any]] = {}
    if not LEGACY_GEOCODE_DISKCACHE_DIR.exists():
        return migrated
    try:
        from diskcache import Cache

        with Cache(LEGACY_GEOCODE_DISKCACHE_DIR) as legacy:
            for key in list(legacy.iterkeys()):
                val = legacy.get(key)
                if (
                    isinstance(key, str)
                    and isinstance(val, (tuple, list))
                    and len(val) == 2
                ):
                    norm_key = _normalize_location_key(key)
                    if norm_key:
                        migrated[norm_key] = {
                            "lat": float(val[0]),
                            "lon": float(val[1]),
                        }
    except Exception as exc:
        logging.debug(f"Skipping legacy geocode migration: {exc}")
    return migrated


def _load_geocode_cache() -> None:
    global _geocode_cache_loaded
    if _geocode_cache_loaded:
        return
    _geocode_cache_loaded = True

    if GEOCODE_CACHE_PATH.exists():
        try:
            data = json.loads(GEOCODE_CACHE_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for key, entry in data.items():
                    if (
                        isinstance(key, str)
                        and isinstance(entry, dict)
                        and "lat" in entry
                        and "lon" in entry
                    ):
                        _geocode_cache[_normalize_location_key(key)] = {
                            "lat": float(entry["lat"]),
                            "lon": float(entry["lon"]),
                        }
                return
        except Exception as exc:
            logging.warning(f"Failed to load geocode cache from disk: {exc}")

    migrated = _migrate_legacy_geocode_cache()
    if migrated:
        _geocode_cache.update(migrated)
        try:
            _atomic_write_json(GEOCODE_CACHE_PATH, _geocode_cache)
            logging.info(f"Migrated {len(migrated)} geocoded locations to {GEOCODE_CACHE_PATH.name}")
        except Exception as exc:
            logging.warning(f"Failed to persist migrated geocode cache: {exc}")


def _save_geocode_cache() -> None:
    try:
        _atomic_write_json(GEOCODE_CACHE_PATH, _geocode_cache)
    except Exception as exc:
        logging.warning(f"Failed to save geocode cache: {exc}")


def _match_open_meteo_qualifier(results: list[dict[str, Any]], qualifier: str) -> dict[str, Any] | None:
    q = qualifier.strip().lower()
    if not q:
        return results[0] if results else None
    country_alias = _COUNTRY_ALIASES.get(q, q)

    for item in results:
        country_code = str(item.get("country_code", "")).lower()
        country = str(item.get("country", "")).lower()
        admin1 = str(item.get("admin1", "")).lower()
        if country_alias == country_code or q == country or q == admin1:
            return item

    for item in results:
        country = str(item.get("country", "")).lower()
        admin1 = str(item.get("admin1", "")).lower()
        if q in admin1 or q in country:
            return item

    return None


async def _geocode_via_open_meteo(location: str, client: httpx.AsyncClient) -> tuple[float, float] | None:
    url = "https://geocoding-api.open-meteo.com/v1/search"
    resp = await client.get(
        url,
        params={"name": location, "count": 5, "language": "en", "format": "json"},
    )
    resp.raise_for_status()
    results = resp.json().get("results") or []
    if results:
        top = results[0]
        return float(top["latitude"]), float(top["longitude"])

    # Fallback for inputs like "London, UK" where Open-Meteo doesn't recognize the qualifier inline.
    if "," in location:
        city, qualifier = [part.strip() for part in location.split(",", 1)]
        if city:
            resp = await client.get(
                url,
                params={"name": city, "count": 10, "language": "en", "format": "json"},
            )
            resp.raise_for_status()
            candidates = resp.json().get("results") or []
            matched = _match_open_meteo_qualifier(candidates, qualifier)
            if matched is not None:
                return float(matched["latitude"]), float(matched["longitude"])

    return None


async def _geocode_via_nominatim(location: str, client: httpx.AsyncClient) -> tuple[float, float] | None:
    resp = await client.get(
        "https://nominatim.openstreetmap.org/search",
        params={"q": location, "format": "json", "limit": 1},
    )
    resp.raise_for_status()
    data = resp.json()
    if not data:
        return None
    return float(data[0]["lat"]), float(data[0]["lon"])


async def geocode_location(location: str) -> tuple[float, float]:
    """Geocode a location string using the permanent RAM + disk cache."""
    _load_geocode_cache()
    norm_key = _normalize_location_key(location)
    if not norm_key:
        raise ValueError("Location must be a non-empty string.")

    cached = _geocode_cache.get(norm_key)
    if cached is not None:
        return float(cached["lat"]), float(cached["lon"])

    logging.info(f"Geocode cache miss for {location!r}")
    client = _get_http_client()

    coords: tuple[float, float] | None = None
    try:
        coords = await _geocode_via_open_meteo(location, client)
    except httpx.HTTPError as exc:
        logging.warning(f"Open-Meteo geocoding failed for {location!r}: {exc}")

    if coords is None:
        coords = await _geocode_via_nominatim(location, client)

    if coords is None:
        raise ValueError(f"Location not found: {location}")

    lat, lon = coords
    _geocode_cache[norm_key] = {"lat": lat, "lon": lon}
    _save_geocode_cache()
    return lat, lon


def _load_local_weather_cache() -> None:
    global _local_grid_url, _local_periods, _local_fetched_at, _local_updated_at, _local_expires_at, _local_cache_loaded
    if _local_cache_loaded:
        return
    _local_cache_loaded = True

    if not LOCAL_WEATHER_CACHE_PATH.exists():
        return
    try:
        data = json.loads(LOCAL_WEATHER_CACHE_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return
        grid_url = data.get("grid_url")
        periods = data.get("periods")
        fetched_at = data.get("fetched_at")
        expires_at = data.get("expires_at")
        if isinstance(grid_url, str) and grid_url:
            _local_grid_url = grid_url
        if isinstance(periods, list) and periods:
            _local_periods = periods
        if isinstance(fetched_at, (int, float)):
            _local_fetched_at = float(fetched_at)
        if isinstance(expires_at, (int, float)):
            _local_expires_at = float(expires_at)
        updated_at = data.get("updated_at")
        if isinstance(updated_at, str):
            _local_updated_at = updated_at
    except Exception as exc:
        logging.warning(f"Failed to load local weather cache from disk: {exc}")


def _save_local_weather_cache() -> None:
    try:
        _atomic_write_json(
            LOCAL_WEATHER_CACHE_PATH,
            {
                "grid_url": _local_grid_url,
                "periods": _local_periods,
                "fetched_at": _local_fetched_at,
                "updated_at": _local_updated_at,
                "expires_at": _local_expires_at,
            },
        )
    except Exception as exc:
        logging.warning(f"Failed to save local weather cache to disk: {exc}")


def _parse_response_expires_at(headers: Any, now_ts: float | None = None) -> float | None:
    """Extract a UTC epoch timestamp from HTTP Expires or Cache-Control max-age headers."""
    if headers is None:
        return None
    expires_raw = headers.get("expires")
    if isinstance(expires_raw, str) and expires_raw.strip():
        try:
            dt = parsedate_to_datetime(expires_raw.strip())
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except (TypeError, ValueError, IndexError):
            pass

    cache_control = headers.get("cache-control")
    if isinstance(cache_control, str):
        match = _MAX_AGE_RE.search(cache_control)
        if match:
            base_ts = time.time() if now_ts is None else now_ts
            return base_ts + int(match.group(1))

    return None


def _is_local_cache_fresh(now_ts: float | None = None) -> bool:
    if not _local_periods or _local_fetched_at is None:
        return False
    now_val = time.time() if now_ts is None else now_ts
    return (now_val - _local_fetched_at) < LOCAL_CACHE_MAX_AGE_SECONDS


async def refresh_local_weather(*, force_grid_lookup: bool = False) -> list[dict[str, Any]]:
    """Fetch the latest NWS forecast for the configured local coordinates and cache it."""
    global _local_grid_url, _local_periods, _local_fetched_at, _local_updated_at, _local_expires_at
    _load_local_weather_cache()

    async with _get_local_refresh_lock():
        t0 = time.perf_counter()
        client = _get_http_client()

        if force_grid_lookup or not _local_grid_url:
            points_url = (
                f"https://api.weather.gov/points/"
                f"{config.LOCAL_WEATHER_LAT:.3f},{config.LOCAL_WEATHER_LON:.3f}"
            )
            points_resp = await client.get(points_url, follow_redirects=True)
            points_resp.raise_for_status()
            _local_grid_url = points_resp.json()["properties"]["forecast"]

        assert _local_grid_url is not None
        forecast_resp = await client.get(_local_grid_url, follow_redirects=True)
        forecast_resp.raise_for_status()
        props = forecast_resp.json()["properties"]
        periods = props["periods"]

        fetched_ts = time.time()
        _local_periods = periods
        _local_fetched_at = fetched_ts
        _local_updated_at = props.get("updateTime") or props.get("generatedAt")
        _local_expires_at = _parse_response_expires_at(
            getattr(forecast_resp, "headers", None), now_ts=fetched_ts
        )
        _save_local_weather_cache()

        logging.info(
            f"Refreshed local NWS weather cache ({len(periods)} periods) "
            f"in {time.perf_counter() - t0:.2f}s"
        )
        return periods


def seconds_until_next_local_refresh(
    now: datetime | None = None,
    refresh_minute: int | None = None,
    *,
    expires_at: Any = _UNSET,
    buffer_seconds: float | None = None,
) -> float:
    """Return seconds until the next local weather refresh.

    Prefers the NWS response's HTTP ``Expires`` timestamp plus a configurable
    buffer (default 120s) so refreshes align with actual CDN/forecast expiry.
    Falls back to the next hourly ``HH:<refresh_minute>:00`` wall-clock time
    if no usable expiration timestamp is available.
    """
    current = now if now is not None else datetime.now()
    now_ts = current.timestamp()

    eff_expires_at = _local_expires_at if expires_at is _UNSET else expires_at
    buf = (
        float(getattr(config, "LOCAL_WEATHER_EXPIRES_BUFFER_SECONDS", 120))
        if buffer_seconds is None
        else float(buffer_seconds)
    )

    if isinstance(eff_expires_at, (int, float)):
        if eff_expires_at > now_ts:
            delay = (eff_expires_at - now_ts) + buf
            return max(buf, min(delay, LOCAL_REFRESH_MAX_INTERVAL_SECONDS))
        # Header was already in the past (clock skew or stale CDN copy): wait briefly
        # rather than spinning in a tight loop.
        return LOCAL_REFRESH_PAST_EXPIRES_DELAY_SECONDS

    minute = (
        config.LOCAL_WEATHER_REFRESH_MINUTE
        if refresh_minute is None
        else refresh_minute
    )
    minute = max(0, min(59, int(minute)))
    target = current.replace(minute=minute, second=0, microsecond=0)
    if target <= current:
        target += timedelta(hours=1)
    return (target - current).total_seconds()


async def fetch_open_meteo_forecast(lat: float, lon: float) -> dict[str, Any]:
    """Fetch a 7-day + current forecast from Open-Meteo with short in-memory TTL caching."""
    cache_key = f"{lat:.3f},{lon:.3f}"
    now_mono = time.monotonic()

    cached = _remote_forecast_cache.get(cache_key)
    if cached is not None and cached[0] > now_mono:
        return cached[1]

    client = _get_http_client()
    resp = await client.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": f"{lat:.4f}",
            "longitude": f"{lon:.4f}",
            "current": (
                "temperature_2m,apparent_temperature,weather_code,"
                "wind_speed_10m,wind_direction_10m,wind_gusts_10m,precipitation"
            ),
            "daily": (
                "weather_code,temperature_2m_max,temperature_2m_min,"
                "precipitation_probability_max,precipitation_sum,snowfall_sum,"
                "wind_speed_10m_max,wind_direction_10m_dominant"
            ),
            "temperature_unit": "fahrenheit",
            "wind_speed_unit": "mph",
            "precipitation_unit": "inch",
            "timezone": "auto",
            "forecast_days": 7,
        },
    )
    resp.raise_for_status()
    data = resp.json()

    if len(_remote_forecast_cache) >= REMOTE_FORECAST_MAX_ENTRIES:
        # Evict expired entries first, otherwise drop oldest entry.
        expired_keys = [k for k, (exp, _) in _remote_forecast_cache.items() if exp <= now_mono]
        for k in expired_keys:
            _remote_forecast_cache.pop(k, None)
        if len(_remote_forecast_cache) >= REMOTE_FORECAST_MAX_ENTRIES:
            oldest_key = min(_remote_forecast_cache.items(), key=lambda item: item[1][0])[0]
            _remote_forecast_cache.pop(oldest_key, None)

    _remote_forecast_cache[cache_key] = (now_mono + REMOTE_FORECAST_TTL_SECONDS, data)
    return data


def _weekend_date_range(ref_today: date) -> tuple[date, date]:
    """Return the (start_date, end_date) covering this weekend relative to ref_today."""
    weekday = ref_today.weekday()  # Mon=0 .. Sun=6
    if weekday <= 4:
        friday = ref_today + timedelta(days=4 - weekday)
        return friday, friday + timedelta(days=2)
    if weekday == 5:  # Saturday
        return ref_today, ref_today + timedelta(days=1)
    return ref_today, ref_today  # Sunday


def _format_nws_detailed_line(period: dict[str, Any]) -> str:
    name = period.get("name") or "Forecast"
    detail = (period.get("detailedForecast") or period.get("shortForecast") or "").strip()
    return f"{name}: {detail}"


def _format_nws_compact_line(period: dict[str, Any]) -> str:
    name = period.get("name") or "Forecast"
    temp = period.get("temperature")
    unit = period.get("temperatureUnit") or "F"
    short = (period.get("shortForecast") or "").strip()

    parts: list[str] = []
    if temp is not None:
        parts.append(f"{temp}°{unit}")
    if short:
        parts.append(short)

    wind_dir = (period.get("windDirection") or "").strip()
    wind_speed = (period.get("windSpeed") or "").strip()
    wind = f"{wind_dir} {wind_speed}".strip()
    if wind:
        parts.append(f"wind {wind}")

    pop = (period.get("probabilityOfPrecipitation") or {}).get("value")
    if isinstance(pop, (int, float)) and pop > 0:
        parts.append(f"{int(round(pop))}% precip")

    return f"{name}: {', '.join(parts)}"


def format_nws_forecast(
    periods: list[dict[str, Any]],
    timeframe: str,
    now: datetime | None = None,
) -> str:
    """Format NWS forecast periods: detailed plain text for today/tomorrow, compact lines otherwise."""
    if not periods:
        return "No forecast data available."

    first_start = periods[0].get("startTime")
    tz = datetime.fromisoformat(first_start).tzinfo if first_start else None
    if now is not None:
        ref_now = now.astimezone(tz) if (tz is not None and now.tzinfo is not None) else now
    else:
        ref_now = datetime.now(tz) if tz is not None else datetime.now()
    ref_today = ref_now.date()

    def _period_date(p: dict[str, Any]) -> date | None:
        st = p.get("startTime")
        return datetime.fromisoformat(st).date() if st else None

    if timeframe == "today":
        selected = [p for p in periods if _period_date(p) == ref_today]
        if not selected:
            selected = periods[:2]
        return "\n".join(_format_nws_detailed_line(p) for p in selected)

    if timeframe == "tomorrow":
        tomorrow = ref_today + timedelta(days=1)
        selected = [p for p in periods if _period_date(p) == tomorrow]
        if not selected:
            selected = periods[2:4] or periods[:2]
        return "\n".join(_format_nws_detailed_line(p) for p in selected)

    if timeframe == "this weekend":
        start_d, end_d = _weekend_date_range(ref_today)
        selected = [
            p for p in periods
            if (d := _period_date(p)) is not None and start_d <= d <= end_d
        ]
        if not selected:
            selected = periods[:6]
        return "\n".join(_format_nws_compact_line(p) for p in selected)

    # "7 day" (or any unrecognized timeframe): compact lines across the full forecast
    return "\n".join(_format_nws_compact_line(p) for p in periods)


def _wmo_description(code: Any) -> str:
    if code is None:
        return "Unknown"
    try:
        return _WMO_WEATHER_CODES.get(int(code), f"Weather code {code}")
    except (TypeError, ValueError):
        return "Unknown"


def _degrees_to_compass(degrees: Any) -> str:
    if degrees is None:
        return ""
    try:
        idx = int((float(degrees) + 22.5) // 45) % 8
        return _COMPASS_DIRECTIONS[idx]
    except (TypeError, ValueError):
        return ""


def _fmt_temp(value: Any) -> str:
    if value is None:
        return "?"
    return f"{round(float(value))}°F"


def _fmt_wind(speed: Any, direction: Any = None, gusts: Any = None) -> str:
    if speed is None:
        return ""
    compass = _degrees_to_compass(direction)
    base = f"{compass} {round(float(speed))} mph".strip()
    if gusts is not None and round(float(gusts)) > round(float(speed)) + 3:
        base += f" (gusts {round(float(gusts))} mph)"
    return base


def _safe_idx(values: Any, idx: int) -> Any:
    if isinstance(values, list) and 0 <= idx < len(values):
        return values[idx]
    return None


def _format_open_meteo_detailed_day(
    label: str,
    day_date: date,
    daily: dict[str, list[Any]],
    idx: int,
) -> str:
    cond = _wmo_description(_safe_idx(daily.get("weather_code"), idx))
    high = _fmt_temp(_safe_idx(daily.get("temperature_2m_max"), idx))
    low = _fmt_temp(_safe_idx(daily.get("temperature_2m_min"), idx))
    pop = _safe_idx(daily.get("precipitation_probability_max"), idx)
    precip = _safe_idx(daily.get("precipitation_sum"), idx)
    snow = _safe_idx(daily.get("snowfall_sum"), idx)
    wind_val = _safe_idx(daily.get("wind_speed_10m_max"), idx)
    dir_val = _safe_idx(daily.get("wind_direction_10m_dominant"), idx)

    parts = [f"{cond}, high {high}, low {low}"]

    if isinstance(pop, (int, float)) and pop > 0:
        precip_text = f"{round(pop)}% chance of precipitation"
        accum: list[str] = []
        if isinstance(snow, (int, float)) and snow >= 0.1:
            accum.append(f"{snow:.1f} in snow")
        elif isinstance(precip, (int, float)) and precip >= 0.05:
            accum.append(f"{precip:.2f} in rain")
        if accum:
            precip_text += f" ({', '.join(accum)})"
        parts.append(precip_text)

    wind = _fmt_wind(wind_val, dir_val)
    if wind:
        parts.append(f"wind {wind}")

    return f"{label} ({day_date.strftime('%A, %b %-d')}): {', '.join(parts)}."


def _format_open_meteo_compact_day(
    day_date: date,
    daily: dict[str, list[Any]],
    idx: int,
) -> str:
    cond = _wmo_description(_safe_idx(daily.get("weather_code"), idx))
    high = _fmt_temp(_safe_idx(daily.get("temperature_2m_max"), idx))
    low = _fmt_temp(_safe_idx(daily.get("temperature_2m_min"), idx))
    pop = _safe_idx(daily.get("precipitation_probability_max"), idx)
    snow = _safe_idx(daily.get("snowfall_sum"), idx)
    wind_val = _safe_idx(daily.get("wind_speed_10m_max"), idx)
    dir_val = _safe_idx(daily.get("wind_direction_10m_dominant"), idx)

    parts = [f"High {high}/Low {low}", cond]

    if isinstance(pop, (int, float)) and pop > 0:
        pop_part = f"{round(pop)}% precip"
        if isinstance(snow, (int, float)) and snow >= 0.1:
            pop_part += f" ({snow:.1f} in snow)"
        parts.append(pop_part)

    wind = _fmt_wind(wind_val, dir_val)
    if wind:
        parts.append(f"wind {wind}")

    return f"{day_date.strftime('%a %b %-d')}: {', '.join(parts)}"


def format_open_meteo_forecast(data: dict[str, Any], timeframe: str) -> str:
    """Format an Open-Meteo response: detailed plain text for today/tomorrow, compact lines otherwise."""
    daily = data.get("daily") or {}
    time_list = daily.get("time") or []
    if not time_list:
        return "No forecast data available."

    dates = [date.fromisoformat(d) for d in time_list]
    ref_today = dates[0]

    if timeframe == "today":
        lines: list[str] = []
        current = data.get("current") or {}
        if current:
            cur_parts = [_fmt_temp(current.get("temperature_2m"))]
            feels = current.get("apparent_temperature")
            if feels is not None:
                cur_parts[0] += f" (feels like {_fmt_temp(feels)})"
            cur_parts.append(_wmo_description(current.get("weather_code")))
            wind = _fmt_wind(
                current.get("wind_speed_10m"),
                current.get("wind_direction_10m"),
                current.get("wind_gusts_10m"),
            )
            if wind:
                cur_parts.append(f"wind {wind}")
            lines.append(f"Current: {', '.join(cur_parts)}.")
        lines.append(_format_open_meteo_detailed_day("Today", dates[0], daily, 0))
        return "\n".join(lines)

    if timeframe == "tomorrow":
        idx = 1 if len(dates) > 1 else 0
        return _format_open_meteo_detailed_day("Tomorrow", dates[idx], daily, idx)

    if timeframe == "this weekend":
        start_d, end_d = _weekend_date_range(ref_today)
        indices = [i for i, d in enumerate(dates) if start_d <= d <= end_d]
        if not indices:
            indices = list(range(min(3, len(dates))))
        return "\n".join(_format_open_meteo_compact_day(dates[i], daily, i) for i in indices)

    # "7 day" (or fallback)
    return "\n".join(
        _format_open_meteo_compact_day(dates[i], daily, i) for i in range(len(dates))
    )


async def get_local_forecast(timeframe: str) -> str:
    """Return the local NWS forecast from the warm in-memory cache (happy path)."""
    _load_local_weather_cache()
    if _is_local_cache_fresh():
        assert _local_periods is not None
        return format_nws_forecast(_local_periods, timeframe)

    # Cold start or stale cache: refresh now, falling back to stale data if NWS fails.
    try:
        periods = await refresh_local_weather()
        return format_nws_forecast(periods, timeframe)
    except httpx.HTTPError as exc:
        if _local_periods:
            logging.warning(f"Local NWS refresh failed ({exc}); serving stale cached forecast")
            return format_nws_forecast(_local_periods, timeframe)
        raise


async def get_forecast(
    *,
    latitude: float | None = None,
    longitude: float | None = None,
    location: str | None = None,
    timeframe: str = "today",
) -> str:
    """Main weather lookup entry point: instant cached NWS for local coords, Open-Meteo for remote."""
    t0 = time.perf_counter()

    if latitude is not None or longitude is not None:
        if latitude is None or longitude is None:
            return json.dumps({
                "result": "ERROR",
                "content": "Both latitude and longitude are required when using coordinates.",
            })
        try:
            lat, lon = float(latitude), float(longitude)
        except (TypeError, ValueError):
            return json.dumps({
                "result": "ERROR",
                "content": "Latitude and longitude must be valid numbers.",
            })
    elif location:
        try:
            lat, lon = await geocode_location(location)
        except (ValueError, httpx.HTTPError) as exc:
            return json.dumps({"result": "ERROR", "content": str(exc)})
    else:
        return json.dumps({
            "result": "ERROR",
            "content": "Provide either both latitude and longitude or a location.",
        })

    if is_local_coordinates(lat, lon):
        try:
            result = await get_local_forecast(timeframe)
        except httpx.HTTPError as exc:
            return json.dumps({"result": "ERROR", "content": str(exc)})
        logging.info(f"Got local weather forecast in {time.perf_counter() - t0:.4f}s")
        return result

    try:
        data = await fetch_open_meteo_forecast(lat, lon)
    except httpx.HTTPError as exc:
        return json.dumps({"result": "ERROR", "content": str(exc)})

    result = format_open_meteo_forecast(data, timeframe)
    logging.info(f"Got remote weather forecast in {time.perf_counter() - t0:.3f}s")
    return result


def reset_state_for_tests() -> None:
    """Reset module-level caches (intended for unit tests)."""
    global _geocode_cache_loaded, _local_grid_url, _local_periods
    global _local_fetched_at, _local_updated_at, _local_expires_at, _local_cache_loaded
    _geocode_cache.clear()
    _geocode_cache_loaded = False
    _local_grid_url = None
    _local_periods = None
    _local_fetched_at = None
    _local_updated_at = None
    _local_expires_at = None
    _local_cache_loaded = False
    _remote_forecast_cache.clear()
