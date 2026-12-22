import asyncio
import json
import time
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from MLXOllama import cache_utils, config, local_tools, weather


def _make_nws_periods(start_date: str = "2026-12-16", tz_offset: str = "-09:00") -> list[dict]:
    """Generate 14 realistic NWS day/night forecast periods starting on start_date."""
    base = datetime.fromisoformat(f"{start_date}T06:00:00{tz_offset}")
    periods = []
    for day_idx in range(7):
        day_dt = base + timedelta(days=day_idx)
        night_dt = day_dt.replace(hour=18)
        day_name = "Today" if day_idx == 0 else day_dt.strftime("%A")
        night_name = "Tonight" if day_idx == 0 else f"{day_dt.strftime('%A')} Night"

        periods.append({
            "name": day_name,
            "startTime": day_dt.isoformat(),
            "temperature": -6 + day_idx * 2,
            "temperatureUnit": "F",
            "windSpeed": "5 mph",
            "windDirection": "SW",
            "shortForecast": "Light Snow" if day_idx % 2 == 0 else "Partly Sunny",
            "detailedForecast": f"{day_name} detailed forecast with high near {-6 + day_idx * 2} and light snow.",
            "probabilityOfPrecipitation": {"unitCode": "wmoUnit:percent", "value": 60 if day_idx % 2 == 0 else 10},
        })
        periods.append({
            "name": night_name,
            "startTime": night_dt.isoformat(),
            "temperature": -14 + day_idx * 2,
            "temperatureUnit": "F",
            "windSpeed": "0 to 5 mph",
            "windDirection": "NE",
            "shortForecast": "Mostly Cloudy",
            "detailedForecast": f"{night_name} detailed forecast with low around {-14 + day_idx * 2}.",
            "probabilityOfPrecipitation": {"unitCode": "wmoUnit:percent", "value": 20},
        })
    return periods


def _make_open_meteo_payload(start_date: str = "2026-12-16") -> dict:
    base = datetime.fromisoformat(f"{start_date}T00:00:00").date()
    dates = [(base + timedelta(days=i)).isoformat() for i in range(7)]
    return {
        "current": {
            "time": f"{start_date}T10:00",
            "temperature_2m": 46.2,
            "apparent_temperature": 42.1,
            "weather_code": 61,
            "wind_speed_10m": 8.4,
            "wind_direction_10m": 180,
            "wind_gusts_10m": 15.2,
            "precipitation": 0.05,
        },
        "daily": {
            "time": dates,
            "weather_code": [61, 2, 71, 3, 0, 1, 80],
            "temperature_2m_max": [50.1, 48.0, 33.4, 41.2, 44.8, 46.0, 49.5],
            "temperature_2m_min": [41.0, 36.6, 25.1, 30.0, 31.2, 34.0, 38.0],
            "precipitation_probability_max": [80, 20, 70, 15, 0, 10, 50],
            "precipitation_sum": [0.35, 0.01, 0.25, 0.0, 0.0, 0.0, 0.12],
            "snowfall_sum": [0.0, 0.0, 1.8, 0.0, 0.0, 0.0, 0.0],
            "wind_speed_10m_max": [12.0, 9.1, 14.3, 6.2, 5.0, 7.4, 11.1],
            "wind_direction_10m_dominant": [180, 225, 0, 90, 315, 270, 135],
        },
    }


def _mock_response(
    payload: object,
    status_code: int = 200,
    headers: dict[str, str] | None = None,
) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = httpx.Headers(headers or {})
    resp.json.return_value = payload
    if status_code >= 400:
        req = httpx.Request("GET", "https://example.test")
        resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            f"HTTP {status_code}", request=req, response=httpx.Response(status_code, request=req)
        )
    else:
        resp.raise_for_status.return_value = None
    return resp


@pytest.fixture(autouse=True)
def isolated_weather_caches(tmp_path, monkeypatch):
    weather.reset_state_for_tests()
    monkeypatch.setattr(weather, "GEOCODE_CACHE_PATH", tmp_path / "geocode_cache.json")
    monkeypatch.setattr(weather, "LOCAL_WEATHER_CACHE_PATH", tmp_path / "local_weather_cache.json")
    monkeypatch.setattr(weather, "LEGACY_GEOCODE_DISKCACHE_DIR", tmp_path / "_geocode_nonexistent")
    yield
    weather.reset_state_for_tests()


# ---------------------------------------------------------------------------
# Coordinate matching & scheduling
# ---------------------------------------------------------------------------

def test_is_local_coordinates_tight_tolerance():
    # Exact home coordinates and 3-decimal rounded coordinates match
    assert weather.is_local_coordinates(config.LOCAL_WEATHER_LAT, config.LOCAL_WEATHER_LON)
    assert weather.is_local_coordinates(64.826, -147.720)

    # Distinct Fairbanks locations (downtown, airport) do NOT match local sector
    assert not weather.is_local_coordinates(64.837845, -147.716675)
    assert not weather.is_local_coordinates(64.8151, -147.8563)
    assert not weather.is_local_coordinates(47.6062, -122.3321)


def test_seconds_until_next_local_refresh():
    # Fallback to HH:05 when no Expires header is stored
    assert weather.seconds_until_next_local_refresh(datetime(2026, 12, 16, 7, 3, 0), 5) == 120.0
    assert weather.seconds_until_next_local_refresh(datetime(2026, 12, 16, 7, 5, 0), 5) == 3600.0
    assert weather.seconds_until_next_local_refresh(datetime(2026, 12, 16, 7, 27, 30), 5) == 2250.0
    assert weather.seconds_until_next_local_refresh(datetime(2026, 12, 16, 23, 45, 0), 5) == 1200.0


def test_seconds_until_next_local_refresh_honors_expires_header_with_buffer():
    now_utc = datetime(2026, 12, 16, 16, 51, 20, tzinfo=timezone.utc)
    expires_ts = weather._parse_response_expires_at(
        httpx.Headers({"Expires": "Wed, 16 Dec 2026 17:12:46 GMT"})
    )
    assert expires_ts is not None

    # 1286s remaining + 120s wiggle room = 1406s
    delay = weather.seconds_until_next_local_refresh(
        now_utc, expires_at=expires_ts, buffer_seconds=120
    )
    assert delay == pytest.approx(1406.0)

    # Very far future Expires is capped at LOCAL_REFRESH_MAX_INTERVAL_SECONDS
    far_future = now_utc.timestamp() + 24 * 3600
    assert weather.seconds_until_next_local_refresh(
        now_utc, expires_at=far_future, buffer_seconds=120
    ) == weather.LOCAL_REFRESH_MAX_INTERVAL_SECONDS

    # Already-past Expires uses safe retry floor instead of tight spin
    past_ts = now_utc.timestamp() - 60
    assert weather.seconds_until_next_local_refresh(
        now_utc, expires_at=past_ts, buffer_seconds=120
    ) == weather.LOCAL_REFRESH_PAST_EXPIRES_DELAY_SECONDS

    # Cache-Control max-age fallback when Expires is missing
    cc_ts = weather._parse_response_expires_at(
        httpx.Headers({"Cache-Control": "public, max-age=1800, s-maxage=3600"}),
        now_ts=1000.0,
    )
    assert cc_ts == 2800.0


def test_refresh_local_weather_stores_and_persists_expires_at():
    periods = _make_nws_periods("2026-12-16")
    mock_client = AsyncMock()
    mock_client.get.side_effect = [
        _mock_response({"properties": {"forecast": "https://api.weather.gov/gridpoints/AFG/492,119/forecast"}}),
        _mock_response(
            {"properties": {"periods": periods, "updateTime": "2026-12-16T15:16:57+00:00"}},
            headers={"Expires": "Wed, 16 Dec 2026 17:12:46 GMT"},
        ),
    ]

    with patch.object(weather, "_get_http_client", return_value=mock_client):
        asyncio.run(weather.refresh_local_weather())

    expected_ts = datetime(2026, 12, 16, 17, 12, 46, tzinfo=timezone.utc).timestamp()
    assert weather._local_expires_at == pytest.approx(expected_ts)

    # Reload from disk backup and verify expires_at survived restart
    weather._local_expires_at = None
    weather._local_cache_loaded = False
    weather._load_local_weather_cache()
    assert weather._local_expires_at == pytest.approx(expected_ts)


# ---------------------------------------------------------------------------
# Local NWS happy path & formatting
# ---------------------------------------------------------------------------

def test_local_happy_path_returns_immediately_without_network():
    periods = _make_nws_periods("2026-12-16")  # Wednesday
    weather._local_periods = periods
    weather._local_fetched_at = time.time()
    weather._local_cache_loaded = True

    fixed_now = datetime(2026, 12, 16, 8, 0, tzinfo=timezone(timedelta(hours=-9)))

    with patch.object(weather, "_get_http_client", side_effect=AssertionError("Should not touch network")):
        with patch.object(weather, "format_nws_forecast", wraps=weather.format_nws_forecast):
            today_out = weather.format_nws_forecast(periods, "today", now=fixed_now)
            tomorrow_out = weather.format_nws_forecast(periods, "tomorrow", now=fixed_now)
            weekend_out = weather.format_nws_forecast(periods, "this weekend", now=fixed_now)
            seven_day_out = weather.format_nws_forecast(periods, "7 day", now=fixed_now)

        # Also exercise the full tool path with local coordinates
        tool_out = asyncio.run(
            local_tools.get_weather_forecast(
                latitude=config.LOCAL_WEATHER_LAT,
                longitude=config.LOCAL_WEATHER_LON,
                timeframe="today",
            )
        )

    assert not tool_out.startswith("[")  # Plain text, not JSON
    assert "Today: Today detailed forecast" in today_out
    assert "Tonight: Tonight detailed forecast" in today_out
    assert "Thursday:" not in today_out

    # Tomorrow uses detailedForecast for ONLY tomorrow (2 periods, not 6!)
    assert tomorrow_out.splitlines() == [
        "Thursday: Thursday detailed forecast with high near -4 and light snow.",
        "Thursday Night: Thursday Night detailed forecast with low around -12.",
    ]

    # This weekend (from Wed Dec 16 -> Fri Dec 18..Sun Dec 20) uses compact lines
    weekend_lines = weekend_out.splitlines()
    assert len(weekend_lines) == 6
    assert weekend_lines[0].startswith("Friday: ")
    assert "detailed forecast" not in weekend_out
    assert "°F" in weekend_lines[0]
    assert "wind" in weekend_lines[0]

    # 7 day returns all 14 compact periods
    seven_day_lines = seven_day_out.splitlines()
    assert len(seven_day_lines) == 14
    assert "detailed forecast" not in seven_day_out


def test_weekend_formatting_on_saturday_returns_current_weekend():
    periods = _make_nws_periods("2026-12-19")  # Saturday
    sat_now = datetime(2026, 12, 19, 10, 0, tzinfo=timezone(timedelta(hours=-9)))
    out = weather.format_nws_forecast(periods, "this weekend", now=sat_now)
    lines = out.splitlines()
    assert len(lines) == 4  # Today (Sat), Tonight, Sunday, Sunday Night
    assert lines[0].startswith("Today:")
    assert lines[2].startswith("Sunday:")


def test_local_cold_start_fetches_nws_and_persists_disk_backup():
    periods = _make_nws_periods("2026-12-16")
    mock_client = AsyncMock()
    mock_client.get.side_effect = [
        _mock_response({"properties": {"forecast": "https://api.weather.gov/gridpoints/AFG/492,119/forecast"}}),
        _mock_response({"properties": {"periods": periods, "updateTime": "2026-12-16T15:16:57+00:00"}}),
    ]

    with patch.object(weather, "_get_http_client", return_value=mock_client):
        out1 = asyncio.run(
            local_tools.get_weather_forecast(
                latitude=64.826,
                longitude=-147.720,
                timeframe="today",
            )
        )
    assert mock_client.get.call_count == 2
    assert weather.LOCAL_WEATHER_CACHE_PATH.exists()
    assert "detailed forecast" in out1

    # Second call uses in-memory cache (0 additional HTTP calls)
    with patch.object(weather, "_get_http_client", side_effect=AssertionError("Should be cached")):
        out2 = asyncio.run(
            local_tools.get_weather_forecast(
                latitude=64.826,
                longitude=-147.720,
                timeframe="tomorrow",
            )
        )
    assert "detailed forecast" in out2

    # Simulate restart: clear RAM, reload from disk JSON with 0 HTTP calls
    weather._local_periods = None
    weather._local_fetched_at = None
    weather._local_cache_loaded = False
    with patch.object(weather, "_get_http_client", side_effect=AssertionError("Should load from disk")):
        out3 = asyncio.run(
            local_tools.get_weather_forecast(
                latitude=64.826,
                longitude=-147.720,
                timeframe="7 day",
            )
        )
    assert len(out3.splitlines()) == 14


def test_local_stale_cache_serves_fallback_if_nws_errors():
    periods = _make_nws_periods("2026-12-16")
    weather._local_grid_url = "https://api.weather.gov/gridpoints/AFG/492,119/forecast"
    weather._local_periods = periods
    weather._local_fetched_at = time.time() - (weather.LOCAL_CACHE_MAX_AGE_SECONDS + 60)
    weather._local_cache_loaded = True

    mock_client = AsyncMock()
    mock_client.get.return_value = _mock_response({}, status_code=503)

    with patch.object(weather, "_get_http_client", return_value=mock_client):
        out = asyncio.run(
            local_tools.get_weather_forecast(
                latitude=config.LOCAL_WEATHER_LAT,
                longitude=config.LOCAL_WEATHER_LON,
                timeframe="today",
            )
        )
    assert "detailed forecast" in out


# ---------------------------------------------------------------------------
# Permanent RAM + disk geolocation cache
# ---------------------------------------------------------------------------

def test_geocode_permanent_ram_and_disk_cache_with_normalization():
    mock_client = AsyncMock()
    mock_client.get.return_value = _mock_response({
        "results": [{"name": "Healy", "admin1": "Alaska", "country_code": "US", "latitude": 63.857, "longitude": -148.966}]
    })

    with patch.object(weather, "_get_http_client", return_value=mock_client):
        lat1, lon1 = asyncio.run(weather.geocode_location("Healy, AK"))

    assert (lat1, lon1) == (63.857, -148.966)
    assert mock_client.get.call_count == 1
    assert weather.GEOCODE_CACHE_PATH.exists()

    # Normalized variant hits RAM with zero HTTP calls
    with patch.object(weather, "_get_http_client", side_effect=AssertionError("Should hit RAM geocode cache")):
        lat2, lon2 = asyncio.run(weather.geocode_location("  healy,   ak  "))
    assert (lat2, lon2) == (63.857, -148.966)

    # Simulate restart: clear RAM and reload from geocode_cache.json with zero HTTP calls
    weather._geocode_cache.clear()
    weather._geocode_cache_loaded = False
    with patch.object(weather, "_get_http_client", side_effect=AssertionError("Should load geocode cache from disk")):
        lat3, lon3 = asyncio.run(weather.geocode_location("HEALY, AK"))
    assert (lat3, lon3) == (63.857, -148.966)


def test_geocode_open_meteo_qualifier_fallback_and_nominatim_fallback():
    # 1. "London, UK": first Open-Meteo call returns empty, split-city call resolves UK -> GB
    mock_client = AsyncMock()
    mock_client.get.side_effect = [
        _mock_response({"results": []}),
        _mock_response({
            "results": [
                {"name": "London", "country_code": "CA", "country": "Canada", "admin1": "Ontario", "latitude": 42.98, "longitude": -81.24},
                {"name": "London", "country_code": "GB", "country": "United Kingdom", "admin1": "England", "latitude": 51.5085, "longitude": -0.1257},
            ]
        }),
    ]
    with patch.object(weather, "_get_http_client", return_value=mock_client):
        lat, lon = asyncio.run(weather.geocode_location("London, UK"))
    assert (lat, lon) == (51.5085, -0.1257)

    # 2. Obscure query falls back to Nominatim
    mock_client2 = AsyncMock()
    mock_client2.get.side_effect = [
        _mock_response({"results": []}),
        _mock_response([{"lat": "64.859", "lon": "-147.821"}]),
    ]
    with patch.object(weather, "_get_http_client", return_value=mock_client2):
        lat2, lon2 = asyncio.run(weather.geocode_location("UAF Campus"))
    assert (lat2, lon2) == (64.859, -147.821)


# ---------------------------------------------------------------------------
# Remote Open-Meteo path & formatting
# ---------------------------------------------------------------------------

def test_remote_open_meteo_path_and_all_timeframes():
    om_payload = _make_open_meteo_payload("2026-12-16")  # Wednesday
    mock_client = AsyncMock()
    mock_client.get.side_effect = [
        _mock_response({
            "results": [{"name": "Seattle", "admin1": "Washington", "country_code": "US", "latitude": 47.6062, "longitude": -122.3321}]
        }),
        _mock_response(om_payload),
    ]

    with patch.object(weather, "_get_http_client", return_value=mock_client):
        today_out = asyncio.run(local_tools.get_weather_forecast(location="Seattle, WA", timeframe="today"))
        # Subsequent timeframes hit both the permanent geocode cache AND the 15-min remote forecast cache!
        tomorrow_out = asyncio.run(local_tools.get_weather_forecast(location="Seattle, WA", timeframe="tomorrow"))
        weekend_out = asyncio.run(local_tools.get_weather_forecast(location="Seattle, WA", timeframe="this weekend"))
        seven_day_out = asyncio.run(local_tools.get_weather_forecast(location="Seattle, WA", timeframe="7 day"))

    assert mock_client.get.call_count == 2  # 1 geocode + 1 Open-Meteo call total across all 4 queries

    assert "Current: 46°F (feels like 42°F), Light rain" in today_out
    assert "Today (Wednesday, Dec 16): Light rain, high 50°F, low 41°F" in today_out
    assert "0.35 in rain" in today_out

    assert tomorrow_out.startswith("Tomorrow (Thursday, Dec 17): Partly cloudy, high 48°F, low 37°F")

    weekend_lines = weekend_out.splitlines()
    assert len(weekend_lines) == 3  # Fri Dec 18, Sat Dec 19, Sun Dec 20
    assert weekend_lines[0].startswith("Fri Dec 18:")
    assert "1.8 in snow" in weekend_lines[0]

    seven_day_lines = seven_day_out.splitlines()
    assert len(seven_day_lines) == 7
    assert seven_day_lines[0].startswith("Wed Dec 16:")
    assert seven_day_lines[-1].startswith("Tue Dec 22:")


def test_location_fairbanks_stays_distinct_from_local_home_coords():
    """Passing location='Fairbanks, AK' must NOT alias to the home NWS coordinates."""
    weather._local_periods = _make_nws_periods("2026-12-16")
    weather._local_fetched_at = time.time()
    weather._local_cache_loaded = True

    om_payload = _make_open_meteo_payload("2026-12-16")
    mock_client = AsyncMock()
    mock_client.get.side_effect = [
        _mock_response({
            "results": [{"name": "Fairbanks", "admin1": "Alaska", "country_code": "US", "latitude": 64.8378, "longitude": -147.7164}]
        }),
        _mock_response(om_payload),
    ]

    with patch.object(weather, "_get_http_client", return_value=mock_client):
        out = asyncio.run(local_tools.get_weather_forecast(location="Fairbanks, AK", timeframe="today"))

    assert "Current: 46°F" in out  # Came from Open-Meteo, not local NWS cache
    assert mock_client.get.call_count == 2


# ---------------------------------------------------------------------------
# Input validation & background refresh loop
# ---------------------------------------------------------------------------

def test_input_validation_errors():
    err1 = json.loads(asyncio.run(local_tools.get_weather_forecast(latitude=64.826)))
    assert err1["result"] == "ERROR"

    err2 = json.loads(asyncio.run(local_tools.get_weather_forecast()))
    assert err2["result"] == "ERROR"


def test_local_weather_refresh_loop_schedules_hourly_and_retries_on_failure():
    sleep_calls: list[float] = []

    async def fake_sleep(seconds: float):
        sleep_calls.append(seconds)
        if len(sleep_calls) >= 2:
            raise asyncio.CancelledError()

    refresh_results = iter([True, False])

    async def fake_refresh() -> bool:
        return next(refresh_results)

    with patch.object(cache_utils, "refresh_local_weather_cache", side_effect=fake_refresh), \
         patch.object(weather, "seconds_until_next_local_refresh", return_value=1800.0), \
         patch.object(asyncio, "sleep", side_effect=fake_sleep):
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(cache_utils.local_weather_cache_refresh_loop())

    assert sleep_calls == [1800.0, 120.0]
