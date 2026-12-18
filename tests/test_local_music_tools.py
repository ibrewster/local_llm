import asyncio
import importlib
import json
import sys
from unittest.mock import AsyncMock, patch
from urllib.parse import quote

import pytest
from quart import Quart

import MLXOllama
from MLXOllama import apple_music, cache_utils, local_tools


# ---------------------------------------------------------------------------
# local_tools.py music tools
# ---------------------------------------------------------------------------

def test_get_current_playback_playing_paused_stopped_and_error():
    playing = {
        "player_state": "playing",
        "id": "t1",
        "name": "Time",
        "artist": "Pink Floyd",
        "album": "The Dark Side of the Moon (1973)",
        "volume": 75,
        "player_position": 42.0,
        "player_duration": 413.0,
    }
    with patch.object(apple_music, "get_current_state", return_value=playing):
        result = json.loads(asyncio.run(local_tools.get_current_playback()))
    assert result["player_state"] == "playing"
    assert result["friendly_summary"] == (
        "Playing: Time by Pink Floyd from The Dark Side of the Moon (1973)"
    )

    with patch.object(apple_music, "get_current_state", return_value={"player_state": "stopped"}):
        stopped = json.loads(asyncio.run(local_tools.get_current_playback()))
    assert stopped["player_state"] == "stopped"
    assert stopped["friendly_summary"] == "Nothing is currently playing."

    with patch.object(
        apple_music, "get_current_state", side_effect=apple_music.MusicError("Music not running")
    ):
        err = json.loads(asyncio.run(local_tools.get_current_playback()))
    assert "Music not running" in err["error"]


def test_pause_music_and_list_playlists():
    with patch.object(apple_music, "pause", return_value=True) as mock_pause:
        res = json.loads(asyncio.run(local_tools.pause_music()))
    mock_pause.assert_called_once_with()
    assert res == {"status": "paused"}

    playlists = [{"id": "7E6DC024309D80FD", "name": "Road Trip", "mediaKind": "song"}]
    with patch.object(apple_music, "list_playlists", return_value=playlists) as mock_pl:
        listed = json.loads(asyncio.run(local_tools.list_playlists()))
    mock_pl.assert_called_once_with()
    assert listed == playlists


def test_search_music_preserves_duplicate_album_names_and_respects_limit():
    albums = [
        {"id": "queen-greatest-hits", "name": "Greatest Hits", "artist": "Queen"},
        {"id": "journey-greatest-hits", "name": "Greatest Hits", "artist": "Journey"},
        {"id": "pink-floyd-dark-side", "name": "The Dark Side of the Moon", "artist": "Pink Floyd"},
    ]
    artists = [
        {"id": "queen", "name": "Queen"},
        {"id": "pink-floyd", "name": "Pink Floyd"},
    ]
    tracks = {
        "query": "greatest hits",
        "tracks": [
            {"id": "t1", "name": "Greatest Hits Intro", "artist": "Queen", "album": "Greatest Hits"},
        ],
        "artists": [],
        "albums": [],
        "playlists": [],
        "genres": [],
    }

    with patch.object(
        apple_music,
        "list_albums",
        return_value={"total": len(albums), "offset": 0, "limit": 10000, "albums": albums},
    ), patch.object(
        apple_music,
        "list_artists",
        return_value={"total": len(artists), "offset": 0, "limit": 10000, "artists": artists},
    ), patch.object(
        apple_music,
        "search_library",
        return_value=tracks,
    ) as mock_search:
        result = json.loads(asyncio.run(local_tools.search_music("Greatest Hits", limit=5)))

    matched_artists = {album["artist"] for album in result["albums"]}
    assert matched_artists == {"Queen", "Journey"}
    assert all("confidence" in album for album in result["albums"])
    assert len(result["tracks"]) == 1
    assert result["tracks"][0]["confidence"] == 80
    mock_search.assert_called_once_with("Greatest Hits", media_type="track", limit=5)

    # Blank query returns empty results without touching apple_music
    with patch.object(apple_music, "list_albums") as mock_albums:
        empty = json.loads(asyncio.run(local_tools.search_music("   ", limit=5)))
    assert empty == {"albums": [], "artists": [], "tracks": []}
    mock_albums.assert_not_called()


def test_playback_tools_forward_arguments_and_shuffle():
    with patch.object(apple_music, "play_track", return_value=True) as mock_track:
        res = json.loads(asyncio.run(local_tools.play_track("ABC123")))
    mock_track.assert_called_once_with("ABC123")
    assert res == {"status": "playing", "track_id": "ABC123"}

    events: list[tuple] = []
    with patch.object(
        apple_music, "set_shuffle", side_effect=lambda mode: events.append(("shuffle", mode)) or True
    ), patch.object(
        apple_music, "play_playlist", side_effect=lambda pid: events.append(("playlist", pid)) or True
    ):
        res = json.loads(asyncio.run(local_tools.play_playlist("7E6DC024309D80FD", shuffle=True)))
    assert events == [("shuffle", "songs"), ("playlist", "7E6DC024309D80FD")]
    assert res == {"status": "playing", "playlist_id": "7E6DC024309D80FD", "shuffle": True}

    with patch.object(apple_music, "play_album", return_value=True) as mock_album:
        res = json.loads(asyncio.run(local_tools.play_album("Pink Floyd", "Animals", shuffle=True)))
    mock_album.assert_called_once_with("Pink Floyd", "Animals", shuffle=True)
    assert res == {"status": "playing", "artist": "Pink Floyd", "album": "Animals", "shuffle": True}

    with patch.object(apple_music, "play_artist", return_value=True) as mock_artist:
        res = json.loads(asyncio.run(local_tools.play_artist("Pink Floyd")))
    mock_artist.assert_called_once_with("Pink Floyd", shuffle=True)
    assert res == {"status": "playing", "artist": "Pink Floyd", "shuffle": True}

    with patch.object(
        apple_music, "play_artist", side_effect=apple_music.MusicNotFoundError("Artist 'Nobody' has no library tracks")
    ):
        err = json.loads(asyncio.run(local_tools.play_artist("Nobody")))
    assert "Nobody" in err["error"]


# ---------------------------------------------------------------------------
# cache_utils.py Apple Music refresh
# ---------------------------------------------------------------------------

def test_refresh_apple_music_caches_runs_both_and_isolates_errors():
    with patch.object(
        apple_music, "refresh_library_cache", side_effect=apple_music.MusicError("library down")
    ) as mock_lib, patch.object(
        apple_music, "refresh_playlist_cache", return_value=[{"id": "1", "name": "Chill"}]
    ) as mock_pl:
        asyncio.run(cache_utils.refresh_apple_music_caches())

    mock_lib.assert_called_once_with()
    mock_pl.assert_called_once_with()


def test_refresh_cache_background_only_refreshes_ha_cache():
    with patch.object(cache_utils, "create_ha_cache", new=AsyncMock(return_value="fake-cache")) as mock_ha, \
            patch.object(cache_utils, "_save_static_caches", new=AsyncMock()), \
            patch.object(cache_utils, "refresh_apple_music_caches", new=AsyncMock()) as mock_am:
        asyncio.run(cache_utils.refresh_cache_background())
    mock_ha.assert_awaited_once()
    mock_am.assert_not_awaited()


# ---------------------------------------------------------------------------
# main.py AirPlay volume endpoint (for hermes_receiver.py)
# ---------------------------------------------------------------------------

@pytest.fixture
def quart_app():
    previous_app = MLXOllama.app
    previous_main = sys.modules.get("MLXOllama.main")
    previous_openai = sys.modules.get("MLXOllama.openai")

    test_app = Quart("test_mlxollama")
    MLXOllama.app = test_app
    sys.modules.pop("MLXOllama.main", None)
    sys.modules.pop("MLXOllama.openai", None)
    importlib.import_module("MLXOllama.main")
    try:
        yield test_app
    finally:
        MLXOllama.app = previous_app
        if previous_main is not None:
            sys.modules["MLXOllama.main"] = previous_main
        else:
            sys.modules.pop("MLXOllama.main", None)
        if previous_openai is not None:
            sys.modules["MLXOllama.openai"] = previous_openai
        else:
            sys.modules.pop("MLXOllama.openai", None)


def test_airplay_volume_endpoint_form_json_and_errors(quart_app):
    async def run_requests():
        client = quart_app.test_client()
        updated = {
            "id": "AA-BB-CC-DD-EE-FF",
            "name": "Israel’s Mac Studio",
            "sound_volume": 60,
            "selected": True,
        }
        encoded_id = quote("Israel’s Mac Studio", safe="")

        with patch.object(apple_music, "set_airplay_device_volume", return_value=updated) as mock_vol:
            resp = await client.put(
                f"/airplay_devices/{encoded_id}/volume",
                data="level=60",
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
            assert resp.status_code == 200
            assert await resp.get_json() == updated
            mock_vol.assert_called_once_with("Israel’s Mac Studio", 60)

        with patch.object(apple_music, "set_airplay_device_volume", return_value=updated) as mock_vol:
            resp = await client.put(
                f"/airplay_devices/{encoded_id}/volume",
                json={"level": 45},
            )
            assert resp.status_code == 200
            mock_vol.assert_called_once_with("Israel’s Mac Studio", 45)

        for bad_kwargs in (
            {"data": "", "headers": {"Content-Type": "application/x-www-form-urlencoded"}},
            {"data": "level=abc", "headers": {"Content-Type": "application/x-www-form-urlencoded"}},
            {"data": "level=101", "headers": {"Content-Type": "application/x-www-form-urlencoded"}},
            {"json": {"level": -1}},
            {"json": {"level": 60.5}},
            {"json": {"level": True}},
        ):
            resp = await client.put(f"/airplay_devices/{encoded_id}/volume", **bad_kwargs)
            assert resp.status_code == 400

        with patch.object(
            apple_music,
            "set_airplay_device_volume",
            side_effect=apple_music.MusicNotFoundError("AirPlay device not found"),
        ):
            resp = await client.put(
                f"/airplay_devices/{encoded_id}/volume",
                data="level=60",
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
            assert resp.status_code == 404

        with patch.object(
            apple_music,
            "set_airplay_device_volume",
            side_effect=apple_music.MusicError("osascript failed"),
        ):
            resp = await client.put(
                f"/airplay_devices/{encoded_id}/volume",
                data="level=60",
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
            assert resp.status_code == 500

    asyncio.run(run_requests())
