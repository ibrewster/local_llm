import io
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

import pytest
from PIL import Image


# Import the standalone module without initializing MLXOllama's application package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "MLXOllama"))
import apple_music


@pytest.fixture(autouse=True)
def reset_library_cache():
    apple_music.clear_library_cache()
    yield
    apple_music.clear_library_cache()


def _library_output(name="Track"):
    return json.dumps({
        "ids": ["track-1"], "names": [name],
        "artists": ["Artist"], "albumArtists": ["Artist"], "albums": ["Album"],
        "trackNumbers": [1], "discNumbers": [1], "durations": [180],
        "mediaKinds": ["song"], "genres": ["Rock"], "compilations": [False],
    })


def _empty_library_output():
    return json.dumps({key: [] for key in apple_music._LIBRARY_ARRAYS})


@pytest.fixture
def tracks():
    return [
        {"id": "t2", "name": "Blue Sky", "artist": "B", "albumArtist": "Artist B", "album": "Zeta",
         "track_number": 2, "disc_number": 1, "duration": 20, "compilation": False,
         "mediaKind": "song", "genre": "Jazz"},
        {"id": "t1", "name": "Blue Moon", "artist": "A", "albumArtist": "Artist A", "album": "Alpha",
         "track_number": 1, "disc_number": 1, "duration": 10, "compilation": False,
         "mediaKind": "song", "genre": "Jazz"},
        {"id": "t3", "name": "02 Intro", "artist": "Feat", "albumArtist": "Other Artist", "album": "Mix",
         "track_number": 1, "disc_number": 2, "duration": 8, "compilation": True,
         "mediaKind": "song", "genre": "Pop"},
        {"id": "t4", "name": "08 Finale", "artist": "Feat 2", "albumArtist": "Other Artist 2", "album": "Mix",
         "track_number": 2, "disc_number": 1, "duration": 12, "compilation": True,
         "mediaKind": "song", "genre": "Pop"},
    ]


def test_library_snapshot_is_lazy_shared_and_protected_from_mutation():
    with patch.object(apple_music, "_call_javascript", return_value=_library_output()) as call:
        result = apple_music.list_tracks()
        result["tracks"][0]["name"] = "Changed by caller"

        albums = apple_music.list_albums()
        tracks = apple_music.list_tracks()

    assert albums["albums"][0]["name"] == "Album"
    assert tracks["tracks"][0]["name"] == "Track"
    call.assert_called_once_with(apple_music._as.FETCH_LIBRARY)


def test_library_snapshot_caches_an_empty_library():
    with patch.object(apple_music, "_call_javascript", return_value=_empty_library_output()) as call:
        assert apple_music.list_tracks()["total"] == 0
        assert apple_music.list_tracks()["total"] == 0
    call.assert_called_once_with(apple_music._as.FETCH_LIBRARY)


def test_bulk_library_data_is_filtered_and_missing_values_use_defaults():
    output = json.dumps({
        "ids": ["song-1", "video-1", "booklet", None],
        "names": ["Café 🎵\nLive", "Video", "Booklet", "No ID"],
        "artists": [None, "Artist", "Artist", "Artist"],
        "albumArtists": [None, "Artist", "Artist", "Artist"],
        "albums": [None, "Album", "Album", "Album"],
        "trackNumbers": [None, 2, 3, 4],
        "discNumbers": [None, 2, 1, 1],
        "durations": [None, 123.5, 0, 0],
        "mediaKinds": [None, "music video", "PDF booklet", "song"],
        "genres": [None, "Rock", "Rock", "Rock"],
        "compilations": [True, False, False, False],
    })
    with patch.object(apple_music, "_call_javascript", return_value=output):
        tracks = apple_music.list_tracks()["tracks"]

    assert [track["id"] for track in tracks] == ["song-1", "video-1"]
    assert tracks[0] == {
        "id": "song-1", "name": "Café 🎵\nLive", "artist": "", "albumArtist": "",
        "album": "", "track_number": 0, "disc_number": 1, "duration": 0.0,
        "compilation": True, "mediaKind": "song", "genre": "",
    }
    assert tracks[1]["duration"] == 123.5


def test_bulk_library_data_rejects_invalid_json_and_misaligned_arrays():
    with patch.object(apple_music, "_call_javascript", return_value="not JSON"):
        with pytest.raises(apple_music.MusicError, match="invalid library data"):
            apple_music.list_tracks()

    apple_music.clear_library_cache()
    misaligned = json.loads(_library_output())
    misaligned["names"] = []
    with patch.object(apple_music, "_call_javascript", return_value=json.dumps(misaligned)):
        with pytest.raises(apple_music.MusicError, match="different lengths"):
            apple_music.list_tracks()


def test_library_fetch_invokes_jxa_without_duplicate_media_kind_query():
    completed = CompletedProcess([], 0, _library_output(), "")
    with patch.object(apple_music.subprocess, "run", return_value=completed) as run:
        assert apple_music.list_tracks()["total"] == 1

    command = run.call_args.args[0]
    assert command[:4] == ["osascript", "-l", "JavaScript", "-e"]
    assert command[4] == apple_music._as.FETCH_LIBRARY
    assert "tracks.persistentID()" in command[4]
    assert "tracks.name()" in command[4]
    assert command[4].count("tracks.mediaKind()") == 1


def test_library_snapshot_expires_after_one_hour(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(apple_music, "_library_cache_now", lambda: now[0])
    with patch.object(
        apple_music, "_call_javascript",
        side_effect=[_library_output("First"), _library_output("Second")],
    ) as call:
        assert apple_music.list_tracks()["tracks"][0]["name"] == "First"
        now[0] += apple_music._LIBRARY_CACHE_TTL - 1
        assert apple_music.list_tracks()["tracks"][0]["name"] == "First"
        now[0] += 1
        assert apple_music.list_tracks()["tracks"][0]["name"] == "Second"
    assert call.call_count == 2


def test_library_cache_can_be_invalidated_and_refreshed():
    with patch.object(
        apple_music, "_call_javascript",
        side_effect=[_library_output("First"), _library_output("After clear"),
                     _library_output("After refresh")],
    ) as call:
        assert apple_music.list_tracks()["tracks"][0]["name"] == "First"
        apple_music.clear_library_cache()
        assert apple_music.list_tracks()["tracks"][0]["name"] == "After clear"

        refreshed = apple_music.refresh_library_cache()
        refreshed[0]["name"] = "Changed refresh result"
        assert apple_music.list_tracks()["tracks"][0]["name"] == "After refresh"

    assert call.call_count == 3


def test_failed_library_fetch_is_not_cached():
    with patch.object(
        apple_music, "_call_javascript",
        side_effect=[apple_music.MusicError("fetch failed"), _library_output()],
    ) as call:
        with pytest.raises(apple_music.MusicError, match="fetch failed"):
            apple_music.list_tracks()
        assert apple_music.list_tracks()["tracks"][0]["name"] == "Track"
    assert call.call_count == 2


def test_concurrent_library_cache_misses_share_one_fetch():
    fetch_started = threading.Event()
    release_fetch = threading.Event()

    def blocked_fetch(_script):
        fetch_started.set()
        assert release_fetch.wait(timeout=5)
        return _library_output()

    start = threading.Barrier(4)

    def request_tracks():
        start.wait(timeout=5)
        return apple_music.list_tracks()

    with patch.object(apple_music, "_call_javascript", side_effect=blocked_fetch) as call:
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(request_tracks) for _ in range(4)]
            assert fetch_started.wait(timeout=5)
            release_fetch.set()
            results = [future.result(timeout=5) for future in futures]

    assert all(result["total"] == 1 for result in results)
    call.assert_called_once_with(apple_music._as.FETCH_LIBRARY)


def test_invalidation_waits_for_in_progress_fetch():
    fetch_started = threading.Event()
    release_fetch = threading.Event()
    invalidation_started = threading.Event()

    def blocked_fetch(_script):
        fetch_started.set()
        assert release_fetch.wait(timeout=5)
        return _library_output()

    def invalidate():
        invalidation_started.set()
        apple_music.clear_library_cache()

    with patch.object(apple_music, "_call_javascript", side_effect=blocked_fetch) as call:
        with ThreadPoolExecutor(max_workers=2) as executor:
            fetch = executor.submit(apple_music.list_tracks)
            assert fetch_started.wait(timeout=5)
            invalidation = executor.submit(invalidate)
            assert invalidation_started.wait(timeout=5)
            assert not invalidation.done()
            release_fetch.set()
            fetch.result(timeout=5)
            invalidation.result(timeout=5)

        assert apple_music.list_tracks()["total"] == 1

    assert call.call_count == 2


def test_playback_queries_remain_live():
    stopped_output = json.dumps({"player_state": "stopped"})
    with patch.object(
        apple_music, "_call_javascript",
        side_effect=[stopped_output, stopped_output],
    ) as js_call, patch.object(
        apple_music, "_call_script",
        side_effect=["true", "true"],
    ) as as_call:
        apple_music.get_current_state()
        apple_music.get_current_state()
        apple_music.play()
        apple_music.play()

    assert js_call.call_count == 2
    assert as_call.call_count == 2


def test_playlist_cache_is_lazy_mutation_safe_and_expires(monkeypatch):
    now = [200.0]
    monkeypatch.setattr(apple_music, "_library_cache_now", lambda: now[0])
    first = json.dumps([{"id": "0123456789ABCDEF", "name": "Chill", "mediaKinds": ["song"]}])
    second = json.dumps([{"id": "0123456789ABCDEF", "name": "Chill Updated", "mediaKinds": ["song"]}])
    with patch.object(apple_music, "_call_javascript", side_effect=[first, second]) as js_call:
        result = apple_music.list_playlists()
        result[0]["name"] = "Mutated"
        assert apple_music.list_playlists()[0]["name"] == "Chill"
        now[0] += apple_music._PLAYLIST_CACHE_TTL - 1
        assert apple_music.list_playlists()[0]["name"] == "Chill"
        now[0] += 1
        assert apple_music.list_playlists()[0]["name"] == "Chill Updated"
    assert js_call.call_count == 2


def test_playlist_cache_can_be_cleared_and_refreshed():
    first = json.dumps([{"id": "0123456789ABCDEF", "name": "First", "mediaKinds": ["song"]}])
    second = json.dumps([{"id": "0123456789ABCDEF", "name": "Second", "mediaKinds": ["song"]}])
    with patch.object(apple_music, "_call_javascript", side_effect=[first, second]) as js_call:
        assert apple_music.list_playlists()[0]["name"] == "First"
        refreshed = apple_music.refresh_playlist_cache()
        refreshed[0]["name"] = "Mutated"
        assert apple_music.list_playlists()[0]["name"] == "Second"
    assert js_call.call_count == 2


def test_play_playlist_reuses_warm_cache_and_retries_on_miss_or_stale_id():
    warm_list = json.dumps([{"id": "0000000000000042", "name": "Chill", "mediaKinds": ["song"]}])
    fresh_names = json.dumps([
        {"id": "0000000000000099", "name": "Chill"},
        {"id": "ABCDEF0123456789", "name": "Brand New"},
    ])
    with patch.object(
        apple_music, "_call_javascript",
        side_effect=[warm_list, fresh_names, fresh_names],
    ) as js_call, patch.object(
        apple_music, "_call_script",
        side_effect=["true", "false", "true", "true"],
    ) as as_call:
        # Warm the user playlist cache via list_playlists().
        apple_music.list_playlists()
        # Cached hit -> 0 extra JS calls, 1 play call with cached persistent ID.
        assert apple_music.play_playlist("Chill") is True
        assert js_call.call_count == 1
        assert as_call.call_args.args == (apple_music._as.PLAY_PLAYLIST, "0000000000000042")

        # Stale ID (recreated playlist) -> clears cache, fetches lightweight names, retries.
        assert apple_music.play_playlist("Chill") is True
        assert js_call.call_count == 2
        assert as_call.call_args.args == (apple_music._as.PLAY_PLAYLIST, "0000000000000099")

        # Newly populated lightweight cache handles "Brand New" with 0 extra JS calls.
        assert apple_music.play_playlist("brand-new") is True
        assert js_call.call_count == 2
        assert as_call.call_args.args == (apple_music._as.PLAY_PLAYLIST, "ABCDEF0123456789")


def test_play_playlist_cold_miss_does_not_double_fetch():
    empty_names = json.dumps([])
    with patch.object(apple_music, "_call_javascript", return_value=empty_names) as js_call:
        with pytest.raises(apple_music.MusicNotFoundError):
            apple_music.play_playlist("Does Not Exist")
    assert js_call.call_count == 1


def test_artwork_cache_reuses_bytes_skips_errors_and_expires(monkeypatch, tracks):
    now = [300.0]
    monkeypatch.setattr(apple_music, "_library_cache_now", lambda: now[0])
    calls = 0

    def fake_artwork(_script, _ids_path, _max_count, output_dir):
        nonlocal calls
        calls += 1
        if calls == 1:
            return "0"  # First attempt missing -> must NOT be cached.
        (Path(output_dir) / "0.bin").write_bytes(f"img-{calls}".encode())
        return "1"

    with patch.object(apple_music, "_fetch_tracks", return_value=tracks), \
            patch.object(apple_music, "_call_script", side_effect=fake_artwork):
        with pytest.raises(apple_music.MusicNotFoundError):
            apple_music.get_album_artwork("Various Artists", "Mix")
        assert apple_music.get_album_artwork("Various Artists", "Mix") == b"img-2"
        assert apple_music.get_album_artwork("Various Artists", "Mix") == b"img-2"
        assert calls == 2

        now[0] += apple_music._ARTWORK_CACHE_TTL
        assert apple_music.get_album_artwork("Various Artists", "Mix") == b"img-3"
        assert calls == 3

        apple_music.clear_artwork_cache()
        assert apple_music.get_album_artwork("Various Artists", "Mix") == b"img-4"
        assert calls == 4


def test_list_tracks_filters_letter_and_paginates(tracks):
    with patch.object(apple_music, "_fetch_tracks", return_value=tracks):
        result = apple_music.list_tracks(offset=1, limit=1, letter="b")
        non_alpha = apple_music.list_tracks(letter="#")
    assert result["total"] == 2
    assert result["letter"] == "B"
    assert [track["id"] for track in result["tracks"]] == ["t2"]
    assert [track["id"] for track in non_alpha["tracks"]] == ["t3", "t4"]


def test_album_compilations_group_under_various_artists(tracks):
    with patch.object(apple_music, "_fetch_tracks", return_value=tracks):
        result = apple_music.list_albums()
        compilation_tracks = apple_music.get_album_tracks("Various Artists", "Mix")
    mix = next(album for album in result["albums"] if album["name"] == "Mix")
    assert mix["artist"] == "Various Artists"
    assert [track["id"] for track in compilation_tracks["tracks"]] == ["t4", "t3"]


def test_genre_tracks_and_group_playback_preserve_album_order(tracks):
    with patch.object(apple_music, "_fetch_tracks", return_value=tracks), \
            patch.object(apple_music, "_play_ids", return_value=2) as play_ids:
        result = apple_music.get_genre_tracks("pop")
        played = apple_music.play_genre("Pop")
    assert [track["id"] for track in result["tracks"]] == ["t4", "t3"]
    assert played is True
    play_ids.assert_called_once_with("HA_Play_Genre", ["t4", "t3"])


def test_album_and_artist_play_use_expected_track_order(tracks):
    with patch.object(apple_music, "_fetch_tracks", return_value=tracks), \
            patch.object(apple_music, "_play_ids", return_value=2) as play_ids:
        apple_music.play_album("Various Artists", "Mix")
        apple_music.play_artist("Artist A")
    assert play_ids.call_args_list[0].args == ("HA_Play_Album", ["t4", "t3"])
    assert play_ids.call_args_list[1].args == ("HA_Play_Artist", ["t1"])


def test_search_filters_categories_and_returns_compatible_shapes(tracks):
    playlists = [{"id": "42", "name": "Blue Playlist", "mediaKind": "song"}]
    with patch.object(apple_music, "_fetch_tracks", return_value=tracks), \
            patch.object(apple_music, "list_playlists", return_value=playlists):
        result = apple_music.search_library("blue", limit=1)
        artist_only = apple_music.search_library("artist", media_type="artist")
    assert result["query"] == "blue"
    assert [track["id"] for track in result["tracks"]] == ["t1"]
    assert result["playlists"] == playlists
    assert result["genres"] == []
    assert artist_only["tracks"] == []
    assert all("name" in artist for artist in artist_only["artists"])


def test_search_playlist_only_does_not_fetch_library():
    playlists = [{"id": "42", "name": "Chill Mix", "mediaKind": "song"}]
    with patch.object(apple_music, "_fetch_tracks") as fetch_tracks, \
            patch.object(apple_music, "list_playlists", return_value=playlists):
        result = apple_music.search_library("chill", media_type="playlist")
    assert result["playlists"] == playlists
    fetch_tracks.assert_not_called()


def test_search_compilation_video_album_preserves_music_video_kind():
    video_tracks = [
        {"id": "v1", "name": "Clip 1", "artist": "A", "albumArtist": "A", "album": "Video Hits",
         "track_number": 1, "disc_number": 1, "duration": 200, "compilation": True,
         "mediaKind": "music video", "genre": "Pop"},
    ]
    with patch.object(apple_music, "_fetch_tracks", return_value=video_tracks):
        result = apple_music.search_library("video", media_type="album")
    assert result["albums"] == [{
        "id": "various-artists-video-hits",
        "name": "Video Hits",
        "artist": "Various Artists",
        "mediaKind": "music video",
    }]


def test_list_playlists_filters_system_and_computes_media_kind_in_python():
    payload = json.dumps([
        {"id": "1", "name": "Library", "mediaKinds": ["song"]},
        {"id": "2", "name": "HA_Play_Album", "mediaKinds": ["song"]},
        {"id": "10", "name": "Videos", "mediaKinds": ["music video"]},
        {"id": "11", "name": "Mixed", "mediaKinds": ["music video", "song"]},
        {"id": "12", "name": "Empty", "mediaKinds": []},
    ])
    with patch.object(apple_music, "_call_javascript", return_value=payload) as js_call:
        playlists = apple_music.list_playlists()
    assert playlists == [
        {"id": "10", "name": "Videos", "mediaKind": "music video"},
        {"id": "11", "name": "Mixed", "mediaKind": "song"},
        {"id": "12", "name": "Empty", "mediaKind": "song"},
    ]
    assert js_call.call_args.args[0] == apple_music._as.PLAYLISTS
    assert js_call.call_args.args[1] == "true"
    assert js_call.call_args.args[3] == "HA_Play_"


def test_play_playlist_persistent_id_skips_playlist_enumeration():
    with patch.object(apple_music, "_fetch_playlists") as fetch_pls, \
            patch.object(apple_music, "_call_script", return_value="true") as call:
        assert apple_music.play_playlist("7e6dc024309d80fd") is True
        assert apple_music.play_playlist("0000000000000005") is True
    fetch_pls.assert_not_called()
    assert call.call_args_list[0].args == (apple_music._as.PLAY_PLAYLIST, "7E6DC024309D80FD")
    assert call.call_args_list[1].args == (apple_music._as.PLAY_PLAYLIST, "0000000000000005")


def test_playlist_lookup_by_name_is_python_side_and_skips_media_kinds():
    playlists = [{"id": "7E6DC024309D80FD", "name": "Música — L'été"}]
    with patch.object(apple_music, "_fetch_playlists", return_value=playlists) as fetch_pls, \
            patch.object(apple_music, "_call_script", return_value="true") as call:
        assert apple_music.play_playlist("Música — L'été") is True
    fetch_pls.assert_called_once_with(include_kinds=False, filter_system=False)
    assert call.call_args.args == (apple_music._as.PLAY_PLAYLIST, "7E6DC024309D80FD")


def test_playlist_not_found_is_distinct_from_automation_errors():
    with patch.object(apple_music, "_call_javascript", return_value="null"):
        with pytest.raises(apple_music.MusicNotFoundError):
            apple_music.get_playlist_tracks("7E6DC024309D80FD")
    with pytest.raises(ValueError, match="persistent ID"):
        apple_music.get_playlist_tracks("00123")
    with patch.object(apple_music, "_call_script", side_effect=apple_music.MusicError("permission denied")):
        with pytest.raises(apple_music.MusicError, match="permission denied"):
            apple_music.play_playlist("7E6DC024309D80FD")


def test_playlist_track_columns_are_decoded_in_python():
    output = json.dumps({
        "id": "7E6DC024309D80FD",
        "playlist": "Café & Friends",
        "tracks": {
            "ids": ["p1"],
            "names": ["Song — One"],
            "artists": ["Artist"],
            "albumArtists": ["Artist"],
            "albums": ["Album"],
            "mediaKinds": ["song"],
        },
    })
    with patch.object(apple_music, "_call_javascript", return_value=output) as call:
        result = apple_music.get_playlist_tracks("7e6dc024309d80fd")
    assert call.call_args.args == (apple_music._as.PLAYLIST_TRACKS, "id", "7E6DC024309D80FD")
    assert result == {
        "id": "7E6DC024309D80FD", "playlist": "Café & Friends",
        "tracks": [{"id": "p1", "name": "Song — One", "artist": "Artist",
                    "albumArtist": "Artist", "album": "Album", "mediaKind": "song"}],
    }


def test_current_playlist_tracks_decodes_empty_and_populated():
    empty_output = json.dumps({
        "id": "", "playlist": "",
        "tracks": {"ids": [], "names": [], "artists": [], "albumArtists": [], "albums": [], "mediaKinds": []},
    })
    with patch.object(apple_music, "_call_javascript", return_value=empty_output) as call:
        assert apple_music.get_current_playlist_tracks() == {"playlist": "", "tracks": []}
    assert call.call_args.args == (apple_music._as.PLAYLIST_TRACKS, "current", "")


def test_airplay_list_and_update_derive_id_in_python():
    devices_payload = json.dumps([
        {
            "index": 1, "name": "Mac Studio", "kind": "computer",
            "active": False, "selected": True, "sound_volume": 100,
            "supports_video": True, "supports_audio": True, "network_address": "",
        },
        {
            "index": 2, "name": "Living Room", "kind": "AirPlay device",
            "active": True, "selected": True, "sound_volume": 42,
            "supports_video": False, "supports_audio": True, "network_address": "00:11:22",
        },
    ])
    with patch.object(apple_music, "_call_javascript", return_value=devices_payload):
        devices = apple_music.list_airplay_devices()
    assert devices[0]["id"] == "Mac Studio"
    assert devices[1]["id"] == "00-11-22"

    updated_payload = json.dumps({
        "name": "Living Room", "kind": "AirPlay device",
        "active": True, "selected": True, "sound_volume": 42,
        "supports_video": False, "supports_audio": True, "network_address": "00:11:22",
    })
    with patch.object(apple_music, "_call_javascript", return_value=updated_payload) as call:
        result = apple_music.set_airplay_device_selected("00-11-22", True)
    assert result["id"] == "00-11-22"
    assert result["name"] == "Living Room"
    assert result["selected"] is True
    assert "index" not in result
    assert call.call_args.args == (apple_music._as.AIRPLAY_UPDATE, "00-11-22", "select", "true")
    with pytest.raises(ValueError):
        apple_music.set_airplay_device_volume("Living Room", 101)


def test_album_and_artist_artwork_resolve_ids_in_python_in_single_call(tracks):
    recorded = []

    def fake_artwork(script, ids_path, max_count, output_dir):
        recorded.append((script, Path(ids_path).read_text(encoding="utf-8").splitlines(), max_count))
        (Path(output_dir) / "0.bin").write_bytes(b"mock image bytes")
        return "1"

    with patch.object(apple_music, "_fetch_tracks", return_value=tracks), \
            patch.object(apple_music, "_call_script", side_effect=fake_artwork) as call:
        album_bytes = apple_music.get_album_artwork("Various Artists", "Mix")
        artist_bytes = apple_music.get_artist_artwork("Artist A")

    assert album_bytes == b"mock image bytes"
    assert artist_bytes == b"mock image bytes"
    assert call.call_count == 2
    assert recorded[0] == (apple_music._as.ARTWORK_BY_TRACK_IDS, ["t4", "t3"], "1")
    assert recorded[1] == (apple_music._as.ARTWORK_BY_TRACK_IDS, ["t1"], "1")


def test_artist_artwork_deduplicates_albums_first():
    multi_tracks = [
        {"id": "a1", "name": "T1", "artist": "Art", "albumArtist": "Art", "album": "Alb1"},
        {"id": "a2", "name": "T2", "artist": "Art", "albumArtist": "Art", "album": "Alb1"},
        {"id": "b1", "name": "T3", "artist": "Art", "albumArtist": "Art", "album": "Alb2"},
    ]
    seen_ids = []

    def fake_artwork(_script, ids_path, _max_count, output_dir):
        seen_ids.append(Path(ids_path).read_text(encoding="utf-8").splitlines())
        (Path(output_dir) / "0.bin").write_bytes(b"img")
        return "1"

    with patch.object(apple_music, "_fetch_tracks", return_value=multi_tracks), \
            patch.object(apple_music, "_call_script", side_effect=fake_artwork) as call:
        assert apple_music.get_artist_artwork("Art") == b"img"

    assert call.call_count == 1
    assert seen_ids == [["a1", "b1", "a2"]]


def test_playlist_artwork_batches_up_to_four_covers_and_builds_collage():
    sample_png = io.BytesIO()
    Image.new("RGB", (20, 20), (255, 0, 0)).save(sample_png, format="PNG")
    png_bytes = sample_png.getvalue()

    playlist_payload = json.dumps({
        "id": "99",
        "playlist": "Road Trip",
        "tracks": {
            "ids": ["p1", "p2", "p3"],
            "names": ["S1", "S2", "S3"],
            "artists": ["Feat 1", "Feat 2", "Artist B"],
            "albumArtists": ["Artist A", "Artist A", "Artist B"],
            "albums": ["Album 1", "Album 1", "Album 2"],
            "mediaKinds": ["song", "song", "song"],
        },
    })
    requested_ids = []

    def fake_artwork(_script, ids_path, max_count, output_dir):
        requested_ids.append((Path(ids_path).read_text(encoding="utf-8").splitlines(), max_count))
        (Path(output_dir) / "0.bin").write_bytes(png_bytes)
        (Path(output_dir) / "1.bin").write_bytes(png_bytes)
        return "2"

    with patch.object(apple_music, "_call_javascript", return_value=playlist_payload), \
            patch.object(apple_music, "_call_script", side_effect=fake_artwork) as call:
        collage_bytes = apple_music.get_playlist_artwork("Road Trip")

    assert call.call_count == 1
    # p2 is deduplicated because (Artist A, Album 1) already appeared via p1.
    assert requested_ids == [(["p1", "p3"], "4")]
    with Image.open(io.BytesIO(collage_bytes)) as img:
        assert img.format == "JPEG"
        assert img.size == (300, 300)


def test_osascript_arguments_are_passed_separately_from_script():
    result = CompletedProcess(args=[], returncode=0, stdout="ok\n", stderr="")
    with patch.object(apple_music.subprocess, "run", return_value=result) as run:
        assert apple_music._run_osascript('on run argv\nreturn "ok"\nend run', 'say "hello" — café') == "ok"
    command = run.call_args.args[0]
    assert command[-1] == 'say "hello" — café'
    assert command[command.index("-e") + 1] == 'on run argv\nreturn "ok"\nend run'


def test_player_control_validation_and_state_shape():
    with patch.object(apple_music, "_call_script", return_value="true") as call:
        assert apple_music.set_volume(0) is True
        assert call.call_args.args == (apple_music._as.SET_VOLUME, "0")
    with pytest.raises(ValueError):
        apple_music.set_volume(101)
    with patch.object(apple_music, "_call_javascript", return_value=json.dumps({"player_state": "stopped"})):
        assert apple_music.get_current_state() == {"player_state": "stopped"}

    playing_payload = json.dumps({
        "player_state": "playing",
        "track": {
            "id": "PID1", "name": "Song", "artist": "Artist",
            "album": "Album", "duration": 210.5, "year": 2024,
        },
        "volume": 75, "muted": False, "repeat": "all",
        "shuffle_enabled": True, "shuffle_mode": "songs",
        "player_position": 42.25, "playlist": "",
    })
    with patch.object(apple_music, "_call_javascript", return_value=playing_payload):
        state = apple_music.get_current_state()
    assert state["player_state"] == "playing"
    assert state["album"] == "Album (2024)"
    assert state["shuffle"] == "songs"
    assert state["muted"] is False
    assert state["volume"] == 75
    assert state["player_position"] == 42.25
    assert state["player_duration"] == 210.5
    assert state["playlist"] == ""


def test_setters_and_playback_send_scalar_arguments():
    with patch.object(apple_music, "_call_script", return_value="true") as call:
        assert apple_music.set_muted(True) is True
        assert call.call_args.args == (apple_music._as.SET_MUTED, "true")
        assert apple_music.set_shuffle("albums") is True
        assert call.call_args.args == (apple_music._as.SET_SHUFFLE, "true", "albums")
        assert apple_music.set_shuffle("off") is False
        assert call.call_args.args == (apple_music._as.SET_SHUFFLE, "false", "songs")
        assert apple_music.set_repeat("off") is False
        assert call.call_args.args == (apple_music._as.SET_REPEAT, "off")
        assert apple_music.set_repeat("one") is True
        assert call.call_args.args == (apple_music._as.SET_REPEAT, "one")
        assert apple_music.seek(12.5) is True
        assert call.call_args.args == (apple_music._as.SEEK, "12.5")


def test_large_ordered_track_ids_are_passed_by_temporary_input_file():
    track_ids = [f"track-{index}" for index in range(500)]

    def read_ids(script, playlist_name, input_path):
        assert script == apple_music._as.PLAY_TRACKS
        assert playlist_name == "HA_Play_Test"
        assert Path(input_path).read_text(encoding="utf-8").splitlines() == track_ids
        return str(len(track_ids))

    with patch.object(apple_music, "_call_script", side_effect=read_ids):
        assert apple_music._play_ids("HA_Play_Test", track_ids) == 500


def test_osascript_runner_propagates_timeout_and_stderr():
    timeout = apple_music.subprocess.TimeoutExpired("osascript", 30)
    with patch.object(apple_music.subprocess, "run", side_effect=timeout):
        with pytest.raises(apple_music.MusicError, match="timed out"):
            apple_music._run_osascript('on run argv\nreturn "ok"\nend run')
    failure = CompletedProcess(args=[], returncode=1, stdout="", stderr="Automation denied")
    with patch.object(apple_music.subprocess, "run", return_value=failure):
        with pytest.raises(apple_music.MusicError, match="Automation denied"):
            apple_music._run_osascript('on run argv\nreturn "ok"\nend run')


def test_play_album_and_artist_forward_shuffle_flag(tracks):
    recorded: list[tuple[str, ...]] = []

    def fake_script(*args):
        recorded.append(args)
        return "2"

    with patch.object(apple_music, "_fetch_tracks", return_value=tracks), \
            patch.object(apple_music, "_call_script", side_effect=fake_script):
        assert apple_music.play_album("Various Artists", "Mix", shuffle=True) is True
        assert apple_music.play_artist("Artist A", shuffle=True) is True
        assert apple_music.play_artist("Artist A", shuffle=False) is True

    assert recorded[0][0] == apple_music._as.PLAY_TRACKS
    assert recorded[0][1] == "HA_Play_Album"
    assert recorded[0][3] == "true"
    assert recorded[1][0] == apple_music._as.PLAY_TRACKS
    assert recorded[1][1] == "HA_Play_Artist"
    assert recorded[1][3] == "true"
    assert len(recorded[2]) == 3  # shuffle=False omits 3rd argv element

    with pytest.raises(ValueError, match="shuffle must be a bool"):
        apple_music.play_album("Various Artists", "Mix", shuffle="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="shuffle must be a bool"):
        apple_music.play_artist("Artist A", shuffle=1)  # type: ignore[arg-type]


def test_refresh_library_cache_preserves_existing_snapshot_on_failure():
    with patch.object(
        apple_music, "_call_javascript",
        side_effect=[_library_output("Cached Good"), apple_music.MusicError("Music busy")],
    ):
        assert apple_music.list_tracks()["tracks"][0]["name"] == "Cached Good"
        with pytest.raises(apple_music.MusicError, match="Music busy"):
            apple_music.refresh_library_cache()
        assert apple_music.list_tracks()["tracks"][0]["name"] == "Cached Good"


def test_refresh_playlist_cache_preserves_existing_snapshot_on_failure():
    warm = json.dumps([{"id": "42", "name": "Keep Me", "mediaKinds": ["song"]}])
    with patch.object(
        apple_music, "_call_javascript",
        side_effect=[warm, apple_music.MusicError("Music busy")],
    ):
        assert apple_music.list_playlists()[0]["name"] == "Keep Me"
        with pytest.raises(apple_music.MusicError, match="Music busy"):
            apple_music.refresh_playlist_cache()
        assert apple_music.list_playlists()[0]["name"] == "Keep Me"


def test_music_access_logging_covers_fetches_controls_and_errors(caplog):
    with caplog.at_level("INFO", logger=apple_music.logger.name):
        with patch.object(apple_music, "_call_javascript", return_value=_library_output()):
            apple_music.list_tracks()
            # Second call is a cache hit and should not log another Music.app fetch.
            apple_music.list_tracks()

        with patch.object(apple_music, "_call_script", return_value="true"):
            apple_music.pause()

        updated_airplay = json.dumps({
            "name": "Living Room",
            "kind": "AirPlay",
            "active": True,
            "selected": True,
            "sound_volume": 60,
            "supports_video": False,
            "supports_audio": True,
            "network_address": "AA:BB:CC",
        })
        with patch.object(apple_music, "_call_javascript", return_value=updated_airplay):
            apple_music.set_airplay_device_volume("Living Room", 60)

        failure = CompletedProcess(args=[], returncode=1, stdout="", stderr="Music denied")
        with patch.object(apple_music.subprocess, "run", return_value=failure):
            with pytest.raises(apple_music.MusicError):
                apple_music._run_osascript('return "ok"')

    info_messages = [r.getMessage() for r in caplog.records if r.levelname == "INFO"]
    warn_messages = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert sum("Fetching Apple Music library from Music.app" in m for m in info_messages) == 1
    assert any("Fetched 1 Apple Music tracks from Music.app" in m for m in info_messages)
    assert any("Sending playback control 'pause' to Music.app" in m for m in info_messages)
    assert any("Setting AirPlay device 'Living Room' volume to 60" in m for m in info_messages)
    assert any("Music denied" in m for m in warn_messages)


