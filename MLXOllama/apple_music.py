"""Direct Python access to Apple Music.app on macOS.

This module mirrors the Music controls, library browsing/search, playlist,
artwork, and AirPlay capabilities of the apple-music-custom server without
starting a server or registering tools anywhere. It requires a logged-in macOS
graphical session and permission for the calling process to control Music.app.

Mutating playback functions return ``True`` on success. Queries return the
same dictionaries and field names exposed by the server API. Artwork functions
return the original image as ``bytes``; playlist artwork is a 300px JPEG
collage and therefore uses the project's existing Pillow dependency.

Playing a track, album, artist, genre, or search selection creates/replaces a
Music user playlist named ``HA_Play_*`` so playback follows the requested
order. The temporary playlists are intentionally left in Music, matching the
source server's behavior.

Library browsing, playlists, search, and artwork share lazy one-hour caches
(with bounded LRU/TTL storage for artwork bytes). Call
``refresh_library_cache()`` / ``refresh_playlist_cache()`` to replace a snapshot
immediately, or ``clear_library_cache()`` to invalidate all cached data without
fetching (``clear_playlist_cache()`` and ``clear_artwork_cache()`` invalidate
their respective caches individually).
"""

from __future__ import annotations

import json
import logging
import math
import re
import subprocess
import tempfile
import threading
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from cachetools import TTLCache

if __package__:
    from . import _apple_music_automation as _as
else:
    import _apple_music_automation as _as


class MusicError(RuntimeError):
    """Base error for Apple Music automation failures."""


class MusicNotFoundError(MusicError):
    """Raised when a requested track, playlist, artwork item, or device is absent."""


_APPLESCRIPT_TIMEOUT = 120
_LIBRARY_CACHE_TTL = 60 * 60
_PLAYLIST_CACHE_TTL = 60 * 60
_ARTWORK_CACHE_TTL = 60 * 60
_ARTWORK_CACHE_MAXSIZE = 256
_LIBRARY_CACHE_LOCK = threading.RLock()
_PLAYLIST_CACHE_LOCK = threading.RLock()
_ARTWORK_CACHE_LOCK = threading.RLock()
_VARIOUS_ARTISTS = "Various Artists"
_TEMP_PLAYLIST_PREFIX = "HA_Play_"
_SYSTEM_PLAYLISTS = frozenset({
    "Library", "Music", "Music Videos", "TV & Movies", "Podcasts",
    "Audiobooks", "Voice Memos", "Genius", "iTunes U", "Downloaded Music",
    "Recently Added", "Recently Played", "Top 25 Most Played", "Top Rated",
    "Purchased",
})
_SYSTEM_PLAYLISTS_JSON = json.dumps(sorted(_SYSTEM_PLAYLISTS))

_LIBRARY_ARRAYS = (
    "ids", "names", "artists", "albumArtists", "albums",
    "trackNumbers", "discNumbers", "durations", "mediaKinds", "genres",
    "compilations",
)
_PLAYLIST_TRACK_ARRAYS = (
    "ids", "names", "artists", "albumArtists", "albums", "mediaKinds",
)
_SLUG_RE = re.compile(r"[^a-z0-9]+")
_PERSISTENT_ID_RE = re.compile(r"^[0-9A-Fa-f]{16}$")
logger = logging.getLogger(__name__)


def _run_osascript(script: str, *arguments: str, language: str | None = None) -> str:
    """Run static AppleScript or JXA source, with values passed through ``argv``."""
    command = ["osascript"]
    if language:
        command.extend(["-l", language])
    command.extend(["-e", script, *arguments])
    started = time.monotonic()
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=_APPLESCRIPT_TIMEOUT,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning(
            "Apple Music osascript (%s) failed after %.2fs: %s",
            language or "AppleScript",
            time.monotonic() - started,
            exc,
        )
        raise MusicError(f"Could not run Apple Music automation: {exc}") from exc
    elapsed = time.monotonic() - started
    if completed.returncode:
        detail = (completed.stderr or completed.stdout).strip()
        logger.warning(
            "Apple Music osascript (%s) exited %d after %.2fs: %s",
            language or "AppleScript",
            completed.returncode,
            elapsed,
            detail or "(no output)",
        )
        raise MusicError(detail or f"osascript exited with status {completed.returncode}")
    logger.debug(
        "Apple Music osascript (%s) completed in %.3fs",
        language or "AppleScript",
        elapsed,
    )
    return completed.stdout.strip()


def _call_script(script: str, *arguments: str) -> str:
    return _run_osascript(script, *arguments)


def _call_javascript(script: str, *arguments: str) -> str:
    return _run_osascript(script, *arguments, language="JavaScript")


def _call_json(script: str, *arguments: str, context: str = "data") -> Any:
    output = _call_javascript(script, *arguments)
    try:
        return json.loads(output)
    except (json.JSONDecodeError, TypeError) as exc:
        raise MusicError(f"Music.app returned invalid {context}: {output[:200]!r}") from exc


def _expect_true(output: str) -> bool:
    if output == "true":
        return True
    if output == "false":
        return False
    raise MusicError(f"Music.app returned invalid boolean data: {output!r}")


def _to_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError, OverflowError):
        return default


def _to_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return default
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _to_text(value: Any) -> str:
    return "" if value is None else str(value)


def _library_cache_now() -> float:
    return time.monotonic()


def _extract_column_arrays(
    values: Any,
    keys: tuple[str, ...],
    context: str,
) -> tuple[list[Any], ...]:
    if not isinstance(values, dict):
        raise MusicError(f"Music.app returned invalid {context}: expected an object of arrays")
    arrays = tuple(values.get(key) for key in keys)
    if any(not isinstance(array, list) for array in arrays):
        raise MusicError(f"Music.app returned invalid {context}: expected property arrays")
    lengths = {len(array) for array in arrays}
    if len(lengths) != 1:
        raise MusicError(f"Music.app returned invalid {context}: property arrays have different lengths")
    return arrays


def _decode_library_tracks(output: str) -> list[dict[str, Any]]:
    try:
        values = json.loads(output)
    except (json.JSONDecodeError, TypeError) as exc:
        raise MusicError(f"Music.app returned invalid library data: {output[:200]!r}") from exc

    (
        ids, names, artists, album_artists, albums,
        track_numbers, disc_numbers, durations, media_kinds, genres,
        compilations,
    ) = _extract_column_arrays(values, _LIBRARY_ARRAYS, "library data")

    tracks: list[dict[str, Any]] = []
    for (
        raw_id, name, artist, album_artist, album,
        track_num, disc_num, duration, raw_kind, genre, compilation,
    ) in zip(
        ids, names, artists, album_artists, albums,
        track_numbers, disc_numbers, durations, media_kinds, genres,
        compilations,
    ):
        track_id = _to_text(raw_id)
        if not track_id:
            continue
        kind = _to_text(raw_kind)
        if kind not in {"song", "music video", ""}:
            continue
        tracks.append({
            "id": track_id,
            "name": _to_text(name),
            "artist": _to_text(artist),
            "albumArtist": _to_text(album_artist),
            "album": _to_text(album),
            "track_number": _to_int(track_num),
            "disc_number": _to_int(disc_num, 1) or 1,
            "duration": _to_float(duration),
            "compilation": compilation is True,
            "mediaKind": kind or "song",
            "genre": _to_text(genre),
        })
    return tracks


_LIBRARY_CACHE: TTLCache[str, tuple[dict[str, Any], ...]] = TTLCache(
    maxsize=1,
    ttl=_LIBRARY_CACHE_TTL,
    timer=lambda: _library_cache_now(),
)


def _copy_tracks(tracks: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [dict(track) for track in tracks]


def _fetch_tracks() -> Sequence[Mapping[str, Any]]:
    """Return the cached read-only library tracks without defensive copying.

    Callers that return full track records directly to user code must copy the
    returned slice via ``_copy_tracks``.
    """
    with _LIBRARY_CACHE_LOCK:
        cached = _LIBRARY_CACHE.get("tracks")
        if cached is not None:
            return cached
        logger.info("Fetching Apple Music library from Music.app (cache miss)")
        started = time.monotonic()
        tracks = tuple(_decode_library_tracks(_call_javascript(_as.FETCH_LIBRARY)))
        _LIBRARY_CACHE["tracks"] = tracks
        logger.info(
            "Fetched %d Apple Music tracks from Music.app in %.2fs",
            len(tracks),
            time.monotonic() - started,
        )
        return tracks


def clear_playlist_cache() -> None:
    """Invalidate cached playlist lists without fetching Music.app data."""
    with _PLAYLIST_CACHE_LOCK:
        _PLAYLIST_CACHE.clear()
        _PLAYLIST_NAMES_CACHE.clear()
    logger.debug("Cleared Apple Music playlist cache")


def clear_artwork_cache() -> None:
    """Invalidate cached album, artist, and playlist artwork bytes."""
    with _ARTWORK_CACHE_LOCK:
        _ARTWORK_CACHE.clear()
    logger.debug("Cleared Apple Music artwork cache")


def clear_library_cache() -> None:
    """Invalidate library, playlist, and artwork caches without fetching Music.app data."""
    with _LIBRARY_CACHE_LOCK:
        _LIBRARY_CACHE.clear()
    clear_playlist_cache()
    clear_artwork_cache()
    logger.debug("Cleared Apple Music library cache")


def refresh_library_cache() -> list[dict[str, Any]]:
    """Fetch and cache a fresh library snapshot, preserving cached data on failure."""
    logger.info("Refreshing Apple Music library cache from Music.app")
    started = time.monotonic()
    with _LIBRARY_CACHE_LOCK:
        fresh = tuple(_decode_library_tracks(_call_javascript(_as.FETCH_LIBRARY)))
        _LIBRARY_CACHE["tracks"] = fresh
    clear_artwork_cache()
    logger.info(
        "Refreshed Apple Music library cache (%d tracks in %.2fs)",
        len(fresh),
        time.monotonic() - started,
    )
    return _copy_tracks(fresh)


def refresh_playlist_cache() -> list[dict[str, Any]]:
    """Fetch and cache a fresh user playlist list, preserving cached data on failure."""
    logger.info("Refreshing Apple Music playlist cache from Music.app")
    started = time.monotonic()
    with _PLAYLIST_CACHE_LOCK:
        fresh = _filter_user_playlists(
            _fetch_playlists(include_kinds=True, filter_system=True)
        )
        _PLAYLIST_CACHE["playlists"] = fresh
        _PLAYLIST_NAMES_CACHE.clear()
        logger.info(
            "Refreshed Apple Music playlist cache (%d playlists in %.2fs)",
            len(fresh),
            time.monotonic() - started,
        )
        return _copy_tracks(fresh)


def _slugify(value: str) -> str:
    return _SLUG_RE.sub("-", str(value).lower()).strip("-")


def _name_sort(value: Any) -> str:
    return str(value or "").casefold()


def _page_args(offset: int, limit: int) -> tuple[int, int]:
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError("offset must be a non-negative integer")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("limit must be a non-negative integer")
    return offset, limit


def _track_artist(track: Mapping[str, Any]) -> str:
    return str(track.get("albumArtist") or track.get("artist") or "")


def _album_grouping_artist(track: Mapping[str, Any]) -> str:
    return _VARIOUS_ARTISTS if track.get("compilation") is True else _track_artist(track)


def _matches_album_artist(track: Mapping[str, Any], artist: str) -> bool:
    if artist == _VARIOUS_ARTISTS and track.get("compilation") is True:
        return True
    return artist in (track.get("albumArtist") or track.get("artist") or "", track.get("artist") or "")


def _track_order(track: Mapping[str, Any]) -> tuple[str, int, int]:
    return (
        str(track.get("album") or "").casefold(),
        int(track.get("disc_number") or 1),
        int(track.get("track_number") or 0),
    )


def _album_artist_order(track: Mapping[str, Any]) -> tuple[int, int]:
    return int(track.get("disc_number") or 1), int(track.get("track_number") or 0)


def _kind_for_media_kinds(kinds: Iterable[Any]) -> str:
    has_any = False
    for kind in kinds:
        has_any = True
        if str(kind or "song") != "music video":
            return "song"
    return "music video" if has_any else "song"


def _kind_for_tracks(tracks: Iterable[Mapping[str, Any]]) -> str:
    return _kind_for_media_kinds(track.get("mediaKind") or "song" for track in tracks)


def _build_artists(
    tracks: Iterable[Mapping[str, Any]],
    *,
    include_kind: bool = False,
) -> list[dict[str, str]]:
    all_videos: dict[str, bool] = {}
    for track in tracks:
        name = _track_artist(track)
        if not name:
            continue
        is_video = str(track.get("mediaKind") or "song") == "music video"
        if name not in all_videos:
            all_videos[name] = is_video
        elif not is_video:
            all_videos[name] = False
    result = []
    for name in sorted(all_videos, key=_name_sort):
        record: dict[str, str] = {"id": _slugify(name), "name": name}
        if include_kind:
            record["mediaKind"] = "music video" if all_videos[name] else "song"
        result.append(record)
    return result


def _build_albums(
    tracks: Iterable[Mapping[str, Any]],
    *,
    include_kind: bool = False,
) -> list[dict[str, str]]:
    all_videos: dict[tuple[str, str], bool] = {}
    for track in tracks:
        name = str(track.get("album") or "")
        if not name:
            continue
        key = (_album_grouping_artist(track), name)
        is_video = str(track.get("mediaKind") or "song") == "music video"
        if key not in all_videos:
            all_videos[key] = is_video
        elif not is_video:
            all_videos[key] = False
    result = []
    for artist, name in sorted(all_videos, key=lambda pair: _name_sort(pair[1])):
        record: dict[str, str] = {
            "id": _slugify(artist + "||" + name),
            "name": name,
            "artist": artist,
        }
        if include_kind:
            record["mediaKind"] = "music video" if all_videos[(artist, name)] else "song"
        result.append(record)
    return result


def _build_genres(tracks: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    all_videos: dict[str, bool] = {}
    for track in tracks:
        genre = str(track.get("genre") or "").strip()
        if not genre:
            continue
        counts[genre] = counts.get(genre, 0) + 1
        is_video = str(track.get("mediaKind") or "song") == "music video"
        if genre not in all_videos:
            all_videos[genre] = is_video
        elif not is_video:
            all_videos[genre] = False
    result = [
        {
            "id": _slugify(name),
            "name": name,
            "count": counts[name],
            "mediaKind": "music video" if all_videos[name] else "song",
        }
        for name in sorted(counts, key=_name_sort)
    ]
    return result


def _play_ids(playlist_name: str, ids: Sequence[str], *, shuffle: bool = False) -> int:
    if not isinstance(shuffle, bool):
        raise ValueError("shuffle must be a bool")
    if not ids:
        raise MusicNotFoundError("No matching tracks were found")
    with tempfile.TemporaryDirectory(prefix="mlx-apple-music-") as temp_dir:
        input_path = Path(temp_dir) / "track-ids.txt"
        input_path.write_text("\n".join(str(track_id) for track_id in ids), encoding="utf-8")
        if shuffle:
            result = _call_script(_as.PLAY_TRACKS, playlist_name, str(input_path), "true")
        else:
            result = _call_script(_as.PLAY_TRACKS, playlist_name, str(input_path))
    added = _to_int(result, -1)
    if added <= 0:
        raise MusicNotFoundError("None of the requested tracks could be played")
    return added


def _fetch_artwork_by_track_ids(track_ids: Sequence[str], max_count: int = 1) -> list[bytes]:
    if not track_ids or max_count <= 0:
        return []
    with tempfile.TemporaryDirectory(prefix="mlx-apple-music-") as temp_dir:
        temp_path = Path(temp_dir)
        ids_path = temp_path / "artwork-ids.txt"
        ids_path.write_text("\n".join(str(track_id) for track_id in track_ids), encoding="utf-8")
        result = _call_script(_as.ARTWORK_BY_TRACK_IDS, str(ids_path), str(max_count), temp_dir)
        found = _to_int(result, -1)
        if found < 0:
            raise MusicError(f"Music.app returned invalid artwork count: {result!r}")
        images: list[bytes] = []
        for index in range(min(found, max_count)):
            try:
                images.append((temp_path / f"{index}.bin").read_bytes())
            except OSError as exc:
                raise MusicError(f"Music.app did not write the artwork data: {exc}") from exc
        return images


# Playback controls and player state.
def _control(operation: str) -> bool:
    logger.info("Sending playback control %r to Music.app", operation)
    return _expect_true(_call_script(_as.PLAYER_CONTROL, operation))


def play() -> bool:
    """Start/resume playback in Music.app."""
    return _control("play")


def pause() -> bool:
    """Pause playback."""
    return _control("pause")


def play_pause() -> bool:
    """Toggle playback between playing and paused."""
    return _control("play_pause")


def stop() -> bool:
    """Stop playback."""
    return _control("stop")


def previous_track() -> bool:
    """Skip to the previous track."""
    return _control("previous_track")


def next_track() -> bool:
    """Skip to the next track."""
    return _control("next_track")


def set_volume(level: int) -> bool:
    """Set Music.app's output volume (0–100)."""
    if isinstance(level, bool) or not isinstance(level, int) or not 0 <= level <= 100:
        raise ValueError("level must be an integer from 0 to 100")
    logger.info("Setting Music.app volume to %d", level)
    return _expect_true(_call_script(_as.SET_VOLUME, str(level)))


def set_muted(muted: bool) -> bool:
    """Mute or unmute Music.app."""
    if not isinstance(muted, bool):
        raise ValueError("muted must be a bool")
    logger.info("Setting Music.app mute to %s", muted)
    return _expect_true(_call_script(_as.SET_MUTED, str(muted).lower()))


def set_shuffle(mode: str | bool | None = "songs") -> bool:
    """Set shuffle to ``songs``, ``albums``, ``groupings``, or off; return enabled state."""
    if mode is False or (isinstance(mode, str) and mode.lower() in {"off", "false"}):
        enabled, selected_mode = False, "songs"
    else:
        selected_mode = "songs" if mode is None or mode is True else str(mode).lower()
        if selected_mode not in {"songs", "albums", "groupings"}:
            raise ValueError("mode must be songs, albums, groupings, or off")
        enabled = True
    logger.info("Setting Music.app shuffle (enabled=%s, mode=%s)", enabled, selected_mode)
    _expect_true(_call_script(_as.SET_SHUFFLE, str(enabled).lower(), selected_mode))
    return enabled


def set_repeat(mode: str | bool | None = "all") -> bool:
    """Set repeat to ``all``, ``one``, or off; return whether repeat is enabled."""
    if mode is False or (isinstance(mode, str) and mode.lower() in {"off", "false"}):
        repeat: str | bool = False
    else:
        repeat = "all" if mode is None or mode is True else str(mode).lower()
        if repeat not in {"all", "one"}:
            raise ValueError("mode must be all, one, or off")
    repeat_value = "off" if repeat is False else str(repeat)
    logger.info("Setting Music.app repeat to %s", repeat_value)
    _expect_true(_call_script(_as.SET_REPEAT, repeat_value))
    return repeat_value != "off"


def seek(position: float) -> bool:
    """Seek to a position in seconds."""
    if (isinstance(position, bool) or not isinstance(position, (int, float))
            or (isinstance(position, float) and not math.isfinite(position)) or position < 0):
        raise ValueError("position must be a non-negative number of seconds")
    logger.info("Seeking Music.app playback to %.1fs", position)
    return _expect_true(_call_script(_as.SEEK, str(position)))


def get_current_state() -> dict[str, Any]:
    """Return the server-compatible now-playing/player state dictionary."""
    logger.info("Querying current playback state from Music.app")
    data = _call_json(_as.CURRENT_STATE, context="player state")
    if not isinstance(data, dict) or not isinstance(data.get("player_state"), str):
        raise MusicError("Music.app returned invalid player state")
    player_state = data["player_state"]
    state: dict[str, Any] = {"player_state": player_state}
    if player_state == "stopped":
        logger.debug("Music.app playback state: stopped")
        return state
    track = data.get("track") if isinstance(data.get("track"), dict) else {}
    album = _to_text(track.get("album"))
    year = _to_int(track.get("year"))
    if year:
        album += f" ({year})"
    shuffle_enabled = bool(data.get("shuffle_enabled"))
    state.update({
        "id": _to_text(track.get("id")),
        "name": _to_text(track.get("name")),
        "artist": _to_text(track.get("artist")),
        "album": album,
        "volume": _to_int(data.get("volume")),
        "muted": bool(data.get("muted")),
        "repeat": _to_text(data.get("repeat")),
        "shuffle": _to_text(data.get("shuffle_mode")) if shuffle_enabled else False,
        "player_position": _to_float(data.get("player_position")),
        "player_duration": _to_float(track.get("duration")),
        "position_timestamp": int(time.time() * 1000),
        "playlist": _to_text(data.get("playlist")),
    })
    logger.debug(
        "Music.app playback state: %s (%r by %r)",
        player_state,
        state["name"],
        state["artist"],
    )
    return state


def get_current_artwork() -> bytes:
    """Return the current track's embedded artwork bytes."""
    logger.info("Fetching current track artwork from Music.app")
    with tempfile.TemporaryDirectory(prefix="mlx-apple-music-") as temp_dir:
        output_path = Path(temp_dir) / "artwork.bin"
        result = _call_script(_as.ARTWORK_CURRENT, str(output_path))
        if result != "ok":
            raise MusicNotFoundError("Artwork is not available for the requested item")
        try:
            return output_path.read_bytes()
        except OSError as exc:
            raise MusicError(f"Music.app did not write the artwork data: {exc}") from exc


# Library browsing and search.
def list_tracks(offset: int = 0, limit: int = 100, letter: str | None = None) -> dict[str, Any]:
    """Browse tracks sorted by name, optionally filtered by initial letter or ``#``."""
    offset, limit = _page_args(offset, limit)
    selected_letter = (letter or "").upper()
    tracks = _fetch_tracks()
    if selected_letter:
        filtered: list[Mapping[str, Any]] = []
        for track in tracks:
            name = str(track.get("name") or "").strip()
            if not name:
                if selected_letter == "#":
                    filtered.append(track)
                continue
            first = name[0].upper()
            if (selected_letter == "#" and not ("A" <= first <= "Z")) or first == selected_letter:
                filtered.append(track)
        ordered = sorted(filtered, key=lambda track: _name_sort(track.get("name")))
    else:
        ordered = sorted(tracks, key=lambda track: _name_sort(track.get("name")))
    return {
        "total": len(ordered),
        "offset": offset,
        "limit": limit,
        "letter": selected_letter or None,
        "tracks": _copy_tracks(ordered[offset:offset + limit]),
    }


def list_artists(offset: int = 0, limit: int = 100) -> dict[str, Any]:
    """List unique library artists, sorted by name and paginated."""
    offset, limit = _page_args(offset, limit)
    artists = _build_artists(_fetch_tracks())
    return {
        "total": len(artists),
        "offset": offset,
        "limit": limit,
        "artists": artists[offset:offset + limit],
    }


def list_albums(offset: int = 0, limit: int = 50) -> dict[str, Any]:
    """List unique albums, grouping compilation tracks under ``Various Artists``."""
    offset, limit = _page_args(offset, limit)
    albums = _build_albums(_fetch_tracks())
    return {
        "total": len(albums),
        "offset": offset,
        "limit": limit,
        "albums": albums[offset:offset + limit],
    }


def list_genres() -> dict[str, Any]:
    """List unique genres with track counts and media-kind information."""
    genres = _build_genres(_fetch_tracks())
    return {"total": len(genres), "genres": genres}


def get_artist_albums(artist: str) -> dict[str, Any]:
    """List albums belonging to an artist, including each album's media kind."""
    tracks = _fetch_tracks()
    by_album: dict[str, list[Mapping[str, Any]]] = {}
    for track in tracks:
        if _track_artist(track) == artist or track.get("artist") == artist:
            name = str(track.get("album") or "")
            if name:
                by_album.setdefault(name, []).append(track)
    albums = [
        {"id": _slugify(artist + "||" + name), "name": name, "mediaKind": _kind_for_tracks(album_tracks)}
        for name, album_tracks in by_album.items()
    ]
    albums.sort(key=lambda album: _name_sort(album["name"]))
    return {"artist": artist, "albums": albums}


def get_artist_tracks(artist: str) -> dict[str, Any]:
    """List an artist's tracks ordered by album, disc, and track number."""
    tracks = [
        track for track in _fetch_tracks()
        if _track_artist(track) == artist or track.get("artist") == artist
    ]
    tracks.sort(key=_track_order)
    fields = ("id", "name", "artist", "album", "track_number", "disc_number", "duration")
    result = [{field: track.get(field) for field in fields} for track in tracks]
    return {"artist": artist, "tracks": result}


def get_album_tracks(artist: str, album: str) -> dict[str, Any]:
    """List album tracks by disc and track number; supports compilation grouping."""
    tracks = [
        track for track in _fetch_tracks()
        if str(track.get("album") or "") == album and _matches_album_artist(track, artist)
    ]
    tracks.sort(key=_album_artist_order)
    fields = ("id", "name", "artist", "album", "track_number", "duration", "disc_number")
    return {
        "artist": artist,
        "album": album,
        "tracks": [{field: track.get(field) for field in fields} for track in tracks],
    }


def get_genre_tracks(genre: str) -> dict[str, Any]:
    """List all tracks in a genre, ordered by album, disc, and track number."""
    target = genre.lower()
    tracks = [
        track for track in _fetch_tracks()
        if str(track.get("genre") or "").lower() == target
    ]
    tracks.sort(key=_track_order)
    return {"genre": genre, "tracks": _copy_tracks(tracks)}


def search_library(query: str, media_type: str = "all", limit: int = 100) -> dict[str, Any]:
    """Search tracks, artists, albums, playlists, and/or genres by case-insensitive name."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must not be empty")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("limit must be a non-negative integer")
    media_type = media_type.lower()
    valid_types = {"all", "track", "artist", "album", "playlist", "genre"}
    if media_type not in valid_types:
        raise ValueError(f"media_type must be one of {', '.join(sorted(valid_types))}")

    needle = query.lower()
    results: dict[str, Any] = {
        "query": needle, "tracks": [], "artists": [], "albums": [], "playlists": [], "genres": [],
    }
    want = lambda category: media_type == "all" or media_type == category

    if media_type != "playlist":
        tracks = _fetch_tracks()

        if want("track"):
            fields = ("id", "name", "artist", "album", "albumArtist", "mediaKind")
            matched = [track for track in tracks if needle in str(track.get("name") or "").lower()]
            matched.sort(key=_track_order)
            results["tracks"] = [
                {field: track.get(field) for field in fields}
                for track in matched[:limit]
            ]

        if want("artist"):
            results["artists"] = [
                artist for artist in _build_artists(tracks, include_kind=True)
                if needle in artist["name"].lower()
            ][:limit]

        if want("album"):
            results["albums"] = [
                album for album in _build_albums(tracks, include_kind=True)
                if needle in album["name"].lower()
            ][:limit]

        if want("genre"):
            results["genres"] = [
                genre for genre in _build_genres(tracks)
                if needle in genre["name"].lower()
            ][:limit]

    if want("playlist"):
        playlists = list_playlists()
        results["playlists"] = [
            playlist for playlist in playlists if needle in playlist["name"].lower()
        ][:limit]
    return results


# Playlist helpers and playback.
def _fetch_playlists(*, include_kinds: bool = True, filter_system: bool = False) -> list[dict[str, Any]]:
    logger.info(
        "Fetching playlists from Music.app (include_kinds=%s, filter_system=%s)",
        include_kinds,
        filter_system,
    )
    started = time.monotonic()
    excluded_json = _SYSTEM_PLAYLISTS_JSON if filter_system else ""
    prefix = _TEMP_PLAYLIST_PREFIX if filter_system else ""
    raw = _call_json(
        _as.PLAYLISTS,
        "true" if include_kinds else "false",
        excluded_json,
        prefix,
        context="playlist list",
    )
    if not isinstance(raw, list):
        raise MusicError("Music.app returned invalid playlist list")
    playlists: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            raise MusicError("Music.app returned invalid playlist entry")
        record: dict[str, Any] = {
            "id": _to_text(item.get("id")),
            "name": _to_text(item.get("name")),
        }
        if include_kinds:
            kinds = item.get("mediaKinds")
            if isinstance(kinds, list):
                record["mediaKind"] = _kind_for_media_kinds(kinds)
            else:
                record["mediaKind"] = _to_text(item.get("mediaKind")) or "song"
        playlists.append(record)
    logger.info(
        "Fetched %d playlists from Music.app in %.2fs",
        len(playlists),
        time.monotonic() - started,
    )
    return playlists


_PLAYLIST_CACHE: TTLCache[str, tuple[dict[str, Any], ...]] = TTLCache(
    maxsize=1,
    ttl=_PLAYLIST_CACHE_TTL,
    timer=lambda: _library_cache_now(),
)
_PLAYLIST_NAMES_CACHE: TTLCache[str, tuple[dict[str, Any], ...]] = TTLCache(
    maxsize=1,
    ttl=_PLAYLIST_CACHE_TTL,
    timer=lambda: _library_cache_now(),
)


def _filter_user_playlists(playlists: Iterable[dict[str, Any]]) -> tuple[dict[str, Any], ...]:
    return tuple(
        playlist for playlist in playlists
        if playlist.get("name") not in _SYSTEM_PLAYLISTS
        and not str(playlist.get("name", "")).startswith(_TEMP_PLAYLIST_PREFIX)
    )


def _get_cached_playlists() -> tuple[dict[str, Any], ...]:
    with _PLAYLIST_CACHE_LOCK:
        cached = _PLAYLIST_CACHE.get("playlists")
        if cached is not None:
            return cached
        filtered = _filter_user_playlists(
            _fetch_playlists(include_kinds=True, filter_system=True)
        )
        _PLAYLIST_CACHE["playlists"] = filtered
        return filtered


def list_playlists() -> list[dict[str, Any]]:
    """List non-system, non-temporary user playlists with media-kind metadata."""
    return _copy_tracks(_get_cached_playlists())


def _decode_playlist_tracks(track_data: Any) -> list[dict[str, Any]]:
    ids, names, artists, album_artists, albums, media_kinds = _extract_column_arrays(
        track_data, _PLAYLIST_TRACK_ARRAYS, "playlist track data",
    )
    tracks: list[dict[str, Any]] = []
    for raw_id, name, artist, album_artist, album, raw_kind in zip(
        ids, names, artists, album_artists, albums, media_kinds,
    ):
        track_id = _to_text(raw_id)
        if not track_id:
            continue
        tracks.append({
            "id": track_id,
            "name": _to_text(name),
            "artist": _to_text(artist),
            "albumArtist": _to_text(album_artist),
            "album": _to_text(album),
            "mediaKind": _to_text(raw_kind) or "song",
        })
    return tracks


def get_playlist_tracks(playlist_id: str) -> dict[str, Any]:
    """Return one playlist's track metadata by persistent ID."""
    value = str(playlist_id).strip().upper()
    if not _PERSISTENT_ID_RE.fullmatch(value):
        raise ValueError("playlist_id must be a 16-character hexadecimal persistent ID")
    logger.info("Fetching tracks for playlist %s from Music.app", value)
    data = _call_json(_as.PLAYLIST_TRACKS, "id", value, context="playlist track data")
    if data is None:
        raise MusicNotFoundError(f"Playlist {value!r} was not found")
    if not isinstance(data, dict) or _to_text(data.get("id")).upper() != value:
        raise MusicError("Music.app returned invalid playlist track data")
    return {
        "id": value,
        "playlist": _to_text(data.get("playlist")),
        "tracks": _decode_playlist_tracks(data.get("tracks")),
    }


def get_current_playlist_tracks() -> dict[str, Any]:
    """Return the current queue's playlist name and tracks, or an empty result."""
    logger.info("Fetching current playlist tracks from Music.app")
    data = _call_json(_as.PLAYLIST_TRACKS, "current", "", context="current-playlist data")
    if not isinstance(data, dict):
        raise MusicError("Music.app returned invalid current-playlist data")
    return {
        "playlist": _to_text(data.get("playlist")),
        "tracks": _decode_playlist_tracks(data.get("tracks")),
    }


def _match_playlist_id(playlists: Iterable[Mapping[str, Any]], value: str) -> str | None:
    for playlist in playlists:
        name = str(playlist.get("name") or "")
        if name == value or _slugify(name) == value:
            return str(playlist["id"])
    return None


def _resolve_playlist_id(value: str) -> tuple[str | None, bool]:
    """Resolve a playlist name/slug using cached metadata; return ``(id, from_cache)``."""
    with _PLAYLIST_CACHE_LOCK:
        cached_full = _PLAYLIST_CACHE.get("playlists")
        if cached_full is not None:
            matched = _match_playlist_id(cached_full, value)
            if matched is not None:
                return matched, True
        cached_names = _PLAYLIST_NAMES_CACHE.get("names")
        if cached_names is not None:
            return _match_playlist_id(cached_names, value), True
        fresh_names = tuple(_fetch_playlists(include_kinds=False, filter_system=False))
        _PLAYLIST_NAMES_CACHE["names"] = fresh_names
        return _match_playlist_id(fresh_names, value), False


def play_playlist(identifier: str) -> bool:
    """Play a playlist by persistent ID, exact name, or server-compatible slug."""
    value = str(identifier).strip()
    logger.info("Playing playlist %r in Music.app", value)
    if _PERSISTENT_ID_RE.fullmatch(value):
        result = _call_script(_as.PLAY_PLAYLIST, value.upper())
        if result != "true":
            raise MusicNotFoundError(f"Playlist {value!r} was not found")
        return True

    target_id, from_cache = _resolve_playlist_id(value)
    if target_id is not None:
        if _call_script(_as.PLAY_PLAYLIST, target_id) == "true":
            return True
        if not from_cache:
            raise MusicNotFoundError(f"Playlist {value!r} was not found")
    elif not from_cache:
        raise MusicNotFoundError(f"Playlist {value!r} was not found")

    # Retry once with a fresh playlist list in case a playlist was added or recreated.
    logger.info("Retrying playlist %r after refreshing playlist names from Music.app", value)
    with _PLAYLIST_CACHE_LOCK:
        _PLAYLIST_CACHE.clear()
        _PLAYLIST_NAMES_CACHE.clear()
        fresh_names = tuple(_fetch_playlists(include_kinds=False, filter_system=False))
        _PLAYLIST_NAMES_CACHE["names"] = fresh_names
    retry_id = _match_playlist_id(fresh_names, value)
    if retry_id is None or _call_script(_as.PLAY_PLAYLIST, retry_id) != "true":
        raise MusicNotFoundError(f"Playlist {value!r} was not found")
    return True


def play_track(track_id: str) -> bool:
    """Play a track by persistent ID in a dedicated one-track playlist."""
    logger.info("Playing track %r in Music.app", track_id)
    try:
        _play_ids("HA_Play_Track", [str(track_id)])
        return True
    except MusicError:
        logger.warning(
            "Playlist playback failed for track %r; falling back to direct Music.app playback",
            track_id,
        )
        direct = _call_script(_as.PLAY_TRACK_DIRECT, str(track_id))
        if direct == "true":
            return True
        raise MusicNotFoundError(f"Track {track_id!r} was not found")


def play_album(artist: str, album: str, shuffle: bool = False) -> bool:
    """Play an album in disc/track order, including compilation albums."""
    if not isinstance(shuffle, bool):
        raise ValueError("shuffle must be a bool")
    tracks = [
        track for track in _fetch_tracks()
        if track.get("album") == album and _matches_album_artist(track, artist)
    ]
    tracks.sort(key=_album_artist_order)
    if not tracks:
        raise MusicNotFoundError(f"Album {album!r} by {artist!r} was not found")
    logger.info(
        "Playing album %r by %r in Music.app (%d tracks, shuffle=%s)",
        album,
        artist,
        len(tracks),
        shuffle,
    )
    _play_ids("HA_Play_Album", [str(track["id"]) for track in tracks], shuffle=shuffle)
    return True


def play_artist(artist: str, shuffle: bool = False) -> bool:
    """Play all of an artist's tracks ordered by album, disc, and track."""
    if not isinstance(shuffle, bool):
        raise ValueError("shuffle must be a bool")
    tracks = [track for track in _fetch_tracks() if _track_artist(track) == artist]
    tracks.sort(key=_track_order)
    if not tracks:
        raise MusicNotFoundError(f"Artist {artist!r} has no library tracks")
    logger.info(
        "Playing artist %r in Music.app (%d tracks, shuffle=%s)",
        artist,
        len(tracks),
        shuffle,
    )
    _play_ids("HA_Play_Artist", [str(track["id"]) for track in tracks], shuffle=shuffle)
    return True


def play_genre(genre: str) -> bool:
    """Play every track in a genre ordered by album, disc, and track."""
    target = genre.lower()
    tracks = [
        track for track in _fetch_tracks()
        if str(track.get("genre") or "").lower() == target
    ]
    tracks.sort(key=_track_order)
    if not tracks:
        raise MusicNotFoundError(f"Genre {genre!r} has no library tracks")
    logger.info("Playing genre %r in Music.app (%d tracks)", genre, len(tracks))
    _play_ids("HA_Play_Genre", [str(track["id"]) for track in tracks])
    return True


def play_search(track_ids: Sequence[str]) -> bool:
    """Play selected persistent IDs sorted by album, disc, and track number."""
    if isinstance(track_ids, (str, bytes)) or not track_ids:
        raise ValueError("track_ids must be a non-empty sequence of IDs")
    ids = {str(track_id) for track_id in track_ids}
    tracks = [track for track in _fetch_tracks() if str(track.get("id")) in ids]
    tracks.sort(key=lambda track: (
        str(track.get("album") or ""),
        int(track.get("disc_number") or 0),
        int(track.get("track_number") or 0),
    ))
    if not tracks:
        raise MusicNotFoundError("No requested track IDs were found")
    logger.info("Playing %d search tracks in Music.app", len(tracks))
    _play_ids("HA_Play_Search_" + str(int(time.time() * 1000)), [str(track["id"]) for track in tracks])
    return True


def play_search_expand(items: Sequence[str | Sequence[str]]) -> bool:
    """Expand ``artist||name`` and ``album||artist||name`` items, then play them."""
    if isinstance(items, (str, bytes)) or not items:
        raise ValueError("items must be a non-empty sequence")
    tracks = _fetch_tracks()
    expanded: list[Mapping[str, Any]] = []
    seen: set[str] = set()
    for item in items:
        if isinstance(item, str):
            parts = item.split("||", 2)
        else:
            parts = [str(part) for part in item]
        if len(parts) == 2 and parts[0] == "artist" and parts[1]:
            matches = [track for track in tracks if _track_artist(track) == parts[1]]
        elif len(parts) == 3 and parts[0] == "album" and parts[1] and parts[2]:
            matches = [
                track for track in tracks
                if track.get("album") == parts[2] and _matches_album_artist(track, parts[1])
            ]
        else:
            continue
        for track in matches:
            track_id = str(track.get("id") or "")
            if track_id and track_id not in seen:
                seen.add(track_id)
                expanded.append(track)
    if not expanded:
        raise MusicNotFoundError("No tracks matched the requested search items")
    logger.info("Playing %d expanded search tracks in Music.app", len(expanded))
    _play_ids("HA_Play_Search", [str(track["id"]) for track in expanded])
    return True


# AirPlay devices.
def _airplay_record(raw: Any, include_index: bool = True) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise MusicError("Music.app returned invalid AirPlay device data")
    try:
        name = _to_text(raw.get("name"))
        network_address = _to_text(raw.get("network_address"))
        device_id = network_address.replace(":", "-") if network_address else name
        record: dict[str, Any] = {
            "id": device_id,
            "name": name,
            "kind": _to_text(raw.get("kind")),
            "active": bool(raw.get("active")),
            "selected": bool(raw.get("selected")),
            "sound_volume": _to_int(raw.get("sound_volume")),
            "supports_video": bool(raw.get("supports_video")),
            "supports_audio": bool(raw.get("supports_audio")),
            "network_address": network_address,
        }
        if include_index:
            index_val = raw.get("index")
            if isinstance(index_val, bool) or not isinstance(index_val, int):
                raise ValueError("invalid index")
            record["index"] = index_val
        return record
    except (ValueError, TypeError) as exc:
        raise MusicError("Music.app returned invalid AirPlay device data") from exc


def list_airplay_devices() -> list[dict[str, Any]]:
    """List AirPlay outputs and their current selection/volume state."""
    logger.info("Listing AirPlay devices from Music.app")
    raw = _call_json(_as.AIRPLAY_LIST, context="AirPlay device data")
    if not isinstance(raw, list):
        raise MusicError("Music.app returned invalid AirPlay device data")
    return [_airplay_record(device) for device in raw]


def get_airplay_device(identifier: str) -> dict[str, Any]:
    """Get one AirPlay device by its ID, network address, or exact name."""
    for device in list_airplay_devices():
        if identifier in (device.get("id"), device.get("name"), device.get("network_address")):
            return device
    raise MusicNotFoundError(f"AirPlay device {identifier!r} was not found")


def set_airplay_device_selected(identifier: str, selected: bool) -> dict[str, Any]:
    """Select or deselect an AirPlay output and return its updated metadata."""
    if not isinstance(selected, bool):
        raise ValueError("selected must be a bool")
    logger.info("Setting AirPlay device %r selected=%s in Music.app", identifier, selected)
    return _update_airplay(identifier, "select", "true" if selected else "false")


def _update_airplay(identifier: str, action: str, value: str) -> dict[str, Any]:
    raw = _call_json(_as.AIRPLAY_UPDATE, identifier, action, value, context="updated AirPlay data")
    if raw is None:
        raise MusicNotFoundError(f"AirPlay device {identifier!r} was not found")
    return _airplay_record(raw, include_index=False)


def set_airplay_device_volume(identifier: str, level: int) -> dict[str, Any]:
    """Set an AirPlay output's volume (0–100) and return its updated metadata."""
    if isinstance(level, bool) or not isinstance(level, int) or not 0 <= level <= 100:
        raise ValueError("level must be an integer from 0 to 100")
    logger.info("Setting AirPlay device %r volume to %d in Music.app", identifier, level)
    return _update_airplay(identifier, "volume", str(level))


# Artwork retrieval.
_ARTWORK_CACHE: TTLCache[tuple[str, ...], bytes] = TTLCache(
    maxsize=_ARTWORK_CACHE_MAXSIZE,
    ttl=_ARTWORK_CACHE_TTL,
    timer=lambda: _library_cache_now(),
)


def _cached_artwork(key: tuple[str, ...], loader: Any) -> bytes:
    with _ARTWORK_CACHE_LOCK:
        cached = _ARTWORK_CACHE.get(key)
        if cached is not None:
            return cached
        image = loader()
        _ARTWORK_CACHE[key] = image
        return image


def get_album_artwork(artist: str, album: str) -> bytes:
    """Return embedded artwork for the named album and artist as image bytes."""
    if not artist or not album:
        raise ValueError("artist and album are required")

    def load() -> bytes:
        logger.info("Fetching album artwork for %r by %r from Music.app", album, artist)
        matches = [
            track for track in _fetch_tracks()
            if str(track.get("album") or "") == album and _matches_album_artist(track, artist)
        ]
        matches.sort(key=_album_artist_order)
        track_ids = [str(track["id"]) for track in matches if track.get("id")]
        images = _fetch_artwork_by_track_ids(track_ids, max_count=1)
        if not images:
            raise MusicNotFoundError("Artwork is not available for the requested item")
        return images[0]

    return _cached_artwork(("album", artist, album), load)


def get_artist_artwork(artist: str) -> bytes:
    """Return artwork for the first available album by the named artist."""
    if not artist:
        raise ValueError("artist is required")

    def load() -> bytes:
        logger.info("Fetching artist artwork for %r from Music.app", artist)
        first_per_album: list[str] = []
        extra_tracks: list[str] = []
        seen_albums: set[str] = set()
        for track in _fetch_tracks():
            album = str(track.get("album") or "")
            track_id = str(track.get("id") or "")
            if album and track_id and _track_artist(track) == artist:
                if album not in seen_albums:
                    seen_albums.add(album)
                    first_per_album.append(track_id)
                else:
                    extra_tracks.append(track_id)
        images = _fetch_artwork_by_track_ids(first_per_album + extra_tracks, max_count=1)
        if not images:
            raise MusicNotFoundError(f"Artwork for artist {artist!r} was not found")
        return images[0]

    return _cached_artwork(("artist", artist), load)


def _dedup_album_track_ids(tracks: Iterable[Mapping[str, Any]]) -> list[str]:
    seen: set[tuple[str, str]] = set()
    candidate_ids: list[str] = []
    for track in tracks:
        artist = _track_artist(track)
        album = str(track.get("album") or "")
        track_id = str(track.get("id") or "")
        key = (artist, album)
        if not artist or not album or not track_id or key in seen:
            continue
        seen.add(key)
        candidate_ids.append(track_id)
    return candidate_ids


def get_playlist_artwork(playlist_name: str) -> bytes:
    """Build and return the source server's 2×2 playlist cover collage as JPEG bytes."""
    if not playlist_name:
        raise ValueError("playlist_name is required")

    def load() -> bytes:
        logger.info("Fetching playlist artwork for %r from Music.app", playlist_name)
        data = _call_json(_as.PLAYLIST_TRACKS, "name", playlist_name, context="playlist artwork metadata")
        if data is None:
            raise MusicNotFoundError(f"Playlist {playlist_name!r} was not found")
        if not isinstance(data, dict) or _to_text(data.get("playlist")) != playlist_name:
            raise MusicError("Music.app returned invalid playlist artwork metadata")
        playlist_tracks = _decode_playlist_tracks(data.get("tracks"))
        covers = _fetch_artwork_by_track_ids(_dedup_album_track_ids(playlist_tracks), max_count=4)
        if not covers:
            covers = _fetch_artwork_by_track_ids(_dedup_album_track_ids(_fetch_tracks()), max_count=4)
        if not covers:
            raise MusicNotFoundError(f"No artwork was found for playlist {playlist_name!r}")
        try:
            from PIL import Image
        except ImportError as exc:
            raise MusicError("Pillow is required to compose playlist artwork") from exc

        while len(covers) < 4:
            covers.append(covers[-1])
        size = 300
        half = size // 2
        collage = Image.new("RGB", (size, size), (0, 0, 0))
        for index, content in enumerate(covers):
            with Image.open(BytesIO(content)) as image:
                cover = image.convert("RGB").resize((half, half))
            collage.paste(cover, ((index % 2) * half, (index // 2) * half))
        output = BytesIO()
        collage.save(output, format="JPEG")
        return output.getvalue()

    return _cached_artwork(("playlist", playlist_name), load)


__all__ = [
    "MusicError", "MusicNotFoundError", "play", "pause", "play_pause", "stop",
    "previous_track", "next_track", "set_volume", "set_muted", "set_shuffle",
    "set_repeat", "seek", "get_current_state", "get_current_artwork", "list_tracks",
    "list_artists", "list_albums", "list_genres", "get_artist_albums",
    "get_artist_tracks", "get_album_tracks", "get_genre_tracks", "search_library",
    "list_playlists", "get_playlist_tracks", "get_current_playlist_tracks",
    "play_playlist", "play_track", "play_album", "play_artist", "play_genre",
    "play_search", "play_search_expand", "list_airplay_devices", "get_airplay_device",
    "set_airplay_device_selected", "set_airplay_device_volume", "get_album_artwork",
    "get_artist_artwork", "get_playlist_artwork", "clear_library_cache",
    "refresh_library_cache", "clear_playlist_cache", "refresh_playlist_cache",
    "clear_artwork_cache",
]
