"""Thin JXA/AppleScript bridge for Music.app; data processing stays in Python.

Data-returning queries use JavaScript for Automation (JXA) with bulk property
fetches and native JSON serialization to minimize Apple Event round-trips and
avoid custom text escaping. Simple playback mutators and raw binary artwork
writes use minimal, dependency-free AppleScript.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# JXA data queries (return JSON strings)
# ---------------------------------------------------------------------------

FETCH_LIBRARY = r'''function run() {
  var app;
  try { app = Application("Music"); } catch (e) { app = Application("iTunes"); }
  if (!app.libraryPlaylists.length) {
    return JSON.stringify({
      ids: [], names: [], artists: [], albumArtists: [], albums: [],
      trackNumbers: [], discNumbers: [], durations: [], mediaKinds: [],
      genres: [], compilations: []
    });
  }
  var tracks = app.libraryPlaylists[0].tracks;
  if (!tracks.length) {
    return JSON.stringify({
      ids: [], names: [], artists: [], albumArtists: [], albums: [],
      trackNumbers: [], discNumbers: [], durations: [], mediaKinds: [],
      genres: [], compilations: []
    });
  }
  return JSON.stringify({
    ids: tracks.persistentID(),
    names: tracks.name(),
    artists: tracks.artist(),
    albumArtists: tracks.albumArtist(),
    albums: tracks.album(),
    trackNumbers: tracks.trackNumber(),
    discNumbers: tracks.discNumber(),
    durations: tracks.duration(),
    mediaKinds: tracks.mediaKind(),
    genres: tracks.genre(),
    compilations: tracks.compilation()
  });
}'''

CURRENT_STATE = r'''function run() {
  var app = Application("Music");
  var state = String(app.playerState() || "stopped");
  if (state === "stopped") {
    return JSON.stringify({player_state: "stopped"});
  }
  var position = 0;
  try {
    var rawPos = app.playerPosition();
    if (typeof rawPos === "number") position = rawPos;
  } catch (e) {}
  var track = null;
  try {
    var t = app.currentTrack.properties();
    track = {
      id: t.persistentID,
      name: t.name,
      artist: t.artist,
      album: t.album,
      duration: t.duration,
      year: t.year
    };
  } catch (e) {}
  var playlist = "";
  try {
    playlist = String(app.currentPlaylist.name() || "");
  } catch (e) {}
  return JSON.stringify({
    player_state: state,
    track: track,
    volume: app.soundVolume(),
    muted: app.mute(),
    repeat: app.songRepeat(),
    shuffle_enabled: app.shuffleEnabled(),
    shuffle_mode: app.shuffleMode(),
    player_position: position,
    playlist: playlist
  });
}'''

PLAYLISTS = r'''function run(argv) {
  var includeKinds = argv[0] === "true";
  var excluded = {};
  if (argv[1]) {
    var excludedList = JSON.parse(argv[1]);
    for (var k = 0; k < excludedList.length; k++) excluded[excludedList[k]] = true;
  }
  var excludePrefix = argv[2] || "";
  var app = Application("Music");
  var pls = app.playlists;
  if (!pls.length) return "[]";
  var ids = pls.persistentID();
  var names = pls.name();
  var result = [];
  for (var i = 0; i < ids.length; i++) {
    var name = names[i] == null ? "" : String(names[i]);
    if (excluded[name] || (excludePrefix && name.indexOf(excludePrefix) === 0)) continue;
    var item = {id: String(ids[i]), name: name};
    if (includeKinds) {
      var mediaKinds = [];
      try {
        var rawKinds = pls[i].tracks.mediaKind();
        var seen = {};
        for (var j = 0; j < rawKinds.length; j++) {
          var mk = rawKinds[j] == null ? "" : String(rawKinds[j]);
          if (!seen[mk]) {
            seen[mk] = true;
            mediaKinds.push(mk);
          }
        }
      } catch (e) {}
      item.mediaKinds = mediaKinds;
    }
    result.push(item);
  }
  return JSON.stringify(result);
}'''

PLAYLIST_TRACKS = r'''function run(argv) {
  var mode = argv[0];
  var target = argv[1] || "";
  var app = Application("Music");
  var pl = null;
  var plId = "";
  var plName = "";
  var emptyTracks = {
    ids: [], names: [], artists: [], albumArtists: [], albums: [], mediaKinds: []
  };
  if (mode === "id") {
    try {
      var idMatches = app.playlists.whose({persistentID: target});
      if (!idMatches.length) return "null";
      pl = idMatches[0];
      plName = String(pl.name() || "");
      plId = String(pl.persistentID());
    } catch (e) {
      return "null";
    }
  } else if (mode === "name") {
    var matches = app.playlists.whose({name: target});
    if (!matches.length) return "null";
    pl = matches[0];
    plId = String(pl.persistentID());
    plName = String(pl.name() || "");
  } else {
    try {
      pl = app.currentPlaylist;
      plName = String(pl.name() || "");
      plId = String(pl.persistentID());
    } catch (e) {
      return JSON.stringify({id: "", playlist: "", tracks: emptyTracks});
    }
  }
  var tracks = pl.tracks;
  var trackData = emptyTracks;
  try {
    var ids = tracks.persistentID();
    if (ids.length > 0) {
      trackData = {
        ids: ids,
        names: tracks.name(),
        artists: tracks.artist(),
        albumArtists: tracks.albumArtist(),
        albums: tracks.album(),
        mediaKinds: tracks.mediaKind()
      };
    }
  } catch (e) {}
  return JSON.stringify({id: plId, playlist: plName, tracks: trackData});
}'''

AIRPLAY_LIST = r'''function run() {
  var app = Application("Music");
  var devs = app.airplayDevices;
  if (!devs.length) return "[]";
  var raw = devs.properties();
  var result = [];
  for (var i = 0; i < raw.length; i++) {
    var d = raw[i];
    result.push({
      index: d.index,
      name: d.name || "",
      kind: d.kind || "",
      active: Boolean(d.active),
      selected: Boolean(d.selected),
      sound_volume: d.soundVolume,
      supports_video: Boolean(d.supportsVideo),
      supports_audio: Boolean(d.supportsAudio),
      network_address: d.networkAddress || ""
    });
  }
  return JSON.stringify(result);
}'''

AIRPLAY_UPDATE = r'''function run(argv) {
  var identifier = argv[0];
  var action = argv[1];
  var value = argv[2];
  var app = Application("Music");
  var devs = app.airplayDevices;
  if (!devs.length) return "null";
  var raw = devs.properties();
  var matchId = null;
  for (var i = 0; i < raw.length; i++) {
    var d = raw[i];
    var name = d.name || "";
    var addr = d.networkAddress || "";
    var normAddr = addr ? addr.replace(/:/g, "-") : "";
    if (identifier === name || (addr && (identifier === addr || identifier === normAddr))) {
      matchId = d.id;
      break;
    }
  }
  if (matchId === null) return "null";
  var dev = devs.byId(matchId);
  if (action === "select") {
    dev.selected = (value === "true");
  } else {
    dev.soundVolume = Number(value);
  }
  var u = dev.properties();
  return JSON.stringify({
    name: u.name || "",
    kind: u.kind || "",
    active: Boolean(u.active),
    selected: Boolean(u.selected),
    sound_volume: u.soundVolume,
    supports_video: Boolean(u.supportsVideo),
    supports_audio: Boolean(u.supportsAudio),
    network_address: u.networkAddress || ""
  });
}'''

# ---------------------------------------------------------------------------
# Thin AppleScript mutators and binary artwork writers
# ---------------------------------------------------------------------------

PLAY_TRACKS = r'''on run argv
  set playlistName to item 1 of argv
  set inputPath to item 2 of argv
  set shuffleFlag to false
  if (count of argv) >= 3 then
    set shuffleFlag to (item 3 of argv is "true")
  end if
  set inputText to read (POSIX file inputPath) as «class utf8»
  set savedDelimiters to AppleScript's text item delimiters
  set AppleScript's text item delimiters to linefeed
  set requestedIds to text items of inputText
  set AppleScript's text item delimiters to savedDelimiters
  tell application "Music"
    try
      delete (every user playlist whose name is playlistName or name is "HA_Play_Search" or name begins with "HA_Play_Search_")
    end try
    set playlistRef to make new user playlist with properties {name:playlistName}
    set addedCount to 0
    repeat with requestedId in requestedIds
      set wantedId to contents of requestedId
      if wantedId is not "" then
        try
          duplicate (first track of library playlist 1 whose persistent ID is wantedId) to playlistRef
          set addedCount to addedCount + 1
        end try
      end if
    end repeat
    if addedCount is 0 then
      delete playlistRef
      return "0"
    end if
    set shuffle enabled to shuffleFlag
    if shuffleFlag then
      set shuffle mode to songs
    end if
    play playlistRef
  end tell
  return addedCount as text
end run'''

PLAY_TRACK_DIRECT = r'''on run argv
  set wantedId to item 1 of argv
  tell application "Music"
    try
      play (first track of library playlist 1 whose persistent ID is wantedId)
      return "true"
    on error
      return "false"
    end try
  end tell
end run'''

PLAY_PLAYLIST = r'''on run argv
  set wantedId to item 1 of argv
  tell application "Music"
    try
      play (first playlist whose persistent ID is wantedId)
      return "true"
    on error
      return "false"
    end try
  end tell
end run'''

PLAYER_CONTROL = r'''on run argv
  set operationName to item 1 of argv
  tell application "Music"
    if operationName is "play" then
      play
    else if operationName is "pause" then
      pause
    else if operationName is "play_pause" then
      playpause
    else if operationName is "stop" then
      stop
    else if operationName is "previous_track" then
      previous track
    else if operationName is "next_track" then
      next track
    end if
  end tell
  return "true"
end run'''

SET_VOLUME = r'''on run argv
  tell application "Music" to set sound volume to item 1 of argv as integer
  return "true"
end run'''

SET_MUTED = r'''on run argv
  tell application "Music" to set mute to (item 1 of argv is "true")
  return "true"
end run'''

SET_SHUFFLE = r'''on run argv
  set enabledValue to item 1 of argv is "true"
  set modeValue to item 2 of argv
  tell application "Music"
    set shuffle enabled to enabledValue
    if enabledValue then
      if modeValue is "albums" then
        set shuffle mode to albums
      else if modeValue is "groupings" then
        set shuffle mode to groupings
      else
        set shuffle mode to songs
      end if
    end if
  end tell
  return "true"
end run'''

SET_REPEAT = r'''on run argv
  set modeValue to item 1 of argv
  tell application "Music"
    if modeValue is "all" then
      set song repeat to all
    else if modeValue is "one" then
      set song repeat to one
    else
      set song repeat to off
    end if
  end tell
  return "true"
end run'''

SEEK = r'''on run argv
  tell application "Music" to set player position to item 1 of argv as real
  return "true"
end run'''

_WRITE_ARTWORK_HANDLER = r'''on writeArtwork(imageData, outputPath)
  set fileRef to open for access (POSIX file outputPath) with write permission
  try
    set eof of fileRef to 0
    write imageData to fileRef
  on error errMsg number errNum
    try
      close access fileRef
    end try
    error errMsg number errNum
  end try
  close access fileRef
end writeArtwork
'''

ARTWORK_CURRENT = _WRITE_ARTWORK_HANDLER + r'''on run argv
  set outputPath to item 1 of argv
  tell application "Music"
    try
      set imageData to data of artwork 1 of current track
      my writeArtwork(imageData, outputPath)
      return "ok"
    on error
      return "notfound"
    end try
  end tell
end run'''

ARTWORK_BY_TRACK_IDS = _WRITE_ARTWORK_HANDLER + r'''on run argv
  set idsPath to item 1 of argv
  set maxCount to item 2 of argv as integer
  set outputDir to item 3 of argv
  set inputText to read (POSIX file idsPath) as «class utf8»
  set savedDelimiters to AppleScript's text item delimiters
  set AppleScript's text item delimiters to linefeed
  set requestedIds to text items of inputText
  set AppleScript's text item delimiters to savedDelimiters
  set foundCount to 0
  tell application "Music"
    repeat with requestedId in requestedIds
      if foundCount >= maxCount then exit repeat
      set wantedId to contents of requestedId
      if wantedId is not "" then
        try
          set imageData to data of artwork 1 of (first track of library playlist 1 whose persistent ID is wantedId)
          my writeArtwork(imageData, outputDir & "/" & (foundCount as text) & ".bin")
          set foundCount to foundCount + 1
        end try
      end if
    end repeat
  end tell
  return foundCount as text
end run'''
