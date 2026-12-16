#!/Users/israel/Development/tts_pipeline/llm_env/bin/python -u
"""Receive multicast audio from the Hermes sender and play it locally.

This script listens for UDP audio packets on a multicast address, stores them in a
shared ring buffer so the receiver process can decouple socket I/O from the audio
callback thread, and streams the buffered PCM samples to the local speaker. It also
optionally ducks AirPlay volume while playback is active, so the local speaker output
remains audible without being overpowered by the AirPlay stream.
"""
import array
import http.client
import json
import math
import multiprocessing as mp
import multiprocessing.shared_memory as shm
import signal
import socket
import subprocess
import threading
import time
import urllib
import urllib.error
import urllib.request

from contextlib import contextmanager
from functools import partial
from urllib.parse import quote

import setproctitle
import sounddevice as sd

import receiver_config

AIRPLAY_ID = getattr(receiver_config, "AIRPLAY_ID", None)
AIRPLAY_API_URL = getattr(receiver_config, "AIRPLAY_API_URL", "http://10.27.81.2:11434")
CLIENT_ID = getattr(receiver_config, "CLIENT_ID", None)
DUCK_BACKEND = getattr(receiver_config, "DUCK_BACKEND", "airplay")
DUCK_DEVICE = getattr(receiver_config, "DUCK_DEVICE", None)
MULTICAST_INTERFACE = getattr(receiver_config, "MULTICAST_INTERFACE", None)

# Audio parameters (match sender)
IP = "239.0.0.1"
PORT = 5005
CHANNELS = 1
RATE = 24000
FRAMES_PER_PACKET = 1024  # must match sender
SAMPLE_FORMAT = 'float32'

# Network recovery parameters (evaluated only off the packet-receiving hot path)
RECONNECT_BACKOFF_INITIAL = 1.0
RECONNECT_BACKOFF_MAX = 5.0
NET_CHECK_TICKS = 6         # 6 * 0.5s idle timeout = 3s between route checks
IGMP_REFRESH_TICKS = 120    # 120 * 0.5s idle timeout = 60s between IGMP refreshes
SLEEP_JUMP_SECONDS = 5.0    # wall-vs-monotonic divergence threshold for sleep/wake
HTTP_TIMEOUT = 1.5
RESTORE_RETRY_INITIAL = 5.0
RESTORE_RETRY_MAX = 30.0
RESTORE_MAX_ATTEMPTS = 6
_HTTP_ERRORS = (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError)

# Queue Parameters
START_THRESHOLD = 3 # minimum packets to start playback
UTTERANCE_GAP_SECONDS = 1.0  # silence required before the next utterance gets a chime

# Pre-allocate a ring buffer of shared memory blocks
RING_SIZE = 4096  # number of slots
MASK = RING_SIZE - 1
BLOCK_BYTES = CHANNELS * FRAMES_PER_PACKET * 4  # 4 bytes per float32 sample


def make_start_chime() -> bytes:
    """Create a prominent but pleasant chime that cuts through background music."""
    # Slightly lengthened the notes to give the ducker more time to engage
    notes = ((440.0, 0.4), (660.0, 0.9))
    samples_list = array.array('f')

    for frequency, duration in notes:
        samples_count = max(1, int(RATE * duration))
        attack_samples = min(int(RATE * 0.05), samples_count // 2)
        two_pi_f = 2.0 * math.pi * frequency

        for i in range(samples_count):
            t = i / RATE
            # Added a 3rd harmonic (3x frequency) at 10% volume.
            # This acts like an acoustic "highlighter" to help it pierce through a dense music mix.
            note = (
                math.sin(two_pi_f * t) +
                0.20 * math.sin(2.0 * two_pi_f * t) +
                0.10 * math.sin(3.0 * two_pi_f * t)
            )

            # Slower exponential decay (-2.0 instead of -4.0).
            # This keeps the volume higher for longer before fading out.
            envelope = math.exp(-2.0 * t)

            if attack_samples > 0 and i < attack_samples:
                envelope *= (i / attack_samples)

            # Boosted overall volume from 0.25 to 0.70.
            # The math stays safely below clipping (1.0 + 0.2 + 0.1 = 1.3 max * 0.7 = 0.91)
            samples_list.append(note * envelope * 0.70)

    # Extended the final silence to 600ms.
    # Combined with the chime, this ensures your 1-second ducker has fully
    # engaged the music volume reduction before the TTS actually starts talking.
    silence_count = int(RATE * 0.6)
    samples_list.extend([0.0] * silence_count)

    rem = len(samples_list) % FRAMES_PER_PACKET
    if rem != 0:
        samples_list.extend([0.0] * (FRAMES_PER_PACKET - rem))

    return samples_list.tobytes()


class BidirectionalEvent:
    """
    A drop-in replacement for threading.Event where wait() means
    "wait for a state change" rather than "wait for set".

    - If the event is currently clear, wait() blocks until it is set.
    - If the event is currently set,  wait() blocks until it is cleared.

    set/clear/is_set behave identically to threading.Event.
    """

    def __init__(self):
        self._set_event   = threading.Event()
        self._clear_event = threading.Event()
        self._clear_event.set()

    def set(self):
        self._clear_event.clear()
        self._set_event.set()

    def clear(self):
        self._set_event.clear()
        self._clear_event.set()

    def is_set(self) -> bool:
        return self._set_event.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        """
        Block until the state changes from what it is at call time.
        Returns True if the change occurred, False on timeout.
        """
        if self._set_event.is_set():
            return self._clear_event.wait(timeout=timeout)
        else:
            return self._set_event.wait(timeout=timeout)
        
    def wait_set(self, timeout: float | None = None) -> bool:
        return self._set_event.wait(timeout=timeout)
    
    def wait_clear(self, timeout: float | None = None) -> bool:
        return self._clear_event.wait(timeout=timeout)


def _get_multicast_interface(probe_ip: str = IP, port: int = PORT) -> str | None:
    """Return the local non-loopback IPv4 address routed toward probe_ip, or None."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        probe.connect((probe_ip, port))
        local_ip = probe.getsockname()[0]
    except OSError:
        return None
    finally:
        probe.close()

    if not local_ip or local_ip == "0.0.0.0" or local_ip.startswith(("127.", "169.254.")):
        return None
    return local_ip


def _open_multicast_socket(local_ip: str) -> tuple[socket.socket, bytes]:
    """Create, bind, and join the multicast group on local_ip."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, int(3.5 * 1024 * 1024))
        actual_size = sock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
        print(f"Allocated SO_RCVBUF: {actual_size} bytes")
        sock.bind(('', PORT))
        mreq = socket.inet_aton(IP) + socket.inet_aton(local_ip)
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
        sock.settimeout(0.5)
        return sock, mreq
    except Exception:
        sock.close()
        raise


def receiver_process(shm_name, read_idx, write_idx, exit_flag):
    """Drain the UDP socket directly into the shared ring buffer.

This receiver runs in a dedicated process to eliminate contention with the main
audio playback loop. On fast networks, contention can delay socket reads just
long enough for the OS-level receive buffer to overflow—even when configured to
its maximum size—resulting in dropped packets.

By isolating the socket reader, this process can drain incoming packets into the
preallocated ring buffer as quickly as they arrive. This prevents socket overruns
and data loss, while ensuring the playback thread remains responsive.
    """
    def _sigterm_handler(signum, frame):
        print("Signal handler in RECEIVER called")
        raise KeyboardInterrupt("SIGTERM received from launchd in RECEIVER")

    signal.signal(signal.SIGTERM, _sigterm_handler)

    setproctitle.setproctitle("Hermes Socket Receiver")
    try:
        existing_shm = shm.SharedMemory(name=shm_name, track=False)
    except TypeError:
        # Python < 3.13
        existing_shm = shm.SharedMemory(name=shm_name)

    buf = existing_shm.buf
    ring_views = [buf[i * BLOCK_BYTES : (i + 1) * BLOCK_BYTES] for i in range(RING_SIZE)]

    mask = MASK
    ring_size = RING_SIZE
    block_bytes = BLOCK_BYTES
    exit_is_set = exit_flag.is_set

    try:
        backoff = RECONNECT_BACKOFF_INITIAL
        logged_wait = False

        while not exit_is_set():
            local_ip = MULTICAST_INTERFACE or _get_multicast_interface()
            if not local_ip:
                if not logged_wait:
                    print("Network unavailable; waiting for multicast interface...")
                    logged_wait = True
                exit_flag.wait(backoff)
                backoff = min(backoff * 2, RECONNECT_BACKOFF_MAX)
                continue

            try:
                sock, mreq = _open_multicast_socket(local_ip)
            except OSError as e:
                print(f"Multicast socket setup failed on {local_ip}: {e}; retrying in {backoff:.1f}s")
                exit_flag.wait(backoff)
                backoff = min(backoff * 2, RECONNECT_BACKOFF_MAX)
                continue

            print(f"Joined multicast {IP}:{PORT} on {local_ip}")
            backoff = RECONNECT_BACKOFF_INITIAL
            logged_wait = False

            recv_into = sock.recv_into
            last_write_idx = write_idx.value
            idle_ticks = 0
            last_wall = time.time()
            last_mono = time.monotonic()

            try:
                while not exit_is_set():
                    try:
                        slot = write_idx.value & mask
                        recv_into(ring_views[slot], block_bytes)

                        write_idx.value += 1
                        if (write_idx.value - read_idx.value) > ring_size:
                            read_idx.value = write_idx.value - ring_size

                    except socket.timeout:
                        # All health checks run strictly when idle (off the packet hot path).
                        now_wall = time.time()
                        now_mono = time.monotonic()
                        if abs((now_wall - last_wall) - (now_mono - last_mono)) > SLEEP_JUMP_SECONDS:
                            print("Clock jump detected (sleep/wake); rejoining multicast")
                            break
                        last_wall = now_wall
                        last_mono = now_mono

                        cur_write = write_idx.value
                        if cur_write != last_write_idx:
                            last_write_idx = cur_write
                            idle_ticks = 0
                            continue

                        idle_ticks += 1
                        if idle_ticks % NET_CHECK_TICKS != 0:
                            continue

                        if not MULTICAST_INTERFACE:
                            current_ip = _get_multicast_interface()
                            if current_ip != local_ip:
                                print(f"Network interface changed ({local_ip} -> {current_ip}); rejoining multicast")
                                break

                        if idle_ticks >= IGMP_REFRESH_TICKS:
                            try:
                                sock.setsockopt(socket.IPPROTO_IP, socket.IP_DROP_MEMBERSHIP, mreq)
                            except OSError:
                                pass
                            sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
                            idle_ticks = 0

            except OSError as e:
                print(f"Socket error in receiver ({e}); reconnecting")
            finally:
                sock.close()

    except KeyboardInterrupt:
        print("Received Keyboard Interrupt. Exiting.")
        exit_flag.set()
    finally:
        print("Exiting Receiver Process")
        for view in ring_views:
            view.release()
        del ring_views
        buf.release()
        del buf
        existing_shm.close()
        print("Receiver process complete")


def fade_airplay(
    start: int,
    end: int,
    duration: float = 0.4,
    steps: int = 16,
    control: str = "AirPlayDuck",
) -> None:
    """Smoothly ramp an ALSA control between two percentages (0-100)."""
    try:
        if steps <= 0 or duration <= 0:
            subprocess.run(["amixer", "-q", "sset", control, f"{end}%"], check=False)
            return

        delay = duration / steps
        with subprocess.Popen(
            ["amixer", "-q", "-s"],
            stdin=subprocess.PIPE,
            text=True,
        ) as proc:
            assert proc.stdin is not None
            for i in range(1, steps + 1):
                level = round(start + (end - start) * (i / steps))
                proc.stdin.write(f"sset '{control}' {level}%\n")
                proc.stdin.flush()
                if i < steps:
                    time.sleep(delay)
            proc.stdin.close()
    except OSError as e:
        print(f"ALSA volume ducking failed: {e}")


def fade_pipewire(
    start: int,
    end: int,
    duration: float = 0.4,
    steps: int = 16,
    app_name: str = "PipeWire ALSA [shairport-sync]",
) -> bool:
    """Smoothly ramp a PipeWire application's sink-input volume via pulsectl."""
    try:
        import pulsectl
    except (ImportError, OSError) as e:
        print(f"PipeWire volume ducking failed: {e}")
        return False

    try:
        with pulsectl.Pulse("hermes-ducker") as pulse:
            streams = [
                si
                for si in pulse.sink_input_list()
                if app_name in (si.proplist or {}).get("application.name", "")
            ]
            if not streams:
                return False

            if steps <= 0 or duration <= 0:
                for si in streams:
                    pulse.volume_set_all_chans(si, end / 100.0)
                return True

            delay = duration / steps
            for i in range(1, steps + 1):
                level = end / 100.0 if i == steps else (start + (end - start) * (i / steps)) / 100.0
                for si in streams:
                    pulse.volume_set_all_chans(si, level)
                if i < steps:
                    time.sleep(delay)
            return True
    except (pulsectl.PulseError, OSError) as e:
        print(f"PipeWire volume ducking failed: {e}")
        return False


def set_airplay_volume(level):
    """Set the AirPlay device volume to the requested level.

    This is used by the ducker to briefly reduce the AirPlay volume while the local
    Hermes audio is playing, then restore it afterward. The function uses a direct
    HTTP PUT instead of a higher-level library so it can stay lightweight and
    dependency-free.

    Args:
        level: Integer percentage from 0 to 100.
    """
    if AIRPLAY_ID is None:
        return False

    url = f"{AIRPLAY_API_URL.rstrip('/')}/airplay_devices/{quote(AIRPLAY_ID, safe='')}/volume"
    payload_bytes = urllib.parse.urlencode({"level": level}).encode('utf-8')
    
    req = urllib.request.Request(url, data=payload_bytes, method='PUT')
    req.add_header('Content-Type', 'application/x-www-form-urlencoded')
    
    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as response:
            return response.status in (200, 204)
    except _HTTP_ERRORS as e:
        print(f"Volume ducking failed: {e}")
        return False


@contextmanager
def duck_airplay(
    duck_level: int = 60,
    fade_down: float = 0.3,
    fade_up: float = 0.6,
    control: str | None = None,
):
    """Duck AirPlay before an announcement and always restore it afterward.

    Dispatches according to ``DUCK_BACKEND`` (default ``"airplay"``):
    - ``"alsa"``: smoothly fades a local ALSA mixer control via ``fade_airplay``.
    - ``"pipewire"``: smoothly fades a PipeWire application's sink-input volume via ``fade_pipewire``.
    - ``"airplay"``: sets remote AirPlay volume via ``set_airplay_volume``.
    """
    if DUCK_BACKEND == "alsa":
        alsa_control = control or DUCK_DEVICE or "AirPlayDuck"
        duck = partial(fade_airplay, 100, duck_level, duration=fade_down, control=alsa_control)
        unduck = partial(fade_airplay, duck_level, 100, duration=fade_up, control=alsa_control)
    elif DUCK_BACKEND == "pipewire":
        app_name = control or DUCK_DEVICE or "PipeWire ALSA [shairport-sync]"
        duck = partial(fade_pipewire, 100, duck_level, duration=fade_down, app_name=app_name)
        unduck = partial(fade_pipewire, duck_level, 100, duration=fade_up, app_name=app_name)
    elif DUCK_BACKEND == "airplay":
        duck = partial(set_airplay_volume, duck_level)
        unduck = partial(set_airplay_volume, 100)
    else:
        if DUCK_BACKEND is not None:
            print(f"Unknown DUCK_BACKEND: {DUCK_BACKEND!r}")
        duck = unduck = lambda: None

    duck_ok = duck()
    state = {"ducked": duck_ok is not False, "restored": True, "unduck": unduck}
    try:
        yield state
    finally:
        if duck_ok is not False:
            state["restored"] = unduck() is not False

def signal_ha(is_playing: bool) -> bool:
    """Send a signal to Home Assistant to indicate the local Hermes audio state.

    This is used by the ducker to notify Home Assistant when the local audio is
    active or has stopped. The function uses a direct HTTP POST instead of a
    higher-level library so it can stay lightweight and dependency-free.

    Args:
        is_playing: Boolean indicating whether the local audio is playing.
    """
    if CLIENT_ID is None:
        return True

    HA_URL = "http://10.27.81.207:8123/api/webhook/remote_audio_status"

    payload = {
        "client_id": CLIENT_ID,
        "state": "playing" if is_playing else "stopped"
    }
    req = urllib.request.Request(
        HA_URL,
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'}
    )

    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT):
            return True
    except _HTTP_ERRORS as e:
        print(f"Failed to signal Home Assistant: {e}")
        return False

def audio_ducker(duck_event: BidirectionalEvent):
    """Lower AirPlay volume while local Hermes audio is active.

    The ducker is a lightweight background thread: it waits for a toggle signal from
    the playback callback, drops the AirPlay volume for the duration of local audio,
    and then restores it when the callback indicates the stream has stopped or gone
    quiet. This keeps the local stream audible without requiring a full audio mixing
    stack.
    """
    print("Ducker Started")
    pending_unduck = None
    pending_ha_stop = False
    restore_delay = RESTORE_RETRY_INITIAL
    restore_attempts = 0
    next_retry = 0.0

    try:
        while not exit_flag.is_set():
            if not duck_event.wait_set(timeout=0.5):
                if (pending_unduck or pending_ha_stop) and time.monotonic() >= next_retry:
                    if pending_unduck and pending_unduck() is not False:
                        pending_unduck = None
                    if pending_ha_stop and signal_ha(False) is not False:
                        pending_ha_stop = False
                    if pending_unduck or pending_ha_stop:
                        restore_attempts += 1
                        if restore_attempts >= RESTORE_MAX_ATTEMPTS:
                            pending_unduck = None
                            pending_ha_stop = False
                        else:
                            restore_delay = min(restore_delay * 2, RESTORE_RETRY_MAX)
                            next_retry = time.monotonic() + restore_delay
                continue

            pending_unduck = None
            pending_ha_stop = False
            print("Ducking Airplay Volume")
            duck_state = None
            ha_started = False
            try:
                with duck_airplay() as duck_state:
                    ha_started = signal_ha(True) is not False
                    while not exit_flag.is_set() and not duck_event.wait_clear(timeout=0.5):
                        pass
                    print("Restoring Airplay Volume")
            except Exception as e:
                print(f"Ducker error: {e}")
            finally:
                if ha_started and signal_ha(False) is False:
                    pending_ha_stop = True
                if duck_state is not None and not duck_state["restored"]:
                    pending_unduck = duck_state["unduck"]
                if pending_unduck or pending_ha_stop:
                    restore_delay = RESTORE_RETRY_INITIAL
                    restore_attempts = 0
                    next_retry = time.monotonic() + restore_delay
    except KeyboardInterrupt:
        pass
    
    print("Ducker thread exited")
    
# Main process
# The application is launched as a standalone listener process: it owns the
# network socket, the shared memory ring, and the playback stream for the local
# speaker. Keeping the producer/consumer split explicit makes it easier to reason
# about startup, buffering, and shutdown timing.
if __name__ == '__main__':
    exit_flag = mp.Event()
    
    def _sigterm_handler(signum, frame):
        print("Signal handler in MAIN called")
        raise KeyboardInterrupt("SIGTERM received from launchd IN MAIN")
    
    signal.signal(signal.SIGTERM, _sigterm_handler)
    
    write_idx = mp.Value('Q', 0, lock=False)
    read_idx = mp.Value('Q', 0, lock=False)  
    
    ring_shm = shm.SharedMemory(create=True, size=RING_SIZE * BLOCK_BYTES)

    proc = mp.Process(
        target=receiver_process,
        args=(ring_shm.name, read_idx, write_idx, exit_flag),
        daemon=True
    )
    proc.start()

    playing = False
    duck_audio = BidirectionalEvent()
    
    volume_thread = threading.Thread(target=audio_ducker, daemon=True, args=(duck_audio, ))
    volume_thread.start()
    
    # Pre-allocate slice views to avoid memory allocations during callback execution
    buf = ring_shm.buf
    ring_slices = [buf[i * BLOCK_BYTES : (i + 1) * BLOCK_BYTES] for i in range(RING_SIZE)]
    SILENCE = b'\x00' * BLOCK_BYTES
    START_CHIME = make_start_chime()
    chime_len = len(START_CHIME)

    # Fast local bindings for closure
    mask = MASK
    start_thresh = START_THRESHOLD
    gap_seconds = UTTERANCE_GAP_SECONDS
    duck_set = duck_audio.set
    duck_clear = duck_audio.clear
    monotonic = time.monotonic
    block_bytes = BLOCK_BYTES

    played_packets = 0
    # The end of the array is the "not playing" sentinel. While a chime is
    # active, this is the offset of the next samples to send to the device.
    chime_position = chime_len
    quiet_since: float | None = None

    def callback(outdata, frames, callback_time, status):
        """sounddevice callback: fill each audio block from the shared ring buffer.

        The callback runs on the audio thread and is expected to be very fast. It
        checks how many packets are waiting in the ring, starts playback once the
        buffer has enough data to avoid startup stutter, plays a chime once at the
        beginning of each utterance, and emits silence when the stream has dropped out.
        """
        global playing, played_packets, chime_position, quiet_since

        # Number of packets buffered since the producer pointer outran the consumer.
        available = write_idx.value - read_idx.value

        if chime_position < chime_len:
            # Output one callback-sized slice at a time. Network audio remains
            # buffered while the chime plays, so speech starts afterward.
            # Safe to assign directly without zero-fill or min() boundary clamping because
            # make_start_chime() guarantees chime_len is an exact multiple of frames (FRAMES_PER_PACKET).
            chime_end = chime_position + block_bytes
            outdata[:] = START_CHIME[chime_position:chime_end]
            chime_position = chime_end
            return

        if not playing:
            played_packets = 0
            if available >= start_thresh:
                playing = True
                duck_set()
                now = monotonic()
                if quiet_since is None or (now - quiet_since) >= gap_seconds:
                    # A sufficiently long quiet period marks a new utterance.
                    chime_position = block_bytes
                    outdata[:] = START_CHIME[:block_bytes]
                    return
            else:
                if quiet_since is None:
                    quiet_since = monotonic()
                outdata[:] = SILENCE
                return

        if available > 0:
            slot = read_idx.value & mask
            outdata[:] = ring_slices[slot]
            read_idx.value += 1
            played_packets += 1
        else:
            # When the network is quiet, stop playback and let the ducker restore the
            # AirPlay volume to avoid a very audible sudden transition.
            outdata[:] = SILENCE
            playing = False
            quiet_since = monotonic()
            duck_clear()
            print(f"Played {played_packets} packets")


    # Sounddevice output stream
    with sd.RawOutputStream(
        samplerate=RATE,
        blocksize=FRAMES_PER_PACKET,
        channels=CHANNELS,
        dtype=SAMPLE_FORMAT,
        callback=callback,
        latency='low'
    ):
        print("Listening for UDP audio...")
        try:
            while not exit_flag.wait(timeout=2.0):
                if not proc.is_alive():
                    print(f"Receiver process exited unexpectedly (code={proc.exitcode}); restarting...")
                    proc.join(timeout=1)
                    proc = mp.Process(
                        target=receiver_process,
                        args=(ring_shm.name, read_idx, write_idx, exit_flag),
                        daemon=True,
                    )
                    proc.start()
                if not volume_thread.is_alive():
                    print("Ducker thread exited unexpectedly; restarting...")
                    volume_thread = threading.Thread(
                        target=audio_ducker,
                        daemon=True,
                        args=(duck_audio,),
                    )
                    volume_thread.start()
            print("exit_flag is now set")
        except KeyboardInterrupt:
            print("Received keyboard interrupt. Exiting")
        finally:
            print("Setting exit flag to signal child")
            exit_flag.set()
    
    print("Hermes Streamer Exiting.")
    proc.join(timeout=2)
    if proc.is_alive():
        print("!!Killing child process after two seconds")
        proc.kill()
        
    if volume_thread.is_alive():
        duck_audio.clear()
        volume_thread.join(timeout=2)

    for sl in ring_slices:
        sl.release()
    del ring_slices
    buf.release()
    del buf
        
    ring_shm.close()
    ring_shm.unlink()

    print("Exited Hermes Listener")