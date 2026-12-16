import array
import http.client
import socket
import struct
import sys
import threading
import types
import unittest
from unittest.mock import MagicMock, call, patch

class TestHermesReceiver(unittest.TestCase):
    def setUp(self):
        # Ensure numpy is not used by hermes_receiver
        if 'hermes_receiver' in sys.modules:
            del sys.modules['hermes_receiver']

    def test_imports_and_constants_without_numpy(self):
        # Block numpy
        original_numpy = sys.modules.get('numpy')
        sys.modules['numpy'] = None
        try:
            import hermes_receiver as hr
            self.assertEqual(hr.SAMPLE_FORMAT, 'float32')
            self.assertEqual(hr.BLOCK_BYTES, hr.CHANNELS * hr.FRAMES_PER_PACKET * 4)
            self.assertEqual(hr.RING_SIZE, 4096)
            self.assertEqual(hr.MASK, 4095)
        finally:
            if original_numpy is not None:
                sys.modules['numpy'] = original_numpy
            else:
                sys.modules.pop('numpy', None)

    def test_make_start_chime(self):
        original_numpy = sys.modules.get('numpy')
        sys.modules['numpy'] = None
        try:
            import hermes_receiver as hr
            chime = hr.make_start_chime()
            self.assertIsInstance(chime, bytes)
            self.assertEqual(len(chime) % hr.BLOCK_BYTES, 0)
            
            # Check float samples
            num_floats = len(chime) // 4
            samples = struct.unpack(f'{num_floats}f', chime)
            self.assertGreater(len(samples), 0)
            # Ensure amplitude is bounded within [-1.0, 1.0]
            max_amp = max(abs(s) for s in samples)
            self.assertLessEqual(max_amp, 1.0)
            self.assertGreater(max_amp, 0.1)
        finally:
            if original_numpy is not None:
                sys.modules['numpy'] = original_numpy
            else:
                sys.modules.pop('numpy', None)

    def test_bidirectional_event(self):
        import hermes_receiver as hr
        event = hr.BidirectionalEvent()
        self.assertFalse(event.is_set())
        
        event.set()
        self.assertTrue(event.is_set())
        self.assertTrue(event.wait_set(timeout=0.1))
        
        event.clear()
        self.assertFalse(event.is_set())
        self.assertTrue(event.wait_clear(timeout=0.1))

    def test_shared_memory_ring_views(self):
        import hermes_receiver as hr
        import multiprocessing.shared_memory as shm
        
        ring_shm = shm.SharedMemory(create=True, size=hr.RING_SIZE * hr.BLOCK_BYTES)
        try:
            buf = ring_shm.buf
            ring_slices = [buf[i * hr.BLOCK_BYTES : (i + 1) * hr.BLOCK_BYTES] for i in range(hr.RING_SIZE)]
            self.assertEqual(len(ring_slices), hr.RING_SIZE)
            
            # Write and verify slice
            test_bytes = b'\x12' * hr.BLOCK_BYTES
            ring_slices[5][:] = test_bytes
            self.assertEqual(bytes(ring_slices[5]), test_bytes)
        finally:
            for sl in ring_slices:
                sl.release()
            del ring_slices
            buf.release()
            del buf
            ring_shm.close()
            ring_shm.unlink()

    def test_config_defaults_backward_compatible(self):
        fake_cfg = types.ModuleType('receiver_config')
        fake_cfg.AIRPLAY_ID = "Living Room"
        fake_cfg.CLIENT_ID = None
        with patch.dict(sys.modules, {'receiver_config': fake_cfg}):
            sys.modules.pop('hermes_receiver', None)
            import hermes_receiver as hr
            self.assertEqual(hr.DUCK_BACKEND, "airplay")
            self.assertIsNone(hr.DUCK_DEVICE)

        fake_cfg_none = types.ModuleType('receiver_config')
        fake_cfg_none.AIRPLAY_ID = "Living Room"
        fake_cfg_none.CLIENT_ID = "kitchen"
        fake_cfg_none.DUCK_BACKEND = None
        with patch.dict(sys.modules, {'receiver_config': fake_cfg_none}):
            sys.modules.pop('hermes_receiver', None)
            import hermes_receiver as hr
            self.assertIsNone(hr.DUCK_BACKEND)
            self.assertIsNone(hr.DUCK_DEVICE)
            with patch.object(hr, 'set_airplay_volume') as mock_set, \
                 patch.object(hr, 'fade_airplay') as mock_fade:
                with hr.duck_airplay():
                    pass
                mock_set.assert_not_called()
                mock_fade.assert_not_called()

    def test_duck_airplay_http_and_restore_on_error(self):
        import hermes_receiver as hr
        with patch.object(hr, 'AIRPLAY_ID', 'Mac Studio'), \
             patch.object(hr, 'DUCK_BACKEND', 'airplay'), \
             patch.object(hr, 'set_airplay_volume') as mock_set, \
             patch.object(hr, 'fade_airplay') as mock_fade:
            with self.assertRaises(RuntimeError):
                with hr.duck_airplay():
                    self.assertEqual(mock_set.call_args_list, [call(60)])
                    raise RuntimeError("boom")
            self.assertEqual(
                mock_set.call_args_list,
                [call(60), call(100)],
            )
            mock_fade.assert_not_called()

    def test_duck_airplay_alsa_default_and_custom_device(self):
        import hermes_receiver as hr
        with patch.object(hr, 'DUCK_BACKEND', 'alsa'), \
             patch.object(hr, 'DUCK_DEVICE', None), \
             patch.object(hr, 'fade_airplay') as mock_fade, \
             patch.object(hr, 'set_airplay_volume') as mock_set:
            with hr.duck_airplay():
                pass
            self.assertEqual(
                mock_fade.call_args_list,
                [
                    call(100, 60, duration=0.3, control='AirPlayDuck'),
                    call(60, 100, duration=0.6, control='AirPlayDuck'),
                ],
            )
            mock_set.assert_not_called()

        with patch.object(hr, 'DUCK_BACKEND', 'alsa'), \
             patch.object(hr, 'DUCK_DEVICE', 'CustomSoftVol'), \
             patch.object(hr, 'fade_airplay') as mock_fade:
            with self.assertRaises(ValueError):
                with hr.duck_airplay():
                    raise ValueError("interrupted")
            self.assertEqual(
                mock_fade.call_args_list,
                [
                    call(100, 60, duration=0.3, control='CustomSoftVol'),
                    call(60, 100, duration=0.6, control='CustomSoftVol'),
                ],
            )

    def test_duck_airplay_unknown_backend_noop(self):
        import hermes_receiver as hr
        with patch.object(hr, 'fade_airplay') as mock_fade, \
             patch.object(hr, 'set_airplay_volume') as mock_set, \
             patch.object(hr, 'DUCK_BACKEND', 'pulseaudio'):
            with hr.duck_airplay():
                pass
            mock_fade.assert_not_called()
            mock_set.assert_not_called()

    def test_fade_airplay_handles_oserror(self):
        import hermes_receiver as hr
        with patch.object(hr.subprocess, 'Popen', side_effect=FileNotFoundError("no amixer")):
            hr.fade_airplay(100, 60, duration=0.1, steps=2)

    def test_audio_ducker_uses_context_manager(self):
        import hermes_receiver as hr
        events = []
        duck_event = hr.BidirectionalEvent()
        fake_exit = threading.Event()
        entered = threading.Event()

        def fake_fade(start, end, duration=0.4, steps=16, control='AirPlayDuck'):
            events.append(('fade', start, end, control))

        def fake_ha(state):
            events.append(('ha', state))
            if state:
                entered.set()

        with patch.object(hr, 'DUCK_BACKEND', 'alsa'), \
             patch.object(hr, 'DUCK_DEVICE', 'AirPlayDuck'), \
             patch.object(hr, 'fade_airplay', side_effect=fake_fade), \
             patch.object(hr, 'signal_ha', side_effect=fake_ha), \
             patch.object(hr, 'exit_flag', fake_exit, create=True):
            t = threading.Thread(target=hr.audio_ducker, args=(duck_event,), daemon=True)
            t.start()
            duck_event.set()
            self.assertTrue(entered.wait(timeout=2))
            fake_exit.set()
            duck_event.clear()
            t.join(timeout=2)
            self.assertFalse(t.is_alive())

        self.assertEqual(
            events,
            [
                ('fade', 100, 60, 'AirPlayDuck'),
                ('ha', True),
                ('fade', 60, 100, 'AirPlayDuck'),
                ('ha', False),
            ],
        )

    def _make_fake_shm(self, hr):
        raw = bytearray(hr.RING_SIZE * hr.BLOCK_BYTES)
        fake_shm = MagicMock()
        fake_shm.buf = memoryview(raw)
        return fake_shm, raw

    def _make_fake_value(self, initial=0):
        return types.SimpleNamespace(value=initial)

    def test_get_multicast_interface_filtering(self):
        import hermes_receiver as hr

        for ip, expected in [
            ("10.27.81.42", "10.27.81.42"),
            ("127.0.0.1", None),
            ("169.254.10.20", None),
            ("0.0.0.0", None),
        ]:
            fake_sock = MagicMock()
            fake_sock.getsockname.return_value = (ip, 12345)
            with patch.object(hr.socket, 'socket', return_value=fake_sock):
                self.assertEqual(hr._get_multicast_interface(), expected)
            fake_sock.close.assert_called_once()

        err_sock = MagicMock()
        err_sock.connect.side_effect = OSError("Network is unreachable")
        with patch.object(hr.socket, 'socket', return_value=err_sock):
            self.assertIsNone(hr._get_multicast_interface())
        err_sock.close.assert_called_once()

    def test_receiver_waits_for_network_and_recovers_from_setup_error(self):
        import hermes_receiver as hr

        fake_shm, raw = self._make_fake_shm(hr)
        read_idx = self._make_fake_value(0)
        write_idx = self._make_fake_value(0)
        exit_flag = threading.Event()
        payload = b'\x5a' * hr.BLOCK_BYTES

        fake_sock = MagicMock()

        def fake_recv_into(view, nbytes):
            view[:nbytes] = payload
            exit_flag.set()
            return nbytes

        fake_sock.recv_into.side_effect = fake_recv_into

        interfaces = iter([None, "10.27.81.15", "10.27.81.15"])
        open_calls = []

        def fake_open(local_ip):
            open_calls.append(local_ip)
            if len(open_calls) == 1:
                raise OSError("ENODEV")
            return fake_sock, socket.inet_aton(hr.IP) + socket.inet_aton(local_ip)

        with patch.object(hr.shm, 'SharedMemory', return_value=fake_shm), \
             patch.object(hr.signal, 'signal'), \
             patch.object(hr.setproctitle, 'setproctitle'), \
             patch.object(hr, 'MULTICAST_INTERFACE', None), \
             patch.object(hr, 'RECONNECT_BACKOFF_INITIAL', 0.001), \
             patch.object(hr, 'RECONNECT_BACKOFF_MAX', 0.002), \
             patch.object(hr, '_get_multicast_interface', side_effect=lambda: next(interfaces)), \
             patch.object(hr, '_open_multicast_socket', side_effect=fake_open):
            hr.receiver_process("fake", read_idx, write_idx, exit_flag)

        self.assertEqual(open_calls, ["10.27.81.15", "10.27.81.15"])
        self.assertEqual(write_idx.value, 1)
        self.assertEqual(bytes(raw[:hr.BLOCK_BYTES]), payload)
        fake_sock.close.assert_called_once()
        fake_shm.close.assert_called_once()

    def test_receiver_rejoins_on_interface_change_and_socket_error(self):
        import hermes_receiver as hr

        fake_shm, _ = self._make_fake_shm(hr)
        read_idx = self._make_fake_value(0)
        write_idx = self._make_fake_value(0)
        exit_flag = threading.Event()

        sock1 = MagicMock()
        # Two timeouts trigger NET_CHECK_TICKS=2 -> interface changed
        sock1.recv_into.side_effect = [socket.timeout, socket.timeout]

        sock2 = MagicMock()
        # Simulate runtime OSError on recv_into -> triggers reconnect
        sock2.recv_into.side_effect = [OSError("ENETDOWN")]

        sock3 = MagicMock()

        def recv_and_exit(view, nbytes):
            exit_flag.set()
            return nbytes

        sock3.recv_into.side_effect = recv_and_exit

        sockets = iter([sock1, sock2, sock3])
        # Initial join: .10; idle check: None (dropped); next join: .20; after ENETDOWN: .20
        interfaces = iter(["10.27.81.10", None, "10.27.81.20", "10.27.81.20"])
        joined_ips = []

        def fake_open(local_ip):
            joined_ips.append(local_ip)
            return next(sockets), socket.inet_aton(hr.IP) + socket.inet_aton(local_ip)

        with patch.object(hr.shm, 'SharedMemory', return_value=fake_shm), \
             patch.object(hr.signal, 'signal'), \
             patch.object(hr.setproctitle, 'setproctitle'), \
             patch.object(hr, 'MULTICAST_INTERFACE', None), \
             patch.object(hr, 'NET_CHECK_TICKS', 2), \
             patch.object(hr, 'IGMP_REFRESH_TICKS', 100), \
             patch.object(hr, 'RECONNECT_BACKOFF_INITIAL', 0.001), \
             patch.object(hr, '_get_multicast_interface', side_effect=lambda: next(interfaces)), \
             patch.object(hr, '_open_multicast_socket', side_effect=fake_open):
            hr.receiver_process("fake", read_idx, write_idx, exit_flag)

        self.assertEqual(joined_ips, ["10.27.81.10", "10.27.81.20", "10.27.81.20"])
        self.assertEqual(write_idx.value, 1)
        sock1.close.assert_called_once()
        sock2.close.assert_called_once()
        sock3.close.assert_called_once()

    def test_receiver_rejoins_on_sleep_wake_clock_jump(self):
        import hermes_receiver as hr

        fake_shm, _ = self._make_fake_shm(hr)
        read_idx = self._make_fake_value(0)
        write_idx = self._make_fake_value(0)
        exit_flag = threading.Event()

        sock1 = MagicMock()
        sock1.recv_into.side_effect = [socket.timeout]

        sock2 = MagicMock()

        def recv_and_exit(view, nbytes):
            exit_flag.set()
            return nbytes

        sock2.recv_into.side_effect = recv_and_exit
        sockets = iter([sock1, sock2])
        open_count = 0

        def fake_open(local_ip):
            nonlocal open_count
            open_count += 1
            return next(sockets), socket.inet_aton(hr.IP) + socket.inet_aton(local_ip)

        # Wall clock jumps by 60s while monotonic advances only 0.5s
        wall_times = iter([1000.0, 1060.0, 1060.5])
        mono_times = iter([100.0, 100.5, 101.0])

        with patch.object(hr.shm, 'SharedMemory', return_value=fake_shm), \
             patch.object(hr.signal, 'signal'), \
             patch.object(hr.setproctitle, 'setproctitle'), \
             patch.object(hr, 'MULTICAST_INTERFACE', None), \
             patch.object(hr, '_get_multicast_interface', return_value="10.27.81.10"), \
             patch.object(hr, '_open_multicast_socket', side_effect=fake_open), \
             patch.object(hr.time, 'time', side_effect=lambda: next(wall_times)), \
             patch.object(hr.time, 'monotonic', side_effect=lambda: next(mono_times)):
            hr.receiver_process("fake", read_idx, write_idx, exit_flag)

        self.assertEqual(open_count, 2)
        sock1.close.assert_called_once()
        sock2.close.assert_called_once()

    def test_receiver_refreshes_igmp_while_idle(self):
        import hermes_receiver as hr

        fake_shm, _ = self._make_fake_shm(hr)
        read_idx = self._make_fake_value(0)
        write_idx = self._make_fake_value(0)
        exit_flag = threading.Event()

        sock = MagicMock()
        timeouts = 0

        def fake_recv(view, nbytes):
            nonlocal timeouts
            timeouts += 1
            if timeouts <= 4:
                raise socket.timeout
            exit_flag.set()
            return nbytes

        sock.recv_into.side_effect = fake_recv
        expected_mreq = socket.inet_aton(hr.IP) + socket.inet_aton("10.27.81.10")

        with patch.object(hr.shm, 'SharedMemory', return_value=fake_shm), \
             patch.object(hr.signal, 'signal'), \
             patch.object(hr.setproctitle, 'setproctitle'), \
             patch.object(hr, 'MULTICAST_INTERFACE', None), \
             patch.object(hr, 'NET_CHECK_TICKS', 2), \
             patch.object(hr, 'IGMP_REFRESH_TICKS', 4), \
             patch.object(hr, '_get_multicast_interface', return_value="10.27.81.10"), \
             patch.object(hr, '_open_multicast_socket', return_value=(sock, expected_mreq)):
            hr.receiver_process("fake", read_idx, write_idx, exit_flag)

        self.assertEqual(
            sock.setsockopt.call_args_list,
            [
                call(socket.IPPROTO_IP, socket.IP_DROP_MEMBERSHIP, expected_mreq),
                call(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, expected_mreq),
            ],
        )

    def test_http_helpers_catch_http_and_connection_errors(self):
        import hermes_receiver as hr

        for exc in (http.client.RemoteDisconnected("closed"), ConnectionResetError("reset")):
            with patch.object(hr, 'AIRPLAY_ID', 'Mac Studio'), \
                 patch.object(hr, 'CLIENT_ID', 'kitchen'), \
                 patch.object(hr.urllib.request, 'urlopen', side_effect=exc):
                self.assertFalse(hr.set_airplay_volume(60))
                self.assertFalse(hr.signal_ha(True))

    def test_duck_airplay_skips_unduck_if_duck_failed(self):
        import hermes_receiver as hr

        with patch.object(hr, 'DUCK_BACKEND', 'airplay'), \
             patch.object(hr, 'set_airplay_volume', return_value=False) as mock_set:
            with hr.duck_airplay() as state:
                self.assertFalse(state["ducked"])
            self.assertEqual(mock_set.call_args_list, [call(60)])
            self.assertTrue(state["restored"])

    def test_audio_ducker_retries_failed_restore_and_ha_stop(self):
        import hermes_receiver as hr

        duck_event = hr.BidirectionalEvent()
        fake_exit = threading.Event()
        entered = threading.Event()
        restored = threading.Event()

        airplay_calls = []
        ha_calls = []

        def fake_set_volume(level):
            airplay_calls.append(level)
            if level == 60:
                return True
            # First restore fails (network dropped mid-utterance), retry succeeds
            if airplay_calls.count(100) == 1:
                return False
            if ha_calls.count(False) >= 2:
                restored.set()
            return True

        def fake_ha(state):
            ha_calls.append(state)
            if state:
                entered.set()
                return True
            # First stop fails, retry succeeds
            if ha_calls.count(False) == 1:
                return False
            if airplay_calls.count(100) >= 2:
                restored.set()
            return True

        with patch.object(hr, 'DUCK_BACKEND', 'airplay'), \
             patch.object(hr, 'AIRPLAY_ID', 'Mac Studio'), \
             patch.object(hr, 'CLIENT_ID', 'kitchen'), \
             patch.object(hr, 'RESTORE_RETRY_INITIAL', 0.01), \
             patch.object(hr, 'RESTORE_RETRY_MAX', 0.02), \
             patch.object(hr, 'set_airplay_volume', side_effect=fake_set_volume), \
             patch.object(hr, 'signal_ha', side_effect=fake_ha), \
             patch.object(hr, 'exit_flag', fake_exit, create=True):
            t = threading.Thread(target=hr.audio_ducker, args=(duck_event,), daemon=True)
            t.start()
            duck_event.set()
            self.assertTrue(entered.wait(timeout=2))
            duck_event.clear()
            self.assertTrue(restored.wait(timeout=3))
            fake_exit.set()
            t.join(timeout=2)
            self.assertFalse(t.is_alive())

        self.assertEqual(airplay_calls, [60, 100, 100])
        self.assertEqual(ha_calls, [True, False, False])

    def _make_fake_pulsectl(self, streams=None, error=None):
        fake_mod = types.ModuleType('pulsectl')

        class FakePulseError(Exception):
            pass

        fake_mod.PulseError = FakePulseError
        volume_calls = []

        class FakePulse:
            def __init__(self, client_name):
                self.client_name = client_name

            def __enter__(self):
                if error is not None:
                    raise error
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def sink_input_list(self):
                return list(streams or [])

            def volume_set_all_chans(self, stream, vol):
                volume_calls.append((stream.index, round(vol, 4)))

        fake_mod.Pulse = FakePulse
        return fake_mod, volume_calls

    def test_fade_pipewire_matches_app_and_ramps_volume(self):
        import hermes_receiver as hr

        streams = [
            types.SimpleNamespace(
                index=103,
                proplist={"application.name": "PipeWire ALSA [python3.13]"},
            ),
            types.SimpleNamespace(
                index=451,
                proplist={"application.name": "PipeWire ALSA [shairport-sync]"},
            ),
        ]
        fake_pulsectl, volume_calls = self._make_fake_pulsectl(streams=streams)

        with patch.dict(sys.modules, {'pulsectl': fake_pulsectl}), \
             patch.object(hr.time, 'sleep') as mock_sleep:
            self.assertTrue(hr.fade_pipewire(100, 60, duration=0.4, steps=4))

        self.assertEqual(
            volume_calls,
            [(451, 0.9), (451, 0.8), (451, 0.7), (451, 0.6)],
        )
        self.assertEqual(mock_sleep.call_count, 3)

        volume_calls.clear()
        with patch.dict(sys.modules, {'pulsectl': fake_pulsectl}), \
             patch.object(hr.time, 'sleep') as mock_sleep:
            self.assertTrue(hr.fade_pipewire(100, 60, duration=0, steps=0))
        self.assertEqual(volume_calls, [(451, 0.6)])
        mock_sleep.assert_not_called()

    def test_fade_pipewire_no_match_missing_library_and_pulse_error(self):
        import hermes_receiver as hr

        fake_empty, volume_calls = self._make_fake_pulsectl(streams=[])
        with patch.dict(sys.modules, {'pulsectl': fake_empty}):
            self.assertFalse(hr.fade_pipewire(100, 60))
        self.assertEqual(volume_calls, [])

        with patch.dict(sys.modules, {'pulsectl': None}):
            self.assertFalse(hr.fade_pipewire(100, 60))

        fake_err, _ = self._make_fake_pulsectl()
        fake_err_with_exc, _ = self._make_fake_pulsectl(error=fake_err.PulseError("disconnected"))
        fake_err_with_exc.PulseError = fake_err.PulseError
        with patch.dict(sys.modules, {'pulsectl': fake_err_with_exc}):
            self.assertFalse(hr.fade_pipewire(100, 60))

    def test_duck_airplay_pipewire_default_and_custom_device(self):
        import hermes_receiver as hr

        with patch.object(hr, 'DUCK_BACKEND', 'pipewire'), \
             patch.object(hr, 'DUCK_DEVICE', None), \
             patch.object(hr, 'fade_pipewire', return_value=True) as mock_pw, \
             patch.object(hr, 'set_airplay_volume') as mock_http, \
             patch.object(hr, 'fade_airplay') as mock_alsa:
            with hr.duck_airplay() as state:
                self.assertTrue(state["ducked"])
            self.assertTrue(state["restored"])
            self.assertEqual(
                mock_pw.call_args_list,
                [
                    call(100, 60, duration=0.3, app_name='PipeWire ALSA [shairport-sync]'),
                    call(60, 100, duration=0.6, app_name='PipeWire ALSA [shairport-sync]'),
                ],
            )
            mock_http.assert_not_called()
            mock_alsa.assert_not_called()

        with patch.object(hr, 'DUCK_BACKEND', 'pipewire'), \
             patch.object(hr, 'DUCK_DEVICE', 'Spotify'), \
             patch.object(hr, 'fade_pipewire', return_value=True) as mock_pw:
            with self.assertRaises(ValueError):
                with hr.duck_airplay():
                    raise ValueError("interrupted")
            self.assertEqual(
                mock_pw.call_args_list,
                [
                    call(100, 60, duration=0.3, app_name='Spotify'),
                    call(60, 100, duration=0.6, app_name='Spotify'),
                ],
            )

        with patch.object(hr, 'DUCK_BACKEND', 'pipewire'), \
             patch.object(hr, 'fade_pipewire', return_value=False) as mock_pw:
            with hr.duck_airplay() as state:
                self.assertFalse(state["ducked"])
            self.assertEqual(mock_pw.call_count, 1)
            self.assertTrue(state["restored"])

    def test_audio_ducker_retries_failed_pipewire_restore(self):
        import hermes_receiver as hr

        duck_event = hr.BidirectionalEvent()
        fake_exit = threading.Event()
        entered = threading.Event()
        restored = threading.Event()
        pw_calls = []

        def fake_pw(start, end, duration=0.4, steps=16, app_name='PipeWire ALSA [shairport-sync]'):
            pw_calls.append((start, end, duration, app_name))
            if end == 60:
                return True
            if sum(1 for _, e, _, _ in pw_calls if e == 100) == 1:
                return False
            restored.set()
            return True

        def fake_ha(state):
            if state:
                entered.set()
            return True

        with patch.object(hr, 'DUCK_BACKEND', 'pipewire'), \
             patch.object(hr, 'DUCK_DEVICE', None), \
             patch.object(hr, 'RESTORE_RETRY_INITIAL', 0.01), \
             patch.object(hr, 'RESTORE_RETRY_MAX', 0.02), \
             patch.object(hr, 'fade_pipewire', side_effect=fake_pw), \
             patch.object(hr, 'set_airplay_volume') as mock_http, \
             patch.object(hr, 'signal_ha', side_effect=fake_ha), \
             patch.object(hr, 'exit_flag', fake_exit, create=True):
            t = threading.Thread(target=hr.audio_ducker, args=(duck_event,), daemon=True)
            t.start()
            duck_event.set()
            self.assertTrue(entered.wait(timeout=2))
            duck_event.clear()
            self.assertTrue(restored.wait(timeout=3))
            fake_exit.set()
            t.join(timeout=2)
            self.assertFalse(t.is_alive())

        self.assertEqual(
            pw_calls,
            [
                (100, 60, 0.3, 'PipeWire ALSA [shairport-sync]'),
                (60, 100, 0.6, 'PipeWire ALSA [shairport-sync]'),
                (60, 100, 0.6, 'PipeWire ALSA [shairport-sync]'),
            ],
        )
        mock_http.assert_not_called()

    def test_set_airplay_volume_uses_mlxollama_endpoint(self):
        import hermes_receiver as hr
        captured = {}

        class _FakeResponse:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def fake_urlopen(req, timeout=None):
            captured["url"] = req.full_url
            captured["method"] = req.get_method()
            captured["data"] = req.data
            captured["content_type"] = req.get_header("Content-type")
            return _FakeResponse()

        with patch.object(hr, 'AIRPLAY_ID', 'Israel’s Mac Studio'), \
             patch.object(hr, 'AIRPLAY_API_URL', 'http://10.27.81.2:11434'), \
             patch.object(hr.urllib.request, 'urlopen', side_effect=fake_urlopen):
            self.assertTrue(hr.set_airplay_volume(60))

        self.assertEqual(
            captured["url"],
            "http://10.27.81.2:11434/airplay_devices/Israel%E2%80%99s%20Mac%20Studio/volume",
        )
        self.assertEqual(captured["method"], "PUT")
        self.assertEqual(captured["data"], b"level=60")
        self.assertEqual(captured["content_type"], "application/x-www-form-urlencoded")

if __name__ == '__main__':
    unittest.main()
