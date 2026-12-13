import array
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

if __name__ == '__main__':
    unittest.main()
