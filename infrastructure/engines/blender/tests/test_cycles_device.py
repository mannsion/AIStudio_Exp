"""Cycles selection without a GPU or a live engine service."""
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, '/engine')
import cycles_device


class FakePreferences:
    def __init__(self, gpu):
        self.devices = [SimpleNamespace(type='CPU', name='CPU', use=True)]
        if gpu:
            self.devices.extend([SimpleNamespace(type='OPTIX', name='Allocated GPU', use=False)])
        self.compute_device_type = ''

    def refresh_devices(self):
        pass


class DeviceTests(unittest.TestCase):
    def test_prefer_allocated_optix(self):
        prefs = FakePreferences(True)
        cycles_device.bpy = SimpleNamespace(context=SimpleNamespace(preferences=SimpleNamespace(addons={'cycles': SimpleNamespace(preferences=prefs)})))
        scene = SimpleNamespace(cycles=SimpleNamespace(device='CPU'))
        result = cycles_device.configure(scene)
        self.assertEqual(result, {'backend': 'OPTIX', 'devices': ['Allocated GPU']})
        self.assertEqual(scene.cycles.device, 'GPU')
        self.assertFalse(prefs.devices[0].use)

    def test_fallback_when_no_accelerator(self):
        prefs = FakePreferences(False)
        cycles_device.bpy = SimpleNamespace(context=SimpleNamespace(preferences=SimpleNamespace(addons={'cycles': SimpleNamespace(preferences=prefs)})))
        scene = SimpleNamespace(cycles=SimpleNamespace(device='GPU'))
        self.assertEqual(cycles_device.configure(scene), {'backend': 'CPU', 'devices': []})
        self.assertEqual(scene.cycles.device, 'CPU')


if __name__ == '__main__':
    unittest.main(argv=[__file__])
