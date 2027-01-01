"""Select an available Cycles accelerator inside the job's allocated device set."""
import bpy


def configure(scene):
    scene.cycles.device = 'CPU'
    try:
        preferences = bpy.context.preferences.addons['cycles'].preferences
    except (AttributeError, KeyError):
        return {'backend': 'CPU', 'devices': []}
    for backend in ('OPTIX', 'CUDA'):
        try:
            preferences.compute_device_type = backend
            refresh = getattr(preferences, 'refresh_devices', None) or preferences.get_devices
            refresh()
            usable = [device for device in preferences.devices if device.type == backend]
            for device in preferences.devices:
                device.use = device in usable
            if usable:
                scene.cycles.device = 'GPU'
                return {'backend': backend, 'devices': [device.name for device in usable]}
        except Exception as error:
            print(f'Cycles {backend} unavailable: {error}', flush=True)
    return {'backend': 'CPU', 'devices': []}
