"""Merge named facial weights into a GLB while preserving original body buffers."""
import bisect
import json
import struct


def compose(source, curves, destination):
    raw = open(source, 'rb').read()
    if raw[:4] != b'glTF' or struct.unpack_from('<I', raw, 4)[0] != 2:
        raise ValueError('Facial cues require a glTF 2.0 binary')
    size, kind = struct.unpack_from('<II', raw, 12)
    if kind != 0x4e4f534a:
        raise ValueError('GLB JSON chunk is missing')
    gltf = json.loads(raw[20:20 + size])
    at = 20 + size
    length, kind = struct.unpack_from('<II', raw, at)
    if kind != 0x004e4942 or at + 8 + length != len(raw):
        raise ValueError('GLB must have one binary chunk')
    binary = bytearray(raw[at + 8:])
    if len(gltf.get('buffers', [])) != 1 or gltf['buffers'][0].get('uri'):
        raise ValueError('External or multiple GLB buffers are unsupported')
    names, frames, fps = curves['names'], curves['frames'], float(curves['fps'])
    if not names or not frames or fps <= 0 or any(len(frame) != len(names) for frame in frames):
        raise ValueError('Invalid facial curve payload')
    animations = gltf.get('animations', [])
    if len(animations) != 1:
        raise ValueError('Facial cues require exactly one body animation')
    animation = animations[0]
    cue_times = [i / fps for i in range(len(frames))]
    nodes = gltf.get('nodes', [])
    meshes = gltf.get('meshes', [])
    found = set()

    def read(index):
        accessor = gltf['accessors'][index]
        if accessor.get('componentType') != 5126 or accessor.get('type') != 'SCALAR' or 'sparse' in accessor:
            raise ValueError('Only scalar float animation accessors are supported')
        view = gltf['bufferViews'][accessor['bufferView']]
        if view.get('buffer', 0) != 0 or view.get('byteStride', 4) != 4:
            raise ValueError('Unsupported animation buffer layout')
        offset = view.get('byteOffset', 0) + accessor.get('byteOffset', 0)
        return list(struct.unpack_from('<' + 'f' * accessor['count'], binary, offset))

    def append(values, times=False):
        while len(binary) % 4:
            binary.append(0)
        offset = len(binary)
        binary.extend(struct.pack('<' + 'f' * len(values), *values))
        view = len(gltf.setdefault('bufferViews', []))
        gltf['bufferViews'].append({'buffer': 0, 'byteOffset': offset, 'byteLength': len(values) * 4})
        index = len(gltf.setdefault('accessors', []))
        accessor = {'bufferView': view, 'componentType': 5126, 'count': len(values), 'type': 'SCALAR'}
        if times:
            accessor.update({'min': [min(values)], 'max': [max(values)]})
        gltf['accessors'].append(accessor)
        return index

    def interpolate(times, values, time):
        right = bisect.bisect_right(times, time)
        if right == 0:
            return values[0]
        if right >= len(times):
            return values[-1]
        left = right - 1
        t = (time - times[left]) / (times[right] - times[left])
        return values[left] * (1 - t) + values[right] * t

    duration = max((max(read(sampler['input'])) for sampler in animation['samplers']), default=0)
    if cue_times[-1] > duration + 1 / fps + 1e-4:
        raise ValueError('Facial cues extend beyond the body clip')
    if cue_times[-1] > duration + 1e-4:
        # An N-frame clip at fps covers N/fps seconds, while its final sample
        # lies at (N-1)/fps. End the cue at that sample without extending motion.
        row = [interpolate(cue_times, [frame[i] for frame in frames], duration) for i in range(len(names))]
        keep = bisect.bisect_left(cue_times, duration - 1e-4)
        cue_times = cue_times[:keep] + [duration]
        frames = frames[:keep] + [row]

    for node_index, node in enumerate(nodes):
        mesh_index = node.get('mesh')
        if mesh_index is None:
            continue
        mesh = meshes[mesh_index]
        targets = mesh.get('extras', {}).get('targetNames', [])
        matched = [(i, targets.index(name)) for i, name in enumerate(names) if name in targets]
        if not matched:
            continue
        found.update(names[i] for i, _ in matched)
        channels = [c for c in animation['channels'] if c['target'].get('node') == node_index and c['target'].get('path') == 'weights']
        if len(channels) > 1:
            raise ValueError('Multiple morph animation channels for one node')
        channel = channels[0] if channels else None
        if channel:
            sampler = animation['samplers'][channel['sampler']]
            if sampler.get('interpolation', 'LINEAR') != 'LINEAR':
                raise ValueError('Nonlinear source morph interpolation cannot be safely merged')
            old_times, old = read(sampler['input']), read(sampler['output'])
            if len(old) != len(old_times) * len(targets):
                raise ValueError('Source morph animation has an invalid size')
            if cue_times[-1] > old_times[-1] + 1e-4:
                raise ValueError('Facial cues extend beyond the body clip')
            old_values = [[old[row * len(targets) + column] for row in range(len(old_times))] for column in range(len(targets))]
            if any(any(abs(value) > 1e-7 for value in old_values[target]) for _, target in matched):
                raise ValueError('Facial cues would overwrite an existing nonzero channel')
            times = sorted(set(old_times + cue_times))
        else:
            defaults = node.get('weights', mesh.get('weights', [0] * len(targets)))
            old_times, old_values, times = [0, cue_times[-1]], [[v, v] for v in defaults], cue_times
        values = []
        for time in times:
            row = [interpolate(old_times, column, time) for column in old_values]
            for cue_index, target_index in matched:
                row[target_index] = interpolate(cue_times, [frame[cue_index] for frame in frames], time)
            values.extend(row)
        sampler = {'input': append(times, True), 'output': append(values), 'interpolation': 'LINEAR'}
        sampler_index = len(animation['samplers'])
        animation['samplers'].append(sampler)
        if channel:
            channel['sampler'] = sampler_index
        else:
            animation['channels'].append({'sampler': sampler_index, 'target': {'node': node_index, 'path': 'weights'}})
    if found != set(names):
        raise ValueError('Face lacks cue targets: ' + ', '.join(sorted(set(names) - found)))
    gltf['buffers'][0]['byteLength'] = len(binary)
    encoded = json.dumps(gltf, separators=(',', ':')).encode()
    encoded += b' ' * (-len(encoded) % 4)
    binary.extend(b'\0' * (-len(binary) % 4))
    with open(destination, 'wb') as out:
        out.write(struct.pack('<4sII', b'glTF', 2, 20 + len(encoded) + 8 + len(binary)))
        out.write(struct.pack('<II', len(encoded), 0x4e4f534a))
        out.write(encoded)
        out.write(struct.pack('<II', len(binary), 0x004e4942))
        out.write(binary)
    return {'channels': names, 'frames': len(frames), 'fps': fps}
