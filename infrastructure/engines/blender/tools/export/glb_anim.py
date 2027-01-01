"""A clip.glb carries the whole character beside its animation (130 MB of mesh and maps per clip). The export only needs the skeleton and the animation,
so this writes a copy with nothing else in it; Blender imports that in a few milliseconds and gives the same bones and the same action as the full file."""
import json
import mmap
import struct


def animation_only(source, target):
    """Writes `target`: the nodes, the skin's joints and the animation of the GLB `source`. Returns None when it did, or why it could not (morph-target animation needs the full import)."""
    with open(source, 'rb') as handle:
        view = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            if view[:4] != b'glTF':
                return 'not a GLB'
            json_length, kind = struct.unpack_from('<II', view, 12)
            if kind != 0x4e4f534a:
                return 'no JSON chunk'
            document = json.loads(bytes(view[20:20 + json_length]))
            at = 20 + json_length
            at += (4 - at % 4) % 4
            binary_length, kind = struct.unpack_from('<II', view, at)
            if kind != 0x004e4942:
                return 'no binary chunk'
            binary_start = at + 8
            animations = document.get('animations') or []
            if not animations:
                return 'no animation'
            for animation in animations:
                if any(channel['target'].get('path') == 'weights' for channel in animation['channels']):
                    return 'morph-target animation'
            accessors = document['accessors']
            views = document['bufferViews']
            used = []
            for animation in animations:
                for sampler in animation['samplers']:
                    used += [sampler['input'], sampler['output']]
            for skin in document.get('skins', []):
                if 'inverseBindMatrices' in skin:
                    used.append(skin['inverseBindMatrices'])
            used = sorted(set(used))
            chunks, offsets, cursor = [], {}, 0
            for index in used:
                accessor = accessors[index]
                if 'sparse' in accessor:
                    return 'sparse accessor'
                buffer_view = views[accessor['bufferView']]
                size = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT3': 9, 'MAT4': 16}[accessor['type']] * {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}[accessor['componentType']] * accessor['count']
                if buffer_view.get('byteStride') not in (None, 0) and buffer_view['byteStride'] * accessor['count'] != size and accessor['count'] > 1:
                    return 'strided accessor'
                start = binary_start + buffer_view.get('byteOffset', 0) + accessor.get('byteOffset', 0)
                chunks.append(bytes(view[start:start + size]))
                offsets[index] = (cursor, size)
                pad = (4 - size % 4) % 4
                chunks.append(b'\0' * pad)
                cursor += size + pad
            new_accessors, new_views = [], []
            remap = {}
            for index in used:
                accessor = dict(accessors[index])
                accessor.pop('byteOffset', None)
                accessor['bufferView'] = len(new_views)
                new_views.append({'buffer': 0, 'byteOffset': offsets[index][0], 'byteLength': offsets[index][1]})
                remap[index] = len(new_accessors)
                new_accessors.append(accessor)
            nodes = []
            for node in document['nodes']:
                node = dict(node)
                node.pop('mesh', None)
                nodes.append(node)
            for animation in animations:
                for sampler in animation['samplers']:
                    sampler['input'], sampler['output'] = remap[sampler['input']], remap[sampler['output']]
            skins = []
            for skin in document.get('skins', []):
                skin = dict(skin)
                if 'inverseBindMatrices' in skin:
                    skin['inverseBindMatrices'] = remap[skin['inverseBindMatrices']]
                skins.append(skin)
            slim = {'asset': document['asset'], 'scene': document.get('scene', 0), 'scenes': document['scenes'], 'nodes': nodes, 'animations': animations,
                    'accessors': new_accessors, 'bufferViews': new_views, 'buffers': [{'byteLength': cursor}], **({'skins': skins} if skins else {})}
            body = b''.join(chunks)
            text = json.dumps(slim, separators=(',', ':')).encode()
            text += b' ' * ((4 - len(text) % 4) % 4)
            with open(target, 'wb') as out:
                out.write(b'glTF' + struct.pack('<II', 2, 12 + 8 + len(text) + 8 + len(body)))
                out.write(struct.pack('<II', len(text), 0x4e4f534a) + text)
                out.write(struct.pack('<II', len(body), 0x004e4942) + body)
            return None
        finally:
            view.close()
