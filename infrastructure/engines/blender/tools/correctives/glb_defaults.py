"""Clear corrective morph defaults while retaining authored animation curves."""
import json
import struct


def clear_defaults(path, prefix):
    with open(path, 'rb') as handle:
        data = handle.read()
    if len(data) < 20 or data[:4] != b'glTF' or struct.unpack_from('<I', data, 4)[0] != 2:
        raise ValueError('Corrective output is not a glTF 2.0 binary')
    length, kind = struct.unpack_from('<II', data, 12)
    if kind != 0x4e4f534a or 20 + length > len(data):
        raise ValueError('Corrective output has an invalid JSON chunk')
    document = json.loads(data[20:20 + length])
    count = 0
    for mesh in document.get('meshes', []):
        names = (mesh.get('extras') or {}).get('targetNames', [])
        for index, name in enumerate(names):
            if name.startswith(prefix):
                count += 1
                if mesh.get('weights') and index < len(mesh['weights']):
                    mesh['weights'][index] = 0.0
    for node in document.get('nodes', []):
        if node.get('mesh') is None or not node.get('weights'):
            continue
        mesh = document['meshes'][node['mesh']]
        for index, name in enumerate((mesh.get('extras') or {}).get('targetNames', [])):
            if name.startswith(prefix) and index < len(node['weights']):
                node['weights'][index] = 0.0
    if not count:
        raise ValueError(f'Corrective output has no {prefix} morph targets')
    encoded = json.dumps(document, separators=(',', ':')).encode('utf-8')
    encoded += b' ' * (-len(encoded) % 4)
    tail = data[20 + length:]
    with open(path, 'wb') as handle:
        handle.write(struct.pack('<4sII', b'glTF', 2, 20 + len(encoded) + len(tail)))
        handle.write(struct.pack('<II', len(encoded), 0x4e4f534a))
        handle.write(encoded)
        handle.write(tail)
    return count
