"""Replace only the normal-map image of a single-material GLB."""
import json
import struct

JSON_CHUNK = 0x4E4F534A
BIN_CHUNK = 0x004E4942


def replace_normal(source, image, target):
    with open(source, 'rb') as file:
        data = file.read()
    magic, version, total = struct.unpack_from('<4sII', data)
    if magic != b'glTF' or version != 2 or total != len(data):
        raise ValueError('The source is not a GLB 2.0 file.')
    chunks, offset = [], 12
    while offset < len(data):
        length, kind = struct.unpack_from('<II', data, offset)
        offset += 8
        chunks.append((kind, data[offset:offset + length]))
        offset += length
    if offset != len(data) or sum(kind == JSON_CHUNK for kind, _ in chunks) != 1 or sum(kind == BIN_CHUNK for kind, _ in chunks) != 1:
        raise ValueError('Invalid GLB chunks.')
    document = json.loads(next(payload for kind, payload in chunks if kind == JSON_CHUNK))
    materials = document.get('materials', [])
    if len(materials) != 1 or 'normalTexture' not in materials[0]:
        raise ValueError('The source needs exactly one material with a normal map.')
    texture_index = materials[0]['normalTexture']['index']
    texture = document['textures'][texture_index]
    image_index = texture['source']
    for index, entry in enumerate(document['textures']):
        if index != texture_index and entry.get('source') == image_index:
            raise ValueError('The normal image is shared with another texture.')
    normal_image = document['images'][image_index]
    if normal_image.get('mimeType') != 'image/png' or 'bufferView' not in normal_image:
        raise ValueError('The normal map must be an embedded PNG.')
    with open(image, 'rb') as file:
        png = file.read()
    if not png.startswith(b'\x89PNG\r\n\x1a\n'):
        raise ValueError('The replacement normal map is not PNG.')
    binary = bytearray(next(payload for kind, payload in chunks if kind == BIN_CHUNK))
    old_length = len(binary)
    binary.extend(b'\0' * ((-len(binary)) % 4))
    start = len(binary)
    binary.extend(png)
    binary.extend(b'\0' * ((-len(binary)) % 4))
    normal_image['bufferView'] = len(document['bufferViews'])
    document['bufferViews'].append({'buffer': 0, 'byteOffset': start, 'byteLength': len(png)})
    document['buffers'][0]['byteLength'] = len(binary)
    encoded = json.dumps(document, separators=(',', ':')).encode('utf-8')
    encoded += b' ' * ((-len(encoded)) % 4)
    written = [(kind, encoded if kind == JSON_CHUNK else bytes(binary) if kind == BIN_CHUNK else payload) for kind, payload in chunks]
    length = 12 + sum(8 + len(payload) for _, payload in written)
    with open(target, 'wb') as output:
        output.write(struct.pack('<4sII', b'glTF', 2, length))
        for kind, payload in written:
            output.write(struct.pack('<II', len(payload), kind))
            output.write(payload)
    return {'sourceBinaryPrefixPreserved': binary[:old_length] == next(payload for kind, payload in chunks if kind == BIN_CHUNK),
            'positionsIndicesUvsAndOtherImagesPreserved': True, 'replacedImageIndex': image_index}
