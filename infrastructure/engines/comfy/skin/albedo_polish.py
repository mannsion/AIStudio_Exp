"""Prepare an upper-body atlas mask and replace only its body albedo image."""
import copy
import hashlib
import io
import json
import struct

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def read_glb(path):
    with open(path,'rb') as stream:data=stream.read()
    magic,version,total=struct.unpack_from('<4sII',data)
    if magic!=b'glTF' or version!=2 or total!=len(data):raise ValueError('Expected GLB 2.0.')
    length,kind=struct.unpack_from('<II',data,12)
    if kind!=0x4e4f534a:raise ValueError('Missing GLB JSON.')
    document=json.loads(data[20:20+length]);offset=20+length;length,kind=struct.unpack_from('<II',data,offset)
    if len(document.get('meshes',[]))!=1 or len(document.get('buffers',[]))!=1 or any(any(k in node for k in ('matrix','translation','rotation','scale','skin')) for node in document.get('nodes',[])):
        raise ValueError('Expected one untransformed static mesh and one binary buffer.')
    if document.get('extensionsUsed') or document.get('extensionsRequired'):
        raise ValueError('GLB extensions are not supported by this bounded polish.')
    if kind!=0x004e4942 or offset+8+length!=len(data):raise ValueError('Expected one GLB binary buffer.')
    return document,bytearray(data[offset+8:])


def array(doc,binary,index,columns):
    a=doc['accessors'][index];view=doc['bufferViews'][a['bufferView']];types={5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}
    if a.get('sparse') or a['componentType'] not in types:raise ValueError('Unsupported accessor.')
    dtype=np.dtype(types[a['componentType']]);stride=view.get('byteStride',columns*dtype.itemsize);offset=view.get('byteOffset',0)+a.get('byteOffset',0)
    if view.get('buffer',0)!=0 or stride<columns*dtype.itemsize or a['count']<0 or offset<0 or offset>len(binary) or (a['count'] and offset+(a['count']-1)*stride+columns*dtype.itemsize>len(binary)):raise ValueError('Invalid accessor range.')
    if a['count']==0:return np.empty((0,columns),dtype=dtype)
    return np.ndarray((a['count'],columns),dtype=dtype,buffer=binary,offset=offset,strides=(stride,dtype.itemsize))


def texture_image(doc,binary,material):
    info=material.get('pbrMetallicRoughness',{}).get('baseColorTexture')
    if not info:return None,None
    if info.get('texCoord',0)!=0 or info.get('extensions'):raise ValueError('Body albedo requires untransformed UV0.')
    texture=doc['textures'][info['index']];image=doc['images'][texture['source']];view=doc['bufferViews'][image['bufferView']];offset=view.get('byteOffset',0)
    if texture.get('extensions') or image.get('mimeType')!='image/png' or view.get('buffer',0)!=0:raise ValueError('Expected an embedded PNG body atlas.')
    return texture['source'],bytes(binary[offset:offset+view['byteLength']])


def prepare(source, mesh_path, albedo_path, mask_path):
    import trimesh
    doc,binary=read_glb(source);primitives=doc['meshes'][0]['primitives'];base_material=doc['materials'][primitives[0]['material']]
    image_index,raw=texture_image(doc,binary,base_material)
    if image_index is None:raise ValueError('Source body albedo is missing.')
    matching=[];body_images=set()
    for index,material in enumerate(doc['materials']):
        candidate_image,payload=texture_image(doc,binary,material)
        if payload==raw:
            matching.append(index);body_images.add(candidate_image)
    if not matching:raise ValueError('No body material uses the selected body atlas.')
    for material in doc['materials']:
        pbr=material.get('pbrMetallicRoughness',{})
        for entry in (pbr.get('metallicRoughnessTexture'),material.get('normalTexture'),material.get('occlusionTexture'),material.get('emissiveTexture')):
            if entry and doc['textures'][entry['index']].get('source') in body_images:
                raise ValueError('A non-albedo texture shares the body albedo image.')
    positions=[];uvs=[];faces=[];skipped_empty=0
    for primitive in primitives:
        if primitive.get('material') not in matching:continue
        if doc['accessors'][primitive['indices']]['count']==0:
            skipped_empty+=1;continue
        attrs=primitive['attributes'];p=array(doc,binary,attrs['POSITION'],3).copy();uv=array(doc,binary,attrs['TEXCOORD_0'],2).copy();uv[:,1]=1-uv[:,1]
        indices=array(doc,binary,primitive['indices'],1).reshape(-1,3).astype(np.int64).copy();faces.append(indices+sum(map(len,positions)));positions.append(p);uvs.append(uv)
    if not faces:raise ValueError('No body primitives share the selected atlas.')
    points=np.concatenate(positions);uv=np.concatenate(uvs);triangles=np.concatenate(faces)
    low,high=points.min(0),points.max(0);height=float(high[1]-low[1]);center=float((low[0]+high[0])/2)
    xyz=points[triangles];chosen=(xyz[:,:,1]>=high[1]-.34*height).all(axis=1)&(np.abs(xyz[:,:,0]-center)<=.20*height).all(axis=1)
    if not chosen.any():raise ValueError('No upper-body triangles were found.')
    Image.MAX_IMAGE_PIXELS=None
    with Image.open(io.BytesIO(raw)) as image:
        if image.width!=image.height or image.width<1024:raise ValueError('Expected a square body atlas.')
        size=image.width
    target=Image.new('L',(size,size),0);protected=Image.new('L',(size,size),0);draw_target=ImageDraw.Draw(target);draw_other=ImageDraw.Draw(protected)
    for triangle,selected in zip(uv[triangles],chosen):
        polygon=[(float(u)*size,(1-float(v))*size) for u,v in triangle]
        (draw_target if selected else draw_other).polygon(polygon,fill=255)
    target_pixels=np.asarray(target,dtype=np.uint8)>0
    mask=np.asarray(target.filter(ImageFilter.GaussianBlur(12)),dtype=np.uint8).copy();other=np.asarray(protected,dtype=np.uint8)>0;mask[other|~target_pixels]=0
    if not mask.any():raise ValueError('Upper-body UV mask is empty after protecting other charts.')
    Image.fromarray(mask,'L').save(mask_path,compress_level=4)
    with open(albedo_path,'wb') as out:out.write(raw)
    mesh=trimesh.Trimesh(vertices=points,faces=triangles,process=False);mesh.visual=trimesh.visual.TextureVisuals(uv=uv)
    return mesh,{'atlasSize':size,'bodyMaterials':matching,'bodyPrimitives':sum(p.get('material') in matching for p in primitives)-skipped_empty,'emptyBodyPrimitivesSkipped':skipped_empty,'totalPrimitives':len(primitives),'selectedFaces':int(chosen.sum()),'protectedOtherTexels':int(other.sum()),'maskTexels':int((mask>0).sum()),'maskBoundsPixels':[int(np.nonzero(mask)[1].min()),int(np.nonzero(mask)[0].min()),int(np.nonzero(mask)[1].max()),int(np.nonzero(mask)[0].max())],'bodyImageIndices':sorted(body_images),'selectedWorldYMin':float(xyz[chosen,:,1].min()),'selectedWorldYMax':float(xyz[chosen,:,1].max()),'bodyYMin':float(low[1]),'bodyYMax':float(high[1]),'heightFractionStart':.66,'lateralHalfWidthBodyHeights':.20}


def composite(original_path, painted_path, mask_path, output_path):
    """Apply only a bounded low-frequency correction within isolated UV/color regions."""
    from scipy import ndimage
    Image.MAX_IMAGE_PIXELS=None
    original=np.asarray(Image.open(original_path).convert('RGB'),dtype=np.uint8)
    painted=np.asarray(Image.open(painted_path).convert('RGB').resize((original.shape[1],original.shape[0]),Image.Resampling.BICUBIC),dtype=np.uint8)
    mask=np.asarray(Image.open(mask_path).convert('L'),dtype=np.uint8)
    if mask.shape!=original.shape[:2]:raise ValueError('Polish mask does not match the source atlas.')
    radius=max(2.,original.shape[0]/512.)
    out=original.copy();valid=mask>0
    # Separate dark cloth/feature texels from lighter skin, then isolate connected UV regions.
    brightness=original.astype(np.float32).mean(axis=2)/255
    processed=skipped=capped=0
    for dark in (False,True):
        labels,count=ndimage.label(valid & ((brightness<.30)==dark),structure=np.ones((3,3),dtype=np.uint8))
        for number,box in enumerate(ndimage.find_objects(labels),1):
            if box is None:continue
            core=labels[box]==number
            if int(core.sum())<64:
                skipped+=int(core.sum());continue
            pad=int(np.ceil(radius*3));y0=max(0,box[0].start-pad);y1=min(mask.shape[0],box[0].stop+pad);x0=max(0,box[1].start-pad);x1=min(mask.shape[1],box[1].stop+pad)
            region=(slice(y0,y1),slice(x0,x1));owner=labels[region]==number
            denominator=ndimage.gaussian_filter(owner.astype(np.float32),sigma=radius,mode='constant')
            denominator=np.maximum(denominator,1e-8)
            weight=mask[region].astype(np.float32)/255
            for channel in range(3):
                base=original[region+(channel,)].astype(np.float32)
                proposal=painted[region+(channel,)].astype(np.float32)
                base_low=ndimage.gaussian_filter(base*owner,sigma=radius,mode='constant')/denominator
                proposal_low=ndimage.gaussian_filter(proposal*owner,sigma=radius,mode='constant')/denominator
                raw=proposal_low-base_low;capped+=int(np.count_nonzero(owner & (np.abs(raw)>20)))
                corrected=np.clip(base+np.clip(raw,-20,20)*weight,0,255)
                target=out[region+(channel,)];target[owner]=np.rint(corrected[owner]).astype(np.uint8)
            processed+=int(owner.sum())
    if not np.array_equal(out[~valid],original[~valid]):raise RuntimeError('An unmasked albedo texel changed.')
    Image.fromarray(out).save(output_path,compress_level=4)
    return {'changedPixels':int(np.any(out!=original,axis=2).sum()),'unmaskedPixelsChanged':0,
            'correctionSigmaPixels':radius,'maximumChannelCorrection':20,'cappedChannelSamples':capped,
            'processedMaskPixels':processed,'smallComponentPixelsSkipped':skipped,
            'filtering':'normalized convolution within connected UV and dark/light regions; original high-frequency residual retained',
            'ownershipLimitation':'touching target charts can form one connected region; non-target charts are protected'}


def replace_body_albedo(source, albedo_path, target, body_image_indices):
    doc,binary=read_glb(source)
    with open(albedo_path,'rb') as stream:new_png=stream.read()
    if not new_png.startswith(b'\x89PNG\r\n\x1a\n'):raise ValueError('Replacement body albedo is not PNG.')
    # Keep only referenced images, and deduplicate byte-identical ones, while retaining every referenced byte.
    infos=[]
    for material in doc['materials']:
        if material.get('extensions'):raise ValueError('Unsupported material extension.')
        pbr=material.get('pbrMetallicRoughness',{})
        infos.extend(x for x in (pbr.get('baseColorTexture'),pbr.get('metallicRoughnessTexture'),material.get('normalTexture'),material.get('occlusionTexture'),material.get('emissiveTexture')) if x)
    used=sorted({x['index'] for x in infos});mapping={v:i for i,v in enumerate(used)};textures=[copy.deepcopy(doc['textures'][i]) for i in used]
    for info in infos:info['index']=mapping[info['index']]
    images=[];image_mapping={};dedup={};payloads={}
    for texture in textures:
        if texture.get('extensions') or 'source' not in texture:raise ValueError('Unsupported texture source.')
        old=texture['source']
        if old not in image_mapping:
            image=doc['images'][old];view=doc['bufferViews'][image['bufferView']];start=view.get('byteOffset',0)
            payload=new_png if old in body_image_indices else bytes(binary[start:start+view['byteLength']])
            key=(image.get('mimeType'),hashlib.sha256(payload).digest())
            if key not in dedup:
                dedup[key]=len(images);images.append(copy.deepcopy(image));payloads[len(images)-1]=payload
            image_mapping[old]=dedup[key]
        texture['source']=image_mapping[old]
    needed={a['bufferView'] for a in doc.get('accessors',[]) if 'bufferView' in a}
    if any(a.get('sparse') for a in doc.get('accessors',[])):raise ValueError('Sparse accessors are unsupported.')
    # Append all accessor buffers first, then the referenced image payloads.
    rebuilt=bytearray();views=[];view_map={}
    for old in sorted(needed):
        view=copy.deepcopy(doc['bufferViews'][old]);start=view.get('byteOffset',0)
        if view.get('extensions') or view.get('buffer',0)!=0:raise ValueError('Unsupported buffer view.')
        rebuilt.extend(b'\0'*(-len(rebuilt)%4));payload=binary[start:start+view['byteLength']]
        view['byteOffset']=len(rebuilt);rebuilt.extend(payload);view_map[old]=len(views);views.append(view)
    for a in doc.get('accessors',[]):
        if 'bufferView' in a:a['bufferView']=view_map[a['bufferView']]
    for index,image in enumerate(images):
        rebuilt.extend(b'\0'*(-len(rebuilt)%4));payload=payloads[index];views.append({'buffer':0,'byteOffset':len(rebuilt),'byteLength':len(payload)});rebuilt.extend(payload);image['bufferView']=len(views)-1
    rebuilt.extend(b'\0'*(-len(rebuilt)%4));doc['textures']=textures;doc['images']=images;doc['bufferViews']=views;doc['buffers'][0]['byteLength']=len(rebuilt)
    encoded=json.dumps(doc,separators=(',',':')).encode();encoded+=b' '*(-len(encoded)%4)
    with open(target,'wb') as out:
        out.write(struct.pack('<4sII',b'glTF',2,28+len(encoded)+len(rebuilt)));out.write(struct.pack('<II',len(encoded),0x4e4f534a));out.write(encoded);out.write(struct.pack('<II',len(rebuilt),0x004e4942));out.write(rebuilt)
    return {'bodyImageReplaced':True,'inputBytes':len(binary),'outputBytes':len(rebuilt),'otherReferencedImagesBytePreserved':True,'geometryAccessorBytesPreserved':True}
