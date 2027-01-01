"""Bake a foot-local roughness and normal transition without changing body textures."""
import copy
import io
import json
import math
import struct

import numpy as np

from forefoot_assemble import accessor, chunks


def transport_normals(positions, normals, uv0, uv1, weights, sampled):
    """Express UV0 tangent normals in UV1's tangent frame on the same surface."""
    positions = np.asarray(positions, dtype=np.float64)
    normals = np.asarray(normals, dtype=np.float64)
    def directions(uv):
        delta1, delta2 = uv[1] - uv[0], uv[2] - uv[0]
        det = delta1[0] * delta2[1] - delta1[1] * delta2[0]
        if abs(det) < 1e-12:
            raise ValueError('Degenerate source or destination UV triangle.')
        edge1, edge2 = positions[1] - positions[0], positions[2] - positions[0]
        return ((edge1 * delta2[1] - edge2 * delta1[1]) / det,
                (edge2 * delta1[0] - edge1 * delta2[0]) / det)
    surface = weights @ normals
    surface /= np.maximum(np.linalg.norm(surface, axis=-1, keepdims=True), 1e-12)
    def frame(uv):
        tangent, bitangent = directions(np.asarray(uv, dtype=np.float64))
        tangent = tangent - np.sum(surface * tangent, axis=-1, keepdims=True) * surface
        tangent /= np.maximum(np.linalg.norm(tangent, axis=-1, keepdims=True), 1e-12)
        cross = np.cross(surface, tangent)
        sign = np.where(np.sum(cross * bitangent, axis=-1, keepdims=True) < 0, -1., 1.)
        return tangent, cross * sign
    t0,b0=frame(uv0);t1,b1=frame(uv1)
    world=t0*sampled[...,0,None]+b0*sampled[...,1,None]+surface*sampled[...,2,None]
    result=np.stack((np.sum(world*t1,axis=-1),np.sum(world*b1,axis=-1),np.sum(world*surface,axis=-1)),axis=-1)
    result/=np.maximum(np.linalg.norm(result,axis=-1,keepdims=True),1e-12)
    return result

def finish(source_path, report, output_path, resolution=2048):
    from PIL import Image
    if resolution < 256 or resolution > 4096:
        raise ValueError('Foot atlas resolution must be 256–4096.')
    doc, binary = chunks(source_path)
    primitives = doc['meshes'][0]['primitives']
    selected = [p for p in primitives if doc['materials'][p['material']].get('name') == 'person foot roughness']
    if not selected:
        raise ValueError('No foot-local body material was found.')
    body = doc['materials'][0]
    pbr = body['pbrMetallicRoughness']
    if 'metallicRoughnessTexture' not in pbr or 'normalTexture' not in body:
        raise ValueError('Original body roughness and normal maps are required.')
    if pbr.get('roughnessFactor',1.) != 1. or pbr.get('metallicFactor',1.) != 1. or body['normalTexture'].get('scale',1.) != 1.:
        raise ValueError('Transition currently requires unit source material factors.')
    if any(info.get('texCoord',0) != 0 or info.get('extensions') for info in (pbr['metallicRoughnessTexture'],body['normalTexture'])):
        raise ValueError('Transition requires untransformed source UV0 maps.')
    def source_image(texture_index):
        texture = doc['textures'][texture_index]
        image = doc['images'][texture['source']]
        view = doc['bufferViews'][image['bufferView']]
        offset = view.get('byteOffset', 0)
        return np.asarray(Image.open(io.BytesIO(binary[offset:offset+view['byteLength']])).convert('RGB'))
    orm = source_image(pbr['metallicRoughnessTexture']['index'])
    normal = source_image(body['normalTexture']['index'])
    base_positions = accessor(doc,binary,primitives[0]['attributes']['POSITION'],3).astype(np.float64)
    base = np.column_stack((base_positions[:,0],-base_positions[:,2],base_positions[:,1]))
    low,high = base.min(0),base.max(0); height=float(high[2]-low[2]); midpoint=float((low[0]+high[0])/2)
    face_sets=[]
    skipped_degenerate=0
    for primitive in selected:
        faces=accessor(doc,binary,primitive['indices'],1).reshape(-1,3).astype(np.int64).copy()
        uv=accessor(doc,binary,primitive['attributes']['TEXCOORD_0'],2)[faces]
        first=uv[:,1]-uv[:,0];second=uv[:,2]-uv[:,0]
        valid=np.abs(first[:,0]*second[:,1]-first[:,1]*second[:,0])>=1e-12
        skipped_degenerate+=int((~valid).sum())
        face_sets.append((primitive,faces[valid],faces[~valid]))
    count=sum(len(faces) for _,faces,_ in face_sets)
    if not count:
        raise ValueError('No nondegenerate foot-seam UV triangles.')
    grid=math.ceil(math.sqrt(count)); cell=resolution//grid
    if cell<8:
        raise ValueError('Foot atlas is too small for the seam triangle count.')
    rough_atlas=np.zeros((resolution,resolution,3),dtype=np.uint8)
    normal_atlas=np.zeros_like(rough_atlas)
    while len(binary)%4: binary.append(0)
    def add_view(data,target=None):
        while len(binary)%4: binary.append(0)
        offset=len(binary);binary.extend(data);v={'buffer':0,'byteOffset':offset,'byteLength':len(data)}
        if target is not None:v['target']=target
        doc['bufferViews'].append(v);return len(doc['bufferViews'])-1
    def add_array(array,component,kind,target):
        value=np.asarray(array,dtype='<f4' if component==5126 else '<u4')
        view=add_view(value.tobytes(),target);a={'bufferView':view,'componentType':component,'count':len(value),'type':kind}
        if kind=='VEC3':a['min']=value.min(0).astype(float).tolist();a['max']=value.max(0).astype(float).tolist()
        doc['accessors'].append(a);return len(doc['accessors'])-1
    updated=[]; index=0; nonzero=0
    for primitive,faces,skipped in face_sets:
        if not len(faces):
            continue
        attrs=primitive['attributes'];pos=accessor(doc,binary,attrs['POSITION'],3).copy();norm=accessor(doc,binary,attrs['NORMAL'],3).copy();uv=accessor(doc,binary,attrs['TEXCOORD_0'],2).copy()
        newuv=np.empty((len(faces)*3,2),dtype=np.float32)
        for face_index,face in enumerate(faces):
            row,col=divmod(index,grid); index+=1
            x0,y0=col*cell+2,row*cell+2; extent=cell-5
            # Image arrays use top-left rows; glTF UVs address the same image orientation.
            coords=np.array([[x0,y0],[x0+extent,y0],[x0,y0+extent]],dtype=float)
            newuv[face_index*3:face_index*3+3]=(coords+.5)/resolution
            px,py=np.meshgrid(np.arange(col*cell,min((col+1)*cell,resolution)),np.arange(row*cell,min((row+1)*cell,resolution)))
            a=np.maximum(0.,(px-x0)/extent);b=np.maximum(0.,(py-y0)/extent); over=(a+b)>1;den=np.where(over,a+b,1.);a/=den;b/=den
            weights=np.stack((1-a-b,a,b),axis=-1)
            source_uv=weights@uv[face]
            world=np.column_stack((pos[face,0],-pos[face,2],pos[face,1])); world_pixels=weights@world
            label='Left' if world[:,0].mean()>midpoint else 'Right'; settings=report['feet'][label];axis=np.asarray(settings['cutPlaneNormal'])
            advance=world_pixels[...,:2]@axis-settings['cutPlaneOffset']
            blend=np.clip((advance/height+.015)/.012,0,1);blend=blend*blend*(3-2*blend);nonzero+=int((blend>0).sum())
            def sample(image):
                x=np.clip((source_uv[...,0]*(image.shape[1]-1)).astype(int),0,image.shape[1]-1)
                y=np.clip((source_uv[...,1]*(image.shape[0]-1)).astype(int),0,image.shape[0]-1)
                return image[y,x].astype(np.float32)
            colors=sample(orm); colors[...,1]=colors[...,1]*(1-blend)+204*blend;colors[...,2]*=(1-blend)
            sampled=sample(normal)/127.5-1
            vectors=transport_normals(pos[face],norm[face],uv[face],newuv[face_index*3:face_index*3+3],weights,sampled)
            vectors=vectors*(1-blend[...,None])+np.array([0,0,1])*blend[...,None];vectors/=np.maximum(np.linalg.norm(vectors,axis=-1,keepdims=True),1e-8)
            rough_atlas[py,px]=np.clip(colors,0,255).astype(np.uint8);normal_atlas[py,px]=np.clip((vectors+1)*127.5,0,255).astype(np.uint8)
        expanded=faces.reshape(-1)
        item=copy.deepcopy(primitive);item['attributes']={'POSITION':add_array(pos[expanded],5126,'VEC3',34962),'NORMAL':add_array(norm[expanded],5126,'VEC3',34962),'TEXCOORD_0':add_array(uv[expanded],5126,'VEC2',34962),'TEXCOORD_1':add_array(newuv,5126,'VEC2',34962)}
        item['indices']=add_array(np.arange(len(expanded)),5125,'SCALAR',34963);updated.append((primitive,item,skipped))
    def add_texture(name,pixels):
        stream=io.BytesIO();Image.fromarray(pixels,'RGB').save(stream,format='PNG'); view=add_view(stream.getvalue());doc['images'].append({'name':name,'bufferView':view,'mimeType':'image/png'});doc['textures'].append({'source':len(doc['images'])-1});return len(doc['textures'])-1
    orm_texture=add_texture('foot transition roughness metallic',rough_atlas);normal_texture=add_texture('foot transition normal',normal_atlas)
    material=copy.deepcopy(body);material['name']='foot smooth material transition';material['pbrMetallicRoughness']['metallicRoughnessTexture']={'index':orm_texture,'texCoord':1};material['normalTexture']={'index':normal_texture,'texCoord':1};doc['materials'].append(material);material_index=len(doc['materials'])-1
    for old,new,skipped in updated:
        new['material']=material_index
        index=primitives.index(old)
        if len(skipped):
            unchanged=copy.deepcopy(old);unchanged['indices']=add_array(skipped.reshape(-1),5125,'SCALAR',34963)
            primitives[index:index+1]=[new,unchanged]
        else:
            primitives[index]=new
    while len(binary)%4:binary.append(0)
    doc['buffers'][0]['byteLength']=len(binary);encoded=json.dumps(doc,separators=(',',':')).encode();encoded+=b' '*(-len(encoded)%4)
    with open(output_path,'wb') as out:
        out.write(struct.pack('<4sII',b'glTF',2,28+len(encoded)+len(binary)));out.write(struct.pack('<II',len(encoded),0x4e4f534a));out.write(encoded);out.write(struct.pack('<II',len(binary),0x004e4942));out.write(binary)
    return {'footBodyTriangles':count,'skippedDegenerateUvTriangles':skipped_degenerate,'atlasResolution':resolution,'affectedAtlasPixels':nonzero,'roughnessAtJoin':.8,'detailNormalAtJoin':'neutral','archFadeStartBodyHeights':-.015,'joinFullBodyHeights':-.003,'originalBufferPrefixRetained':True,'geometryAndUv0PerCornerPreserved':True,'normalTransport':'UV0 tangent frame to UV1 tangent frame per triangle', 'note':'Per-triangle derivative frames approximate renderer tangent interpolation; inspect both transition boundaries.'}
