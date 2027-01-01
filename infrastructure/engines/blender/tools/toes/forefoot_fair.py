"""Bounded outer-foot seam fairing on GLB positions and normals only."""
import json
import os
import struct
import sys
from collections import deque

import numpy as np
from mathutils.bvhtree import BVHTree

sys.path.insert(0, '/engine/tools/toes')
from forefoot_assemble import chunks, accessor
from intersections import strict_triangle_cross


def fair(source, fit, target, maximum=.0005, width=.012, iterations=4):
    doc, binary = chunks(source)
    primitives = doc['meshes'][0]['primitives']
    if any('skin' in n or any(k in n for k in ('matrix','translation','rotation','scale')) for n in doc.get('nodes',[])):
        raise ValueError('Foot fairing requires an untransformed static mesh.')
    accessors = sorted({p['attributes']['POSITION'] for p in primitives})
    geometry_accessors = set(accessors) | {p['attributes']['NORMAL'] for p in primitives}
    geometry_views = {doc['accessors'][index]['bufferView'] for index in geometry_accessors}
    for index in geometry_views:
        view = doc['bufferViews'][index]
        if view.get('buffer', 0) != 0 or view.get('byteStride', 12) != 12:
            raise ValueError('Interleaved or external geometry cannot be patched safely.')
        begin = view.get('byteOffset', 0); end = begin + view['byteLength']
        for other_index, other in enumerate(doc['bufferViews']):
            if other_index == index or other.get('buffer', 0) != 0:
                continue
            left = other.get('byteOffset', 0); right = left + other['byteLength']
            if max(begin, left) < min(end, right):
                raise ValueError('A geometry buffer overlaps another buffer view.')
    arrays = {i: accessor(doc,binary,i,3).copy() for i in accessors}
    offsets = {}; parts=[]
    for index in accessors:
        offsets[index]=sum(len(p) for p in parts)
        a=arrays[index]; parts.append(np.column_stack((a[:,0],-a[:,2],a[:,1])).astype(np.float64))
    points=np.concatenate(parts);low,high=points.min(0),points.max(0);height=float(high[2]-low[2]);mid=(low[0]+high[0])/2
    if not height>0 or not 0<maximum<=.001 or not 0<width<=.03 or not 1<=iterations<=10:
        raise ValueError('Invalid foot bounds or fairing limits.')
    keys=np.rint(points/(height*1e-7)).astype(np.int64)
    _,inverse,first_counts=np.unique(keys,axis=0,return_inverse=True,return_counts=True)
    welded=np.zeros((len(first_counts),3));np.add.at(welded,inverse,points);welded/=first_counts[:,None]
    faces=[]; graft=[]
    for primitive in primitives:
        ids=accessor(doc,binary,primitive['indices'],1).reshape(-1,3).astype(np.int64)
        physical=inverse[ids+offsets[primitive['attributes']['POSITION']]]
        faces.append(physical)
        name=doc['materials'][primitive['material']].get('name','')
        graft.append(np.full(len(ids),'forefoot source paint' in name,dtype=bool))
    faces=np.concatenate(faces);graft=np.concatenate(graft)
    valid=(faces[:,0]!=faces[:,1])&(faces[:,1]!=faces[:,2])&(faces[:,2]!=faces[:,0])
    faces=faces[valid];graft=graft[valid]
    foot=(welded[faces,2]<low[2]+height*.14).all(axis=1)
    local_faces=faces[foot];local_graft=graft[foot]
    if not local_graft.any():raise ValueError('The forefoot graft is missing.')
    edge=np.concatenate((local_faces[:,[0,1]],local_faces[:,[1,2]],local_faces[:,[2,0]]))
    edge=np.sort(edge,axis=1);edge=np.unique(edge,axis=0)
    adjacency=[[] for _ in range(len(welded))]
    for a,b in edge:
        adjacency[int(a)].append(int(b));adjacency[int(b)].append(int(a))
    connected=np.zeros(len(welded),dtype=bool);queue=deque(np.unique(local_faces[local_graft]).tolist());connected[list(queue)]=True
    while queue:
        current=queue.popleft()
        for other in adjacency[current]:
            if not connected[other]:connected[other]=True;queue.append(other)
    selected=np.zeros(len(welded),dtype=bool)
    for label,sign in (('Left',1),('Right',-1)):
        settings=fit['feet'][label];axis=np.asarray(settings['cutPlaneNormal']);advance=welded[:,:2]@axis-settings['cutPlaneOffset']
        selected|=connected & ((welded[:,0]-mid)*sign>0) & (welded[:,2]<low[2]+height*.14) & (np.abs(advance)<height*width)
    # Smooth only inside the strip, with exterior and distal vertices fixed.
    original=welded.copy();work=welded.copy();cap=height*maximum
    for _ in range(iterations):
        sums=np.zeros_like(work);counts=np.zeros(len(work),dtype=np.int32)
        np.add.at(sums,edge[:,0],work[edge[:,1]]);np.add.at(sums,edge[:,1],work[edge[:,0]])
        np.add.at(counts,edge[:,0],1);np.add.at(counts,edge[:,1],1)
        use=selected&(counts>0);work[use]+=.30*(sums[use]/counts[use,None]-work[use])
        delta=work-original;length=np.linalg.norm(delta,axis=1);scale=np.minimum(1.,cap/np.maximum(length,1e-30));work=original+delta*scale[:,None]
    moved=selected&(np.linalg.norm(work-original,axis=1)>height*1e-10)
    if not moved.any():raise ValueError('No outer junction vertices were moved.')
    touched=moved[local_faces].any(axis=1)
    before=original[local_faces];after=work[local_faces]
    cross0=np.cross(before[:,1]-before[:,0],before[:,2]-before[:,0]);cross1=np.cross(after[:,1]-after[:,0],after[:,2]-after[:,0])
    area=np.linalg.norm(cross1,axis=1);collapsed=int(np.count_nonzero(touched&(area<height*height*1e-12)))
    if collapsed or not np.isfinite(work).all():raise ValueError('Fairing collapsed a face or produced nonfinite coordinates.')
    def crossings(coordinates):
        tree=BVHTree.FromPolygons(coordinates.tolist(),local_faces.tolist(),all_triangles=True)
        pairs={(min(a,b),max(a,b)) for a,b in tree.overlap(tree) if a!=b and (touched[a] or touched[b])}
        return {(a,b) for a,b in pairs if not (set(local_faces[a])&set(local_faces[b])) and strict_triangle_cross(coordinates[local_faces[a]],coordinates[local_faces[b]])}
    old_cross=crossings(original);new_cross=crossings(work);introduced=new_cross-old_cross
    if introduced:raise ValueError(f'Fairing introduced {len(introduced)} strict transverse crossing pairs.')
    # Area-weighted normals use only the graft-connected outer component.
    normal_sum=np.zeros_like(work)
    outer_faces=connected[local_faces].all(axis=1)
    for corner in range(3):np.add.at(normal_sum,local_faces[outer_faces,corner],cross1[outer_faces])
    normal_len=np.linalg.norm(normal_sum,axis=1);normals=normal_sum/np.maximum(normal_len[:,None],1e-30)
    before_binary=bytes(binary)
    changed_ranges=[]
    for index in accessors:
        data=accessor(doc,binary,index,3);start=offsets[index];physical=inverse[start:start+len(data)];mask=moved[physical]
        transformed=work[physical];data[mask,0]=transformed[mask,0];data[mask,1]=transformed[mask,2];data[mask,2]=-transformed[mask,1]
        if 'min' in doc['accessors'][index]:doc['accessors'][index]['min']=data.min(0).astype(float).tolist()
        if 'max' in doc['accessors'][index]:doc['accessors'][index]['max']=data.max(0).astype(float).tolist()
        changed_ranges.append(doc['accessors'][index]['bufferView'])
    seen={}
    for primitive in primitives:
        pi=primitive['attributes']['POSITION'];ni=primitive['attributes']['NORMAL']
        if ni in seen and seen[ni]!=pi:raise ValueError('Shared normal accessor has incompatible positions.')
        seen[ni]=pi
    for ni,pi in seen.items():
        data=accessor(doc,binary,ni,3);physical=inverse[offsets[pi]:offsets[pi]+len(data)];mask=moved[physical]&(normal_len[physical]>0);v=normals[physical]
        data[mask,0]=v[mask,0];data[mask,1]=v[mask,2];data[mask,2]=-v[mask,1];changed_ranges.append(doc['accessors'][ni]['bufferView'])
    allowed=np.zeros(len(binary),dtype=bool)
    for index in set(changed_ranges):
        view=doc['bufferViews'][index];start=view.get('byteOffset',0);allowed[start:start+view['byteLength']]=True
    before_bytes=np.frombuffer(before_binary,dtype=np.uint8);after_bytes=np.frombuffer(binary,dtype=np.uint8)
    if np.any(before_bytes[~allowed]!=after_bytes[~allowed]):raise RuntimeError('A non-geometry buffer changed.')
    encoded=json.dumps(doc,separators=(',',':')).encode();encoded+=b' '*(-len(encoded)%4)
    while len(binary)%4:binary.append(0)
    with open(target,'wb') as out:
        out.write(struct.pack('<4sII',b'glTF',2,28+len(encoded)+len(binary)));out.write(struct.pack('<II',len(encoded),0x4e4f534a));out.write(encoded);out.write(struct.pack('<II',len(binary),0x004e4942));out.write(binary)
    return {'maximumBodyHeightFraction':maximum,'stripHalfWidthBodyHeightFraction':width,'iterations':iterations,
            'outerConnectedVertices':int(connected.sum()),'movedWeldedVertices':int(moved.sum()),'maximumDisplacement':float(np.linalg.norm(work-original,axis=1).max()),
            'collapsedFaces':collapsed,'baselineStrictCrossings':len(old_cross),'resultStrictCrossings':len(new_cross),'newStrictCrossings':len(introduced),
            'nonGeometryBufferBytesChanged':0,'note':'Coplanar contacts are not detected; original source is retained.'}


if __name__=='__main__':
    args=json.load(open(sys.argv[sys.argv.index('--')+1]));out=args['out']
    with open(args['report']) as stream:fit=json.load(stream)
    result=fair(args['mesh'],fit,os.path.join(out,'mesh.glb'),float(args.get('maximum',.0005)),float(args.get('width',.012)),int(args.get('iterations',4)))
    with open(os.path.join(out,'forefoot-fair.json'),'w') as stream:json.dump(result,stream,indent=2)
