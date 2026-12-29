import numpy as np,json,struct
def write_glb(path,meshes):
    """meshes: {name: dict(pos,nrm,idx, col(Nx4 0..1), extra={'_LIMB':N float}, uv)}"""
    bl=b'';bv=[];ac=[];ms=[];nd=[]
    def add(a,ct,ty,target,mm=False,norm=False):
        nonlocal bl
        bl+=b'\0'*(-len(bl)%4); bv.append(dict(buffer=0,byteOffset=len(bl),byteLength=a.nbytes,target=target)); bl+=a.tobytes()
        d=dict(bufferView=len(bv)-1,componentType=ct,count=len(a),type=ty)
        if mm: d['min']=a.min(0).tolist(); d['max']=a.max(0).tolist()
        if norm: d['normalized']=True
        ac.append(d); return len(ac)-1
    for n,m in meshes.items():
        at=dict(POSITION=add(m['pos'].astype('<f4'),5126,'VEC3',34962,True),NORMAL=add(m['nrm'].astype('<f4'),5126,'VEC3',34962))
        if 'uv' in m: at['TEXCOORD_0']=add(m['uv'].astype('<f4'),5126,'VEC2',34962)
        if 'col' in m: at['COLOR_0']=add(np.clip(m['col'],0,1).astype('<f4'),5126,'VEC4',34962)
        for k,v in m.get('extra',{}).items(): at[k]=add(v.astype('<f4'),5126,'SCALAR',34962)
        ms.append(dict(name=n,primitives=[dict(attributes=at,indices=add(m['idx'].astype('<u4').ravel(),5125,'SCALAR',34963))])); nd.append(dict(name=n,mesh=len(ms)-1))
    bl+=b'\0'*(-len(bl)%4)
    j=json.dumps(dict(asset=dict(version='2.0',generator='asmara8k'),scene=0,scenes=[dict(nodes=list(range(len(nd))))],nodes=nd,meshes=ms,accessors=ac,bufferViews=bv,buffers=[dict(byteLength=len(bl))])).encode(); j+=b' '*(-len(j)%4)
    open(path,'wb').write(struct.pack('<III',0x46546C67,2,28+len(j)+len(bl))+struct.pack('<II',len(j),0x4E4F534A)+j+struct.pack('<II',len(bl),0x004E4942)+bl)
