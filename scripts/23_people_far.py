"""Distant versions of the same characters: one mesh each, colours taken from the textures, limb codes for the vertex-shader walk.
Usage (Blender python): python 23_people_far.py <chr dir> <textures dir> <out.glb>   Alpha codes: .25 top tint, .5 trousers tint, .75 skin, 0 as is"""
import bpy,sys,os,numpy as np,json,struct,math
from mathutils import kdtree
D,T,OUT=sys.argv[1:4]; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
WEAR=dict(youth=('male_casualsuit04','shoes05'),casual=('male_casualsuit03','shoes01'),worker=('male_casualsuit01','shoes04'),jacket=('male_casualsuit05','shoes01'),suit=('male_elegantsuit01','shoes03'),elder_m=('male_casualsuit05','shoes01'),modern_w=('female_elegantsuit01','shoes03'),braid=('female_casualsuit01','shoes06'),zuria=('','shoes03'),elder_w=('','shoes03'))
TRI=dict(near=5200); IM={}
def img(n):
    if n not in IM:
        i=bpy.data.images.load(f'{T}/{n}.webp'); i.colorspace_settings.name='Non-Color'; w,h=i.size; a=np.empty(w*h*4,'f4'); i.pixels.foreach_get(a); a=a.reshape(h,w,4); k=max(1,w//256); a=a[:h//k*k,:w//k*k].reshape(h//k,k,w//k,k,4).mean((1,3)); a[...,:3]=np.where(a[...,:3]<=.04045,a[...,:3]/12.92,((a[...,:3]+.055)/1.055)**2.4); IM[n]=a
    return IM[n]
def load(n):
    b=open(f'{D}/{n}.glb','rb').read(); jl=struct.unpack('<I',b[12:16])[0]; j=json.loads(b[20:20+jl]); B=b[28+jl:]
    def ac(i): a=j['accessors'][i]; v=j['bufferViews'][a['bufferView']]; k={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']]; return np.frombuffer(B,{5126:'<f4',5125:'<u4',5121:'u1'}[a['componentType']],a['count']*k,v['byteOffset']).reshape(-1,k)
    return j,ac
def rot(ax,a): c,s=math.cos(a),math.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1]]) if ax=='z' else np.array([[1,0,0],[0,c,-s],[0,s,c]])
def one(n):
    j,ac=load(n); names=[q['name'] for q in j['nodes']][:-1]; J=-ac(j['skins'][0]['inverseBindMatrices'])[:,12:15]; par=[-1]*len(names)
    for i,q in enumerate(j['nodes']):
        for c in q.get('children',[]): par[c]=i
    ix=names.index; R={i:np.eye(3) for i in range(len(names))}
    for s,g in(('L',-1),('R',1)):
        R[ix('upperarm01_'+s)]=rot('z',g*math.radians(33)); hip,ank=J[ix('upperleg01_'+s)],J[ix('foot_'+s)]; R[ix('upperleg01_'+s)]=rot('z',g*(math.atan2(abs(ank[0]-hip[0]),hip[1]-ank[1])-.02)); R[ix('foot_'+s)]=R[ix('upperleg01_'+s)].T
        e,w,h=J[ix('lowerarm01_'+s)],J[ix('wrist_'+s)],J[ix('upperarm01_'+s)]; u=(e-h)/np.linalg.norm(e-h); f=(w-e)/np.linalg.norm(w-e); a=np.cross(f,u); a/=np.linalg.norm(a); t=math.acos(u@f)*.8; K=np.array([[0,-a[2],a[1]],[a[2],0,-a[0]],[-a[1],a[0],0]]); R[ix('lowerarm01_'+s)]=np.eye(3)+math.sin(t)*K+(1-math.cos(t))*K@K
    M=[None]*len(names); t=[None]*len(names)
    for i in range(len(names)): M[i]=(M[par[i]] if par[i]>=0 else np.eye(3))@R[i]; t[i]=t[par[i]]+M[par[i]]@(J[i]-J[par[i]]) if par[i]>=0 else J[i]
    M=np.array(M); t=np.array(t); off=t-np.einsum('nij,nj->ni',M,J); V=[];F=[];C=[];L=[];G=[];o=0; w0,sh=WEAR[n]; part=lambda b:1 if any(k in names[b] for k in('leg','foot','toe')) and names[b].endswith('L') else 2 if any(k in names[b] for k in('leg','foot','toe')) else 3 if names[b].split('_')[0].rstrip('0123456789-') in('upperarm','lowerarm','wrist','finger') and names[b].endswith('L') else 4 if names[b].split('_')[0].rstrip('0123456789-') in('upperarm','lowerarm','wrist','finger') else 0
    for p in j['meshes'][0]['primitives']:
        m=j['materials'][p['material']]['name']
        if m in('lash','teeth','brow'): continue
        a=p['attributes']; x=ac(a['POSITION']); w=ac(a['WEIGHTS_0']); q=ac(a['JOINTS_0']); y=sum(w[:,k:k+1]*(np.einsum('nij,nj->ni',M[q[:,k]],x)+off[q[:,k]]) for k in range(4)); uv=ac(a['TEXCOORD_0'])
        f={'skin':'skin_'+n,'top':w0,'bottom':w0,'suit':w0,'shoes':sh,'hat':'fedora01','eye':'eye'}.get(m); c=np.ones((len(x),4),'f4')
        if f: I=img(f); c[:,:3]=I[np.clip(((1-uv[:,1])*len(I)).astype(int),0,len(I)-1),np.clip((uv[:,0]*I.shape[1]).astype(int),0,I.shape[1]-1),:3]
        elif m=='hair': c[:,:3]=(.016,.013,.011) if n!='elder_w' else (.10,.095,.09)
        else: c[:,:3]=(.70,.68,.63)
        c[:,3]=.75 if m=='skin' else .25 if m=='top' else .5 if m=='bottom' else 0
        if m=='eye': c[:,:3]=c[:,:3]*.35
        if m in('top','bottom'): l=c[:,:3].mean(1); c[:,:3]=np.clip(l/max(np.median(l),1e-3),.3,1.8)[:,None]*.5
        lim=np.array([part(b) for b in q[np.arange(len(q)),w.argmax(1)]],float)
        if m=='skirt': lim[:]=5
        if m in('drape','hair','hat','eye'): lim[:]=0
        V.append(y);F.append(ac(p['indices']).reshape(-1,3).astype(int)+o);C.append(c);L.append(lim);G.append(np.full(len(x),{'skin':0,'top':1,'suit':1,'zuria':1}.get(m,len(G)+2)));o+=len(x)
    V=np.vstack(V);F=np.vstack(F);C=np.vstack(C);L=np.concatenate(L); s=1.72/V[:,1].max() if n!='elder_m' else 1.77/V[:,1].max(); V=V*s
    grp=np.concatenate(G); tot=sum(((grp[F[:,0]]==g)).sum()*wt(g) for g in np.unique(grp)); oP=[];oN=[];oI=[];oC=[];oL=[]; o=0
    for g in np.unique(grp):   # each garment is simplified by itself, so edges between them stay clean
        s_=np.flatnonzero(grp==g); f=F[grp[F[:,0]]==g]; r=np.full(len(V),-1); r[s_]=np.arange(len(s_)); v=V[s_]; u,ui,inv=np.unique(np.round(v,5),axis=0,return_index=True,return_inverse=True); f=inv.ravel()[r[f]]; f=f[(f[:,0]!=f[:,1])&(f[:,1]!=f[:,2])&(f[:,0]!=f[:,2])]
        me=bpy.data.meshes.new(n); me.from_pydata(u.tolist(),[],f.tolist()); ob=bpy.data.objects.new(n,me); bpy.context.scene.collection.objects.link(ob); kd=kdtree.KDTree(len(u)); [kd.insert(x,i) for i,x in enumerate(u)]; kd.balance()
        d=ob.modifiers.new('d','DECIMATE'); d.ratio=min(1,TRI['near']*wt(g)/tot)
        if g==0: vg=ob.vertex_groups.new(name='k'); vg.add(list(range(len(u))),1.,'REPLACE'); vg.add([i for i,x in enumerate(u) if x[1]>1.45],.2,'REPLACE'); d.vertex_group='k'; d.vertex_group_factor=.6
        mm=ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); mm.calc_loop_triangles()
        if not len(mm.loop_triangles): continue
        P=np.array([x.co[:] for x in mm.vertices]); k=s_[ui[[kd.find(p)[1] for p in P]]]; oP.append(P); oN.append(np.array([x.normal[:] for x in mm.vertices])); oI.append(np.array([t.vertices[:] for t in mm.loop_triangles])+o); oC.append(C[k]); oL.append(L[k]); o+=len(P)
    print(n,len(F),'->',sum(map(len,oI)),flush=True); return n,np.vstack(oP),np.vstack(oN),np.vstack(oI),np.vstack(oC),np.concatenate(oL)
wt=lambda g:{0:1.5,1:1.2}.get(g,.8)
B=bytearray();bv=[];acs=[];ms=[]
def acc(a,ct,ty,t=None):
    while len(B)%4: B.append(0)
    bv.append(dict(buffer=0,byteOffset=len(B),byteLength=a.nbytes,**({'target':t} if t else {}))); B.extend(a.tobytes()); d=dict(bufferView=len(bv)-1,componentType=ct,count=a.size if ty=='SCALAR' else len(a),type=ty)
    if ty=='VEC3': d.update(min=a.min(0).tolist(),max=a.max(0).tolist())
    acs.append(d); return len(acs)-1
bpy.ops.wm.read_factory_settings(use_empty=True)
for n in WEAR: n,P,N,I,C,L=one(n); ms.append(dict(name=n,primitives=[dict(attributes=dict(POSITION=acc(P.astype('<f4'),5126,'VEC3',34962),NORMAL=acc(N.astype('<f4'),5126,'VEC3',34962),COLOR_0=acc(C.astype('<f4'),5126,'VEC4',34962),_LIMB=acc(L.astype('<f4'),5126,'SCALAR',34962)),indices=acc(I.astype('<u4').ravel(),5125,'SCALAR',34963))]))
js=json.dumps(dict(asset=dict(version='2.0'),scene=0,scenes=[dict(nodes=list(range(len(ms))))],nodes=[dict(name=m['name'],mesh=i) for i,m in enumerate(ms)],meshes=ms,accessors=acs,bufferViews=bv,buffers=[dict(byteLength=len(B)+(-len(B)%4))])).encode(); js+=b' '*(-len(js)%4)
while len(B)%4: B.append(0)
open(OUT,'wb').write(struct.pack('<III',0x46546C67,2,28+len(js)+len(B))+struct.pack('<II',len(js),0x4E4F534A)+js+struct.pack('<II',len(B),0x004E4942)+bytes(B))
