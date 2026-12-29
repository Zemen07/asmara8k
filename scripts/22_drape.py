"""Drapes the netela (over head and shoulders) and the gabi (over the shoulders) with Blender's cloth simulation. Needs bpy. Usage: python 22_drape.py <name> <chr dir>"""
import bpy,sys,numpy as np,json,struct,math
n,D=sys.argv[1:3]; b=open(f'{D}/{n}.glb','rb').read(); jl=struct.unpack('<I',b[12:16])[0]; j=json.loads(b[20:20+jl]); BIN=b[28+jl:]
def ac(i): a=j['accessors'][i]; v=j['bufferViews'][a['bufferView']]; k={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']]; return np.frombuffer(BIN,{5126:'<f4',5125:'<u4',5121:'u1'}[a['componentType']],a['count']*k,v['byteOffset']).reshape(-1,k)
names=[q['name'] for q in j['nodes']][:-1]; IB=ac(j['skins'][0]['inverseBindMatrices']); JP=-IB[:,12:15]; par=[-1]*len(names)
for i,q in enumerate(j['nodes']):
    for c in q.get('children',[]): par[c]=i
def rot(ax,a): c,s=math.cos(a),math.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1]]) if ax=='z' else np.array([[1,0,0],[0,c,-s],[0,s,c]])
R={i:np.eye(3) for i in range(len(names))}; R[names.index('upperarm01_L')]=rot('z',-math.radians(31)); R[names.index('upperarm01_R')]=rot('z',math.radians(31)); R[names.index('lowerarm01_L')]=rot('z',-math.radians(14)); R[names.index('lowerarm01_R')]=rot('z',math.radians(14))
M=[None]*len(names); t=[None]*len(names)
for i in range(len(names)):
    if par[i]<0: M[i]=R[i]; t[i]=JP[i]
    else: M[i]=M[par[i]]@R[i]; t[i]=t[par[i]]+M[par[i]]@(JP[i]-JP[par[i]])
M=np.array(M); t=np.array(t); off=t-np.einsum('nij,nj->ni',M,JP)
P=[];F=[];Wj=[];Ww=[];o=0
for p in j['meshes'][0]['primitives']:
    if j['materials'][p['material']]['name'] in('lash','brow','eye','teeth','drape'): continue
    a=p['attributes']; x=ac(a['POSITION']); w=ac(a['WEIGHTS_0']); q=ac(a['JOINTS_0']); y=sum(w[:,k:k+1]*(np.einsum('nij,nj->ni',M[q[:,k]],x)+off[q[:,k]]) for k in range(4)); P.append(y); F.append(ac(p['indices']).reshape(-1,3).astype(int)+o); o+=len(x); Wj.append(q); Ww.append(w)
P=np.vstack(P); F=np.vstack(F); Wj=np.vstack(Wj); Ww=np.vstack(Ww)
u,inv=np.unique(np.round(P,4),axis=0,return_inverse=True); F=inv.ravel()[F]; F=F[(F[:,0]!=F[:,1])&(F[:,1]!=F[:,2])&(F[:,0]!=F[:,2])]
bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene
Z=lambda v:np.column_stack([v[:,0],-v[:,2],v[:,1]])
me=bpy.data.meshes.new('b'); me.from_pydata(Z(u).tolist(),[],F.tolist()); body=bpy.data.objects.new('b',me); sc.collection.objects.link(body); body.modifiers.new('c','COLLISION'); body.collision.thickness_outer=.006; body.collision.cloth_friction=18
head=JP[names.index('head')]; top=P[:,1].max(); gabi=n=='elder_m'; W,L=(2.05,1.0) if not gabi else (2.0,1.05); nx,ny=112,66; sh=t[names.index('upperarm01_L')][1]
xs=np.linspace(-W/2,W/2,nx+1); ys=np.linspace(-L/2,L/2,ny+1); V=[]; hd=P[(np.abs(P[:,0])<.02)&(P[:,1]>top-.09)]; FR=-hd[np.argmin(np.abs(hd[:,1]-(top-.045))+(hd[:,2]<0)*9),2]
for yy in ys:
    for xx in xs:
        if gabi:   # starts as a collar round the shoulders, open at the front
            a=xx/W*2*math.pi*.93; r=.30+(.5-yy/L)*.16; V.append((math.sin(a)*r*1.12,math.cos(a)*r-.02,sh+.085+yy*.5+.0*abs(a)))
        else: V.append((xx,FR+(yy+L/2),top+.012-.22*max(0,abs(xx)-.05)))
Q=[(r*(nx+1)+k,r*(nx+1)+k+1,(r+1)*(nx+1)+k+1,(r+1)*(nx+1)+k) for r in range(ny) for k in range(nx)]
cm=bpy.data.meshes.new('c'); cm.from_pydata(V,[],Q); co=bpy.data.objects.new('c',cm); sc.collection.objects.link(co); m=co.modifiers.new('cl','CLOTH'); s=m.settings; s.quality=7; s.mass=.16; s.air_damping=2.5; s.tension_stiffness=s.compression_stiffness=16; s.shear_stiffness=5; s.bending_stiffness=.12; m.collision_settings.distance_min=.005; m.collision_settings.use_self_collision=True; m.collision_settings.self_distance_min=.004; m.collision_settings.collision_quality=3; m.collision_settings.friction=16
if not gabi:
    vg=co.vertex_groups.new(name='pin')
    ch=np.array([0,top-.105,-FR-.085]); rel=P[(P[:,1]>top-.24)&(np.abs(P[:,0])<.13)]-ch; rr=np.linalg.norm(rel,axis=1); ru=rel/rr[:,None]
    for k in range(nx+1):
        a=xs[k]/.128
        if abs(a)<1.42:
            d=np.array([math.sin(a),math.cos(a)*.93,.42*math.cos(a)-.10*abs(a)]); d/=np.linalg.norm(d); near=np.argsort(-(ru@d))[:14]; q=ch+d*(rr[near].max()+.009); cm.vertices[k].co=(q[0],-q[2],q[1]); vg.add([k],1.,'REPLACE')
            for r_ in range(1,9): f=(1-r_/9)**2; v_=cm.vertices[r_*(nx+1)+k].co; v_[:]=(v_[0]*(1-f)+q[0]*f,-q[2]+r_*L/ny,v_[2]*(1-f)+(q[1]+.004)*f)
    s.vertex_group_mass='pin'
N=64; sc.frame_end=N; m.point_cache.frame_end=N
for f in range(1,N+1): sc.frame_set(f)
ev=co.evaluated_get(bpy.context.evaluated_depsgraph_get()); X=np.array([v.co[:] for v in ev.data.vertices]); X=np.column_stack([X[:,0],X[:,2],-X[:,1]])
# bind to the nearest skin, smoothed over the cloth, and return to the rest pose
from mathutils import kdtree
kd=kdtree.KDTree(len(P)); [kd.insert(p,i) for i,p in enumerate(P)]; kd.balance(); WW=np.zeros((len(X),len(names)))
allow=[i for i,q in enumerate(names) if q.split('_')[0] in('root','spine05','spine03','spine01','neck01','head','clavicle','upperarm01')]
for i,x in enumerate(X):
    for _,q,d in kd.find_n(x,6):
        for k in range(4):
            g=Wj[q,k]
            while g not in allow: g=par[g]
            WW[i,g]+=Ww[q,k]/(d+.02)
WW/=WW.sum(1,keepdims=True); G=WW.reshape(ny+1,nx+1,-1)
for _ in range(14): E=np.pad(G,((1,1),(1,1),(0,0)),'edge'); G=(E[1:-1,1:-1]*2+E[2:,1:-1]+E[:-2,1:-1]+E[1:-1,2:]+E[1:-1,:-2])/6
WW=G.reshape(len(X),-1); BM=np.einsum('vn,nij->vij',WW,M); BO=WW@off; rest=np.einsum('vij,vj->vi',np.linalg.inv(BM),X-BO); uv=np.array([[k/nx,r/ny] for r in range(ny+1) for k in range(nx+1)]); np.savez_compressed(f'{D}/{n}_drape.npz',pos=rest,quad=np.array(Q),uv=uv,w=WW); print(n,X.min(0),X.max(0))
