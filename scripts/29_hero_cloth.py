"""Hero cyclist, step 2: jersey and bib shorts. Cut from the garment guide mesh, then simulated as cloth on the body in the riding position (Blender),
so that the folds at the belly, hips and armpits come from the real change of posture. Results are carried back to the rest position.
Usage: python 29_hero_cloth.py <work folder> <rider> <jersey|bib>"""
import sys,os,json,math,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from hero_lib import *; import bmesh
from mathutils import Vector,bvhtree
WK,WHO,GAR=sys.argv[1:4]; Z=np.load(f'{WK}/{WHO}_rig.npz'); v,F,G,W,J=Z['v'],Z['F'],Z['G'],Z['W'],Z['J']; ix={b:i for i,b in enumerate(Z['bones'])}; PO=json.load(open(f'{WK}/{WHO}_pose.json')); H=v[np.unique(F[G=='body']),1].max(); k=H/1.8
def normals_q(v,F):
    n=np.zeros_like(v)
    for t in((0,1,2),(0,2,3)): a,b,c=(v[F[:,k]] for k in t); q=np.cross(b-a,c-a); [np.add.at(n,F[:,k],q) for k in t]
    return n/np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-12)
bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene; j=lambda n:J[ix[n]]
tg=F[G=='helper-tights']; bt=np.vstack([tg[:,[0,1,2]],tg[:,[0,2,3]]]); 
def V_(a): return Vector((a[0],-a[2],a[1]))
def compact(f): u,inv=np.unique(f,return_inverse=True); return u,inv.reshape(f.shape)
u,f=compact(tg); o=mesh('g',v[u],f); m=o.modifiers.new('s','SUBSURF'); m.levels=2 if GAR=='jersey' else 2; m.subdivision_type='CATMULL_CLARK'; bpy.context.view_layer.objects.active=o; bpy.ops.object.modifier_apply(modifier='s'); bm=bmesh.new(); bm.from_mesh(o.data)
def cut(p,n): bmesh.ops.bisect_plane(bm,geom=bm.verts[:]+bm.edges[:]+bm.faces[:],plane_co=V_(p),plane_no=V_(np.array(n)/np.linalg.norm(n)),clear_outer=True,dist=1e-5)
def cutside(p,n,side):
    """cut only one limb"""
    fs=[x for x in bm.faces if side(np.array([x.calc_center_median().x,x.calc_center_median().z,-x.calc_center_median().y]))]; es={e for x in fs for e in x.edges}; vs={q for x in fs for q in x.verts}; bmesh.ops.bisect_plane(bm,geom=list(vs)+list(es)+fs,plane_co=V_(p),plane_no=V_(np.array(n)/np.linalg.norm(n)),clear_outer=True,dist=1e-5)
hip=j('upperleg01.L')[1]; nk=j('neck01')
if GAR=='jersey':
    cut((0,hip+.012*k,0),(0,-1,.16)); cut((0,nk[1]+.036*k,nk[2]),(0,1,.52))
    for s,sg in(('L',1),('R',-1)): a,b=j('upperarm01.'+s),j('lowerarm01.'+s); p=a+(b-a)*.74; d=(b-a)/np.linalg.norm(b-a); cutside(p,d,lambda c,s=sg,a=a:c[0]*s>abs(a[0])*.95)
else:
    cut((0,hip+.075*k,0),(0,1,-.10))
    for s,sg in(('L',1),('R',-1)): a,b=j('upperleg01.'+s),j('lowerleg01.'+s); p=a+(b-a)*.70; d=(b-a)/np.linalg.norm(b-a); cutside(p,d,lambda c,s=sg:c[0]*s>0.004 and c[1]<hip-.12)
    bmesh.ops.delete(bm,geom=[x for x in bm.faces if abs(x.calc_center_median().x)>.27*k],context='FACES')
bmesh.ops.triangulate(bm,faces=[x for x in bm.faces if len(x.verts)>4]); bm.to_mesh(o.data); bm.free(); x=co(o); fc=[list(p.vertices) for p in o.data.polygons]
# ---- weights by nearest point on the guide mesh
def transfer(x,sv,st,SW):
    t=bvhtree.BVHTree.FromPolygons(sv.tolist(),st.tolist()); R=np.array([bary(p,sv,st[t.find_nearest(p)[2]],SW) for p in x]); return R/R.sum(1,keepdims=True)
def bary(p,sv,t,SW): a,b,c=sv[t]; e0,e1,e2=b-a,c-a,np.array(p)-a; d00,d01,d11,d20,d21=e0@e0,e0@e1,e1@e1,e2@e0,e2@e1; q=d00*d11-d01*d01+1e-18; y=np.clip((d11*d20-d01*d21)/q,0,1); z=np.clip((d00*d21-d01*d20)/q,0,1); return SW[t[0]]*max(0,1-y-z)+SW[t[1]]*y+SW[t[2]]*z
adj=[]
if True: # the same for the pattern itself
    E_=np.array(sorted({tuple(sorted((q[i],q[(i+1)%len(q)]))) for q in fc for i in range(len(q))})); m_=np.clip(1.4*np.exp(-((x[:,0]/.05)**2))*np.exp(-(((x[:,1]-hip+.02)/.15)**2)),0,1)*(x[:,2]<0)
    for _ in range(500): a=np.zeros_like(x); d=np.zeros(len(x)); np.add.at(a,E_[:,0],x[E_[:,1]]); np.add.at(d,E_[:,0],1); np.add.at(a,E_[:,1],x[E_[:,0]]); np.add.at(d,E_[:,1],1); x[:,2]=np.where(m_>.04,np.minimum(x[:,2],a[:,2]/d),x[:,2])
GW=transfer(x,v,bt,W); pose=PO['hoods']; bodyf=F[G=='body']; bw=skin(v,W,J,pose); ub,fb=compact(bodyf); bs=v[ub].copy(); m_=np.exp(-((bs[:,0]/.05)**2))*np.exp(-(((bs[:,1]-hip+.02)/.15)**2))*(bs[:,2]<0)
for _ in range(260): # cloth spans the hollows of the seat instead of following them
    a=np.zeros_like(bs); d=np.zeros(len(bs))
    for i in range(4): p_,q_=fb[:,i],fb[:,(i+1)%4]; np.add.at(a,p_,bs[q_]); np.add.at(d,p_,1); np.add.at(a,q_,bs[p_]); np.add.at(d,q_,1)
    bs[:,2]=np.where(m_>.03,np.minimum(bs[:,2],a[:,2]/np.maximum(d,1)),bs[:,2])   # only ever outward
bw=skin(bs,W[ub],J,pose)
if GAR=='jersey': bw=bw+normals_q(bw,fb)*(.0050*np.clip((hip+.11-bs[:,1])/.03,0,1)*(np.abs(bs[:,0])<.24))[:,None]
B=mesh('body',bw,fb); sm=B.modifiers.new('s','SUBSURF'); sm.levels=1; bpy.context.view_layer.objects.active=B; bpy.ops.object.modifier_apply(modifier='s'); c=B.modifiers.new('c','COLLISION'); B.collision.thickness_outer=.0022; B.collision.cloth_friction=9
# ---- garment: rest size a little smaller than the skin it covers, started slightly outside
nb=normals_=None
def vn(x,f):
    n=np.zeros_like(x); T=np.array([[q[0],q[i],q[i+1]] for q in f for i in range(1,len(q)-1)]); a=np.cross(x[T[:,1]]-x[T[:,0]],x[T[:,2]]-x[T[:,0]]); [np.add.at(n,T[:,i],a) for i in range(3)]; return n/np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-12)
sh=.965 if GAR=='jersey' else .93; px=skin(x,GW,J,pose); px=px+vn(px,fc)*(.004 if GAR=='jersey' else .0028); rest=x+vn(x,fc)*(.0045 if GAR=='jersey' else .001); 
o.data.vertices.foreach_set('co',np.stack([px[:,0],-px[:,2],px[:,1]],1).ravel()); o.data.update(); o.shape_key_add(name='Basis'); r=o.shape_key_add(name='rest'); 
# girth is tight, length is generous: that is what makes small folds across the body when bending
cen=GW@J; d_=rest-cen; R_=cen+d_*np.array([sh,1,sh]) if GAR=='bib' else np.stack([rest[:,0]*sh,rest[:,1],rest[:,2]],1); r.data.foreach_set('co',np.stack([R_[:,0],-R_[:,2],R_[:,1]],1).ravel().astype('f4')); r.value=0
from collections import Counter
ec=Counter(tuple(sorted((q[i],q[(i+1)%len(q)]))) for q in fc for i in range(len(q))); bd=np.unique([e for e,n in ec.items() if n==1]); pin=np.zeros(len(x)); kd=[Vector(px[i]) for i in bd]
from mathutils import kdtree; T=kdtree.KDTree(len(bd)); [T.insert(p,i) for i,p in enumerate(kd)]; T.balance(); dist=np.array([T.find(p)[2] for p in px]); w=np.clip(1-dist/(.022 if GAR=='jersey' else .03),0,1); vg=o.vertex_groups.new(name='pin'); [vg.add([int(i)],float(w[i])*.96,'REPLACE') for i in np.flatnonzero(w>0)]
cl=o.modifiers.new('cloth','CLOTH'); s=cl.settings; s.quality=6; s.mass=.16; s.tension_stiffness=22 if GAR=='jersey' else 30; s.compression_stiffness=8; s.shear_stiffness=6; s.bending_stiffness=.035 if GAR=='jersey' else .08; s.tension_damping=12; s.compression_damping=12; s.shear_damping=8; s.air_damping=2; s.vertex_group_mass='pin'; s.pin_stiffness=1; s.rest_shape_key=o.data.shape_keys.key_blocks['rest']; cl.collision_settings.collision_quality=3; cl.collision_settings.distance_min=.0012; cl.collision_settings.use_self_collision=False; cl.collision_settings.use_collision=True; cl.point_cache.frame_end=60
import time; t0=time.time(); N=int(os.environ.get('N','26')); 
for f_ in range(1,N+1): sc.frame_set(f_)
e=o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); q=np.empty(len(e.vertices)*3,'f4'); e.vertices.foreach_get('co',q); q=q.reshape(-1,3); out=np.stack([q[:,0],q[:,2],-q[:,1]],1).astype(float); print(GAR,len(x),'points',round(time.time()-t0,1),'s, moved',np.linalg.norm(out-px,axis=1).mean().round(4),np.linalg.norm(out-px,axis=1).max().round(3))
np.savez_compressed(f'{WK}/{WHO}_{GAR}.npz',ride=out,start=px,rest0=x,W=GW,f=np.array([list(q)+[-1]*(4-len(q)) for q in fc]))
