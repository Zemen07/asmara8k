"""Hero cyclist, step 4: assemble every part for the browser. Skin (only what shows), cloth carried back to the rest position, gloves, socks, shoes, helmet, glasses, eyes,
lashes, brows and teeth, with weights, expression shapes, baked ambient occlusion and normals from the detailed versions.
Usage: python 31_hero_build.py <data 1.3> <data 1.1.1> <work folder> <rider> <out.glb>"""
import sys,os,json,math,glob,struct,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from hero_lib import *; from scipy.spatial import cKDTree; from mathutils import Vector,bvhtree
A3,A1,WK,WHO,OUT=sys.argv[1:6]; ns={}; src=open(os.path.dirname(os.path.abspath(__file__))+'/20_characters.py').read().split('# ---------------------------------------------------------------- the people')[0].replace("D3,D1,OUT=(sys.argv+['','',''])[1:4]","D3,D1=A3,A1"); ns.update(A3=A3,A1=A1); exec(src,ns); clo,fit=ns['clo'],ns['fit']
Z=np.load(f'{WK}/{WHO}_rig.npz'); v,T,F,FT,G,W,J=[Z[k] for k in('v','T','F','FT','G','W','J')]; B=list(Z['bones']); ix={b:i for i,b in enumerate(B)}; j=lambda n:J[ix[n]]; EX=['x_blink','x_squint','x_open','x_strain','x_smile','x_flare']; E={k:Z[k] for k in EX}; pose=json.load(open(f'{WK}/{WHO}_pose.json'))['hoods']
fb=F[G=='body']; ftb=FT[G=='body']; k=v[np.unique(fb),1].max()/1.8; tri=lambda q:np.vstack([q[:,[0,1,2]],q[:,[0,2,3]]])
def vn(x,t): n=np.zeros_like(x); a=np.cross(x[t[:,1]]-x[t[:,0]],x[t[:,2]]-x[t[:,0]]); [np.add.at(n,t[:,i],a) for i in range(3)]; return n/np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-12)
N=vn(v,tri(fb)); hip=j('upperleg01.L')[1]; nk=j('neck01'); eye=(j('eye.L')+j('eye.R'))/2; P={}
def part(name,pos,nrm,t,w,uv=None,col=None,pat=None,mor=None): P[name]=dict(pos=np.asarray(pos,float),nrm=np.asarray(nrm,float),idx=np.asarray(t,int),w=w,uv=np.zeros((len(pos),2)) if uv is None else uv,col=np.zeros((len(pos),3)) if col is None else np.asarray(col,float),pat=pat,mor=mor)
one=lambda n,b:np.eye(len(B))[[ix[b]]*n]
# ---------------------------------------------------------------- skin that shows
hem=dict(neck=lambda q:(q-[0,nk[1]+.036*k,nk[2]])@np.array([0,1,.52])/1.127); lim={}
for s,sg in(('L',1),('R',-1)):
    a,b=j('upperarm01.'+s),j('lowerarm01.'+s); d=(b-a)/np.linalg.norm(b-a); aw=W[:,[ix[n+'.'+s] for n in('upperarm01','upperarm02','lowerarm01','lowerarm02','wrist')]+[i for i,n in enumerate(B) if n.startswith('finger') and n.endswith(s)]].sum(1)>.5; lim['arm'+s]=lambda q,a=a+(b-a)*.74,d=d,m=aw:np.where(m,(q-a)@d,-1); lim['arm'+s+'_']=lambda q,a=a+(b-a)*.74,d=d,A=a,sg=sg:np.where(q[:,0]*sg>abs(A[0])*.95,(q-a)@d,9.)
    a,b=j('upperleg01.'+s),j('lowerleg01.'+s); d2=(b-a)/np.linalg.norm(b-a); lim['leg'+s]=lambda q,a=a+(b-a)*.70,d=d2,sg=sg:np.where((q[:,0]*sg>.004)&(q[:,1]<hip-.12),(q-a)@d,-1); lim['leg'+s+'_']=lambda q,a=a+(b-a)*.70,d=d2,sg=sg:np.where(q[:,0]*sg>.0,(q-a)@d,9.)
top=v[np.unique(fb)]; SOCK=.215*k
show=np.zeros(len(v),bool); show|=(hem['neck'](v)>-.075)&(np.abs(v[:,0])<.12); 
for s in 'LR': show|=lim['arm'+s](v)>-.030; show|=(lim['leg'+s](v)>-.030)&(v[:,1]>SOCK-.013)
# ---- how far along each finger (glove ends after the first joint)
GL=np.zeros(len(v))
for s in 'LR':
    wr,el=j('wrist.'+s),j('lowerarm01.'+s); d=(wr-el)/np.linalg.norm(wr-el); inh=np.isin(W.argmax(1),[ix[b] for b in B if b.endswith('.'+s) and (b.startswith('finger') or b.startswith('wrist') or b.startswith('lowerarm02'))]); g=(v-wr)@d+.020; g=np.where(inh,g,-1); cut_=np.full(len(v),9.)
    fw=np.stack([W[:,[ix[f'finger{f}-{n}.{s}'] for n in(1,2,3)]].sum(1) for f in range(1,6)],1); f=fw.argmax(1); on=fw.max(1)>.45
    for q in range(5):
        a,b=j(f'finger{q+1}-{2 if q==0 else 1}.{s}'),j(f'finger{q+1}-{3 if q==0 else 2}.{s}'); L=np.linalg.norm(b-a); m=on&(f==q); cut_[m]=((L*(.35 if q==0 else .78))-((v-a)@((b-a)/L)))[m]
    GL=np.where(inh,np.minimum(g,cut_),GL if s=='R' else -1); 
    if s=='L': GLl=GL.copy()
GL=np.maximum(GL,GLl); glove=(GL[fb]>-.0005).all(1); under=(GL[fb]>.006).all(1); keep=show[fb].any(1)&~under
head=(W[:,[ix[b] for b in('head','neck03','neck02','neck01','eye.L','eye.R')]].sum(1)>.5)
def skinpart(name,sel):
    q,qt=fb[sel],ftb[sel]; key=np.stack([q.ravel(),qt.ravel()],1); u,inv=np.unique(key,axis=0,return_inverse=True); inv=inv.reshape(-1,4); i=u[:,0]; part(name,v[i],N[i],tri(inv),W[i],T[u[:,1]],np.zeros((len(i),3)),None,{e:E[e][i] for e in EX} if name!='limbs' else None)
HU,HV=(.630,1.),(.134,.834); uvq=T[ftb]; inb=((uvq[...,0]>HU[0])&(uvq[...,1]>HV[0])&(uvq[...,1]<HV[1])).all(1); hd_=head[fb].all(1)|(head[fb].any(1)&inb)
skinpart('head',keep&hd_&inb); mth=(v[fb][...,1]>eye[1]-.115).all(1)&(np.abs(v[fb][...,0])<.05).all(1)&(v[fb][...,2]>eye[2]-.10).all(1); skinpart('mouth',keep&hd_&~inb&mth); skinpart('limbs',keep&(~hd_|(~inb&~mth))); P['head']['uv']=(P['head']['uv']-[HU[0],HV[0]])/[HU[1]-HU[0],HV[1]-HV[0]]
# ---------------------------------------------------------------- garments
def bnd(t): e=np.sort(np.vstack([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]),1); u,c=np.unique(e,axis=0,return_counts=True); return u[c==1]
def rim(p,n,t,extra,depth=.0016):
    """turn the edge of the cloth inward so that it has thickness"""
    d=np.vstack([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]); s=np.sort(d,1); u,inv,c=np.unique(s,axis=0,return_inverse=True,return_counts=True); d=d[c[inv.ravel()]==1]; b=np.unique(d); m=np.full(len(p),-1); m[b]=np.arange(len(b))+len(p); m2=m+len(b); out=np.zeros_like(p); np.add.at(out,d[:,0],np.cross(p[d[:,1]]-p[d[:,0]],n[d[:,0]])); np.add.at(out,d[:,1],np.cross(p[d[:,1]]-p[d[:,0]],n[d[:,1]])); o=out[b]/np.maximum(np.linalg.norm(out[b],axis=1)[:,None],1e-9)
    p2=np.vstack([p,p[b]+o*depth*.55-n[b]*depth*.5,p[b]-n[b]*depth]); n2=np.vstack([n,o,-n[b]*.4+o*.9]); a,b_=d[:,0],d[:,1]; q=np.vstack([np.stack([b_,a,m[a]],1),np.stack([b_,m[a],m[b_]],1),np.stack([m[b_],m[a],m2[a]],1),np.stack([m[b_],m2[a],m2[b_]],1)]); n2/=np.linalg.norm(n2,axis=1)[:,None]; return p2,n2,np.vstack([t,q]),[np.vstack([x,x[b],x[b]]) for x in extra]
def deci(p,t,n):
    o=mesh('d',p,t); m=o.modifiers.new('d','DECIMATE'); m.ratio=min(1,n/len(t)); e=o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); e.calc_loop_triangles(); q=np.empty(len(e.vertices)*3,'f4'); e.vertices.foreach_get('co',q); q=q.reshape(-1,3); r=np.array([x.vertices[:] for x in e.loop_triangles]); bpy.data.objects.remove(o); return np.stack([q[:,0],q[:,2],-q[:,1]],1).astype(float),r
bpy.ops.wm.read_factory_settings(use_empty=True)
def garment(name,cnt):
    z=np.load(f'{WK}/{WHO}_{name}.npz'); p,r0,GW,f=z['ride'],z['rest0'],z['W'],z['f']; t=np.vstack([f[:,[0,1,2]],f[f[:,3]>=0][:,[0,2,3]]]); y=r0[:,1]-(hip+.012*k)+.16*r0[:,2]
    if name=='bib': t=t[~((y[t]>.004).all(1)&(r0[t][:,:,1]>hip-.05).all(1))]
    if name=='jersey': # the back pockets sit a little proud, with an open top edge
        n=vn(p,t); h=r0[:,1]-hip; pk=(r0[:,2]<nk[2])*np.clip((.118-np.abs(r0[:,0]))/.012,0,1)*np.clip((h-.035)/.02,0,1)*(h<.168); p=p+n*(pk*.0032*(.4+.6*np.clip((h-.03)/.13,0,1)))[:,None]
    u,inv=np.unique(t,return_inverse=True); t=inv.reshape(-1,3); p,r0,GW=p[u],r0[u],GW[u]; n=vn(p,t)
    for _ in range(1): pass
    lp,lt=deci(p,t,cnt); d,i=cKDTree(p).query(lp,k=3); wgt=1/(d+1e-5); wgt/=wgt.sum(1,keepdims=True); tb=bvhtree.BVHTree.FromPolygons(p.tolist(),t.tolist()); h_=[tb.find_nearest(q) for q in lp.tolist()]; tt=t[[q[2] for q in h_]]; X_=np.array([list(q[0]) for q in h_]); e0,e1,e2=p[tt[:,1]]-p[tt[:,0]],p[tt[:,2]]-p[tt[:,0]],X_-p[tt[:,0]]; dt=lambda a,b:(a*b).sum(1); d00,d01,d11,d20,d21=dt(e0,e0),dt(e0,e1),dt(e1,e1),dt(e2,e0),dt(e2,e1); q_=d00*d11-d01**2+1e-20; b1=(d11*d20-d01*d21)/q_; b2=(d00*d21-d01*d20)/q_; bc=np.clip(np.stack([1-b1-b2,b1,b2],1),0,1); bc/=bc.sum(1,keepdims=True); mixw=lambda a:(a[tt]*bc[...,None]).sum(1); ln=mixw(n); ln/=np.linalg.norm(ln,axis=1)[:,None]; lr,lw=mixw(r0),mixw(GW)
    hd=np.full(len(lp),1.); be=bnd(lt); bt=cKDTree(lr[np.unique(be)]); hd=bt.query(lr)[0]
    pl=[np.abs(lim[('arm' if name=='jersey' else 'leg')+s+'_'](lr)) for s in 'LR']+([np.abs(hem['neck'](lr)),np.abs((hip+.012*k-lr[:,1])-.16*lr[:,2]*-1*-1)] if name=='jersey' else []); hd=np.minimum.reduce(pl)
    rn=vn(lr,lt)*(.0050 if name=='jersey' else .0022)
    lp,ln,lt,(lr,lw,rn,hd)=rim(lp,ln,lt,[lr,lw,rn,hd[:,None]]); rn2=ln*0; A,tr=blend(pose,lw,J); q=np.linalg.solve(A,(lp-tr)[...,None])[...,0]; qn=np.linalg.solve(A,ln[...,None])[...,0]; qn/=np.linalg.norm(qn,axis=1)[:,None]
    sd=np.minimum(np.abs(lr[:,0])-abs(j('upperarm01.L')[0])*1.02,.2)*10; sl=np.zeros(len(lr)); uv=np.zeros((len(lr),2)); uv[:,0]=np.abs(np.arctan2(lr[:,0],lr[:,2]-(nk[2]-.02)))*.135; uv[:,1]=lr[:,1]
    for s,sg in(('L',1),('R',-1)):
        a,b=(j('upperarm01.'+s),j('lowerarm01.'+s)) if name=='jersey' else (j('upperleg01.'+s),j('lowerleg01.'+s)); d_=(b-a)/np.linalg.norm(b-a); g=lr-a; along=g@d_; per=g-along[:,None]*d_; e1=np.cross(d_,[0,0,1.]); e1/=np.linalg.norm(e1); e2=np.cross(d_,e1); an=np.abs(np.arctan2(per@e2,per@e1*sg)); m=(lr[:,0]*sg>abs(a[0])*.98)&(along>-.02) if name=='jersey' else (lr[:,0]*sg>0)&(along>.10); uv[m,0]=an[m]*(.055 if name=='jersey' else .085); uv[m,1]=along[m]; sl[m]=np.clip(along[m]/np.linalg.norm(b-a),0,1)
    part(name,q,qn,lt,lw,uv,np.stack([hd[:,0]*10,sl,sd],1),lr,{'x_blink':lr+rn-q,'normal':(lambda a:a/np.maximum(np.linalg.norm(a,axis=1)[:,None],1e-9))(rn)-qn})
garment('jersey',12800); garment('bib',6200)
# ---------------------------------------------------------------- gloves: the hand itself, a little larger, open at the fingers
q=fb[glove]; u,inv=np.unique(q,return_inverse=True); t=tri(inv.reshape(q.shape)); p=v[u]+N[u]*.0011; hd=cKDTree(p[np.unique(bnd(t))]).query(p)[0]; pal=[]
for s in 'LR': a=j(f'finger3-1.{s}')-j(f'wrist.{s}'); c=j(f'finger5-1.{s}')-j(f'finger2-1.{s}'); n=np.cross(a,c)*(-1 if s=='L' else 1); pal.append(n/np.linalg.norm(n))
pm=np.where(p[:,0]>0,N[u]@pal[0],N[u]@pal[1]); p2,n2,t2,(w2,u2,h2,pm2)=rim(p,N[u],t,[W[u],p[:,:2]*1.,hd[:,None],pm[:,None]],.0013); part('glove',p2,n2,t2,w2,np.stack([p2[:,2],p2[:,1]],1),np.stack([h2[:,0]*20,pm2[:,0]*.5+.5,h2[:,0]*0],1),p2.copy())
# ---------------------------------------------------------------- socks: rings around the leg
bt=bvhtree.BVHTree.FromPolygons(v.tolist(),tri(fb).tolist()); PP=[];UV=[];TT=[];o0=0
for s in 'LR':
    a,b=j('foot.'+s),j('lowerleg01.'+s); nr,ns_=14,36; ys=np.linspace(.070*k,SOCK,nr); p=np.zeros((nr,ns_+1,3))
    for i,y in enumerate(ys):
        c=a+(b-a)*(y-a[1])/(b[1]-a[1]); 
        for q in range(ns_+1): an=q/ns_*2*np.pi; d=np.array([math.cos(an),0,math.sin(an)]); h=bt.ray_cast(Vector(c),Vector(d),.12)[0]; p[i,q]=np.array(h)+d*(.0019+.0005*(i>nr-4)) if h else c+d*.04
    p[:,-1]=p[:,0]; idx=np.arange(nr*(ns_+1)).reshape(nr,-1); quad=np.stack([idx[:-1,:-1],idx[1:,:-1],idx[1:,1:],idx[:-1,1:]],-1).reshape(-1,4)[:,::1]; PP.append(p.reshape(-1,3)); UV.append(np.stack(np.meshgrid(np.linspace(0,1,ns_+1),ys/SOCK),-1).reshape(-1,2)); TT.append(tri(quad)+o0); o0+=nr*(ns_+1)
p=np.vstack(PP); t=np.vstack(TT); uv=np.vstack(UV); n=vn(p,t); 
c=np.zeros(len(p)); c=(n[:,0]*(p[:,0]-np.sign(p[:,0])*abs(j('foot.L')[0]))).sum(); 
if c<0: t=t[:,::-1]; n=-n
wt=W[cKDTree(v[np.unique(fb)]).query(p)[1]*0+np.unique(fb)[cKDTree(v[np.unique(fb)]).query(p)[1]]]; p2,n2,t2,(w2,uv2)=rim(p,n,t,[wt,uv],.0016); part('sock',p2,n2,t2,w2,uv2,None,p2.copy())
# ---------------------------------------------------------------- hard parts: normals from the detailed shapes
hz=np.load(f'{WK}/{WHO}_helmet.npz'); sz=np.load(f'{WK}/{WHO}_shoe.npz')
def big(p,t,mn=150):
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components as cc; n=len(p); l=cc(coo_matrix((np.ones(len(t)*2),(np.r_[t[:,0],t[:,1]],np.r_[t[:,1],t[:,2]])),(n,n)),directed=False)[1]; c=np.bincount(l,minlength=n); return t[c[l[t[:,0]]]>=mn]
def hard(name,lp,lt,la,hp,ht,bone):
    lt=big(lp,lt,60); u,inv=np.unique(lt,return_inverse=True); lp,la,lt=lp[u],la[u],inv.reshape(-1,3); hn=vn(hp,ht); fn=vn(lp,lt); d,i=cKDTree(hp).query(lp,k=12); same=((hn[i]*fn[:,None]).sum(-1)>.45); w_=same/(d+1e-5)+1e-9; n=(hn[i]*w_[...,None]).sum(1); n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-9); return lp,n,lt,la,one(len(lp),bone)
p,n,t,a,w=hard('helmet',hz['lv'],hz['lf'],hz['la'],hz['hv'],hz['hf'],'head'); part('helmet',p,n,t,w,p[:,[0,2]],a,p.copy())
A=[hard('shoe',sz[s+'lv'],sz[s+'lf'],sz[s+'la'],sz[s+'hv'],sz[s+'hf'],'foot.'+s) for s in 'LR']; o=len(A[0][0]); p=np.vstack([A[0][0],A[1][0]]); part('shoe',p,np.vstack([A[0][1],A[1][1]]),np.vstack([A[0][2],A[1][2]+o]),np.vstack([A[0][4],A[1][4]]),p[:,[0,2]],np.vstack([A[0][3],A[1][3]]),p.copy())
for n_,a in(('lens','gl'),('frame','fr'),('strap','st')): p,t=hz[a+'v'],hz[a+'f']; part(n_,p,vn(p,t),t,one(len(p),'head'),np.stack([(p[:,0]-0)*8,(p[:,1]-eye[1])*16+.5],1))
# ---------------------------------------------------------------- eyes: globe with a raised cornea; brows, lashes, teeth
PP=[];TT=[];UV=[];WW=[];o0=0; nr,ns_=17,28
for s in 'LR':
    h=v[np.unique(F[G==('helper-l-eye' if s=='L' else 'helper-r-eye')])]; c=j('eye.'+s); r=np.median(np.linalg.norm(h-c,axis=1)); th=np.r_[np.linspace(0,.62,10),np.linspace(.75,1.7,7)]; p=[];uv=[]
    for a in th:
        x=r*math.sin(a); z=r*math.cos(a); lim_=.485; bul=.0011*max(0,1-(a/lim_)**2)**.8 if a<lim_ else 0
        for q in range(ns_+1): b=q/ns_*2*np.pi; p.append(c+[x*math.cos(b),x*math.sin(b),z+bul]); uv.append([a*math.cos(b),a*math.sin(b)])
    p=np.array(p); idx=np.arange(nr*(ns_+1)).reshape(nr,-1); PP.append(p); UV.append(uv); TT.append(tri(np.stack([idx[:-1,:-1],idx[1:,:-1],idx[1:,1:],idx[:-1,1:]],-1).reshape(-1,4))+o0); WW.append(one(len(p),'eye.'+s)); o0+=len(p); print('eye radius',r.round(4))
p=np.vstack(PP); t=np.vstack(TT); a=p[t]; t=t[np.linalg.norm(np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]),axis=1)>1e-12]; n=vn(p,t); n[np.abs(np.vstack(UV)).sum(1)<1e-6]=[0,0,1]; part('eye',p,n,t,np.vstack(WW),np.vstack(UV))
def soft(name,path,sel=None):
    g=clo(path); x=fit(g,v); f_,ft=g['F'],g['FT']
    if sel is not None: m=sel(x,f_); f_,ft=f_[m],ft[m]
    key=np.stack([f_.ravel(),ft.ravel()],1); u,inv=np.unique(key,axis=0,return_inverse=True); i=u[:,0]; t=tri(inv.reshape(-1,4)); w=np.clip((W[g['i']]*np.clip(g['w'],0,None)[...,None]).sum(1),0,None); w/=np.maximum(w.sum(1,keepdims=True),1e-9); part(name,x[i],vn(x[i],t),t,w[i],g['T'][u[:,1]],None,None,{e:(E[e][g['i']]*g['w'][...,None]).sum(1)[i] for e in EX})
CF=json.load(open(os.path.dirname(os.path.abspath(__file__))+'/heroes.json'))[WHO]; br=CF.get('brow',7)
soft('lash',f'{A1}/eyelashes/eyelashes01/eyelashes01.mhclo'); soft('teeth',f'{A1}/teeth/teeth_base/teeth_base.mhclo',lambda x,f:x[f][...,2].mean(1)>x[:,2].max()-.020)
# ---------------------------------------------------------------- ambient occlusion in the riding position
sc=bpy.context.scene; sc.render.engine='CYCLES'; sc.cycles.samples=48; sc.cycles.device='CPU'; w_=bpy.data.worlds.new('w'); sc.world=w_; w_.light_settings.distance=.16; obs={}
for n,p in P.items():
    if n in('lens','lash','brow','teeth'): continue
    o=mesh(n,skin(p['pos'],p['w'],J,pose),p['idx']); a=o.data.color_attributes.new('ao','FLOAT_COLOR','POINT'); o.data.color_attributes.active_color=a; o.data.materials.append(mat(n,(1,1,1))); obs[n]=o
sc.render.bake.target='VERTEX_COLORS'
for o in obs.values(): o.select_set(True); bpy.context.view_layer.objects.active=o
bpy.ops.object.bake(type='AO',target='VERTEX_COLORS')
for n,o in obs.items(): a=np.empty(len(o.data.vertices)*4,'f4'); o.data.color_attributes['ao'].data.foreach_get('color',a); P[n]['ao']=a.reshape(-1,4)[:,0]
# ---------------------------------------------------------------- write
bl=bytearray();bv=[];ac=[];ms=[]
def acc(a,ct,ty,mm=False,norm=False):
    while len(bl)%4: bl.append(0)
    st=a[0].nbytes if a.ndim>1 else 0; bv.append(dict(buffer=0,byteOffset=len(bl),byteLength=a.nbytes,**({'byteStride':st} if st else {}))); bl.extend(a.tobytes()); d=dict(bufferView=len(bv)-1,componentType=ct,count=len(a),type=ty)
    if mm: d.update(min=a.min(0).tolist(),max=a.max(0).tolist())
    if norm: d['normalized']=True
    ac.append(d); return len(ac)-1
rd=lambda a,b:(np.round(np.asarray(a)*2**b)/2**b).astype('<f4')
tot=0
for n,p in P.items():
    o=np.argsort(-p['w'],1)[:,:4]; w=np.take_along_axis(p['w'],o,1); w/=w.sum(1,keepdims=True); wi=np.round(w*255).astype(int); wi[:,0]+=255-wi.sum(1); ao=p.get('ao',np.ones(len(p['pos']))); 
    at=dict(POSITION=acc(rd(p['pos'],15),5126,'VEC3',True),NORMAL=acc(np.c_[np.round(p['nrm']*127),np.zeros(len(ao))].astype('i1'),5120,'VEC3',norm=True),TEXCOORD_0=acc(rd(p['uv'],14),5126,'VEC2'),_DAT=acc(np.c_[ao,np.clip(p['col'],-8,8)/8].astype('<f4'),5126,'VEC4'),JOINTS_0=acc(np.where(wi>0,o,0).astype('u1'),5121,'VEC4'),WEIGHTS_0=acc(wi.astype('u1'),5121,'VEC4',norm=True))
    if p['pat'] is not None: at['_PAT']=acc((p['pat']/2).astype('<f4'),5126,'VEC3')
    pr=dict(attributes=at,indices=acc(p['idx'].astype('<u2' if len(ao)<65000 else '<u4').ravel(),5123 if len(ao)<65000 else 5125,'SCALAR'))
    if p['mor']: pr['targets']=[dict(POSITION=acc(rd(p['mor'][e],15),5126,'VEC3',True),**(dict(NORMAL=acc(p['mor']['normal'].astype('<f4'),5126,'VEC3')) if 'normal' in p['mor'] else {})) for e in (EX if n not in('jersey','bib') else EX[:1])]
    ms.append(dict(name=n,primitives=[pr])); tot+=len(p['idx']); print(n,len(p['idx']),'triangles',len(ao),'corners, ao',float(np.mean(ao).round(2)))
js=json.dumps(dict(asset=dict(version='2.0',generator='asmara8k'),scene=0,scenes=[dict(nodes=list(range(len(ms))))],nodes=[dict(name=m['name'],mesh=i) for i,m in enumerate(ms)],meshes=ms,accessors=ac,bufferViews=bv,buffers=[dict(byteLength=len(bl)+(-len(bl)%4))])).encode(); js+=b' '*(-len(js)%4)
while len(bl)%4: bl.append(0)
open(OUT,'wb').write(struct.pack('<III',0x46546C67,2,28+len(js)+len(bl))+struct.pack('<II',len(js),0x4E4F534A)+js+struct.pack('<II',len(bl),0x004E4942)+bytes(bl)); print(tot,'triangles',os.path.getsize(OUT)>>10,'KB'); np.savez(f'{WK}/{WHO}_parts.npz',**{f'{n}_{a}':p[a] for n,p in P.items() for a in('pos','nrm','idx','w','ao','uv') if a in p})
