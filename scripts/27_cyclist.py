"""Racing cyclist (body and kit) and racing bicycle for the championship.
The body is the MakeHuman base mesh (CC0) in fitted kit; helmet, glasses and the bicycle are modelled here and copy no maker's design.
Usage: python 27_cyclist.py <makehuman data 1.3> <makehuman data 1.1.1> <skin texture folder> <out.glb> <out joints.json>
Colour alpha: 0 as is, .25 kit (rgb = share of first colour, second colour, white), .5 metal, .75 skin, 1 glossy dark, .125 bike paint (rgb as kit)"""
import sys,os,re,json,math,struct,numpy as np,bpy
A3,A1,TEX,OUT,JO=sys.argv[1:6]; H=os.path.dirname(os.path.abspath(__file__)); src=open(H+'/20_characters.py').read().split('B=base(); WT=')[0].replace("D3,D1,OUT=(sys.argv+['','',''])[1:4]",'D3,D1=A3,A1'); exec(src)
from mathutils import kdtree
V,T,F,FT,G=base(); W,par,JV=weights(len(V)); ix=BONES.index
cfg=dict(f=0,age=26,mix=.58,h=1.75,weight=-.75,muscle=.15,face={**N0,'head/head-oval':.5,'chin/chin-triangle':.2}); v=shape(V,cfg); J=np.array([v[JV[b]].mean(0) for b in BONES]); body=np.unique(F[G=='body']); y0=v[body,1].min(); s=1.75/(v[body,1].max()-y0); v=(v-[0,y0,0])*s; J=(J-[0,y0,0])*s
def R(ax,a): ax=ax/np.linalg.norm(ax); K=np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]]); return np.eye(3)+math.sin(a)*K+(1-math.cos(a))*K@K
# ---- fingers curl round the bar in the rest shape already
M=[None]*len(BONES); P=[None]*len(BONES); L=[np.eye(3) for _ in BONES]
for sd in 'LR':
    f=lambda n:J[ix(f'finger{n}.{sd}')]; along=f('2-2')-f('2-1'); across=f('3-1')-f('2-1'); ax=np.cross(along,np.cross(across,along)); ax/=np.linalg.norm(ax); palm=np.cross(along,ax); 
    ax=np.cross(np.cross(across,along),along)*(1 if sd=='L' else 1); ax/=np.linalg.norm(ax); k=1 if sd=='L' else 1
    # the axis runs across the knuckles; the sign that brings the fingertips toward the palm (down and in from the back of the hand)
    ax=across/np.linalg.norm(across); tip=J[ix(f'finger2-2.{sd}')]+along; inn=np.array([-1 if sd=='L' else 1,0,0.]); best=max((1,-1),key=lambda q:((R(ax,q*.9)@along)@inn))
    for n,a in(('2-1',62),('2-2',78),('3-1',66),('3-2',82)): L[ix(f'finger{n}.{sd}')]=R(ax,best*math.radians(a))
    L[ix(f'finger1-1.{sd}')]=R(along,-best*math.radians(18)); L[ix(f'finger1-2.{sd}')]=R(ax,best*math.radians(35))
for i in range(len(BONES)): p=par[i]; M[i]=(M[p] if p>=0 else np.eye(3))@L[i]; P[i]=P[p]+M[p]@(J[i]-J[p]) if p>=0 else J[i]
M=np.array(M);P=np.array(P); off=P-np.einsum('nij,nj->ni',M,J); v=np.einsum('vb,vbk->vk',W,np.einsum('bij,vj->vbi',M,v)+off[None])
B17=dict(pelvis=['root'],spine=['spine05','spine03'],chest=['spine01','clavicle.L','clavicle.R'],neck=['neck01'],head=['head'],uaL=['upperarm01.L'],faL=['lowerarm01.L','lowerarm02.L'],haL=['wrist.L'],uaR=['upperarm01.R'],faR=['lowerarm01.R','lowerarm02.R'],haR=['wrist.R'],thL=['upperleg01.L'],shL=['lowerleg01.L'],foL=['foot.L','toe1-1.L'],thR=['upperleg01.R'],shR=['lowerleg01.R'],foR=['foot.R','toe1-1.R']); K=list(B17); mp={b:i for i,(k,l) in enumerate(B17.items()) for b in l}
def m17(b):
    while b not in mp: b=BONES[par[ix(b)]]
    return mp[b]
Q=np.zeros((len(v),17)); [Q.__setitem__((slice(None),m17(b)),Q[:,m17(b)]+W[:,i]) for i,b in enumerate(BONES)]
JJ=dict(pelvis=J[ix('root')],spine=J[ix('spine05')],chest=J[ix('spine01')],neck=J[ix('neck01')],head=J[ix('head')],**{a+s_:J[ix(b+'.'+s_)] for a,b in(('ua','upperarm01'),('fa','lowerarm01'),('ha','wrist'),('th','upperleg01'),('sh','lowerleg01'),('fo','foot')) for s_ in 'LR'})
eye=(J[ix('eye.L')]+J[ix('eye.R')])/2; grip=np.mean([v[np.argsort(-Q[:,K.index('haL')])[:900]].mean(0)],0); toe=J[ix('toe1-1.L')]; un=lambda a:a/np.linalg.norm(a); HA=un(J[ix('finger2-1.L')]-J[ix('wrist.L')]); HC=un(J[ix('finger3-1.L')]-J[ix('finger2-1.L')]); json.dump({**{k:[round(float(x),4) for x in JJ[k]] for k in K},'eye':eye.round(4).tolist(),'grip':grip.round(4).tolist(),'toe':toe.round(4).tolist(),'along':HA.round(4).tolist(),'across':HC.round(4).tolist()},open(JO,'w'))
# ---- regions of the body
FB=F[G=='body']; TB=FT[G=='body']; dom=Q[FB].mean(1).argmax(1); c=v[FB].mean(1); nn=normals(v,FB); al=lambda a,b:np.clip(((c-JJ[a])@(JJ[b]-JJ[a]))/((JJ[b]-JJ[a])@(JJ[b]-JJ[a])),-.5,1.5)
name=np.array(K)[dom]; reg=np.full(len(FB),'skin',dtype='<U8'); core=np.isin(name,['pelvis','spine','chest']); nk=JJ['neck'][1]
reg[core&(c[:,1]>JJ['thL'][1]+.030)&(c[:,1]<nk+.035)]='jersey'; reg[(name=='neck')&(c[:,1]<nk+.028)]='jersey'; reg[core&(c[:,1]<=JJ['thL'][1]+.030)]='bib'
for sd in 'LR':
    t=al('ua'+sd,'fa'+sd); reg[(name=='ua'+sd)&(t<.66)]='jersey'; t=al('th'+sd,'sh'+sd); reg[(name=='th'+sd)&(t<.74)]='bib'; t=al('sh'+sd,'fo'+sd); reg[((name=='sh'+sd)&(t>.60))]='sock'; reg[(name=='fo'+sd)]='gone'; reg[(name=='fo'+sd)&(c[:,1]>.055)&(np.abs(c[:,2]-JJ['fo'+sd][2])<.075)]='sock'; reg[name=='ha'+sd]='glove'; t=al('fa'+sd,'ha'+sd); reg[(name=='fa'+sd)&(t>.95)]='glove'
im=bpy.data.images.load(TEX+'/skin_casual.webp'); im.colorspace_settings.name='Non-Color'; w_,h_=im.size; I=np.empty(w_*h_*4,'f4'); im.pixels.foreach_get(I); I=I.reshape(h_,w_,4)[...,:3]; k=max(1,w_//512); I=I[:h_//k*k,:w_//k*k].reshape(h_//k,k,w_//k,k,3).mean((1,3)); I=np.where(I<=.04045,I/12.92,((I+.055)/1.055)**2.4)
uvv=np.zeros((len(v),2)); uvv[FB.ravel()]=T[TB.ravel()]; skin=I[np.clip((uvv[:,1]*len(I)).astype(int),0,len(I)-1),np.clip((uvv[:,0]*I.shape[1]).astype(int),0,I.shape[1]-1)]
bpy.ops.wm.read_factory_settings(use_empty=True)
def smooth(x,f,n,mask):
    for _ in range(n):
        a=np.zeros_like(x); d=np.zeros(len(x))
        for i in range(4):
            j=f[:,i]; q=f[:,(i+1)%4]; np.add.at(a,j,x[q]); np.add.at(d,j,1); np.add.at(a,q,x[j]); np.add.at(d,q,1)
        x=np.where((mask&(d>0))[:,None],a/np.maximum(d,1)[:,None],x)
    return x
INF=dict(skin=0,jersey=.0065,bib=.0045,sock=.003,glove=.0012); RT=dict(skin=3600,jersey=3000,bib=1900,sock=700,glove=1800); near=[];
def decim(x,f,cols,w,n,keep=None):
    u,inv=np.unique(f,return_inverse=True); f=inv.reshape(f.shape); x0=x[u]; me=bpy.data.meshes.new('m'); me.from_pydata(x0.tolist(),[],f.tolist()); ob=bpy.data.objects.new('m',me); bpy.context.scene.collection.objects.link(ob); kd=kdtree.KDTree(len(u)); [kd.insert(p,i) for i,p in enumerate(x0)]; kd.balance(); tot=sum(len(q)-2 for q in f)
    if n<tot:
        d=ob.modifiers.new('d','DECIMATE'); d.ratio=n/tot
        if keep is not None: vg=ob.vertex_groups.new(name='k'); a=keep[u]; vg.add(np.flatnonzero(~a).tolist(),1.,'REPLACE'); vg.add(np.flatnonzero(a).tolist(),.12,'REPLACE'); d.vertex_group='k'; d.vertex_group_factor=.8
    mm=ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); mm.calc_loop_triangles(); p=np.array([q.co[:] for q in mm.vertices]); N=np.array([q.normal[:] for q in mm.vertices]); t=np.array([q.vertices[:] for q in mm.loop_triangles]); j=u[[kd.find(q)[1] for q in p]]; return p,N,t,cols[j],w[j]
def collect(scale):
    out=[]
    for r in INF:
        f=FB[reg==r]; x=v+nn*INF[r]
        if r=='bib': under=(Q[:,:3].sum(1)>.5)&(v[:,1]>JJ['thL'][1]+.020); x=np.where(under[:,None],v-nn*.010,x)
        if r=='skin': # skin goes a little way under the cloth, but nothing is kept where it can never be seen
            g=np.zeros(len(v),bool); g[f]=True; f=FB[g[FB].any(1)&((reg=='skin')|~np.isin(reg,['shoe']))]; x=v-nn*.0005*(~g[:,None])
        if r=='jersey': m=np.zeros(len(v),bool); m[f]=True; x=smooth(x,f,3,m); x=x+nn*.003
        col=np.ones((len(v),4)); X=v
        if r=='skin': col[:,:3]=skin; col[:,3]=.75; hd=Q[:,4]>.5; hair=hd&((X[:,1]>eye[1]+.075)|((X[:,2]<eye[2]-.10)&(X[:,1]>eye[1]-.055))); col[hair,:3]=skin[hair]*.18
        elif r=='jersey': col[:]=(1,0,0,.25)
        elif r=='bib': col[:]=(.022,.022,.025,0)
        elif r=='sock': col[:]=(.62,.62,.60,0)
        elif r=='glove': col[:]=(.025,.025,.028,0)
        if r=='bib': f=FB[(reg==r)|((reg=='jersey')&core&(c[:,1]<JJ['thL'][1]+.13))]
        n=int(RT[r]*scale); f=f[v[f][...,1].mean(1)>-9]; kp=(Q[:,4]>.4)&(v[:,2]>eye[2]-.09) if r=='skin' else None; out.append(decim(x,f,col,Q,n,kp))
    return out
def surf(P_,nu,nv,col,bone,close=False):
    """a grid surface: points (nu,nv,3), one colour per point"""
    p=np.array(P_).reshape(-1,3); f=np.array([[i*nv+j,(i+1)*nv+j,(i+1)*nv+(j+1)%nv,i*nv+(j+1)%nv] for i in range(nu-1) for j in range(nv if close else nv-1)]); N=normals(p,f); t=np.vstack([f[:,[0,1,2]],f[:,[0,2,3]]]); w=np.zeros((len(p),17)); w[:,bone]=1; return p,N,t,np.array(col).reshape(-1,4),w
def shoes(lo=False):
    out=[]; S_=[(-.066,.010,.022,.050),(-.060,.022,.006,.074),(-.040,.0305,.000,.090),(-.010,.0330,-.002,.094),(.020,.0335,-.002,.092),(.050,.0345,-.001,.086),(.080,.0375,.000,.076),(.110,.0420,.000,.067),(.140,.0455,.000,.059),(.170,.0450,.001,.052),(.195,.0400,.003,.045),(.215,.0310,.007,.038),(.226,.0160,.012,.030)]
    S_=S_[::2] if lo else S_; n=8 if lo else 20
    for sd,s_ in(('L',1),('R',-1)):
        a=JJ['fo'+sd]; d=(toe-J[ix('foot.L')])*(s_,0,1); yw=math.atan2(d[0],d[2]); P_=[];C_=[]
        for z,w,y0_,y1_ in S_:
            for k_ in range(n):
                q=2*math.pi*k_/n; e=2.6; cx_,sy=math.cos(q),math.sin(q); x_=w*np.sign(cx_)*abs(cx_)**(2/e)+(-s_*.006 if z>.1 else 0); y=(y0_+y1_)/2+(y1_-y0_)/2*np.sign(sy)*abs(sy)**(2/e); P_.append((a[0]+x_*math.cos(yw)+z*math.sin(yw),y,a[2]+z*math.cos(yw)-x_*math.sin(yw))); C_.append((.02,.02,.021,0) if y<y0_+.010 else (.045,.045,.05,0) if .035<z<.048 and sy>.2 else (.62,.62,.60,0))
        p,N,t,c_,w=surf(P_,len(S_),n,C_,K.index('fo'+sd),True); cen=p.reshape(len(S_),n,3).mean(1).repeat(n,0)
        if ((p-cen)*N).sum()<0: t=t[:,[0,2,1]]; N=-N
        out.append((p,N,t,c_,w))
        if not lo: ct=np.array([a[0]+.075*math.sin(yw),.080,a[2]+.075*math.cos(yw)]); out.append(rod([ct,ct+(0,.007,.002)],.011,.011,(.03,.03,.035,.5),K.index('fo'+sd),10,True))
    return out
def gear():
    hd=v[(Q[:,4]>.6)&np.isin(np.arange(len(v)),body)]; top=hd[:,1].max(); fr=hd[hd[:,1]>eye[1]+.03]; cx=0; zc=(fr[:,2].max()+fr[:,2].min())/2; rx=np.abs(fr[:,0]).max()+.017; rz=(fr[:,2].max()-fr[:,2].min())/2+.020; cy=eye[1]+.040; ry=top-cy+.028; out=[]; nu,nv=24,84; P_=[];C_=[]
    for i in range(nu):
        a=math.pi/2*(1-i/(nu-1))**1.0
        for j in range(nv):
            b=2*math.pi*j/nv; x,z=math.sin(b),math.cos(b); y=math.sin(a); q=math.cos(a); back=max(0,-z); drop=-.030*back*(1-y)+.012*max(0,z)*(1-y); X=x*q; ridge=math.cos(X*19+.0) ; vent=ridge<-.30 and .22<y<.93 and abs(x*q)<.80 and (abs(z*q+.12)>.10); r=1+(.030 if not vent else -.050)*min(1,y*3)
            P_.append((x*q*rx*r,cy+y*ry*r+drop,zc+z*q*(rz+.022*back*(1-y*.4))*r-.004)); C_.append((.012,.012,.012,0) if vent else ((0,1,0,.25) if y<.12 else (0,0,1,.25) if abs(X)<.55 else (1,0,0,.25)))
    out.append(surf(P_,nu,nv,C_,4,True)); P_=[];C_=[] # inner rim
    for i in range(3):
        for j in range(nv): b=2*math.pi*j/nv; x,z=math.sin(b),math.cos(b); back=max(0,-z); k=1-.055*i; P_.append((x*rx*k,cy-.030*back+.012*max(0,z)-(.004 if i==1 else -.006*i),zc+z*(rz+.022*back)*k-.004)); C_.append((.02,.02,.02,0))
    out.append(surf(P_,3,nv,C_,4,True)); P_=[];C_=[]; e=eye; R_=.076 # one wrap-round lens
    fx=v[(Q[:,4]>.6)&(np.abs(v[:,1]-e[1])<.012)]; zf=fx[:,2].max()
    for i in range(7):
        y=(i/6-.5)
        for j in range(27): a=(j/26-.5)*2.45; h=.044*(1-.30*abs(a/1.22)**2.4)-(.012 if abs(a)<.10 and i==0 else 0); P_.append((math.sin(a)*R_,e[1]+.003+y*h+(.010 if abs(a)<.12 and i==0 else 0),zf-.056+math.cos(a)*.070-.0)); C_.append((.10,.045,.02,1) if i<5 else (0,0,1,.25))
    p,N,t,c_,w=surf(P_,7,27,C_,4); 
    if (N[:,2].mean()<0): t=t[:,[0,2,1]]; N=-N
    out.append((p,N,t,c_,w))
    for sx in(-1,1): # temples and the chin strap
        a=np.array([sx*math.sin(1.2)*R_,e[1]+.010,zf-.056+math.cos(1.2)*.070]); b=np.array([sx*(rx-.012),e[1]+.004,zc+.005]); out.append(rod([a,b],.0028,.0045,(0,0,1,.25),4,5)); out.append(rod([np.array([sx*(rx-.012),cy+.0,zc+.045]),np.array([sx*(rx-.020),e[1]-.060,zc+.040]),np.array([sx*.022,e[1]-.128,zc+.052])],.0018,.0065,(.02,.02,.02,0),4,5)); out.append(rod([np.array([sx*(rx-.012),cy-.01,zc-.030]),np.array([sx*(rx-.020),e[1]-.060,zc+.036])],.0018,.0065,(.02,.02,.02,0),4,5))
    return out
def rod(pts,a,b,col,bone,n=8,cap=False):
    """tube with an oval section through points; a across, b along the vertical"""
    pts=np.array(pts,float); m=len(pts); P_=[];C_=[]
    for i in range(m):
        d=pts[min(i+1,m-1)]-pts[max(i-1,0)]; d/=np.linalg.norm(d)+1e-9; u=np.cross(d,[0,1,0]) if abs(d[1])<.97 else np.cross(d,[0,0,1]); u/=np.linalg.norm(u); w=np.cross(u,d); A=a[i] if hasattr(a,'__len__') else a; B_=b[i] if hasattr(b,'__len__') else b
        for j in range(n): t=2*math.pi*j/n; P_.append(pts[i]+u*math.cos(t)*A+w*math.sin(t)*B_); C_.append(col[i] if hasattr(col[0],'__len__') else col)
    p,N,t,c_,w=surf(P_,m,n,C_,bone,True); cen=pts[np.repeat(np.arange(m),n)]
    if ((p-cen)*N).sum()<0: t=t[:,[0,2,1]]; N=-N
    if cap:
        for i in(0,m-1): k=len(p); p=np.vstack([p,pts[i:i+1]]); dd=pts[0]-pts[1] if i==0 else pts[-1]-pts[-2]; dd/=np.linalg.norm(dd); N=np.vstack([N,dd[None]]); c_=np.vstack([c_,c_[i*n:i*n+1]]); w=np.vstack([w,w[:1]]); r=[[k,i*n+j,i*n+(j+1)%n] for j in range(n)]; r=np.array(r); q=np.cross(p[r[0,1]]-p[k],p[r[0,2]]-p[k])@dd; t=np.vstack([t,r if q>0 else r[:,[0,2,1]]])
    return p,N,t,c_,w
def crisp(p,N,t,c_,w):
    """one colour per triangle, so that painted edges do not blur into each other"""
    if (np.abs(c_[:,3]-.75)<.02).any(): return p,N,t,c_,w
    u,ci=np.unique(c_.round(4),axis=0,return_inverse=True); ci=ci.ravel(); q=ci[t]; m=q[:,0]; key=np.stack([t.ravel(),np.repeat(m,3)],1); k,inv=np.unique(key,axis=0,return_inverse=True); return p[k[:,0]],N[k[:,0]],inv.reshape(-1,3),u[k[:,1]],w[k[:,0]]
def pack(L_):
    o=0;P_=[];N_=[];I_=[];C_=[];S_=[]
    for p,N,t,c_,w in (crisp(*q) for q in L_): P_.append(p);N_.append(N);I_.append(t+o);C_.append(c_);S_.append(w);o+=len(p)
    w=np.vstack(S_); j=np.argsort(-w,1)[:,:2]; a=np.take_along_axis(w,j,1); a/=a.sum(1,keepdims=True); return dict(pos=np.vstack(P_),nrm=np.vstack(N_),idx=np.vstack(I_),col=np.vstack(C_),b2=np.stack([j[:,0],j[:,1],a[:,0]],1).astype('f4'))
# ---- bicycle: x across, z forward, origin on the road between the wheels. Bone slots: 0 frame, 1 rear wheel, 2 front wheel, 3 cranks, 4 handlebar and fork, 5/6 pedals, 7 chain
BB=(0,.272,-.085); AX=.335; ZR,ZF=-.495,.495
def bike(lo=False):
    o=[]; blk=(.014,.014,.015,0); rub=(.022,.022,.022,0); met=(.42,.42,.43,.5); dk=(.05,.05,.055,.5); f1=(1,0,0,.125); f2=(0,1,0,.125); f3=(0,0,1,.125); add=lambda *a,**k:o.append(rod(*a,**k)); ar=np.array; sg=22 if lo else 48
    def ring(z,r,a,b,col,bone,n):
        q=np.linspace(0,2*np.pi,sg+1); P_=[];C_=[]
        for t in q:
            for j in range(n): u=2*np.pi*j/n; P_.append((a*np.cos(u),AX+(r+b*np.sin(u))*np.cos(t),z+(r+b*np.sin(u))*np.sin(t))); C_.append(col)
        p,N,t,c_,w=surf(P_,sg+1,n,C_,bone,True); cen=np.repeat(np.stack([0*q,AX+r*np.cos(q),z+r*np.sin(q)],1),n,0)
        if ((p-cen)*N).sum()<0: t=t[:,[0,2,1]]; N=-N
        o.append((p,N,t,c_,w))
    for z,b in((ZR,1),(ZF,2)):
        ring(z,.322,.0135,.0130,rub,b,6 if lo else 10); ring(z,.293,.0125,.0230,(.020,.020,.022,.5),b,4 if lo else 8); add([(-.050,AX,z),(-.022,AX,z),(.022,AX,z),(.050,AX,z)],[.010,.019,.019,.010],[.010,.019,.019,.010],dk,b,8,cap=True)
        N_=10 if lo else 22
        for i in range(N_): a=2*np.pi*i/N_; a2=a+(.30 if i%4<2 else -.30); sx=.020*(1 if i%2 else -1); add([(sx,AX+.017*math.cos(a2),z+.017*math.sin(a2)),(sx*.12,AX+.274*math.cos(a),z+.274*math.sin(a))],.0009 if not lo else .0016,.0014,dk,b,3)
        for k_ in range(1 if lo else 1): # disc rotor and its spider
            x_=-.030; q=np.linspace(0,2*np.pi,(14 if lo else 40)+1); P_=[(x_+e_,AX+r*math.cos(t),z+r*math.sin(t)) for t in q for r,e_ in((.052,0),(.070,.0009),(.070,-.0009),(.052,0))]; o.append(surf(P_,len(q),4,[met]*len(P_),b)); [add([(x_,AX+.015*math.cos(t),z+.015*math.sin(t)),(x_,AX+.054*math.cos(t+.3),z+.054*math.sin(t+.3))],.0012,.004,dk,b,4) for t in np.linspace(0,2*np.pi,6)[:-1]]
        if not lo: add([(0,AX+.268,z),(0,AX+.236,z)],.0026,.0026,met,b,5) # valve
    n=6 if lo else 12; bb=ar(BB); st=ar((0,.775,-.232)); hd=ar((0,.785,.335)); hb=ar((0,.655,.378))
    add([hb+(0,.004,-.006),bb+(0,.02,.02)],[.023,.031],[.031,.040],[f1,f2],0,n); add([hd+(0,-.012,-.008),st+(0,-.006,.012)],[.017,.012],[.022,.014],[f3,f1],0,n); add([bb,bb+(st-bb)*.45,st],[.026,.017,.015],[.026,.026,.022],[f2,f1,f1],0,n); add([hb+(0,-.02,.006),hd+(0,.018,-.006)],[.022,.020],[.032,.028],[f1,f1],0,n,cap=True); add([bb+(-.043,0,0),bb+(.043,0,0)],.023,.023,blk,0,n,cap=True)
    for sx in(-1,1):
        add([(sx*.018,BB[1]+.002,BB[2]-.030),(sx*.036,.292,-.240),(sx*.055,AX-.004,ZR+.012)],[.009,.009,.007],[.019,.014,.011],[f2,f1,f1],0,n); add([(sx*.012,.640,-.200),(sx*.036,.520,-.330),(sx*.052,AX+.008,ZR+.004)],[.006,.006,.006],[.011,.009,.008],f1,0,n); add([(sx*.052,AX,ZR-.004),(sx*.060,AX,ZR+.0)],.016,.016,dk,0,8,cap=True)
        add([(sx*.020,.652,.386),(sx*.047,.612,.402),(sx*.052,.470,.452),(sx*.052,AX,ZF)],[.013,.011,.008,.007],[.024,.021,.015,.010],[f1,f1,f3,f1],4,n); add([(sx*.052,AX,ZF),(sx*.058,AX,ZF)],.013,.013,dk,4,8,cap=True)
    add([(0,.655,.386),(0,.700,.366)],.020,.026,f1,4,n)
    add([st+(0,-.01,.003),(0,.905,-.272)],.010,.015,blk,0,n) # aero post, rails, saddle
    if not lo: [add([(sx*.020,.921,-.350),(sx*.021,.906,-.290),(sx*.021,.906,-.240),(sx*.012,.920,-.190)],.0032,.0032,met,0,5) for sx in(-1,1)]
    P_=[];C_=[]; prof=[(-.385,.010,.944),(-.378,.050,.950),(-.355,.069,.952),(-.320,.071,.950),(-.285,.056,.946),(-.250,.036,.943),(-.205,.023,.943),(-.160,.019,.944),(-.128,.015,.942),(-.120,.004,.936)]
    for z,w,y in prof:
        for t in np.linspace(-1,1,5 if lo else 11): P_.append((t*w,y-.018*abs(t)**2.6-.004*(1-abs(t)),z)); C_.append((.018,.018,.019,0))
        for t in np.linspace(1,-1,3 if lo else 5): P_.append((t*w*.8,y-.024-.004*(1-abs(t)),z)); C_.append((.018,.018,.019,0))
    k_=(5+3) if lo else 16; p,N,t,c_,w=surf(P_,len(prof),k_,C_,0,True); 
    if (N[:3,1].mean()<0): t=t[:,[0,2,1]]; N=-N
    o.append((p,N,t,c_,w))
    # handlebar: tops, flat hoods, compact drops
    add([(0,.800,.334),(0,.838,.322)],.016,.016,blk,4,n,cap=True); add([(0,.822,.330),(0,.829,.395)],[.017,.015],[.019,.017],f1,4,n); add([(-.200,.832,.410),(-.150,.832,.402),(-.05,.829,.396),(.05,.829,.396),(.150,.832,.402),(.200,.832,.410)],[.012,.014,.014,.014,.014,.012],[.010,.009,.013,.013,.009,.010],blk,4,n)
    for sx in(-1,1):
        x=sx*.202; add([(x,.832,.408),(x,.831,.440),(x,.826,.468),(x*1.02,.800,.492),(x*1.04,.762,.496),(x*1.06,.727,.474),(x*1.07,.710,.436),(x*1.08,.706,.385),(x*1.08,.706,.350)],.0145,.0145,(.03,.03,.032,0),4,n,cap=True)
        add([(x,.838,.448),(x,.848,.485),(x*.99,.856,.525),(x*.98,.876,.553),(x*.98,.900,.560)],[.012,.015,.0145,.0125,.007],[.012,.019,.019,.016,.009],(.02,.02,.021,0),4,n,cap=True); add([(x*.99,.860,.546),(x*1.01,.815,.558),(x*1.03,.770,.545),(x*1.05,.742,.534)],[.005,.0075,.007,.004],[.006,.006,.006,.004],(.03,.03,.032,.5),4,5 if lo else 8,cap=True) # brake and gear lever
    add([(0,.846,.415),(0,.849,.470)],.019,.006,(.03,.03,.03,0),4,8,cap=True); o.append(surf([(sx_,.8555+.0005,z) for z in(.420,.476) for sx_ in(-.0165,.0165)],2,2,[(.05,.075,.055,1)]*4,4)); p,N,t,c_,w=o[-1]; o[-1]=(p,np.tile([0,1.,0],(4,1)),t if np.cross(p[t[0,1]]-p[t[0,0]],p[t[0,2]]-p[t[0,0]])[1]>0 else t[:,::-1],c_,w)
    # chainrings, cassette, cranks, pedals, derailleurs, chain
    X=.044
    def cog(r,x,z,y,bone,col,w_=.0022,m=36,sp=0):
        m=16 if lo else m; q=np.linspace(0,2*np.pi,m+1); P_=[(x+e,y+rr*math.cos(t),z+rr*math.sin(t)) for i,t in enumerate(q) for rr,e in((r*.80,w_),(r*(1.0 if i%2 else .975),w_),(r*(1.0 if i%2 else .975),-w_),(r*.80,-w_))]; o.append(surf(P_,m+1,4,[col]*len(P_),bone,True))
    cog(.103,X,BB[2],BB[1],3,dk,m=52); cog(.078,X-.007,BB[2],BB[1],3,dk,m=38); [add([(X,BB[1],BB[2]),(X,BB[1]+.088*math.cos(a),BB[2]+.088*math.sin(a))],.004,.009,blk,3,6) for a in np.linspace(0,2*np.pi,5)[:-1]+.5]
    for i in range(3 if lo else 8): cog(.030+i*.0050,.040-i*.0028,ZR,AX,1,met if i%2 else (.30,.30,.31,.5),.0011,m=24)
    for sx,s_,pb in((1,1,5),(-1,-1,6)): add([(sx*.056,BB[1],BB[2]),(sx*.066,BB[1],BB[2]+s_*.09),(sx*.072,BB[1],BB[2]+s_*.1725)],[.010,.0085,.009],[.017,.014,.012],blk,3,n,cap=True); y,z=BB[1],BB[2]+s_*.1725; add([(sx*.072,y,z),(sx*.140,y,z)],.0055,.0055,met,pb,6); add([(sx*.093,y,z-.036),(sx*.096,y,z+.006),(sx*.096,y,z+.048)],[.020,.032,.018],[.007,.009,.006],blk,pb,8,cap=True)
    add([(.052,AX-.022,ZR-.004),(.050,AX-.062,ZR+.010),(.046,AX-.120,ZR+.046)],[.007,.006,.005],[.013,.012,.010],dk,0,6,cap=True); cog(.022,.044,ZR+.008,AX-.068,0,blk,.003,m=14); cog(.022,.044,ZR+.044,AX-.130,0,blk,.003,m=14); add([(.052,.395,-.135),(.050,.372,-.120)],.006,.018,dk,0,6,cap=True)
    c_=[(BB[1]+.103,BB[2]),(AX+.046,ZR)],[(BB[1]-.103,BB[2]),(AX-.152,ZR+.046)],[(AX-.110,ZR+.030),(AX-.050,ZR+.028)]
    for (a,b) in c_:
        l=math.dist(a,b); m=max(2,round(l/(.0254 if not lo else .09)))
        for i in range(m): t0,t1=i/m,(i+(.62 if not lo else 1))/m; add([(X-.002,a[0]+(b[0]-a[0])*t0,a[1]+(b[1]-a[1])*t0),(X-.002,a[0]+(b[0]-a[0])*t1,a[1]+(b[1]-a[1])*t1)],.0032,.0046,(.16,.15,.14,.5),7,4)
    # calipers, cages and bottles, hose
    add([(-.046,AX+.040,ZF-.060),(-.046,AX+.090,ZF-.045)],.012,.016,blk,4,6,cap=True); add([(-.044,AX+.020,ZR+.078),(-.044,AX+.0,ZR+.125)],.012,.014,blk,0,6,cap=True)
    for a,b,col in((bb+(hb-bb)*.30+(0,.047,-.034),bb+(hb-bb)*.66+(0,.047,-.034),(0,0,1,.25)),(bb+(st-bb)*.26+(0,.012,.052),bb+(st-bb)*.60+(0,.012,.052),(0,1,0,.25))): d=(b-a)/np.linalg.norm(b-a); L_=np.linalg.norm(b-a); add([a,a+d*L_*.55,a+d*L_*.60,a+d*L_*.68,a+d*L_*.96,b,b+d*.006,b+d*.022],[.036,.0365,.031,.0365,.036,.026,.014,.012],[.036,.0365,.031,.0365,.036,.026,.014,.012],[col]*5+[blk]*3,0,8 if lo else 14,cap=True); add([a-d*.006,a+d*.05],.038,.038,blk,0,8 if lo else 14)
    if not lo:
        for sx in(-1,1): add([(sx*.19,.845,.470),(sx*.10,.800,.470),(sx*.02,.770,.420),(0,.745,.372)],.0025,.0025,blk,4,5)
    return o
near=collect(1)+gear()+shoes(); far=collect(.115)+shoes(True)
def lowgear():
    g=gear(); return [decim(p,t,c_,w,max(12,int(len(t)*k)))for (p,N,t,c_,w),k in zip(g[:1]+g[2:3],(.10,.14))]
def flip(m): m['pos']=m['pos']*(-1,1,1); m['nrm']=m['nrm']*(-1,1,1); m['idx']=m['idx'][:,::-1].copy(); return m   # drawn mirrored: +x is the rider's left, the chain belongs on the right
meshes=dict(cyclist=pack(near),cyclist_low=pack(far+lowgear()),bike=flip(pack(bike())),bike_low=flip(pack([decim(p,t,c_,w,max(8,int(len(t)*.55))) if len(t)>60 else (p,N,t,c_,w) for p,N,t,c_,w in bike(True)])))
bl=bytearray();bv=[];ac=[];ms=[]
def acc(a,ct,ty,mm=False):
    while len(bl)%4: bl.append(0)
    bv.append(dict(buffer=0,byteOffset=len(bl),byteLength=a.nbytes)); bl.extend(a.tobytes()); d=dict(bufferView=len(bv)-1,componentType=ct,count=a.size if ty=='SCALAR' else len(a),type=ty)
    if mm: d.update(min=a.min(0).tolist(),max=a.max(0).tolist())
    ac.append(d); return len(ac)-1
for n,m in meshes.items(): print(n,len(m['idx']),'triangles',len(m['pos']),'corners',m['pos'].min(0).round(3),m['pos'].max(0).round(3)); ms.append(dict(name=n,primitives=[dict(attributes=dict(POSITION=acc(m['pos'].astype('<f4'),5126,'VEC3',True),NORMAL=acc(m['nrm'].astype('<f4'),5126,'VEC3'),COLOR_0=acc(np.clip(m['col'],0,1).astype('<f4'),5126,'VEC4'),_LIMB=acc(m['b2'].astype('<f4'),5126,'VEC3')),indices=acc(m['idx'].astype('<u4').ravel(),5125,'SCALAR'))]))
js=json.dumps(dict(asset=dict(version='2.0',generator='asmara8k'),scene=0,scenes=[dict(nodes=list(range(len(ms))))],nodes=[dict(name=m['name'],mesh=i) for i,m in enumerate(ms)],meshes=ms,accessors=ac,bufferViews=bv,buffers=[dict(byteLength=len(bl)+(-len(bl)%4))])).encode(); js+=b' '*(-len(js)%4)
while len(bl)%4: bl.append(0)
open(OUT,'wb').write(struct.pack('<III',0x46546C67,2,28+len(js)+len(bl))+struct.pack('<II',len(js),0x4E4F534A)+js+struct.pack('<II',len(bl),0x004E4942)+bytes(bl)); print(os.path.getsize(OUT)>>10,'KB')
