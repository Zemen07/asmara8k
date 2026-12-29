"""Vehicles seen in photographs of Asmara (see src/data/evidence.ts). Same signed-distance bodies as 07_models.py, but triangles are cut exactly along window, lamp and sill lines so edges are crisp.
Usage: python 11_vehicles.py outDir"""
import numpy as np,sys,os,importlib.util
from multiprocessing import Pool
here=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,here); from glb import write_glb
sp=importlib.util.spec_from_file_location('m7',here+'/07_models.py'); m7=importlib.util.module_from_spec(sp); sp.loader.exec_module(m7)
sm,ell,rbox,vol,mesh,orient,poly2,tube,M=(getattr(m7,k) for k in('sm','ell','rbox','vol','mesh','orient','poly2','tube','M'))
CAR=dict(
 sedan=dict(L=4.2,W=1.64,body=[(-2.08,.23),(-2.1,.84),(-1.98,.95),(-1.1,.98),(.74,.95),(1.92,.80),(2.08,.70),(2.1,.25)],cab=[(-1.46,.94),(-1.0,1.35),(.10,1.38),(.86,.92)],wh=(-1.24,1.28),r=.29,belt=.96,tum=.2,pil=[-.40],door=[-1.0,-.40,.62],round=.07),
 taxi=dict(L=4.05,W=1.68,body=[(-1.98,.23),(-2.0,.88),(-1.8,1.02),(-1.0,1.04),(.95,.98),(1.75,.80),(1.99,.60),(2.0,.23)],cab=[(-1.7,.98),(-1.05,1.42),(.1,1.46),(1.12,.94)],wh=(-1.2,1.25),r=.3,belt=1.0,tum=.24,pil=[-.42],door=[-1.05,-.42,.68],round=.13),
 seicento=dict(L=3.25,W=1.38,body=[(-1.6,.27),(-1.62,.60),(-1.42,.86),(-.95,.98),(.72,.93),(1.36,.84),(1.58,.62),(1.6,.26)],cab=[(-1.12,.92),(-.68,1.33),(.12,1.38),(.72,.9)],wh=(-1.0,1.0),r=.27,belt=.93,tum=.24,pil=[-.36],door=[-.36,.56],round=.14),
 beetle=dict(L=4.05,W=1.5,body=[(-2.0,.27),(-1.98,.6),(-1.72,.92),(-1.1,1.12),(.6,.98),(1.3,.95),(1.85,.70),(2.0,.4)],cab=[(-1.42,.98),(-.85,1.38),(-.12,1.49),(.42,1.40),(.70,.94)],wh=(-1.2,1.2),r=.32,belt=1.0,tum=.24,pil=[-.44],door=[-.44,.55],round=.17),
 pickup=dict(L=4.9,W=1.7,body=[(-2.42,.5),(-2.44,1.06),(-.95,1.08),(1.0,1.10),(2.25,1.0),(2.42,.86),(2.42,.46)],cab=[(-1.0,1.04),(-.88,1.70),(.42,1.72),(1.08,1.06)],wh=(-1.5,1.45),r=.37,belt=1.10,tum=.15,pil=[-.26],door=[-.9,-.26,.78],round=.06),
 minibus=dict(L=4.6,W=1.68,body=[(-2.28,.27),(-2.3,1.12),(1.75,1.12),(2.2,.95),(2.28,.7),(2.26,.27)],cab=[(-2.28,1.0),(-2.2,1.92),(1.05,1.95),(1.86,1.04)],wh=(-1.3,1.45),r=.31,belt=1.1,tum=.1,pil=[-1.2,.0],door=[-1.2,0,1.0],round=.09),
 coaster=dict(L=6.9,W=2.02,body=[(-3.4,.42),(-3.43,1.3),(3.1,1.3),(3.42,1.05),(3.42,.42)],cab=[(-3.42,1.15),(-3.36,2.5),(2.7,2.54),(3.2,1.2)],wh=(-1.9,2.1),r=.38,belt=1.32,tum=.08,pil=[-2.6,-1.6,-.6,.4,1.4],door=[.95,1.85],round=.12),
 bus=dict(L=10.4,W=2.46,body=[(-5.15,.42),(-5.18,1.3),(5.1,1.3),(5.18,.9),(5.15,.42)],cab=[(-5.16,1.15),(-5.1,2.92),(4.98,2.95),(5.12,1.15)],wh=(-2.9,2.9),r=.48,belt=1.28,tum=.04,pil=[-3.9,-2.7,-1.5,-.3,.9,2.1],door=[3.55,4.55,-.2,.9],round=.08),
 bluebus=dict(L=9.6,W=2.4,body=[(-4.75,.5),(-4.78,1.55),(4.7,1.55),(4.78,1.1),(4.75,.5)],cab=[(-4.76,1.4),(-4.72,2.85),(4.62,2.88),(4.74,1.4)],wh=(-2.5,2.9),r=.5,belt=1.6,tum=.05,pil=[-3.7,-2.5,-1.3,-.1,1.1,2.3],door=[3.6,4.4],round=.12))
BIG=('bus','bluebus','coaster')
def split(v,n,f,g):
    """cut triangles along g=0"""
    s=g>0; k=s[f].sum(1); keep=(k==0)|(k==3); T=f[~keep]; N=[f[keep]]; V=[v]; Q=[n]; base=len(v); cache={}; nv=[]; nn=[]; out=[]
    def mid(a,b):
        a,b=(a,b) if a<b else (b,a)
        if (a,b) not in cache:
            t=np.clip(g[a]/(g[a]-g[b]),.02,.98); cache[a,b]=base+len(nv); nv.append(v[a]+(v[b]-v[a])*t); q=n[a]+(n[b]-n[a])*t; nn.append(q/(np.linalg.norm(q)+1e-9))
        return cache[a,b]
    for t in T:
        w=s[t]; i=int(np.argmax(w)) if w.sum()==1 else int(np.argmin(w)); a,b,c=t[i],t[(i+1)%3],t[(i+2)%3]; p,q=mid(a,b),mid(a,c); out+= [(a,p,q),(p,b,c),(p,c,q)]
    if out: N.append(np.array(out)); V.append(np.array(nv)); Q.append(np.array(nn))
    return np.vstack(V),np.vstack(Q),np.vstack(N)
def car(kind,far=False):
    k=CAR[kind]; W=k['W']/2; L=k['L']/2; r=k['r']; big=kind in BIG; belt=k['belt']; top=max(p[1] for p in k['cab']); R0=k['round']; ly={'sedan':.70,'taxi':.70,'seicento':.72,'beetle':.77,'pickup':.88,'minibus':.80,'coaster':.86,'bus':.82,'bluebus':.95}[kind]
    rnd=kind in('beetle','seicento')
    def comp(P):
        x=np.abs(P[...,0]); y=P[...,1]; z=P[...,2]; zy=np.stack([z,y],-1); tp=1-(.05 if big else .10+R0*.25)*np.clip(np.abs(z)/L,0,1.1)**4; tb=1-.05*np.clip((.55-y)/.4,0,1)-.03*np.clip((y-.7)/.5,0,1)
        def ext(d,w,R): q=np.stack([d+R,x-w+R],-1); return np.linalg.norm(np.maximum(q,0),axis=-1)+np.minimum(q.max(-1),0)-R
        body=ext(poly2(k['body'],zy),W*tp*tb,R0); cab=ext(poly2(k['cab'],zy),(W-.05)*tp-k['tum']*np.clip((y-belt)/(top-belt),0,1.2),R0*.9); sh=sm(body,cab,.03)
        if rnd:  # separate wings
            for wz in k['wh']: sh=sm(sh,np.maximum(np.hypot(z-wz,(y-r)*1.02)-(r+.14),np.abs(x-W+.10)-.11)-.02,.06)
        for wz in k['wh']: sh=np.maximum(sh,-np.maximum(np.hypot(z-wz,y-r)-(r+.045),W-.28-x))
        if not far:
            for dz in k['door']: sh=np.maximum(sh,-np.maximum(np.maximum(np.abs(z-dz)-.007,W*tp-.03-x),np.maximum(.33-y,y-belt)))
        if kind=='pickup': sh=np.maximum(sh,-rbox(P,(0,1.0,-1.72),(W-.08,.42,.64),.03))
        wh=np.full(x.shape,9.)
        for wz in k['wh']:
            rr=np.hypot(z-wz,y-r); wh=np.minimum(wh,np.maximum(rr-r,np.abs(x-W+.12)-.09)-.012); wh=np.maximum(wh,-np.maximum(rr-r*.62,W-.045-x)); wh=np.minimum(wh,np.maximum(rr-r*.2,np.abs(x-W+.085)-.03)-.008)
        bz=L-.02; by=.45 if not big else .58; bh=.05 if rnd else .075
        bum=np.minimum(rbox(P,(0,by,bz),(W*.88,bh,.055),.035),rbox(P,(0,by+.01,-bz),(W*.88,bh,.055),.035))
        lq=P.copy(); lq[...,0]=x; lz={'beetle':1.74,'seicento':1.49}.get(kind,L-.06)
        hl=ell(lq,(W*.72,ly,lz),(.095,.095,.09)) if rnd else rbox(lq,(W*.70,ly,lz),(.17 if kind!='taxi' else .2,.06 if kind!='taxi' else .085,.09),.03 if kind!='taxi' else .07)
        tl=ell(lq,(W*.80,ly+.02,-L+.16),(.055,.09,.08)) if rnd else rbox(lq,(W*.78,ly+(.1 if not big else .15),-L+.055),(.11,.09,.07),.025)
        mz=[p for p in k['cab']][-1][0]; mi=ell(lq,(W+.055,belt+.08,mz-.28),(.075,.055,.04)) if not big else rbox(lq,(W+.12,belt+.55,L-.25),(.05,.17,.05),.03)
        o=dict(shell=sh,wheel=wh,bumper=bum,head=hl,tail=tl,mirror=mi)
        if kind=='taxi': o['sign']=rbox(P,(0,top+.045,-.3),(.19,.06,.075),.02)
        return o
    s=({True:.055,False:.024}[big] if kind!='coaster' else .036) if not far else (.075 if not big else .12); P,lo,s=vol((-W-.24,-.02,-L-.15),(W+.24,top+.2,L+.15),s); D=np.stack(list(comp(P).values())).min(0); v,n,f=mesh(D,lo,s,(15000 if not big else 14000) if not far else 1500)
    F=lambda q:np.stack(list(comp(q).values())).min(0); v,n,f=orient(v,n,f,F); E=.012
    # window field: >0 inside glass. Side panes keep clear of the pillars, front and rear panes of the corners
    def glass(p):
        x=np.abs(p[:,0]); y=p[:,1]; z=p[:,2]; e=poly2(k['cab'],p[:,[2,1]]); lim=W-(.15 if not big else .12)-k['tum']*.8*np.clip((y-belt)/(top-belt),0,1); yy=np.minimum(y-belt-.03,top-(.075 if not big else .32)-y)
        a=np.minimum(yy,-e-(.075 if not big else .06)); 
        for q in k['pil']: a=np.minimum(a,np.abs(z-q)-.03)
        if kind=='minibus': a=np.maximum(a,-9)
        a=np.minimum(a,x-lim-.05); b=np.minimum(yy,lim-x); 
        if kind=='pickup': b=np.where(z<-1.06,-1.,b)
        return np.maximum(a,b)
    PL=[lambda p:p[:,1]-(belt+.03),lambda p:p[:,1]-(top-(.075 if not big else .32))]+[(lambda p,z=q+d:np.where(p[:,1]>belt-.1,p[:,2]-z,-1.)) for q in k['pil'] for d in(-.03,.03)]
    if kind in('sedan','pickup','minibus'): PL+=[lambda p:p[:,1]-ly-.058,lambda p:p[:,1]-ly+.058]
    if kind=='bluebus': PL+=[lambda p:p[:,1]-1.02,lambda p:p[:,1]-1.08]
    wf=lambda p:np.where(np.minimum(*[np.hypot(p[:,2]-w,p[:,1]-r) for w in k['wh']])<r*1.02,1,0)
    for q in(.24,.63): PL.append(lambda p,q=q:np.minimum(*[np.hypot(p[:,2]-w,p[:,1]-r) for w in k['wh']])-r*q)
    for g in PL: v,n,f=split(v,n,f,g(v))
    G=[glass]
    if not big: G.append(lambda p:(.30 if not rnd else .16)-p[:,1])
    if kind in('sedan','pickup','minibus'): G.append(lambda p:np.minimum(np.minimum(p[:,2]-L+.13,.058-np.abs(p[:,1]-ly)),W*.46-np.abs(p[:,0])))   # grille
    if kind=='bluebus': G+= [lambda p:p[:,1]-belt+.22,lambda p:np.minimum(p[:,1]-1.02,1.08-p[:,1])]
    for q in('bumper','head','tail','sign'):
        if q in comp(v[:2]) : G.append(lambda p,q=q:(lambda e:e['shell']-e[q])(comp(p)))
    for g in G: v,n,f=split(v,n,f,g(v))
    gn=np.stack([F(v+np.eye(3)[i]*E)-F(v-np.eye(3)[i]*E) for i in range(3)],-1); gl=np.linalg.norm(gn,axis=1)[:,None]; n=np.where(gl>1e-6,gn/(gl+1e-9),n)
    ct=v[f].mean(1); fn=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]); fa=np.linalg.norm(fn,axis=1); ok=fa>1e-9; f,ct,fn=f[ok],ct[ok],fn[ok]/fa[ok][:,None]
    e=comp(ct); ks=list(e); kk=np.array(ks,object)[np.stack([np.abs(e[q])+(.002 if q=='shell' else 0) for q in ks]).argmin(0)]; gg=[g(ct)>0 for g in G]; c=np.zeros((len(f),4)); BLK=(.02,.02,.02,0)
    for i,q in enumerate(kk):
        x,y,z=ct[i]
        if q=='shell':
            c[i]=(1,1,1,.25)
            if gg[0][i]: c[i]=(.02,.025,.028,.5)
            elif fn[i,1]<-.8 or (not big and gg[1][i]): c[i]=BLK
            elif kind in('sedan','pickup','minibus') and gg[2][i]: c[i]=BLK
            elif kind=='bluebus' and (gg[1][i] or gg[2][i]): c[i]=(.82,.83,.82,0)
        elif q=='wheel':
            wz=min(k['wh'],key=lambda w:abs(w-z)); rr=np.hypot(z-wz,y-r); c[i]=(.42,.42,.43,0) if rr<r*.24 else (.30,.30,.31,0) if rr<r*.63 else (.018,.018,.018,0)
        elif q=='bumper': c[i]=(.55,.55,.56,0) if rnd or kind=='sedan' else (.05,.05,.05,0) if kind!='taxi' else (1,1,1,.25)
        elif q=='head': c[i]=(.8,.8,.76,.75)
        elif q=='tail': c[i]=(.35,.02,.015,1)
        elif q=='mirror': c[i]=(1,1,1,.25) if not big else BLK
        elif q=='sign': c[i]=(.9,.88,.8,0)
    key=np.unique(np.concatenate([np.column_stack([f[:,j],np.round(c*50)]) for j in range(3)]),axis=0,return_inverse=True); u,inv=key[0],key[1].ravel(); nf=inv.reshape(3,-1).T; vi=u[:,0].astype(int)
    m=M(); m.add(v[vi],n[vi],nf,u[:,1:]/50.)
    AMB=(.62,.20,.012,0)
    def box(cx,cy,cz,a,b,d,col):
        V=[];N=[];Fc=[]
        for ax in range(3):
            for sg in(-1,1):
                nrm=np.zeros(3); nrm[ax]=sg; u_=np.roll(nrm,1); w_=np.cross(nrm,u_); h=np.array([a,b,d]); q=[(nrm+su*u_+sw*w_)*h+np.array([cx,cy,cz]) for su,sw in((-1,-1),(1,-1),(1,1),(-1,1))]; o=len(V); V+=q; N+=[nrm]*4; Fc+=[(o,o+1,o+2),(o,o+2,o+3)]
        m.add(np.array(V),np.array(N),np.array(Fc),col)
    for sx in(-1,1):   # indicators on all four corners
        box(sx*W*.9 if not rnd else sx*W*.78,ly-(.0 if not rnd else .17),L-.11 if not rnd else L-.16,.035,.045,.055,AMB); box(sx*W*.9 if not rnd else sx*W*.80,ly+.1 if not rnd else ly+.13,-L+(.055 if not rnd else .2),.03,.04,.06,AMB)
    # number plates: vertex colour holds the picture coordinates, blue = 1 and alpha = .125 mark them for the shader
    def plate(z,y,sg):
        a,b=.165,.085 if not rnd else .08; x=[sg*a,-sg*a,-sg*a,sg*a]; V=np.array([(x[0],y-b,z),(x[1],y-b,z),(x[2],y+b,z),(x[3],y+b,z)]); m.add(V,np.tile((0,0,float(sg)),(4,1)),np.array([(0,1,2),(0,2,3)]) if sg<0 else np.array([(0,1,2),(0,2,3)])[:, ::1],np.array([(0,0,1,.125),(1,0,1,.125),(1,1,1,.125),(0,1,1,.125)]))
    py=(.45 if not big else .58); plate(L+.045,py+.005,1); plate(-L-.05 if not rnd else -L-.0,py+(.16 if not rnd else .17) if not big else py+.02,-1)
    if not far:
        if rnd:   # engine lid louvres
            for j in range(5 if kind=='seicento' else 9):
                if kind=='seicento': [box(sx*.2,.66+j*.032,-1.50+j*.035,.13,.006,.02,BLK) for sx in(-1,1)]
                else: box((j-4)*.055,.965,-1.60,.012,.035,.03,BLK)
        CH=(.5,.5,.5,0)
        for sx in(-1,1):
            for dz in k['door'][:-1] if not big else []: box(sx*(W-.012),belt-.10,dz+.13,.018,.013,.06,CH if rnd or kind in('sedan',) else (1,1,1,.25))
        cz=k['cab'][-1][0]
        for sx in(-.35,.12): m.add(*tube((sx*W,belt+.02,cz-.04),(sx*W+.42*W,belt+.19,cz-.24),.007,5),BLK)
        m.add(*tube((W*.5,.27,-L+.3),(W*.5,.27,-L-.06),.024,8),(.12,.11,.10,0))
        if kind=='sedan': m.add(*tube((-W*.8,belt-.02,1.0),(-W*.84,belt+.62,.8),.004,4),CH)
        if kind=='bluebus':
            RK=(.12,.33,.62,0)
            for sx in(-1,1): m.add(*tube((sx*.95,top+.2,-4.1),(sx*.95,top+.2,2.6),.018,6),RK); m.add(*tube((sx*.7,.6,-L-.03),(sx*.7,top+.15,-L-.03),.018,6),RK) if sx>0 else None
            for z in np.arange(-4.1,2.7,.6): m.add(*tube((-.95,top+.2,z),(.95,top+.2,z),.014,5),RK); [m.add(*tube((sx*.95,top-.05,z),(sx*.95,top+.2,z),.012,5),RK) for sx in(-1,1)]
        if kind=='taxi': pass
    return kind+('_far' if far else ''),m.out()|dict(plate=[ly,L])
# ---------------- bicycles. _LIMB: 1 rear wheel, 2 front wheel, 3 cranks, 4 steered front, 5/6 left/right pedal
CR=np.array([0,.30,-.05])
def bicycle(road=False):
    m=M(); lim=[]; fr=(1,1,1,.25); bk=(.03,.03,.03,0); st=(.5,.5,.5,0); br=(.16,.07,.03,0)
    def T(a,b,r,c,l=0,n=8): t=tube(a,b,r,n); m.add(*t,c); lim.extend([l]*len(t[0]))
    tr=.012 if road else .018; RR=.335
    for z,l in((-.52,1),(.52,2)):
        q=np.linspace(0,2*np.pi,33)
        for a,b in zip(q,q[1:]):
            P=lambda t,r:(0,.34+r*np.cos(t),z+r*np.sin(t)); T(P(a,RR),P(b,RR),tr,bk,l,6); T(P(a,RR-.024),P(b,RR-.024),.009,st,l,5)
        for i,a in enumerate(q[:-1:1]): s=.03*(1 if i%2 else -1); a2=a+(.35 if i%4<2 else -.35); T((s,.34+.02*np.cos(a2),z+.02*np.sin(a2)),(0,.34+(RR-.02)*np.cos(a),z+(RR-.02)*np.sin(a)),.0013,st,l,3)
        T((-.05,.34,z),(.05,.34,z),.02,st,l)
        if not road:   # mudguards
            for a,b in zip(np.linspace(-2.2 if z<0 else -1.0,.95 if z<0 else 1.9,15)[:-1],np.linspace(-2.2 if z<0 else -1.0,.95 if z<0 else 1.9,15)[1:]): t=lambda a:(0,.34+.375*np.cos(a),z+.375*np.sin(a)); T(t(a),t(b),.017,fr,4 if z>0 else 0,6)
    bb=tuple(CR); seat=(0,.80,-.21); hd=(0,.83,.345); hb=(0,.66,.395); rx=(0,.34,-.52)
    for a,b,r in((bb,seat,.015),(seat,hd,.014),(bb,hb,.017),(hd,hb,.019)): T(a,b,r,fr)
    for sx in(-1,1): T((sx*.045,.34,-.52),(sx*.02,CR[1],-.09),.009,fr); T((sx*.045,.34,-.52),(sx*.015,.78,-.21),.008,fr); T((sx*.045,.34,.52),(sx*.04,.64,.40),.011,fr,4); T((sx*.04,.64,.40),(0,.68,.39),.011,fr,4)
    T(seat,(0,.93,-.245),.012,st)
    for sx in(-1,1): T((sx*.055,.945,-.34),(0,.955,-.10),.034,br if not road else bk,0,8)
    T(hd,(0,.95 if not road else .88,.31),.012,st,4)
    if road:
        T((-.2,.90,.40),(.2,.90,.40),.012,st,4); T((0,.88,.31),(0,.90,.40),.013,st,4)
        for sx in(-1,1):
            c=[(sx*.2,.90,.40),(sx*.21,.89,.50),(sx*.21,.80,.53),(sx*.21,.74,.47),(sx*.21,.75,.38)]
            for a,b in zip(c,c[1:]): T(a,b,.014,bk,4)
            T((sx*.21,.88,.51),(sx*.21,.78,.56),.006,st,4)
    else:
        for sx in(-1,1):
            T((0,.95,.31),(sx*.16,1.0,.33),.011,st,4); T((sx*.16,1.0,.33),(sx*.27,1.0,.18),.011,st,4); T((sx*.25,1.0,.21),(sx*.29,1.0,.10),.016,bk,4); T((sx*.17,.985,.34),(sx*.27,.975,.22),.005,st,4)
        for sx in(-1,1): T((sx*.07,.735,-.30),(sx*.07,.735,-.78),.007,bk); T((sx*.05,.34,-.52),(sx*.07,.735,-.72),.006,bk)
        for z in np.linspace(-.34,-.76,5): T((-.07,.735,z),(.07,.735,z),.006,bk)
        T((0,.78,.45),(0,.78,.50),.045,st,4,10)
    q=np.linspace(0,2*np.pi,25); X=.045
    for a,b in zip(q,q[1:]): T((X,CR[1]+.095*np.cos(a),CR[2]+.095*np.sin(a)),(X,CR[1]+.095*np.cos(b),CR[2]+.095*np.sin(b)),.004,st,3,4)
    for a in q[:-1:5]: T((X,CR[1],CR[2]),(X,CR[1]+.09*np.cos(a),CR[2]+.09*np.sin(a)),.006,st,3,4)
    T((-.06,CR[1],CR[2]),(.06,CR[1],CR[2]),.02,st,3)
    for sx,s in((1,1),(-1,-1)): T((sx*.065,CR[1],CR[2]),(sx*.075,CR[1],CR[2]+s*.17),.010,st,3); T((sx*.075,CR[1],CR[2]+s*.17),(sx*.17,CR[1],CR[2]+s*.17),.014,bk,3)
    for y0,y1 in((.095,.035),(-.095,-.035)): 
        A=np.array([X,CR[1]+y0,CR[2]]); B=np.array([X,.34+y1,-.52]); n=26
        for i in range(n): T(A+(B-A)*i/n,A+(B-A)*(i+.62)/n,.0042,(.07,.065,.06,0),7,4)   # chain links
    o=m.out(); o['extra']=dict(_LIMB=np.array(lim,float)); return o
def job(a): return car(*a)
if __name__=='__main__':
    with Pool(4) as p: d=dict(p.map(job,[(k,f) for k in ('bus','coaster','bluebus','sedan','taxi','seicento','beetle','pickup','minibus') for f in(False,True)],chunksize=1))
    print({k:len(x['idx']) for k,x in d.items()}); [x.pop('plate') for x in d.values()]; d['bicycle']=bicycle(); d['roadbike']=bicycle(True); print(len(d['bicycle']['idx']),len(d['roadbike']['idx'])); write_glb(sys.argv[1]+'/vehicles.glb',d)
