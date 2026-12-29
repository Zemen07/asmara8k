"""Procedurally sculpt people, vehicles and vegetation (signed-distance fields -> marching cubes -> decimated GLB)."""
import numpy as np,sys,os
from skimage.measure import marching_cubes
import fast_simplification as fs
from multiprocessing import Pool
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from glb import write_glb
W=sys.argv[1]
sm=lambda a,b,k:(lambda h:b*(1-h)+a*h-k*h*(1-h))(np.clip(.5+.5*(b-a)/k,0,1))
def cap(P,a,b,ra,rb=None,sx=1.,sz=1.):
    rb=ra if rb is None else rb; a=np.array(a,float); b=np.array(b,float); q=P-a; d=b-a; t=np.clip((q@d)/(d@d),0,1); v=q-t[...,None]*d; v=v/np.array([sx,1,sz]); return (np.linalg.norm(v,axis=-1)-(ra+(rb-ra)*t))*min(sx,sz,1)
def ell(P,c,r): r=np.array(r,float); q=(P-np.array(c))/r; k=np.linalg.norm(q,axis=-1); return (k-1)*r.min()
def rbox(P,c,h,r): q=np.abs(P-np.array(c))-np.array(h)+r; return np.linalg.norm(np.maximum(q,0),axis=-1)+np.minimum(q.max(-1),0)-r
def vol(lo,hi,s):
    ax=[np.arange(l,h+s,s) for l,h in zip(lo,hi)]; return np.stack(np.meshgrid(*ax,indexing='ij'),-1),np.array(lo),s
def mesh(D,lo,s,target):
    v,f,_,_=marching_cubes(D,0.); v=v*s+lo; r=1-target/len(f)
    if r>0: v,f=fs.simplify(v.astype('f4'),f.astype('i4'),target_reduction=float(r))
    v=v.astype(float); fn=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]); n=np.zeros_like(v)
    for k in range(3): np.add.at(n,f[:,k],fn)
    n/=np.linalg.norm(n,axis=1)[:,None]+1e-12
    return v,n,f
def orient(v,n,f,fun):
    e=1e-2; o=fun(v+n*e)-fun(v-n*e)
    if np.median(o)<0: return v,-n,f[:,::-1]
    return v,n,f
# ---------------- people
def person(kind):
    fem=kind in('zuria','modern_w','elder_w'); hip=.93; sh=1.42 if not fem else 1.36; H=1.74 if not fem else 1.64; sk=kind in('zuria','modern_w','elder_w'); leg_r=.075
    shx=.185 if not fem else .16
    def parts(P):
        d={}; hy=H-.115
        head=sm(ell(P,(0,hy,.008),(.076,.112,.094)),ell(P,(0,hy-.07,.03),(.054,.05,.062)),.035); head=sm(head,ell(P,(0,hy-.018,.103),(.013,.022,.018)),.012); head=sm(head,ell(P,(.081,hy-.01,0),(.012,.03,.018)),.008); head=sm(head,ell(P,(-.081,hy-.01,0),(.012,.03,.018)),.008)
        head=np.maximum(head,-ell(P,(.03,hy+.008,.104),(.017,.009,.012))); head=np.maximum(head,-ell(P,(-.03,hy+.008,.104),(.017,.009,.012)))
        d['head']=sm(head,cap(P,(0,sh,-.01),(0,hy-.06,0),.052,.047),.02)
        yy=P[...,1]; ys=np.array([hip-.12,hip,hip+.13,hip+.27,sh-.13,sh-.03,sh+.03]); wd=np.interp(yy,ys,(.158,.160,.146,.164,.176,.160,.118) if not fem else (.165,.160,.122,.138,.148,.136,.095)); dp=np.interp(yy,ys,(.112,.112,.100,.112,.112,.088,.060)); zc=np.interp(yy,ys,(-.004,-.004,.0,.004,.0,-.012,-.018))
        tor=np.maximum((np.sqrt((P[...,0]/wd)**2+((P[...,2]-zc)/dp)**2+1e-6)-1)*np.minimum(wd,dp),np.maximum(hip-.10-yy,yy-sh-.03)*.9)
        tor=sm(tor,cap(P,(-shx-.012,sh-.045,-.008),(0,sh+.035,-.018),.044,.052),.045); tor=sm(tor,cap(P,(shx+.012,sh-.045,-.008),(0,sh+.035,-.018),.044,.052),.045)
        if fem: tor=sm(sm(tor,ell(P,(.07,sh-.15,.08),(.06,.06,.05)),.05),ell(P,(-.07,sh-.15,.08),(.06,.06,.05)),.05)
        u=P[...,1]*34+np.abs(P[...,0])*30+1.6*np.sin(P[...,2]*13+P[...,0]*9); fold=-.0045*(1-np.abs(np.sin(u)))**4*(.35+.65*np.sin(P[...,1]*7.1+P[...,0]*11+P[...,2]*8)**2)
        jac=kind in('suit','jacket','elder_m')
        if jac: tor=np.minimum(sm(tor,rbox(P,(0,hip-.02,0),(.165,.13,.11),.07),.08)-.012,9)+0
        d['torso']=tor-.008+fold
        for s,nm in((1,'L'),(-1,'R')):
            x=.09*s; l=sm(cap(P,(x,hip,0),(x,.5,.01),.088,.062),cap(P,(x,.5,.01),(x,.09,-.01),.06,.05),.04)+fold*.8
            if not sk: d['leg'+nm]=l-.008
            else: d['leg'+nm]=l+.012
            foot=sm(rbox(P,(x,.045,.045),(.045,.042,.125),.035),cap(P,(x,.07,-.03),(x,.13,-.01),.044),.03); d['shoe'+nm]=foot
            ax=(shx+.022)*s; a=sm(cap(P,(ax,sh-.055,-.006),(ax*1.13,sh-.31,-.02),.049,.040),cap(P,(ax*1.13,sh-.31,-.02),(ax*1.13,sh-.53,.035),.041,.031),.03)+fold*.6-(.006 if jac else 0)
            d['arm'+nm]=a; d['hand'+nm]=sm(ell(P,(ax*1.13,sh-.6,.05),(.018,.055,.034)),cap(P,(ax*1.13,sh-.56,.05),(ax*1.08,sh-.6,.085),.012),.015)
        if sk:
            L=.12 if kind!='modern_w' else .45; y=P[...,1]; t=np.clip((hip+.12-y)/(hip+.12-L),0,1); a=np.arctan2(P[...,0],P[...,2]); R=.15+t*(.15 if kind!='modern_w' else .07)+.012*t*np.sin(a*11+1.3)+.006*t*np.sin(a*23)
            d['skirt']=np.maximum(np.hypot(P[...,0],P[...,2]*1.15)-R,np.maximum(L-y,y-hip-.2))*.8
        hair=ell(P,(0,hy+.018,-.012),(.085,.108,.1))
        if kind in('zuria','elder_w'):   # netsela over head and shoulders
            sha=np.abs(sm(ell(P,(0,hy+.0,-.02),(.112,.15,.128)),ell(P,(0,sh-.14,-.01),(shx+.065,.27,.150)),.10))-.009; sha=np.maximum(sha,-ell(P,(0,hy-.02,.16),(.082,.125,.12))); sha=np.maximum(sha,-(P[...,1]-(sh-.36)-.09*np.sin(P[...,0]*7+1)))
            d['shawl']=sha+fold; 
        if fem: hair=sm(hair,ell(P,(0,hy-.03,-.09),(.065,.08,.055)),.05)
        d['hair']=np.maximum(hair,-(P[...,1]-hy-.028+np.clip(-(P[...,2]-.02)*1.6,-.1,.12)))
        if kind in('elder_m','suit'):
            yb=hy+.065; r=np.hypot(P[...,0],P[...,2]*.85)
            if kind=='elder_m': d['hat']=sm(np.maximum(r-.145,np.abs(P[...,1]-yb)-.006),np.maximum(r-.088,np.abs(P[...,1]-yb-.045)-.05),.02)
        if jac:
            d['shirt']=np.maximum(ell(P,(0,sh-.08,.075),(.045,.15,.06)),-9)
        return d
    P,lo,s=vol((-.42,-.01,-.36),(.42,H+.12,.36),.0115); d=parts(P); D=np.stack(list(d.values())).min(0)
    v,n,f=mesh(D,lo,s,5200); fu=lambda q:np.stack(list(parts(q).values())).min(0); v,n,f=orient(v,n,f,fu)
    e=parts(v); ks=list(e); k=np.array(ks,object)[np.stack([e[q] for q in ks]).argmin(0)]
    skin=(.25,.118,.064); COL=dict(head=skin,handL=skin,handR=skin,hair=(.018,.014,.012),shoeL=(.04,.03,.025),shoeR=(.04,.03,.025),shirt=(.8,.8,.78),shawl=(.86,.85,.81),hat=(.12,.09,.07),legL=skin,legR=skin)
    c=np.zeros((len(v),4)); limb=np.zeros(len(v))
    for i,q in enumerate(k):
        a=0.
        if q in COL: rgb=COL[q]
        else: rgb=(1,1,1)
        if q in('torso','armL','armR'): a=.25
        if q in('legL','legR','skirt') and not(sk and q!='skirt'): rgb=(1,1,1); a=.5
        if kind in('zuria','elder_w') and q in('torso','armL','armR','skirt'):
            rgb=(.84,.83,.79); a=0
            band=(q=='skirt' and .14<v[i,1]<.21) or (q=='torso' and abs(v[i,0])<.028 and v[i,2]>0) 
            if band: rgb=(1,1,1); a=.25      # tilfi embroidered band, tinted per person
        if q=='shawl' and v[i,1]<sh-.3: rgb=(1,1,1); a=.25
        if q=='head' and abs(v[i,1]-(H-.115-.055))<.008 and v[i,2]>.08 and abs(v[i,0])<.026: rgb=(.22,.08,.07)
        if q=='head' and v[i,1]>H-.115-.004 and v[i,1]<H-.115+.02 and .016<abs(v[i,0])<.046 and v[i,2]>.075: rgb=(.05,.035,.03)
        c[i]=(*rgb,a); limb[i]={'legL':1,'shoeL':1,'legR':2,'shoeR':2,'armL':3,'handL':3,'armR':4,'handR':4,'skirt':5}.get(q,0)
    return kind,dict(pos=v,nrm=n,idx=f,col=c,extra=dict(_LIMB=limb))
# ---------------- vehicles
def poly2(p,P):  # signed distance to polygon in (z,y)
    q=P; d=np.full(q.shape[:-1],1e9); s=np.ones(q.shape[:-1]); p=np.array(p,float); j=len(p)-1
    for i in range(len(p)):
        e=p[j]-p[i]; w=q-p[i]; b=w-e*np.clip((w@e)/(e@e),0,1)[...,None]; d=np.minimum(d,(b*b).sum(-1)); c1=q[...,1]>=p[i,1]; c2=q[...,1]<p[j,1]; c3=e[0]*w[...,1]>e[1]*w[...,0]; al=(c1&c2&c3)|(~c1&~c2&~c3); s=np.where(al,-s,s); j=i
    return s*np.sqrt(d)
CAR={
 'sedan':dict(L=4.25,W=1.68,body=[(-2.1,.32),(-2.12,.86),(-1.95,.95),(-1.05,.98),(.72,.96),(1.9,.76),(2.1,.62),(2.12,.34)],cab=[(-1.42,.94),(-.92,1.38),(.12,1.40),(.92,.93)],wh=(-1.24,1.3),r=.3,belt=.97,tum=.24),
 'seicento':dict(L=3.25,W=1.4,body=[(-1.6,.34),(-1.62,.62),(-1.38,.86),(-.8,.98),(.72,.93),(1.42,.8),(1.6,.56),(1.6,.33)],cab=[(-1.02,.92),(-.62,1.34),(.18,1.38),(.72,.9)],wh=(-1.0,1.0),r=.27,belt=.94,tum=.26),
 'beetle':dict(L=4.05,W=1.52,body=[(-2.0,.36),(-1.98,.6),(-1.7,.9),(-1.1,1.12),(.6,.98),(1.3,.94),(1.85,.68),(2.0,.4)],cab=[(-1.45,.98),(-.85,1.38),(-.1,1.48),(.42,1.38),(.72,.94)],wh=(-1.2,1.2),r=.32,belt=1.0,tum=.26),
 'pickup':dict(L=4.9,W=1.74,body=[(-2.42,.5),(-2.44,1.08),(-.62,1.1),(1.0,1.12),(2.25,.98),(2.42,.8),(2.42,.46)],cab=[(-.62,1.06),(-.5,1.72),(.52,1.74),(1.15,1.08)],wh=(-1.5,1.45),r=.38,belt=1.12,tum=.16),
 'minibus':dict(L=4.7,W=1.7,body=[(-2.32,.36),(-2.34,1.12),(1.75,1.12),(2.25,.95),(2.32,.7),(2.3,.36)],cab=[(-2.32,1.0),(-2.2,1.94),(1.0,1.96),(1.78,1.06)],wh=(-1.35,1.5),r=.33,belt=1.1,tum=.1),
 'bus':dict(L=10.2,W=2.45,body=[(-5.05,.45),(-5.08,1.35),(5.0,1.35),(5.08,.9),(5.05,.45)],cab=[(-5.06,1.2),(-5.0,2.95),(4.85,2.98),(5.02,1.2)],wh=(-2.9,3.1),r=.48,belt=1.3,tum=.04)}
def car(kind,far=False):
    k=CAR[kind]; W=k['W']/2; L=k['L']/2; r=k['r']; big=kind=='bus'
    top=max(p[1] for p in k['cab']); pil={'minibus':[-1.2,-.05],'bus':[-3.8,-2.6,-1.4,-.2,1.0,2.2,3.4]}.get(kind,[-.42] if kind!='pickup' else [])
    def comp(P):
        x=np.abs(P[...,0]); y=P[...,1]; z=P[...,2]; zy=np.stack([z,y],-1); tp=1-.12*np.clip(np.abs(z)/L,0,1.1)**4; tb=1-.05*np.clip((.55-y)/.4,0,1)-.03*np.clip((y-.7)/.5,0,1)
        def ext(d,w,R): q=np.stack([d+R,x-w+R],-1); return np.linalg.norm(np.maximum(q,0),axis=-1)+np.minimum(q.max(-1),0)-R
        body=ext(poly2(k['body'],zy),W*tp*tb,.09); cab=ext(poly2(k['cab'],zy),(W-.05)*tp-k['tum']*np.clip((y-k['belt'])/(top-k['belt']),0,1.2),.075); shell=sm(body,cab,.035)
        for wz in k['wh']: shell=np.maximum(shell,-np.maximum(np.hypot(z-wz,y-r)-(r+.055),W-.26-x))
        for dz in {'sedan':[-.95,-.42,.62],'seicento':[-.42,.55],'beetle':[-.4,.55],'pickup':[-.55,.75],'minibus':[-1.2,-.05,.95],'bus':[2.6,3.6,-1.2,-.2]}[kind]: shell=np.maximum(shell,-np.maximum(np.maximum(np.abs(z-dz)-.007,W*tp-.03-x),np.maximum(.42-y,y-k['belt'])))
        if kind=='pickup': shell=np.maximum(shell,-rbox(P,(0,1.0,-1.55),(W-.09,.42,.8),.03))
        wh=np.full(x.shape,9.)
        for wz in k['wh']: 
            rr=np.hypot(z-wz,y-r); wh=np.minimum(wh,np.maximum(rr-r,np.abs(x-W+.13)-.1)-.012); wh=np.maximum(wh,-np.maximum(rr-r*.58,W-.05-x))
        bz=L-.03; bum=np.minimum(rbox(P,(0,.46 if not big else .6,bz),(W*.86,.07,.06),.04),rbox(P,(0,.47 if not big else .6,-bz),(W*.86,.07,.06),.04))
        lz={'beetle':1.72,'seicento':1.5}.get(kind,L-.07); ly={'sedan':.68,'seicento':.7,'beetle':.76,'pickup':.86,'minibus':.78,'bus':.95}[kind]
        lq=P.copy(); lq[...,0]=x; hl=ell(lq,(W*.7,ly,lz),(.1,.095,.1)) if kind in('beetle','seicento') else rbox(lq,(W*.68,ly,lz),(.16,.065,.09),.03)
        tl=rbox(lq,(W*.74,ly+.04,-L+.07),(.12,.07,.08),.03)
        mi=ell(lq,(W+.05,k['belt']+.06,.62 if kind not in('minibus','bus') else L-.62),(.07,.055,.045))
        o=dict(shell=shell,wheel=wh,bumper=bum,head=hl,tail=tl,mirror=mi)
        if kind=='sedan': o['sign']=rbox(P,(0,top+.05,-.35),(.17,.055,.07),.02)
        return o
    s=(.024 if not big else .05) if not far else (.075 if not big else .11); P,lo,s=vol((-W-.18,-.02,-L-.15),(W+.18,top+.18,L+.15),s); d=comp(P); D=np.stack(list(d.values())).min(0); v,n,f=mesh(D,lo,s,(20000 if not big else 16000) if not far else 1300)
    v,n,f=orient(v,n,f,lambda q:np.stack(list(comp(q).values())).min(0)); f0=f
    E_=.012; F_=lambda q:np.stack(list(comp(q).values())).min(0); gn=np.stack([F_(v+np.eye(3)[i]*E_)-F_(v-np.eye(3)[i]*E_) for i in range(3)],-1); gl_=np.linalg.norm(gn,axis=1)[:,None]; n=np.where(gl_>1e-6,gn/(gl_+1e-9),n)
    # crisp shading: split colours per face
    ct=v[f].mean(1); fn=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]); fn/=np.linalg.norm(fn,axis=1)[:,None]+1e-9; e=comp(ct); ks=list(e); kk=np.array(ks,object)[np.stack([np.abs(e[q]) if q!='shell' else np.abs(e[q])+.002 for q in ks]).argmin(0)]
    c=np.zeros((len(f),4)); cabp=poly2(k['cab'],ct[:,[2,1]])
    for i,q in enumerate(kk):
        x,y,z=ct[i]; g=(.5,.5,.5,.25)
        if q=='shell':
            c[i]=(1,1,1,.25)
            gl=y>k['belt']+.025 and y<top-.075 and abs(fn[i,1])<.88
            if gl:
                if abs(fn[i,0])>.55: gl=cabp[i]<-.07 and all(abs(z-p)>.035 for p in pil)
                else: gl=abs(x)<W-.13-k['tum']*.8*(y-k['belt'])/(top-k['belt'])
            if gl: c[i]=(.02,.025,.028,.5)
            if y<.40 and not big: c[i]=(.03,.03,.03,0)
            if kind in('sedan','minibus') and z>L-.1 and .5<y<.62 and abs(x)<W*.45: c[i]=(.02,.02,.02,0)
            if fn[i,1]<-.8: c[i]=(.02,.02,.02,0)
        elif q=='wheel':
            wz=min(k['wh'],key=lambda w:abs(w-z)); rr=np.hypot(z-wz,y-r); c[i]=(.22,.22,.23,0) if rr<r*.6 else (.018,.018,.018,0)
        elif q=='bumper': c[i]=(.55,.55,.56,0) if kind in('beetle','seicento') else (.05,.05,.05,0)
        elif q=='head': c[i]=(.8,.8,.76,.75)
        elif q=='tail': c[i]=(.35,.02,.015,1)
        elif q=='mirror': c[i]=(1,1,1,.25)
        elif q=='sign': c[i]=(.9,.85,.5,0)
    # weld by (vertex,colour,part), recompute smooth normals with crease via colour split
    key=np.unique(np.concatenate([np.column_stack([f[:,j],np.round(c*50)]) for j in range(3)]),axis=0,return_inverse=True); u,inv=key[0],key[1].ravel(); nf=inv.reshape(3,-1).T; vi=u[:,0].astype(int)
    return kind+('_far' if far else ''),dict(pos=v[vi],nrm=n[vi],idx=nf,col=u[:,1:]/50.)
def tube(a,b,r,n=8,r2=None):
    a=np.array(a,float);b=np.array(b,float);d=(b-a)/np.linalg.norm(b-a);u=np.cross(d,[0,1,0] if abs(d[1])<.9 else [1,0,0]);u/=np.linalg.norm(u);w=np.cross(d,u);t=np.arange(n)*2*np.pi/n;R=np.cos(t)[:,None]*u+np.sin(t)[:,None]*w;v=np.vstack([a+R*r,b+R*(r2 if r2 is not None else r)]);i=np.arange(n);j=(i+1)%n
    return v,np.vstack([R,R]),np.vstack([np.column_stack([i,j,i+n]),np.column_stack([j,j+n,i+n])])
class M:
    def __init__(s): s.v=[];s.n=[];s.f=[];s.c=[];s.k=0
    def add(s,v,n,f,c): s.v.append(v);s.n.append(n);s.f.append(f+s.k);s.c.append(np.tile(c,(len(v),1)) if np.ndim(c)==1 else c);s.k+=len(v)
    def out(s): return dict(pos=np.vstack(s.v),nrm=np.vstack(s.n),idx=np.vstack(s.f),col=np.vstack(s.c))
def bicycle():
    m=M(); fr=(1,1,1,.25); bk=(.03,.03,.03,0); st=(.5,.5,.5,0); T=lambda a,b,r,c:m.add(*tube(a,b,r),c)
    for z in(-.52,.52):
        q=np.linspace(0,2*np.pi,25)
        for a,b in zip(q,q[1:]): T((0,.34+.33*np.cos(a),z+.33*np.sin(a)),(0,.34+.33*np.cos(b),z+.33*np.sin(b)),.017,bk)
        for a in q[::2]: T((0,.34,z),(0,.34+.32*np.cos(a),z+.32*np.sin(a)),.0025,st)
    for a,b in(((0,.34,-.52),(0,.3,-.06)),((0,.3,-.06),(0,.82,-.2)),((0,.34,-.52),(0,.8,-.19)),((0,.3,-.06),(0,.78,.34)),((0,.8,-.19),(0,.86,.32)),((0,.95,.29),(0,.34,.52))): T(a,b,.016,fr)
    T((0,.82,-.2),(0,.93,-.23),.014,st); T((0,.945,-.32),(0,.95,-.12),.055,bk); T((-.27,1.0,.22),(.27,1.0,.22),.012,st); T((0,.95,.29),(0,1.,.22),.012,st); T((-.1,.3,-.06),(.1,.3,-.06),.012,bk)
    return m.out()
# ---------------- vegetation
def leaf(m,p,d,up,l,w,c,fold=.25):
    d=d/np.linalg.norm(d); s=np.cross(d,up); s/=np.linalg.norm(s)+1e-9; n=np.cross(s,d); q=np.array([p,p+d*l*.45+s*w/2-n*w*fold,p+d*l,p+d*l*.45-s*w/2-n*w*fold]); m.add(q,np.tile(n,(4,1)),np.array([[0,1,2],[0,2,3]]),c)
def palm(seed,H,lod):
    g=np.random.default_rng(seed); m=M(); nseg=14 if lod==0 else 4; lean=g.normal(0,.25,2); P=lambda t:np.array([lean[0]*t*t,H*t,lean[1]*t*t])
    for i in range(nseg):
        a,b=i/nseg,(i+1)/nseg; bo=lambda t:.27+.12*np.exp(-t*9)+.17*np.exp(-((t-.95)/.07)**2); ra=bo(a)+(.035*(i%2) if lod==0 else 0); rb=bo(b)+.035*((i+1)%2)*(lod==0); m.add(*tube(P(a),P(b),ra*.95,10 if lod==0 else 5,rb*.95),(.115,.092,.07,0))
    top=P(1); nf=58 if lod==0 else 26
    for k in range(nf):
        az=k*2.39996+g.uniform(-.2,.2); u=k/nf; el=1.25-2.25*u+g.uniform(-.1,.1); L=3.45+g.uniform(-.25,.35)-(.4 if u<.15 else 0); d=np.array([np.cos(az)*np.cos(el),np.sin(el),np.sin(az)*np.cos(el)]); p=top.copy()+d*.12; dead=u>.86; ns=15 if lod==0 else 5; col=np.array([.085,.145,.055,.0]) if not dead else np.array([.30,.22,.12,.0]); col[:3]*=g.uniform(.75,1.25)
        for i in range(ns):
            t=i/ns; d=d+np.array([0,-.052*(16/ns)*(1.0 if not dead else 2.),0]); d/=np.linalg.norm(d); q=p+d*L/ns
            if lod==0: m.add(*tube(p,q,.022*(1-t)+.004,3),np.array([.2,.21,.09,0]))
            s=np.cross(d,[0,1,0]); s/=np.linalg.norm(s)+1e-9; wl=(.66*np.sin(np.pi*min(1,t*.86+.16))**.7+.06)
            for sg in(1,-1):
                if lod==0:
                    for h in(0,.5): leaf(m,p+(q-p)*h,s*sg*.8+d*.55+np.array([0,-.30,0]),np.array([0,1,.01]),wl,.055,col*np.array([1,1,1,1])*(1.0+.25*t))
                else: leaf(m,p,s*sg*.8+d*.55+np.array([0,-.3,0]),np.array([0,1,.01]),wl,.34,col)
            p=q
    return m.out()
def broad(seed,H,R,col,lod,cy=False,flower=None):
    g=np.random.default_rng(seed); m=M(); bark=(.16,.125,.095,0)
    if not cy:
        th=H*.36; m.add(*tube((0,0,0),(0,th,0),.17*H/7,9,.12*H/7),bark); cl=[]
        for k in range(9 if lod==0 else 5):
            az=k*2.4; r=R*(.35+.45*g.random()); y=th+(H-th)*(.25+.6*g.random()); e=np.array([np.cos(az)*r,y,np.sin(az)*r]); m.add(*tube((0,th*.9,0),e,.075*H/7,6,.02),bark); cl.append((e,R*g.uniform(.38,.58)))
        cl.append((np.array([0,H*.82,0]),R*.55))
    N=3000 if lod==0 else 420; ls=.2 if lod==0 else .62
    for i in range(N):
        if cy: y=H*(g.random()**1.25)*.97+.15; r=R*(1-y/H)**.6*min(1,y/.8+.3); a=g.uniform(0,6.283); o=np.array([np.cos(a),.9,np.sin(a)]); p=np.array([np.cos(a)*r,y,np.sin(a)*r])*np.array([1,1,1]); sh=.7+.5*g.random()
        else:
            c,rr=cl[g.integers(len(cl))]; o=g.normal(size=3); o/=np.linalg.norm(o); q=g.random()**.35; p=c+o*rr*q*np.array([1,.72,1]); sh=(.45+.6*q)*(.8+.35*o[1])
        d=o*.5+g.normal(size=3)*.55+np.array([0,-.1,0]); cc=np.array(flower if flower is not None and g.random()<.55 else col); leaf(m,p,d,o+np.array([.01,.3,0]),ls*g.uniform(.7,1.3),ls*.62*g.uniform(.7,1.2),np.array([*(cc*sh*g.uniform(.8,1.2)),0]))
        m.n[-1]=np.tile((o+np.array([0,.35,0]))/np.linalg.norm(o+np.array([0,.35,0])),(4,1))
    return m.out()
def job(a):
    k,x=a
    return person(x) if k=='p' else car(x,k=='f')
if __name__=='__main__':
    with Pool(4) as p: r=p.map(job,[('p',x) for x in('suit','casual','elder_m','jacket','zuria','modern_w')]+[('c',x) for x in CAR]+[('f',x) for x in CAR],chunksize=1)
    d=dict(r); write_glb(W+'/people.glb',{k:d[k] for k in('suit','casual','elder_m','jacket','zuria','modern_w')}); v={k+q:d[k+q] for k in CAR for q in('','_far')}; v['bicycle']=bicycle(); write_glb(W+'/vehicles.glb',v)
    t={}
    for l in(0,1):
        t[f'palm_{l}']=palm(1,7.4,l); t[f'broad_{l}']=broad(2,6.8,2.9,(.10,.155,.045),l); t[f'olive_{l}']=broad(3,5.0,2.1,(.17,.2,.11),l); t[f'cypress_{l}']=broad(4,8.5,1.05,(.055,.10,.04),l,True); t[f'bougain_{l}']=broad(5,3.2,1.7,(.09,.15,.05),l,False,(.5,.045,.22))
    write_glb(W+'/plants.glb',t)
    for n,q in(('people',{k:d[k] for k in('suit','zuria')}),('veh',v),('plants',t)): print(n,{k:len(x['idx']) for k,x in q.items()})
