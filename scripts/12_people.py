"""Close-up people: finely sculpted heads (eyes, lids, lips, ears, hair types), hands with fingers and clothing details, drawn within 13 m. Farther away the lighter figures from 07_models.py are used.
All shapes are original. Usage: python 12_people.py outDir"""
import numpy as np,sys,os,importlib.util
from multiprocessing import Pool
here=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,here); from glb import write_glb
def imp(n,f): sp=importlib.util.spec_from_file_location(n,here+'/'+f); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
m7=imp('m7','07_models.py'); m11=imp('m11','11_vehicles.py'); sm,cap,ell,rbox,vol,mesh,orient=(getattr(m7,k) for k in('sm','cap','ell','rbox','vol','mesh','orient')); split=m11.split
SKIN=(.25,.118,.064); KIND=dict(suit='crop',casual='crop',elder_m='grey',jacket='fade',youth='afro',zuria='cover',modern_w='pull',braid='braid')
FEM=('zuria','modern_w','braid')
def noise(P,f): return np.sin(P[...,0]*f+1.7*np.sin(P[...,1]*f*.8))*np.sin(P[...,1]*f*1.1+1.3*np.sin(P[...,2]*f*.9))*np.sin(P[...,2]*f*.95+1.9*np.sin(P[...,0]*f*1.05))
def smooth(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def build(c,v,n,f,limb): return dict(pos=v,nrm=n,idx=f,col=c,extra=dict(_LIMB=limb))
def weld(v,n,f,c,limb):
    key=np.unique(np.concatenate([np.column_stack([f[:,j],np.round(c*200)]) for j in range(3)]),axis=0,return_inverse=True); u,inv=key[0],key[1].ravel(); vi=u[:,0].astype(int); return build(u[:,1:]/200.,v[vi],n[vi],inv.reshape(3,-1).T,limb[vi])
def grad(F,v,n,E=.0015):
    g=np.stack([F(v+np.eye(3)[i]*E)-F(v-np.eye(3)[i]*E) for i in range(3)],-1); l=np.linalg.norm(g,axis=1)[:,None]; return np.where(l>1e-7,g/(l+1e-9),n)
def head(kind):
    fem=kind in FEM; H=1.64 if fem else 1.74; hy=H-.115; sh=1.36 if fem else 1.42; hr=KIND[kind]; old=kind=='elder_m'; EY=(.0305,hy+.006,.0735)
    def skin(P):
        x=np.abs(P[...,0]); q=np.stack([x,P[...,1]-hy,P[...,2]],-1); y=q[...,1]; z=q[...,2]; w=.93 if fem else 1.
        h=ell(q,(0,.028,-.004),(.074*w+.002,.089,.094)); face=ell(q,(0,-.026,.026),(.054*w,.074,.066)); h=sm(h,face,.03)
        h=sm(h,ell(q,(.026,-.066,.040),(.024*w,.022,.034)),.03); h=sm(h,ell(q,(0,-.088,.062),(.018 if fem else .023,.0145,.0165)),.022)                     # jaw, chin
        h=sm(h,ell(q,(.044*w,-.018,.058),(.018,.013,.019)),.02); h=sm(h,cap(q,(0,.031,.088),(.043,.028,.070),.0065 if fem else .0095,.007),.016)                  # cheekbone, brow
        h=np.maximum(h,-ell(q,(.0305,.006,.094),(.0195,.0125,.0185))+0) if False else -sm(-h,ell(q,(.0305,.005,.097),(.020,.0125,.0205)),.009)                     # sockets
        h=sm(h,cap(q,(0,.020,.089),(0,-.017,.105),.0062,.0088),.010); h=sm(h,ell(q,(0,-.021,.108),(.0095,.0085,.0095)),.007); h=sm(h,ell(q,(.0115,-.0245,.0965),(.0078,.0068,.0088)),.006); h=-sm(-h,ell(q,(.0065,-.0315,.1015),(.0036,.004,.006)),.003)   # nose
        h=sm(h,ell(q,(.0,-.047,.086),(.027,.013,.0135)),.012); cup=.0035*np.clip(1-x/.012,0,1)*0
        h=sm(h,cap(q,(.0045,-.0445-cup.mean(),.0995),(.0195,-.0490,.0885),.0050,.0026),.0035); h=sm(h,cap(q,(0,-.0560,.0985),(.0175,-.0520,.0880),.0062,.0028),.0035)     # lips
        h=-sm(-h,cap(q,(0,-.0500,.1065),(.0225,-.0495,.0930),.0016,.0010),.002)
        e=ell(q,(.077*w,-.004,-.008),(.0085,.030,.0175)); e=sm(e,cap(q,(.083*w,.020,-.010),(.080*w,-.026,.000),.0055,.0045),.006); e=-sm(-e,ell(q,(.088*w,.002,-.002),(.0065,.016,.0085)),.004); h=sm(h,e,.006)
        a=np.stack([x-EY[0],y-.006,z-EY[2]],-1); R=np.linalg.norm(a,axis=-1); el=np.arctan2(a[...,1],a[...,2]); lid=np.maximum(np.abs(R-.0136)-.0011,-(np.maximum(el-.24-.10*np.clip(1-np.abs(a[...,0])/.012,0,1)+.0,-.36-el)*.0136)); lid=np.maximum(lid,-a[...,2]-.001); h=sm(h,lid,.003)
        nk=cap(P,(0,sh-.02,-.016),(0,hy-.055,-.010),.053 if not fem else .045,.046 if not fem else .039); 
        if not fem: nk=sm(nk,ell(P,(0,sh+.055,.038),(.008,.012,.010)),.012)
        h=sm(h,nk,.022)
        if old: h=h+.0007*np.sin(y*520)*smooth(.045,.06,y)*smooth(.06,.08,z)+.0010*smooth(.004,.0,np.abs(x-.030+(y+.03)*-.55))*smooth(-.06,-.03,y)*smooth(-.012,-.03,y)*smooth(.05,.07,z)
        return h+.00022*noise(P,1100)
    def hair(P):
        x=np.abs(P[...,0]); y=P[...,1]-hy; z=P[...,2]; q=np.stack([x,y,z],-1); line=.066-.010*smooth(.010,.040,x)+.012*smooth(.040,.056,x)-np.clip(-(z-.048)*1.35,0,.17); base=ell(q,(0,.030,-.006),(.0785,.0925,.0985)); t={'crop':.004,'grey':.002,'fade':.005}.get(hr,.004)
        if hr=='afro': b=sm(ell(q,(0,.052,-.014),(.104,.100,.112)),base-.01,.02)+.0045*noise(P,230); line=line-.004
        elif hr=='pull': b=np.minimum(base-.004,sm(ell(q,(0,.05,-.118),(.036,.034,.034)),base,.012)); b=b+.0012*np.sin(np.arctan2(P[...,0],y+.02)*46)
        elif hr=='braid':
            ph=P[...,0]*230; b=base-.004-.0032*np.abs(np.cos(ph*.5))*(1-.35*np.abs(np.sin(z*260)))
            for k in range(-3,4): zz=-.088-.004*abs(k); d=cap(P,(k*.017,hy+.02,zz),(k*.021,hy-.135,-.082),.0072,.0045)-.0012*np.sin(P[...,1]*420); b=np.minimum(b,d) ; line=np.where(d<.003,-1.,line)
        else: b=base-t+.0011*noise(P,620)
        b=b+.0075*(1-smooth(0,.026,y-line))*(line>-.9); b=np.maximum(b,line-y); b=np.maximum(b,-ell(q,(.082,-.004,.004),(.017,.030,.022))) if hr!='afro' else b
        return b
    def cover(P):   # netsela over the head
        q=P-np.array([0,hy,0]); s=np.abs(ell(q,(0,.022,-.014),(.094,.112,.118))-.002+.0022*np.sin(P[...,1]*95+P[...,0]*40)*np.sin(P[...,2]*60))-.0022; return np.maximum(s,-ell(q,(0,-.026,.105),(.066,.104,.108)))
    def hat(P): yb=hy+.052; r=np.hypot(P[...,0],(P[...,2]+.004)*.84); h=P[...,1]-yb; brim=np.maximum(r-.128,np.abs(h-.016*smooth(.09,.13,r)*np.abs(P[...,0])/.12+.010*smooth(.09,.13,P[...,2]))-.0032); top=.088+.10*P[...,2]*0-.9*np.abs(P[...,0])*0; crown=-sm(-np.maximum(r-(.0845-.20*np.clip(h,0,.1)),np.abs(h-top/2)-top/2),ell(P,(0,yb+.108,.004),(.020,.034,.085)),.012); crown=np.maximum(crown,.0); crown=-sm(-(np.maximum(r-(.0845-.20*np.clip(h,0,.1)),np.abs(h-top/2)-top/2)),ell(P,(0,yb+.108,.004),(.020,.034,.085)),.012); return sm(brim,crown,.010)
    parts=dict(skin=skin,hair=hair) if hr!='cover' else dict(skin=skin)
    if kind=='elder_m': parts['hat']=hat
    out=[]
    for q,F in parts.items():
        P,lo,s=vol((-.15,hy-.21,-.16),(.15,hy+.20,.16),.0031 if q in('skin',) else .0042); D=F(P)
        if q=='skin': D=np.maximum(D,sh-.035-P[...,1])
        v,n,f=mesh(D,lo,s,dict(skin=9000,hair=3600 if hr in('afro','braid') else 2200,shawl=2000,hat=1600)[q]); v,n,f=orient(v,n,f,F)
        limb=np.full(len(v),8.); 
        if q=='skin':
            y=lambda p:p[:,1]-hy; ax=lambda p:np.abs(p[:,0])
            lips=lambda p:np.minimum(.0215-ax(p)-.0*p[:,1],np.minimum(np.minimum(-.0395-.0032*np.clip(1-np.abs(ax(p)-.004)/.006,0,1)*0-y(p),y(p)+.0630),np.minimum(p[:,2]-.080,(.0105-np.abs(y(p)+.0505))-ax(p)**2*17)))
            brow=lambda p:np.minimum(np.minimum(.0036*(1-.5*smooth(.028,.048,ax(p)))-np.abs(y(p)-(.0285+.006*smooth(.012,.032,ax(p))-.006*smooth(.034,.05,ax(p)))),np.minimum(ax(p)-.0125,.049-ax(p))),p[:,2]-.045)
            lash=lambda p:.0012-np.abs(np.hypot((ax(p)-EY[0])/1.02,0)*0+np.abs(np.linalg.norm(np.column_stack([ax(p)-EY[0],y(p)-.006,p[:,2]-EY[2]]),axis=1)-.0137)+np.clip(np.abs(np.arctan2(y(p)-.006,p[:,2]-EY[2])-.36)-.05,0,9)*.03)
            beard=lambda p:np.minimum(np.minimum(-.036-y(p)+.050*smooth(.026,.066,ax(p))-.006*np.sin(ax(p)*150),y(p)+.103),np.minimum(p[:,2]-.004,.004+np.maximum(np.abs(y(p)+.05)-.012,ax(p)-.024)))
            G=[lips,brow,lash]+([beard] if kind in('elder_m','jacket') else [])
            for g in G: v,n,f=split(v,n,f,g(v))
            ct=v[f].mean(1); c=np.tile((*SKIN,0.),(len(f),1)); L=lips(ct)>0; c[L]=(.20,.075,.062,0) if not fem else (.235,.082,.070,0); up=(ct[:,1]-hy>-.0502)&L; c[up]*=(.82,.85,.85,1)
            c[brow(ct)>0]=(.045,.032,.026,0) if not old else (.20,.19,.18,0); c[lash(ct)>0]=(.03,.022,.02,0)
            if len(G)>3: b=beard(ct)>0; b&=~L; c[b]=(.30,.29,.28,0) if old else (.115,.072,.05,0)
            limb=np.full(len(v),8.); y=v[:,1]-hy; r=np.linalg.norm(np.column_stack([np.abs(v[:,0])-EY[0],y-.006,v[:,2]-EY[2]]),axis=1); el=np.arctan2(y-.006,v[:,2]-EY[2]); limb[(r<.0152)&(el>.2)&(el<1.1)]=9.
            jw=smooth(-.0505,-.056,y)*smooth(.015,.055,v[:,2])*smooth(-.135,-.105,y); limb=np.where(jw>.02,10+jw,limb)
            neck=v[:,1]<sh+.03; limb[neck]=0
        else:
            c=np.zeros((len(f),4)); c[:]=dict(hair=(.016,.012,.010,0) if hr!='grey' else (.33,.32,.31,0),shawl=(.86,.85,.81,0),hat=(.10,.075,.06,0))[q]
            if q=='hat': yb=hy+.052; rr=lambda p:np.hypot(p[:,0],(p[:,2]+.004)*.84); g=lambda p:np.minimum(np.minimum(p[:,1]-yb-.005,yb+.026-p[:,1]),.094-rr(p)); v,n,f=split(v,n,f,g(v)); c=np.tile((.10,.075,.06,0.),(len(f),1)); limb=np.full(len(v),8.)
        n=grad(F,v,n); out.append(weld(v,n,f,c,limb))
    # eyeballs: sclera, iris and pupil as crisp rings
    for sx in(-1,1):
        V=[];N=[];C=[];Fc=[]; prof=[(0,(.008,.006,.006)),(.18,(.008,.006,.006)),(.18,(.075,.032,.014)),(.52,(.05,.022,.011)),(.55,(.02,.012,.01)),(.59,(.40,.35,.31)),(1.0,(.38,.32,.28)),(1.7,(.30,.21,.18))]; m=20
        for a,cl in prof:
            for j in range(m): t=j/m*2*np.pi; d=np.array([np.sin(a)*np.cos(t)+sx*.02,np.sin(a)*np.sin(t),np.cos(a)+(.05 if a<.43 else 0)]); V.append(np.array([sx*EY[0],EY[1],EY[2]])+d*.0127); N.append(d/np.linalg.norm(d)); C.append((*cl,0.))
        for i in range(len(prof)-1):
            for j in range(m): a,b=i*m+j,i*m+(j+1)%m; Fc+=[(a,a+m,b),(b,a+m,b+m)]
        out.append(build(np.array(C),np.array(V),np.array(N),np.array(Fc),np.full(len(V),8.)))
    return out
def hand(kind,s):
    fem=kind in FEM; sh=1.36 if fem else 1.42; shx=.16 if fem else .185; ax=(shx+.022)*1.13; W=np.array([ax,sh-.535,.036]); k=.92 if fem else 1.
    def F(P):
        q=(P*np.array([s,1,1])-W)/k; d=sm(ell(q,(0,-.045,.010),(.0125,.040,.034)),cap(q,(0,.02,0),(0,-.02,.004),.0235,.021),.02)
        for i,(z,l) in enumerate(((.034,.066),(.014,.076),(-.005,.071),(-.022,.056))):
            b=(.001,-.074+.004*i*.5,z); m_=(.0045+.0*i,-.074-l*.52,z*.98+.002); e=(-.006,-.074-l,z*.95+.001); f=sm(cap(q,b,m_,.0084,.0076),cap(q,m_,e,.0076,.0062),.004); d=sm(d,f,.006)
        return sm(d,sm(cap(q,(-.004,-.022,.030),(-.012,-.055,.056),.0115,.0088),cap(q,(-.012,-.055,.056),(-.014,-.083,.062),.0088,.0070),.005),.010)*k
    P,lo,st=vol((ax-.06,sh-.71,-.035),(ax+.05,sh-.50,.125),.0032); P2=P*np.array([s,1,1]); D=F(P2); D=np.maximum(D,P[...,1]-(sh-.525)); v,n,f=mesh(D,lo,st,1500)
    if s<0: v[:,0]*=-1; f=f[:,::-1]; n[:,0]*=-1
    v,n,f=orient(v,n,f,F); n=grad(F,v,n); c=np.tile((*SKIN,0.),(len(f),1)); ct=v[f].mean(1); q=(ct*np.array([s,1,1])-W)/k; c[(q[:,0]<-.0)&(q[:,1]<-.02)]=(.27*1.25,.155*1.35,.095*1.45,0); return weld(v,n,f,c,np.full(len(v),3. if s>0 else 4.))
def body(kind):
    base={'youth':'casual','braid':'modern_w'}.get(kind,kind); _,o=m7.person(base) if False else (0,None)
    fem=kind in FEM; H=1.64 if fem else 1.74; sh=1.36 if fem else 1.42; hip=.93; jac0=kind in('suit','jacket','elder_m')
    # take the garment field of the light figure at a finer step, without head, hair and hands
    src=m7.person.__code__; g=field(base); keep=lambda P:{q:d for q,d in g(P).items() if q not in('head','hair','handL','handR','hat')}
    wr=lambda P:.0004*noise(P,70)
    def parts(P):
        d=keep(P); w=wr(P)
        for q in d:
            if q in('torso','armL','armR','legL','legR','skirt','shawl') and not(fem and q in('legL','legR')): d[q]=d[q]+w
        x=np.abs(P[...,0]); y=P[...,1]; z=P[...,2]
        if 'torso' in d and kind not in('zuria',): d['torso']=np.minimum(d['torso'],np.maximum(np.abs(np.hypot(P[...,0],(z+.008)*1.05)-.064)-.004,np.abs(y-sh-.030+.25*(z-.02)*(1 if kind in('casual','jacket','suit','elder_m') else 0))-.020))  # collar
        if kind in('jacket',): d['torso']=np.minimum(d['torso'],np.maximum(d['torso']-.010,np.abs(y-hip+.02)-.02))
        if not fem:
            for q in('legL','legR'): d[q]=d[q]+.013
            if not jac0: d['torso']=np.maximum(np.minimum(d['torso'],sm(d['torso'],rbox(P,(0,hip+.055,0),(.160,.10,.108),.075),.05)),hip-.045-y)
        else:
            for q in('legL','legR'): d[q]=np.maximum(d[q],y-.70)
            for q in('shoeL','shoeR'): d[q]=np.maximum(d[q]+.005,np.minimum(y-.062,9)+np.clip(z-.02,-.05,.10)*.35)
        for q in('armL','armR'): d[q]=d[q]+(.007 if not fem else .009)
        if 'shawl' in d and kind=='zuria': d['shawl']=np.maximum(d['shawl'],-ell(P,(0,H-.137,.15),(.070,.112,.115)))
        return d
    P,lo,s=vol((-.40,-.01,-.34),(.40,sh+(.09 if kind!='zuria' else .33),.34),.0078); D=np.stack(list(parts(P).values())).min(0); v,n,f=mesh(D,lo,s,11000); F=lambda q:np.stack(list(parts(q).values())).min(0); v,n,f=orient(v,n,f,F)
    jac=kind in('suit','jacket','elder_m'); ax=lambda p:np.abs(p[:,0]); G=[]; ks0=list(parts(v[:3]))
    for q in('shoeL','shoeR','legL','legR','skirt','shawl'):
        if q in ks0: G.append(lambda p,q=q:(lambda e:np.stack([e[k] for k in e if k!=q]).min(0)-e[q])(parts(p)))
    front=lambda p:p[:,2]-.03
    if jac: G.append(lambda p:np.minimum(np.minimum(.046*np.clip((p[:,1]-(sh-.27))/.27,0,1)-ax(p),front(p)),sh+.05-p[:,1]))
    if kind in('suit','elder_m'): G.append(lambda p:np.minimum(np.minimum(.013+.006*np.clip((sh-p[:,1])/.25,0,1)-ax(p),front(p)),np.minimum(p[:,1]-(sh-.215),sh+.0-p[:,1])))
    if kind in('casual','youth'): G.append(lambda p:np.minimum(.016-np.abs(p[:,1]-hip-.035),.4-ax(p)))
    if kind=='youth': G+= [lambda p:np.minimum(.024-np.abs(ax(p)-.10),np.minimum(p[:,1]-hip-.05,sh-.0-p[:,1]))]
    if kind=='zuria': G+=[lambda p:.032-np.abs(p[:,1]-.175),lambda p:np.minimum(.020-ax(p),np.minimum(p[:,2]-.02,p[:,1]-.21)),lambda p:np.minimum(.006-np.abs(p[:,1]-.23),1.)]
    LN=[lambda p:p[:,0]]
    if jac: LN+=[lambda p:.046*(p[:,1]-(sh-.27))/.27-ax(p),lambda p:p[:,1]-(sh-.27),lambda p:p[:,1]-sh]
    if kind in('suit','elder_m'): LN+=[lambda p:.013+.006*(sh-p[:,1])/.25-ax(p),lambda p:p[:,1]-(sh-.215)]
    if kind=='youth': LN+=[lambda p:ax(p)-.076,lambda p:ax(p)-.124,lambda p:p[:,1]-hip-.05]
    if kind=='zuria': LN+=[lambda p:ax(p)-.020,lambda p:p[:,1]-.21,lambda p:p[:,1]-.143,lambda p:p[:,1]-.207,lambda p:p[:,1]-.224,lambda p:p[:,1]-.236]
    for g_ in LN+[q for q in G[:len([1 for q in('shoeL','shoeR','legL','legR','skirt','shawl') if q in ks0])]]: v,n,f=split(v,n,f,g_(v))
    ct=v[f].mean(1); e=parts(ct); ks=list(e); k=np.array(ks,object)[np.stack([np.abs(e[q]) for q in ks]).argmin(0)]; val=[g_(ct)>0 for g_ in G]; c=np.zeros((len(f),4)); no=len([q for q in('shoeL','shoeR','legL','legR','skirt','shawl') if q in ks0]); W=(1,1,1)
    for i,q in enumerate(k):
        a=0.
        if q in('torso','armL','armR','shirt'): rgb,a=W,.25
        elif q in('legL','legR'): rgb,a=(SKIN,0.) if fem else (W,.5)
        elif q=='skirt': rgb,a=W,.5
        elif q in('shoeL','shoeR'): rgb=(.035,.027,.022) if kind!='youth' else (.62,.62,.60)
        elif q=='shawl': rgb=(.86,.85,.81)
        else: rgb=W
        t=val[no:]
        if kind=='zuria' and q in('torso','armL','armR','skirt'): rgb,a=((1,1,1),.25) if (q=='skirt' and (t[0][i] or t[2][i])) or t[1][i] else ((.84,.83,.79),0.)
        if jac and q in('torso','shirt') and t[0][i]: rgb,a=(.78,.78,.75),0.
        if kind in('suit','elder_m') and q in('torso','shirt') and t[1][i]: rgb,a=((.20,.03,.035) if kind=='suit' else (.05,.06,.12)),0.
        if kind in('casual','youth') and t[0][i] and q in('torso','legL','legR') and False: rgb,a=(.05,.03,.02),0.
        if kind=='youth' and q=='torso' and t[1][i]: rgb,a=(.78,.78,.76),0.
        c[i]=(*rgb,a)
    LM={'legL':1,'shoeL':1,'legR':2,'shoeR':2,'armL':3,'armR':4,'skirt':5}; ev=parts(v); kv=np.array(ks,object)[np.stack([ev[q] for q in ks]).argmin(0)]; limb=np.array([LM.get(q,0) for q in kv],float); n=grad(F,v,n,.004); return weld(v,n,f,c,limb)
def field(kind):
    """the inner parts() of 07_models.person, reached without copying it"""
    box={}; old=m7.vol
    class Stop(Exception): pass
    def spy(*a):
        fr=sys._getframe(1); box['p']=fr.f_locals['parts']; raise Stop
    m7.vol=spy
    try: m7.person(kind)
    except Stop: pass
    m7.vol=old; return box['p']
def join(ms):
    o=0; I=[]; 
    for m in ms: I.append(m['idx']+o); o+=len(m['pos'])
    return dict(pos=np.vstack([m['pos'] for m in ms]),nrm=np.vstack([m['nrm'] for m in ms]),idx=np.vstack(I),col=np.vstack([m['col'] for m in ms]),extra=dict(_LIMB=np.concatenate([m['extra']['_LIMB'] for m in ms])))
def job(a):
    k,near=a
    if near: return k+'_near',join(head(k)+[hand(k,1),hand(k,-1),body(k)])
    return k,m7.person({'youth':'casual','braid':'modern_w'}.get(k,k))[1]
if __name__=='__main__':
    with Pool(4) as p: d=dict(p.map(job,[(k,n) for n in(True,False) for k in KIND],chunksize=1))
    print({k:len(x['idx']) for k,x in d.items()}); write_glb(sys.argv[1]+'/people.glb',d)
