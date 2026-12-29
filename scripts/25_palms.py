"""Date palms (Phoenix) as in the photographs of Harnet Avenue: cut leaf bases round the trunk, arching pinnate fronds, a few dry ones hanging, and one topped trunk. Three living forms so neighbours differ.
Usage: python 25_palms.py <uncompressed plants.glb from 07_models.py> <out.glb>"""
import numpy as np,json,struct,sys,os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from glb import write_glb
class M:
    def __init__(s): s.v=[];s.n=[];s.f=[];s.c=[];s.k=0
    def add(s,v,n,f,c): v=np.asarray(v,float); s.v.append(v);s.n.append(n);s.f.append(np.asarray(f)+s.k);s.c.append(np.tile(c,(len(v),1)) if np.ndim(c)==1 else c);s.k+=len(v)
    def out(s): return dict(pos=np.vstack(s.v),nrm=np.vstack(s.n),idx=np.vstack(s.f),col=np.clip(np.vstack(s.c),0,1))
U=lambda a:np.asarray(a,float)/(np.linalg.norm(a)+1e-9)
def tube(m,P,R,c,n):
    P=np.array(P,float); V=[];Nn=[]; 
    for i,p in enumerate(P):
        d=U(P[min(i+1,len(P)-1)]-P[max(i-1,0)]); u=U(np.cross(d,[1,.01,0] if abs(d[1])>.7 else [0,1,0])); w=np.cross(d,u); t=np.arange(n)*2*np.pi/n; o=np.cos(t)[:,None]*u+np.sin(t)[:,None]*w; V.append(p+o*R[i]); Nn.append(o)
    F=[]; 
    for i in range(len(P)-1):
        for k in range(n): a=i*n+k; b=i*n+(k+1)%n; F+=[[a,b,a+n],[b,b+n,a+n]]
    m.add(np.vstack(V),np.vstack(Nn),F,c)
def frond(m,p,az,el,L,g,near,dead):
    ns=20 if near else 7; d=np.array([np.cos(az)*np.cos(el),np.sin(el),np.sin(az)*np.cos(el)]); base=np.array([.135,.150,.072]) if not dead else np.array([.27,.20,.115]); base=base*g.uniform(.82,1.2)+np.array([.022,.010,0])*g.uniform(-.4,1.); P=[p]; D=[d]; bend=g.uniform(.85,1.25)*(1 if not dead else 1.6); side=g.normal(0,.05)
    for i in range(ns): t=i/ns; d=U(d+np.array([-np.sin(az)*side,-.085*bend*(.35+1.5*t)*(20/ns)*.62,np.cos(az)*side])); P.append(P[-1]+d*L/ns); D.append(d)
    tw=g.uniform(-.35,.35); tube(m,P if near else P[::2],[.030*(1-i/ns)+.004 for i in range(ns+1)][::1 if near else 2],np.array([.25,.235,.12,0]) if not dead else np.array([.25,.18,.10,0]),3)
    for i in range(1 if near else 0,ns):
        d=D[i]; s0=U(np.cross(d,[0,1,.001])); u0=np.cross(s0,d); s1=s0*np.cos(tw)+u0*np.sin(tw); up=np.cross(s1,d)
        for h in((0,.5) if near else (0.,)):
            t=(i+h)/ns; q=P[i]+(P[i+1]-P[i])*h; ln=(.50*np.sin(np.pi*min(1,t*.80+.17))**.8+.03)*g.uniform(.85,1.12)
            for sg in(1,-1):
                if dead and g.random()<.35: continue
                a=U(s1*sg*(.92-.45*t)+d*(.50+.5*t)+up*(.34-.25*t)*g.uniform(.4,1.4)); w=.034 if near else .27; e=q+a*ln*.55; f=q+a*ln+np.array([0,-1,0])*ln*(.16 if not dead else .45)*g.uniform(.5,1.4); b=U(np.cross(a,up)); n=U(np.cross(b,a)); n=n if n[1]>0 else -n; n=U(n+np.array([0,.25,0])+U(np.array([P[i][0],0,P[i][2]]))*.25); c=base*g.uniform(.86,1.15)*(1+.22*t); tip=c*(1.15 if g.random()>.12 else 1)+(np.array([.10,.06,0]) if g.random()<.10 else 0)
                m.add([q,e+b*w*.5,f,e-b*w*.5],np.tile(n,(4,1)),[[0,1,2],[0,2,3]],np.array([[*c,0],[*c,0],[*tip,0],[*c,0]]))
def palm(seed,H,near,nf=78,skirt=7,topped=False,lean=.25,thick=1.):
    g=np.random.default_rng(seed); m=M(); ln=g.normal(0,lean,2); Pt=lambda t:np.array([ln[0]*t*t,H*t,ln[1]*t*t]); R=lambda t:thick*(.235+.10*np.exp(-t*10)+.10*np.exp(-((t-.97)/.09)**2)); n=26 if near else 5; T=np.linspace(0,1,n+1); tube(m,[Pt(t) for t in T],[R(t)*(1+.03*g.normal()*near) for t in T],(.118,.098,.078,0),12 if near else 6)
    if near:   # leaf bases left by pruning: overlapping wedges in a spiral, long and fresh under the crown
        k=0; y=.25
        while y<H*.995:
            t=y/H; a=k*2.39996+g.normal(0,.06); o=np.array([np.cos(a),0,np.sin(a)]); s=np.array([-np.sin(a),0,np.cos(a)]); r=R(t)*.96; fresh=max(0,(t-.90)/.10); h=.13+.16*fresh; w=.085+.02*fresh; out=.035+.13*fresh**1.5+g.uniform(0,.018); p=Pt(t)+o*r; tp=p+np.array([0,h,0])+o*out; c=np.array([.135,.112,.088])*(g.uniform(.7,1.3))+np.array([.10,.07,.03])*fresh; cc=np.array([[*c*.75,0]]*2+[[*c*1.1,0]]*2+[[*(c*1.45),0]]*2); v=[p-s*w,p+s*w,tp-s*w*.72,tp+s*w*.72,tp-s*w*.6-o*(out+.02),tp+s*w*.6-o*(out+.02)]; n1=U(o+np.array([0,-.3,0])); n2=np.array([0,1.,0]); m.add(v,np.array([n1,n1,n1,n1,n2,n2]),[[0,2,1],[1,2,3],[2,4,3],[3,4,5]],cc); k+=1; y+=.0205/thick if t<.9 else .012
    top=Pt(1)
    if topped: m.add([top+np.array([np.cos(a)*R(1)*1.0,.02,np.sin(a)*R(1)*1.0]) for a in np.arange(9)*.698]+[top+[0,.05,0]],np.tile([0,1,0],(10,1)),[[(i+1)%9,i,9] for i in range(9)],(.21,.165,.115,0)); return m.out()
    N=nf if near else int(nf*.48)
    for k in range(N): u=k/N; az=k*2.39996+g.uniform(-.3,.3); el=1.42-1.75*u**.85+g.uniform(-.12,.12); frond(m,top+np.array([np.cos(az),.25-.4*u,np.sin(az)])*.16,az,el,(3.55-.8*max(0,.25-u)*4*.5)*g.uniform(.88,1.12),g,near,u>.95)
    for k in range(skirt if near else skirt//2): az=g.uniform(0,6.28); frond(m,top+np.array([np.cos(az)*.2,-.25,np.sin(az)*.2]),az,-.75+g.uniform(-.3,.1),2.7*g.uniform(.8,1.1),g,near,True)
    return m.out()
b=open(sys.argv[1],'rb').read(); jl=struct.unpack('<I',b[12:16])[0]; j=json.loads(b[20:20+jl]); B=b[28+jl:]; D={}
def ac(i): a=j['accessors'][i]; v=j['bufferViews'][a['bufferView']]; k={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4}[a['type']]; return np.frombuffer(B,{5126:'<f4',5125:'<u4'}[a['componentType']],a['count']*k,v['byteOffset']+a.get('byteOffset',0)).reshape(-1,k)
for m in j['meshes']:
    if not m['name'].startswith('palm'): p=m['primitives'][0]; a=p['attributes']; D[m['name']]=dict(pos=ac(a['POSITION']),nrm=ac(a['NORMAL']),col=ac(a['COLOR_0']),idx=ac(p['indices']).reshape(-1,3))
for n,k in(('palm',dict(seed=1,H=7.4)),('palmb',dict(seed=5,H=6.3,nf=66,skirt=12,lean=.45,thick=1.08)),('palmc',dict(seed=9,H=8.6,nf=84,skirt=4,lean=.35,thick=.92)),('palmd',dict(seed=12,H=4.6,topped=True,lean=.15))):
    for l in(0,1): D[f'{n}_{l}']=palm(near=l==0,**k); print(n,l,len(D[f'{n}_{l}']['idx']))
write_glb(sys.argv[2],D)
