"""The racing bicycle at full detail, our own design. Frame, fork, saddle, hoods and cranks are modelled as smooth solids; wheels, cassette, chain and controls are built to size
(28 mm tyres on 50 mm rims, 172.5 mm cranks, 52/36 rings, 12 sprockets, 12.7 mm chain pitch). x = rider's left, y up, z forward, origin on the road between the wheels.
Usage: python 33_hero_bike.py <out.glb>"""
import sys,os,json,math,struct,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from hero_lib import *; from skimage.measure import marching_cubes; from scipy.spatial import cKDTree; from multiprocessing import Pool
OUT=sys.argv[1]; A=np.array; WR=.335; ZR,ZF=-.495,.495; BB=A([0,.272,-.085]); CR=.1725
K=dict(paint=0,carbon=1,alloy=2,black=3,rubber=4,tape=5,tyre=6,rotor=7,screen=8,bottle=9,saddle=10,chrome=11)
def smin(a,b,r): return np.minimum(a,b)-np.maximum(r-np.abs(a-b),0)**2/(4*r)
def smax(a,b,r): return -smin(-a,-b,r)
class G_:
    def __init__(s,lo,hi,h): s.lo,s.h=A(lo,float),h; ax=[np.arange(a,b,h,dtype='f4') for a,b in zip(lo,hi)]; s.x,s.y,s.z=np.meshgrid(*ax,indexing='ij')
    def tube(s,a,b,ra,rb,e=2.,cap=1.):
        a,b=A(a,float),A(b,float); L=np.linalg.norm(b-a); d=(b-a)/L; sx=A([1,0,0])-d*d[0] if abs(d[0])<.98 else A([0,0,1.])-d*d[2]; sx/=np.linalg.norm(sx); n=np.cross(d,sx); X=[s.x-a[0],s.y-a[1],s.z-a[2]]; al=sum(q*c for q,c in zip(X,d)); t=np.clip(al/L,0,1); w=ra[0]+(rb[0]-ra[0])*t; h=ra[1]+(rb[1]-ra[1])*t; u=sum(q*c for q,c in zip(X,sx)); v=sum(q*c for q,c in zip(X,n)); k=((np.abs(u)/w)**e+(np.abs(v)/h)**e)**(1/e); m=np.minimum(w,h); return smax((k-1)*m,np.maximum(-al,al-L),.006)
    def ell(s,c,r,e=2.): return (((np.abs(s.x-c[0])/r[0])**e+(np.abs(s.y-c[1])/r[1])**e+(np.abs(s.z-c[2])/r[2])**e)**(1/e)-1)*min(r)
    def cyl(s,c,r,l): return smax(np.hypot(s.y-c[1],s.z-c[2])-r,np.abs(s.x-c[0])-l,.002)
    def box(s,c,r,rd=.003,rot=0):
        y,z=s.y-c[1],s.z-c[2]; ca,sa=math.cos(rot),math.sin(rot); y,z=y*ca+z*sa,-y*sa+z*ca; q=[np.abs(s.x-c[0])-r[0]+rd,np.abs(y)-r[1]+rd,np.abs(z)-r[2]+rd]; return np.sqrt(sum(np.maximum(a,0)**2 for a in q))+np.minimum(np.maximum(np.maximum(q[0],q[1]),q[2]),0)-rd
    def iso(s,D): p,f,_,_=marching_cubes(D.astype('f4'),0.); return p*s.h+s.lo,f.copy()
def vn(x,t): n=np.zeros_like(x); a=np.cross(x[t[:,1]]-x[t[:,0]],x[t[:,2]]-x[t[:,0]]); [np.add.at(n,t[:,i],a) for i in range(3)]; return n/np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-12)
def lod(p,f,n,k,uv=None):
    o=mesh('d',p,f); m=o.modifiers.new('d','DECIMATE'); m.ratio=min(1,n/len(f)); e=o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); e.calc_loop_triangles(); q=np.empty(len(e.vertices)*3,'f4'); e.vertices.foreach_get('co',q); q=q.reshape(-1,3); t=A([x.vertices[:] for x in e.loop_triangles]); lp=np.stack([q[:,0],q[:,2],-q[:,1]],1).astype(float); hn=vn(p,f); fn=vn(lp,t); d,i=cKDTree(p).query(lp,k=8); w=((hn[i]*fn[:,None]).sum(-1)>.5)/(d+1e-5)+1e-9; N=(hn[i]*w[...,None]).sum(1); N/=np.linalg.norm(N,axis=1)[:,None]; return lp,N,t,k,np.stack([lp[:,2],lp[:,1]],1)
def lathe(pr,n,k,c=(0,0,0),crease=.75,solid=True): # profile (r,x) turned about the x axis; u along the rim in metres, v along the profile
    pr=A(pr,float); d0=np.diff(pr,axis=0); mid=(pr[1:]+pr[:-1])/2; c0=A([0 if solid else pr[:,0].mean(),(pr[:,1].min()+pr[:,1].max())/2]); q0=mid-c0; pr=pr[::-1] if (q0[:,0]*d0[:,1]-q0[:,1]*d0[:,0]).sum()<0 else pr; L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pr,axis=0),axis=1))]; P,N,T,U=[],[],[],[]; 
    for s in range(len(pr)-1):
        d=pr[s+1]-pr[s]; nn=A([d[1],-d[0]]); nn/=np.linalg.norm(nn)+1e-12
        def ns(i,j):
            if i<0 or i>=len(pr)-1: return nn
            q=pr[i+1]-pr[i]; q=A([q[1],-q[0]]); q/=np.linalg.norm(q)+1e-12; return (nn+q)/np.linalg.norm(nn+q) if nn@q>crease else nn
        na,nb=ns(s-1,0),ns(s+1,0); b=len(P)
        for i in range(n+1):
            a=i/n*2*np.pi; ca,sa=math.cos(a),math.sin(a)
            for q,m,l in((pr[s],na,L[s]),(pr[s+1],nb,L[s+1])): P.append([q[1],q[0]*ca,q[0]*sa]); N.append([m[1],m[0]*ca,m[0]*sa]); U.append([a/(2*np.pi),l])
        for i in range(n): T+=[[b+2*i,b+2*i+1,b+2*i+3],[b+2*i,b+2*i+3,b+2*i+2]]
    P,N,T=A(P),A(N),A(T); g=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]); fl=(g*N[T].mean(1)).sum(1)<0; T[fl]=T[fl][:,::-1]; return P+A(c),N,T,k,A(U)
def sweep(pts,r,k,n=12,cap=True):
    pts=A(pts,float); m=len(pts); r=np.broadcast_to(A(r,float),(m,)) if np.ndim(r)<2 else r; d=np.gradient(pts,axis=0); d/=np.linalg.norm(d,axis=1)[:,None]; u=np.cross(d[0],[.31,.9,.2]); L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]; P,N,U=[],[],[]
    for i in range(m):
        u=u-d[i]*(u@d[i]); u/=np.linalg.norm(u); w=np.cross(d[i],u)
        for j in range(n+1): a=j/n*2*np.pi; q=u*math.cos(a)+w*math.sin(a); P.append(pts[i]+q*r[i]); N.append(q); U.append([L[i],j/n])
    T=[]
    for i in range(m-1):
        for j in range(n): a=i*(n+1)+j; b=a+n+1; T+=[[a,a+1,b+1],[a,b+1,b]]
    if cap:
        for i,s in((0,-1),(m-1,1)): c=len(P); P.append(pts[i]); N.append(d[i]*s); U.append([L[i],0]); q=[len(P)+j for j in range(n)]; [(P.append(P[i*(n+1)+j]),N.append(d[i]*s),U.append([L[i],0])) for j in range(n)]; T+=[[c,q[j],q[(j+1)%n]] if s>0 else [c,q[(j+1)%n],q[j]] for j in range(n)]
    return A(P),A(N),A(T),k,A(U)
def spl(p,n):
    p=A(p,float); t=np.linspace(0,len(p)-1,n); o=[]
    for x in t: i=min(int(x),len(p)-2); f=x-i; a,b,c,d=p[max(i-1,0)],p[i],p[i+1],p[min(i+2,len(p)-1)]; o.append(.5*(2*b+(c-a)*f+(2*a-5*b+4*c-d)*f*f+(3*b-a-3*c+d)*f**3))
    return A(o)
def gear(n,x,th,k,hole=.6,c=(0,0,0),deep=.0042,step_=2):
    """a toothed ring, chamfered teeth, open middle"""
    r=n*.0127/(2*np.pi); m=n*(4 if step_==4 else 2); a=np.arange(m)/m*2*np.pi; ro=(r+A([.0006,deep,deep,.0006])[np.arange(m)%4]) if step_==4 else r+np.where(np.arange(m)%2,deep,-.0006); ri=r*hole if hole<1 else r-hole+1; P,N,T=[],[],[]
    for s in(1,-1):
        b=len(P); 
        for i in range(m): c_,s_=math.cos(a[i]),math.sin(a[i]); P+=[[x+s*th/2,ri*c_,ri*s_],[x+s*th/2*.6,ro[i]*c_,ro[i]*s_]]; N+=[[s,0,0],[s*.95,.3*c_,.3*s_]]
        for i in range(m): p,q=b+2*i,b+2*((i+1)%m); t=[[p,p+1,q+1],[p,q+1,q]]; T+=t if s>0 else [u[::-1] for u in t]
    b=len(P); 
    for i in range(m):
        c_,s_=math.cos(a[i]),math.sin(a[i])
        for s in(1,-1): P.append([x+s*th/2*.6,ro[i]*c_,ro[i]*s_]); N.append([0,c_,s_])
    for i in range(m): p,q=b+2*i,b+2*((i+1)%m); T+=[[p,p+1,q+1],[p,q+1,q]]
    P=A(P); return P+A(c),A(N,float),A(T),k,np.stack([P[:,1],P[:,2]],1)
def move(m,o): return (m[0]+A(o),)+m[1:]
def rotx(m,a): c,s=math.cos(a),math.sin(a); R=A([[1,0,0],[0,c,-s],[0,s,c]]); return (m[0]@R.T,m[1]@R.T)+m[2:]
HU,HL=A([0,.812,.326]),A([0,.668,.3737]); SA=A([0,.955,-.245]); sd=(SA-BB)/np.linalg.norm(SA-BB); up=lambda y:BB+sd*(y-BB[1])/sd[1]
def frame(_):
    bpy.ops.wm.read_factory_settings(use_empty=True); g=G_([-.085,.215,-.54],[.085,.86,.42],.0025); st=up(.752); D=g.tube(HL,HU,(.0245,.030),(.0205,.027)); D=smin(D,g.tube([0,.715,.350],BB+[0,.012,.012],(.0225,.037),(.030,.031),2.6),.030); D=smin(D,g.tube([0,.782,.322],up(.742)+[0,0,.01],(.0195,.021),(.0140,.0170),2.4),.026); D=smin(D,g.tube(BB,st,(.026,.024),(.0155,.0215),2.3),.024); D=smin(D,g.cyl(BB,.0265,.038),.018)
    for s in(1,-1): D=smin(D,g.tube([s*.030,.272,-.105],[s*.064,.338,-.488],(.0085,.0165),(.0055,.0105),2.4),.014); D=smin(D,g.tube([s*.012,.655,up(.655)[2]-.008],[s*.064,.345,-.487],(.0060,.0115),(.0050,.0085),2.4),.014); D=smin(D,g.ell([s*.064,WR,ZR],[.0062,.017,.017]),.010)
    whl=smax(np.hypot(g.y-WR,g.z-ZR)-.346,np.abs(g.x)-.0225,.012); D=smax(D,-whl,.004); D=np.maximum(D,-(g.cyl([0,WR,ZR],.0062,.09))); D=smax(D,-(np.maximum(np.hypot(g.y-BB[1],g.z-BB[2])-.019,.034-np.abs(g.x))),.001); D=np.maximum(D,-smax(g.tube(up(.70),up(.80),(.0085,.0135),(.0085,.0135),2.3),.70-g.y,.001)); p,f=g.iso(D); o=[lod(p,f,7600,K['paint'])]
    o+=[lathe([(.0265,.0365),(.0265,.041),(.0165,.041)],28,K['alloy'],BB),lathe([(.0165,-.041),(.0265,-.041),(.0265,-.0365)],28,K['alloy'],BB)]
    for s in(1,-1): o.append(lathe([(0,s*.0725),(.0065,s*.0725),(.0085,s*.071),(.0085,s*.066)][::1 if s>0 else -1],16,K['black'],(0,WR,ZR)))
    # rear brake on the left stay, front mech, bottles in their cages
    g=G_([.03,.30,-.49],[.085,.42,-.37],.0012); D=smin(g.box([.0560,.372,-.427],[.012,.020,.028],.007,.32),g.box([.0560,.352,-.400],[.007,.010,.022],.004,.2),.006); D=np.maximum(D,-g.box([.0535,.372,-.430],[.0016,.03,.02],.0005,.32)); p,f=g.iso(D); o.append(lod(p,f,700,K['black']))
    b=BB+(A([0,.715,.350])-BB)*.56; ax=A([0,.715,.350])-BB; ax/=np.linalg.norm(ax); nn=A([0,ax[2],-ax[1]]); nn=nn if nn[1]>0 else -nn; S_=up(.52); sx=sd; s2=A([0,-sd[2],sd[1]])
    for c,d,e in((b-ax*.075+nn*.075,ax,nn),(up(.425)+s2*.066,sd,s2)):
        P=lathe([(0,0),(.030,0),(.0355,.004),(.0365,.012),(.0365,.050),(.0345,.054),(.0345,.062),(.0365,.066),(.0365,.128),(.034,.136),(.031,.1365),(.031,.150),(.0275,.157),(.013,.163),(.0095,.166),(.0095,.178),(.006,.181),(0,.181)],26,K['bottle']); R=np.stack([np.cross(d,[1,0,0]),d,A([1,0,0])]); # x axis of the lathe goes along the tube
        B_=np.stack([d,np.cross(d,[1.,0,0]),A([1.,0,0])],1); 
        if np.linalg.det(B_)<0: B_[:,1]*=-1
        o.append((P[0]@B_.T+c,P[1]@B_.T,P[2],P[3],P[4])); 
        for s in(1,-1): o.append(sweep(spl([c-e*.036+d*.004,c+A([s*.026,0,0])-e*.028+d*.012,c+A([s*.0385,0,0])+d*.045,c+A([s*.030,0,0])+e*.026+d*.088,c+A([s*.006,0,0])+e*.0395+d*.096],22),.0030,K['carbon'],6))
        o.append(sweep([c-e*.0385+d*.0,c-e*.0385+d*.10],.0045,K['carbon'],6))
    f=BB+A([-.044,.117,-.012]); o.append(sweep(spl([f+[.006,-.004,-.035],f+[.006,.004,0],f+[.006,.0,.035]],9),.0035,K['black'],6)); o.append(sweep(spl([f+[-.006,-.006,-.036],f+[-.006,.004,0],f+[-.006,-.002,.034]],9),.0032,K['alloy'],6)); o.append(sweep([f+[.004,.002,0],f+[.022,.018,-.012]],.008,K['black'],10))
    # rear mech, hanging from the right dropout
    g=G_([-.105,.20,-.56],[-.05,.35,-.44],.0012); D=g.box([-.082,.305,-.503],[.0125,.014,.022],.006,.5); D=smin(D,g.box([-.076,.322,-.497],[.010,.017,.011],.005,.1),.008); D=smin(D,g.box([-.088,.288,-.489],[.009,.018,.013],.005,-.4),.008); p,f=g.iso(D); o.append(lod(p,f,900,K['black']))
    for x in(-.0735,-.0855): g=G_([x-.006,.17,-.56],[x+.006,.31,-.43],.0012); D=np.maximum(g.tube([x,.276,-.474],[x,.206,-.462],(.004,.0165),(.004,.0145)),np.abs(g.x-x)-.0012); D=np.maximum(D,-np.maximum(np.maximum(np.hypot(g.y-.241,g.z+.4675)-.0095,0),0)); p,f=g.iso(D); o.append(lod(p,f,420,K['carbon']))
    return 'frame',o
def steer(_):
    bpy.ops.wm.read_factory_settings(use_empty=True); g=G_([-.075,.30,.29],[.075,.70,.53],.0019); D=g.tube(HL+[0,.004,0],HL-(HU-HL)*.10,(.0245,.030),(.026,.029))
    for s in(1,-1): D=smin(D,g.tube([s*.020,.655,.381],[s*.043,.56,.402],(.0095,.021),(.0080,.0195),2.4),.014); D=smin(D,g.tube([s*.043,.56,.402],[s*.056,.338,.490],(.0080,.0195),(.0062,.0105),2.4),.004); D=smin(D,g.ell([s*.056,WR,ZF],[.0062,.0155,.0155]),.008)
    D=smax(D,-smax(np.hypot(g.y-WR,g.z-ZF)-.345,np.abs(g.x)-.0225,.012),.004); D=np.maximum(D,-g.cyl([0,WR,ZF],.0062,.09)); p,f=g.iso(D); o=[lod(p,f,3000,K['paint'])]; d=(HU-HL)/np.linalg.norm(HU-HL)
    o.append(sweep([HU-d*.001,HU+d*.004,HU+d*.0045,HU+d*.016],[.0245,.0225,.0175,.0175],K['black'],24)); sT=HU+d*.034; CL=A([0,.866,.402]); g=G_([-.035,.80,.28],[.035,.91,.43],.0014); D=smin(g.tube(sT-d*.019,sT+d*.019,(.0195,.0195),(.0190,.0190)),g.tube(sT+[0,0,.004],CL,(.0165,.0180),(.0205,.0175),2.5),.012); D=smin(D,g.cyl(CL,.0205,.024),.006); D=np.maximum(D,-(np.abs(g.z-CL[2]-.007)-.0006)); p,f=g.iso(D); o.append(lod(p,f,1900,K['carbon'])); o.append(sweep([sT+d*.0185,sT+d*.0225],.0160,K['alloy'],20))
    for s in(1,-1):
        top=spl([[0,CL[1],CL[2]],[s*.07,.866,.403],[s*.150,.866,.408],[s*.188,.866,.420],[s*.204,.865,.447]],26); dr=spl([[s*.204,.865,.447],[s*.207,.862,.478],[s*.209,.844,.507],[s*.212,.812,.519],[s*.216,.776,.506],[s*.219,.750,.474],[s*.220,.739,.430],[s*.221,.735,.385]],44); al=np.vstack([top,dr[1:]]); r=np.interp(np.r_[0,np.cumsum(np.linalg.norm(np.diff(al,axis=0),axis=1))],[0,.028,.045,.075,.08,9],[.0158,.0158,.0125,.0120,.0148,.0148]); i=30+np.argmax(r[30:]>.0147); o.append(sweep(al[:i+1],np.minimum(r[:i+1],.0158),K['carbon'],14,False)); o.append(sweep(al[i:],.0148,K['tape'],16)); o.append(sweep([al[i]-(al[i+1]-al[i])*.4,al[i]+(al[i+1]-al[i])*1.2],.0154,K['black'],14)); o.append(sweep([al[-1],al[-1]+[0,0,-.003]],.0152,K['black'],14))
        x=s*.2085; g=G_([x-.03,.83,.43],[x+.03,.95,.58],.0013); D=g.tube([x,.873,.462],[x+s*.001,.882,.532],(.0165,.0190),(.0145,.0165),2.5); D=smin(D,g.tube([x,.884,.532],[x-s*.001,.917,.552],(.0140,.0150),(.0110,.0110),2.3),.016); D=smin(D,g.ell([x-s*.001,.921,.554],[.0115,.0115,.0125]),.010); D=smax(D,-(np.hypot(np.hypot(0,g.z-.42),(g.y-.80))-.050),.004); D+=.00028*np.maximum(np.sin(g.z*2400),0)*(g.y>.865)*(g.z<.53); p,f=g.iso(D); o.append(lod(p,f,1500,K['rubber']))
        lv=spl([[x,.880,.546],[x+s*.001,.862,.560],[x+s*.004,.828,.561],[x+s*.007,.792,.549],[x+s*.009,.768,.540]],20); w=np.interp(np.linspace(0,1,20),[0,.3,.8,1],[.0085,.0082,.0095,.0060]); m=sweep(lv,1.,K['carbon'],10); q=m[0].copy(); cen=np.repeat(lv,11,0); ofs=q[:220]-cen; q[:220]=cen+ofs*np.stack([np.repeat(w,11),np.repeat(w*.42,11),np.repeat(w*.42,11)],1); q[220:]=lv[-1] if False else np.where(np.arange(len(q)-220)[:,None]<11,lv[0]+(q[220:]-lv[0])*.004,lv[-1]+(q[220:]-lv[-1])*.004); o.append((q,m[1],m[2],m[3],m[4]))
        g=G_([x-s*.011-.012,.80,.520],[x-s*.011+.012,.875,.56],.0011); D=g.box([x-s*.012,.846,.541],[.0030,.020,.0085],.002,.12); p,f=g.iso(D); o.append(lod(p,f,220,K['black']))
        o.append(sweep(spl([[s*.20,.856,.452],[s*.15,.850,.425],[s*.05,.846,.412],[s*.012,.838,.392]],16),.0024,K['black'],6))
    # computer on its mount, front brake
    c=A([0,.888,.462]); th=.22; g=G_([-.032,.86,.40],[.032,.91,.52],.0012); D=g.box(c,[.0265,.0075,.0430],.0055,th); p,f=g.iso(D); o.append(lod(p,f,700,K['black'])); ca,sa=math.cos(th),math.sin(th); q=[]; 
    for a,b in((-1,-1),(1,-1),(1,1),(-1,1)): y,z=.0079,b*.0365; q.append(c+[a*.0215,y*ca-z*sa*1.,y*sa+z*ca])
    q=A(q); n=np.cross(q[1]-q[0],q[2]-q[0]); T=A([[0,1,2],[0,2,3]]); T=T if n[1]>0 else T[:,::-1]; n=n*np.sign(n[1])/np.linalg.norm(n); o.append((q,np.tile(n,(4,1)),T,K['screen'],A([[0,0],[1,0],[1,1],[0,1]],float))); o.append(sweep(spl([[0,.866,.420],[0,.862,.440],[0,.872,.456]],8),.006,K['black'],8))
    g=G_([.025,.385,.36],[.080,.50,.46],.0012); D=smin(g.box([.0515,.440,.418],[.0115,.026,.018],.006,-.35),g.box([.0515,.470,.412],[.007,.018,.010],.004,-.35),.006); p,f=g.iso(D); o.append(lod(p,f,600,K['black']))
    for s in(1,-1): o.append(lathe([(0,s*.064),(.0065,s*.064),(.0082,s*.0625),(.0082,s*.058)][::1 if s>0 else -1],16,K['black'],(0,WR,ZF)))
    return 'steer',o
def wheel(_):
    a=np.linspace(-2.45,2.45,19); R=WR-.0145; tyre=[(R+.0145*math.cos(t)+(.0006 if abs(t)<.25 else 0),.0142*math.sin(t)) for t in a]; o=[lathe(tyre[::-1],84,K['tyre'],crease=.5,solid=False)]; q=[(.3095,.0118),(.302,.0135),(.292,.0142),(.280,.0136),(.268,.0108),(.2605,.0062),(.2580,0)]; prof=q+[(r,-x) for r,x in q[::-1][1:]]; o.append(lathe(prof,84,K['carbon'],crease=.4,solid=False)); 
    o.append(lathe([(.0095,.052),(.0095,.044),(.0225,.040),(.0225,.036),(.0125,.030),(.0110,0),(.0125,-.022),(.0225,-.026),(.0225,-.030),(.0095,-.034),(.0095,-.050)],24,K['black'],crease=.8))
    for i in range(24): # bladed spokes, laced two-cross
        s=1 if i%2 else -1; a=i/24*2*np.pi; b=a+(1 if (i//2)%2 else -1)*.95; x=.038 if s>0 else -.028; p0=A([x,.0215*math.cos(b),.0215*math.sin(b)]); p1=A([s*.002,.2610*math.cos(a),.2610*math.sin(a)]); d=p1-p0; d/=np.linalg.norm(d); e=np.cross(d,[1,0,0]); e/=np.linalg.norm(e); f=np.cross(d,e); P=[];N=[]
        for p in(p0,p1):
            for u,v in((1,0),(0,1),(-1,0),(0,-1)): P.append(p+e*u*.0015+f*v*.00055); N.append(e*u*.3+f*v)
        T=[]; [T.extend([[j,(j+1)%4,4+(j+1)%4],[j,4+(j+1)%4,4+j]]) for j in range(4)]; P,N,T=A(P),A(N),A(T); g_=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]); fl=(g_*N[T].mean(1)).sum(1)<0; T[fl]=T[fl][:,::-1]; N/=np.linalg.norm(N,axis=1)[:,None]; o.append((P,N,T,K['black'],np.zeros((8,2))))
    v=A([[.0,.256,0],[.0,.300,0]]); o.append(sweep([[0,.215,0],[0,.262,0]],.0026,K['chrome'],8)); return 'wheel',o
def rotor(_):
    o=[lathe([(.0700,-.0009),(.0700,.0009),(.0565,.0009),(.0565,-.0009),(.0700,-.0009)][::-1],72,K['rotor'],crease=.9,solid=False)]
    for i in range(6): a=i/6*2*np.pi; o.append(sweep([[0,.018*math.cos(a),.018*math.sin(a)],[0,.057*math.cos(a+.42),.057*math.sin(a+.42)]],.0024,K['black'],5,False))
    o.append(lathe([(.012,-.002),(.021,-.002),(.021,.002),(.012,.002)][::-1],24,K['black'])); return 'rotor',o
COG=[11,12,13,14,15,17,19,21,24,27,30,34]
def cassette(_): return 'cassette',[gear(n,i*.0036,.0017,K['chrome'],hole=.62 if n>15 else .5,deep=.0036,step_=4) for i,n in enumerate(COG)]+[lathe([(.0165,.043),(.0165,-.002),(.0125,-.0045),(.0,-.0045)],20,K['alloy'])]
def crank(_):
    bpy.ops.wm.read_factory_settings(use_empty=True); o=[gear(52,-.0478,.0024,K['black'],hole=.86,step_=4),gear(36,-.0402,.0022,K['black'],hole=.84,step_=4)]
    for s in(-1,1):
        x0,x1=(-.056,-.0665) if s<0 else (.052,.0665); g=G_([min(x0,x1)-.02,-.10 if s<0 else -.03,-.10 if s<0 else -.20],[max(x0,x1)+.02,.10 if s<0 else .03,.20 if s<0 else .03],.0016); D=g.tube([x0,0,0],[x1,0,CR*-s],(.0085,.0165),(.0065,.0118),2.6); D=smin(D,g.cyl([x0,0,0],.0205,.010),.008); D=smin(D,g.cyl([x1,0,CR*-s],.0128,.0068),.006)
        if s<0:
            for a in(.55,2.35,-.75,-2.35): D=smin(D,g.tube([x0+.005,0,0],[-.0495,.079*math.sin(a),.079*math.cos(a)],(.0050,.0130),(.0036,.0085),2.3),.010)
        D=np.maximum(D,-g.cyl([x0+s*.012,0,0],.0085,.006)); p,f=g.iso(D); o.append(lod(p,f,2100 if s<0 else 900,K['carbon'])); o.append(lathe([(0,x0+s*.004),(.0085,x0+s*.004)] if s>0 else [(.0085,x0+s*.004),(0,x0+s*.004)],16,K['alloy']))
    o.append(lathe([(.0120,.050),(.0120,-.050)],20,K['alloy'])); return 'crank',o
def pedal(_):
    bpy.ops.wm.read_factory_settings(use_empty=True); g=G_([-.012,-.02,-.055],[.075,.02,.06],.0013); D=g.tube([.012,0,0],[.056,0,0],(.0105,.0105),(.0095,.0095)); D=np.minimum(D,g.box([.034,-.001,.003],[.024,.0085,.032],.006)); D=np.maximum(D,-g.box([.034,.012,.004],[.018,.006,.018],.002)); D=np.minimum(D,g.box([.034,.004,-.034],[.017,.009,.010],.004)); p,f=g.iso(D); return 'pedal',[lod(p,f,900,K['black']),lathe([(.0045,-.008),(.0045,.014)][::-1],10,K['chrome'])]
def post(_):
    bpy.ops.wm.read_factory_settings(use_empty=True); g=G_([-.095,-.075,-.175],[.095,.02,.175],.0016); z,y,x=g.z,g.y,np.abs(g.x); t=np.clip((z+.125)/.265,0,1); w=.0705*(1-t)**.75+.0185-.012*np.clip(1-t*6,0,1)*0+.012*np.exp(-((t-.12)/.16)**2); w=w*np.sqrt(np.clip(1-np.clip((-.112-z)/.018,0,1)**2,0,1))*np.sqrt(np.clip(1-np.clip((z-.128)/.014,0,1)**2,0,1)); ytop=.0-.0055*np.sin(np.clip((z+.02)/.14,0,1)*np.pi)-.62*np.maximum(x-.016,0)**1.45-.004*np.clip((z-.09)/.05,0,1)+.006*np.clip((-.07-z)/.05,0,1); th=.017+.016*np.clip((x-.03)/.04,0,1)*0; D=smax(smax(x-w,y-ytop,.012),ytop-.0150-.42*np.maximum(x-.02,0)-y,.006); slot=smax(x-.0095*np.sqrt(np.clip(1-((z-.005)/.085)**2,0,1)),np.abs(z-.005)-.085,.003); D=smax(D,-slot,.004); D=np.maximum(D,-.030-y-.4*0); p,f=g.iso(D); f=big(p,f); S_=[0,.0,0]; o=[lod(p,f,3000,K['saddle'])]
    for s in(1,-1): o.append(sweep(spl([[s*.014,-.018,.105],[s*.020,-.036,.062],[s*.022,-.043,.030],[s*.022,-.043,-.045],[s*.030,-.032,-.085],[s*.036,-.018,-.105]],24),.0036,K['alloy'],8))
    pt=A([0,-.040,0]); g=G_([-.035,-.075,-.045],[.035,-.025,.045],.0013); D=smin(g.box([0,-.044,-.004],[.0285,.0080,.017],.005),g.tube([0,-.075,.006],[0,-.050,-.002],(.0085,.0140),(.010,.0140)),.010); p,f=g.iso(D); o.append(lod(p,f,700,K['black'])); L=.30; o2=sweep([pt,pt-sd*L],1.,K['carbon'],20); q=o2[0]; al=(q-pt)@sd; cen=pt+al[:,None]*sd; of=q-cen; e2=np.cross(sd,[1,0,0]); u=of[:,0]; v_=of@e2; ln=np.hypot(u,v_)+1e-9; q=cen+np.outer(np.sign(u)*(np.abs(u)/ln)**.9*.0083*np.minimum(ln,1),[1,0,0])+np.outer(np.sign(v_)*(np.abs(v_)/ln)**.9*.0132*np.minimum(ln,1),e2); nn=np.outer(u/.0083,[1,0,0])+np.outer(v_/.0132,e2); nn/=np.linalg.norm(nn,axis=1)[:,None]+1e-9; o.append((q,np.where(np.abs(o2[1]@sd)[:,None]>.9,o2[1],nn),o2[2],o2[3],o2[4])); return 'post',o
def big(p,t):
    from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components as cc; n=len(p); l=cc(coo_matrix((np.ones(len(t)*2),(np.r_[t[:,0],t[:,1]],np.r_[t[:,1],t[:,2]])),(n,n)),directed=False)[1]; c=np.bincount(l); return t[l[t[:,0]]==c.argmax()]
def link(_): # two half links: a pair of inner plates, a pair of outer plates, two rollers
    o=[]; p=.0127
    for i,(x,r) in enumerate(((.00125,.0041),(.0024,.0042))):
        for s in(1,-1):
            z0=i*p; pts=[]; 
            for a in np.linspace(-np.pi/2,np.pi/2,5): pts.append([z0+p+r*math.cos(a),r*math.sin(a)])
            pts.append([z0+p/2,r*.62]); 
            for a in np.linspace(np.pi/2,1.5*np.pi,5): pts.append([z0+r*math.cos(a),r*math.sin(a)])
            pts.append([z0+p/2,-r*.62]); q=A(pts); n=len(q); P=np.vstack([np.c_[np.full(n,s*x),q[:,1],q[:,0]],[[s*x,0,z0+p/2]]]); T=A([[n,(j+1)%n,j] for j in range(n)]); g_=np.cross(P[T[0,1]]-P[T[0,0]],P[T[0,2]]-P[T[0,0]])[0]; T=T if g_*s>0 else T[:,::-1]; o.append((P,np.tile([s,0,0],(n+1,1)).astype(float),T,K['chrome'],np.zeros((n+1,2)))); 
            P2=np.vstack([np.c_[np.full(n,s*x),q[:,1],q[:,0]],np.c_[np.full(n,s*(x-.0009)),q[:,1],q[:,0]]]); N2=P2-A([0,0,z0+p/2]); N2[:,0]=0; N2/=np.linalg.norm(N2,axis=1)[:,None]; T2=[]; [T2.extend([[j,(j+1)%n,n+(j+1)%n],[j,n+(j+1)%n,n+j]]) for j in range(n)]; T2=A(T2); g_=np.cross(P2[T2[:,1]]-P2[T2[:,0]],P2[T2[:,2]]-P2[T2[:,0]]); fl=(g_*N2[T2].mean(1)).sum(1)<0; T2[fl]=T2[fl][:,::-1]; o.append((P2,N2,T2,K['chrome'],np.zeros((2*n,2))))
        o.append(move(lathe([(.0038,.0012),(.0038,-.0012)],7,K['alloy']),(0,0,i*p)))
    return 'link',o
def pulley(_): return 'pulley',[gear(12,0,.0022,K['black'],hole=.45,deep=.003),lathe([(0,.004),(.0055,.004),(.0055,-.004),(0,-.004)],12,K['alloy'])]
def run(f): return globals()[f](0)
if __name__=='__main__':
    with Pool(4) as pool: R=dict(pool.map(run,['frame','steer','post','crank','pedal','wheel','rotor','cassette','link','pulley'],chunksize=1))
    bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene; sc.render.engine='CYCLES'; sc.cycles.samples=40; w_=bpy.data.worlds.new('w'); sc.world=w_; w_.light_settings.distance=.10; M={}; obs={}; AT=dict(crank=BB,wheel=(0,WR,ZR),rotor=(.043,WR,ZR),cassette=(-.062,WR,ZR),post=(0,.994,-.262),pedal=BB+[.068,0,CR],pulley=(-.0795,.276,-.474),link=(0,-1,0))
    for n,o in R.items():
        b=0; T=[]; 
        for m in o: T.append(m[2]+b); b+=len(m[0])
        M[n]=dict(pos=np.vstack([m[0] for m in o]),nrm=np.vstack([m[1] for m in o]),idx=np.vstack(T),uv=np.vstack([m[4] for m in o]),kind=np.concatenate([np.full(len(m[0]),m[3]) for m in o])); ob=mesh(n,M[n]['pos']+A(AT.get(n,(0,0,0))),M[n]['idx']); a=ob.data.color_attributes.new('ao','FLOAT_COLOR','POINT'); ob.data.color_attributes.active_color=a; ob.data.materials.append(mat(n,(1,1,1))); obs[n]=ob
    sc.render.bake.target='VERTEX_COLORS'
    for o in obs.values(): o.select_set(True); bpy.context.view_layer.objects.active=o
    bpy.ops.object.bake(type='AO',target='VERTEX_COLORS')
    bl=bytearray();bv=[];ac=[];ms=[]
    def acc(a,ct,ty,mm=False):
        while len(bl)%4: bl.append(0)
        bv.append(dict(buffer=0,byteOffset=len(bl),byteLength=a.nbytes)); bl.extend(a.tobytes()); d=dict(bufferView=len(bv)-1,componentType=ct,count=len(a),type=ty)
        if mm: d.update(min=a.min(0).tolist(),max=a.max(0).tolist())
        ac.append(d); return len(ac)-1
    tot=0; rd=lambda a,b:(np.round(np.asarray(a)*2**b)/2**b).astype('<f4')
    for n,m in M.items():
        o=obs[n]; a=np.empty(len(o.data.vertices)*4,'f4'); o.data.color_attributes['ao'].data.foreach_get('color',a); ao=np.ones(len(m['pos'])) if n=='link' else a.reshape(-1,4)[:,0]; nn=m['nrm']/np.maximum(np.linalg.norm(m['nrm'],axis=1)[:,None],1e-9); g_=np.cross(m['pos'][m['idx'][:,1]]-m['pos'][m['idx'][:,0]],m['pos'][m['idx'][:,2]]-m['pos'][m['idx'][:,0]]); ag=((g_*nn[m['idx']].mean(1)).sum(1)>=0).mean()
        ms.append(dict(name=n,primitives=[dict(attributes=dict(POSITION=acc(rd(m['pos'],15),5126,'VEC3',True),NORMAL=acc(nn.astype('<f4'),5126,'VEC3'),TEXCOORD_0=acc(rd(m['uv'],14),5126,'VEC2'),_DAT=acc(np.c_[ao,m['kind']/16,ao*0].astype('<f4'),5126,'VEC3')),indices=acc(m['idx'].astype('<u4').ravel(),5125,'SCALAR'))])); tot+=len(m['idx']); print(n,len(m['idx']),'triangles; faces/normals agree',ag.round(3),'ao',ao.mean().round(2))
    js=json.dumps(dict(asset=dict(version='2.0',generator='asmara8k'),scene=0,scenes=[dict(nodes=list(range(len(ms))))],nodes=[dict(name=m['name'],mesh=i) for i,m in enumerate(ms)],meshes=ms,accessors=ac,bufferViews=bv,buffers=[dict(byteLength=len(bl)+(-len(bl)%4))])).encode(); js+=b' '*(-len(js)%4)
    while len(bl)%4: bl.append(0)
    open(OUT,'wb').write(struct.pack('<III',0x46546C67,2,28+len(js)+len(bl))+struct.pack('<II',len(js),0x4E4F534A)+js+struct.pack('<II',len(bl),0x004E4942)+bytes(bl)); print(tot,'triangles',os.path.getsize(OUT)>>10,'KB')
