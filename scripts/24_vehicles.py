"""Detailed vehicles built from parts in Blender (python with bpy). Proportions follow photographs taken in Asmara; no manufacturer data or badges are used.
Usage: python 24_vehicles.py <out dir> <name>   ->  <out>/<name>.npz with near, glass and far meshes (24b packs them into vehicles.glb)
Vertex colour alpha: .25 paint, .5 dark glass, .75 headlight, 1 tail lamp, .125 plate, 0 as is. limb: 1/2 front wheels, 3/4 rear wheels."""
import bpy,bmesh,sys,math,numpy as np
from mathutils import Vector,Matrix
OUT,NAME=sys.argv[1:3]; bpy.ops.wm.read_factory_settings(use_empty=True); COL=bpy.context.scene.collection
MAT={}; 
PAINT=(1,1,1,.25); BLK=(.018,.018,.02,0); RUB=(.03,.03,.032,0); PLA=(.055,.055,.058,0); CHR=(.62,.63,.64,.0625); STEEL=(.34,.35,.36,.0625); LINE=(.42,.36,.28,0); FLOOR=(.05,.045,.04,0); SEAT=(.17,.095,.055,0); SEAT2=(.10,.11,.14,0); LAMP=(.92,.92,.88,.75); TAIL=(.45,.012,.012,1); AMB=(.55,.16,.01,0); WHT=(.78,.78,.76,0); DASH=(.045,.042,.04,0); GLASS=(.02,.03,.03,.5); YEL=(.75,.42,.02,0); WOOD=(.16,.07,.03,0)
def mat(c):
    if c not in MAT: m=bpy.data.materials.new(str(len(MAT))); m['c']=c; MAT[c]=m
    return MAT[c]
def obj(V,F,c,smooth=True):
    me=bpy.data.meshes.new('m'); me.from_pydata([tuple(map(float,v)) for v in V],[],[tuple(map(int,f)) for f in F]); me.materials.append(mat(c)); o=bpy.data.objects.new('o',me); COL.objects.link(o); bm=bmesh.new(); bm.from_mesh(me); bmesh.ops.remove_doubles(bm,verts=bm.verts,dist=1e-5); bmesh.ops.recalc_face_normals(bm,faces=bm.faces); bm.to_mesh(me); bm.free(); return o
def boo(a,b,op='DIFFERENCE'):
    bs=b if isinstance(b,list) else [b]
    for x in bs:
        m=a.modifiers.new('b','BOOLEAN'); m.object=x; m.operation=op; m.solver='EXACT'; m.material_mode='TRANSFER'
        d=bpy.data.meshes.new_from_object(a.evaluated_get(bpy.context.evaluated_depsgraph_get())); a.modifiers.clear(); a.data=d
    return a
def cp(o): q=o.copy(); q.data=o.data.copy(); COL.objects.link(q); return q
def rm(*o):
    for x in o:
        for y in (x if isinstance(x,list) else [x]): bpy.data.objects.remove(y)
def box(x0,x1,y0,y1,z0,z1,c,r=0,seg=3):
    V=[(x,y,z) for x in(x0,x1) for y in(y0,y1) for z in(z0,z1)]; o=obj(V,[(0,1,3,2),(4,6,7,5),(0,4,5,1),(2,3,7,6),(0,2,6,4),(1,5,7,3)],c)
    if r: m=o.modifiers.new('v','BEVEL'); m.width=min(r,(x1-x0)*.49,(y1-y0)*.49,(z1-z0)*.49); m.segments=seg; m.limit_method='NONE'; o.data=bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get())); o.modifiers.clear()
    return o
def prism(P,ax,a,b,c):
    """polygon extruded along x (points z,y), or z (points x,y), or y (points x,z)"""
    n=len(P); f=(lambda p,t:(t,p[1],p[0])) if ax=='x' else (lambda p,t:(p[0],p[1],t)) if ax=='z' else (lambda p,t:(p[0],t,p[1])); V=[f(p,a) for p in P]+[f(p,b) for p in P]; return obj(V,[tuple(range(n)),tuple(range(2*n-1,n-1,-1))]+[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)],c)
def rnd(P,r,s=5):
    """round the corners of a polygon"""
    P=np.array(P,float); n=len(P); O=[]
    for i in range(n):
        p,a,b=P[i],P[i-1]-P[i],P[(i+1)%n]-P[i]; la,lb=np.linalg.norm(a),np.linalg.norm(b); d=min(r,la*.45,lb*.45); A=p+a/la*d; B=p+b/lb*d
        for k in range(s+1): t=k/s; O.append((1-t)**2*A+2*t*(1-t)*p+t*t*B)
    return O
def off(P,d):
    """offset a convex-ish polygon outwards by d"""
    P=np.array(P,float); n=len(P); ar=sum(P[i][0]*P[(i+1)%n][1]-P[(i+1)%n][0]*P[i][1] for i in range(n)); s=1 if ar>0 else -1; O=[]
    for i in range(n):
        a=P[i]-P[i-1]; b=P[(i+1)%n]-P[i]; a/=np.linalg.norm(a)+1e-12; b/=np.linalg.norm(b)+1e-12; na=np.array([a[1],-a[0]])*s; nb=np.array([b[1],-b[0]])*s; m=na+nb; m/=max(np.linalg.norm(m),1e-9); O.append(P[i]+m*d/max(.35,m@na))
    return O
def tube(P,r,c,n=8,cap=True):
    P=[np.array(p,float) for p in P]; V=[];F=[]; up=np.array([0,1,0.])
    for i,p in enumerate(P):
        d=P[min(i+1,len(P)-1)]-P[max(i-1,0)]; d/=np.linalg.norm(d)+1e-9; u=np.cross(d,up); u=np.cross(d,[1,0,0]) if np.linalg.norm(u)<.2 else u; u/=np.linalg.norm(u); w=np.cross(d,u); R=r[i] if isinstance(r,(list,tuple)) else r
        for k in range(n): a=k/n*2*math.pi; V.append(p+(u*math.cos(a)+w*math.sin(a))*R)
    for i in range(len(P)-1):
        for k in range(n): F.append((i*n+k,i*n+(k+1)%n,(i+1)*n+(k+1)%n,(i+1)*n+k))
    if cap: F+= [tuple(range(n)),tuple(range(len(V)-1,len(V)-n-1,-1))]
    return obj(V,F,c)
def rev(P,c,o=(0,0,0),ax='x',n=40,sc=(1,1)):
    """profile (radius, along) turned round an axis"""
    V=[];F=[]; m=len(P)
    for i in range(n):
        a=i/n*2*math.pi; ca,sa=math.cos(a)*sc[0],math.sin(a)*sc[1]
        for r,t in P: V.append((o[0]+t,o[1]+r*sa,o[2]+r*ca) if ax=='x' else (o[0]+r*ca,o[1]+r*sa,o[2]+t) if ax=='z' else (o[0]+r*ca,o[1]+t,o[2]+r*sa))
    for i in range(n):
        for k in range(m-1): F.append((i*m+k,((i+1)%n)*m+k,((i+1)%n)*m+k+1,i*m+k+1))
    return obj(V,F,c)
def smo(P,x):
    """monotone cubic through points"""
    P=np.array(P,float); X,Y=P[:,0],P[:,1]; h=np.diff(X); d=np.diff(Y)/h; m=np.zeros(len(X)); m[0],m[-1]=d[0],d[-1]
    for i in range(1,len(X)-1): m[i]=0 if d[i-1]*d[i]<=0 else (h[i-1]+h[i])*3/((2*h[i]+h[i-1])/d[i-1]+(h[i]+2*h[i-1])/d[i])
    x=np.clip(x,X[0],X[-1]); i=np.clip(np.searchsorted(X,x)-1,0,len(h)-1); t=(x-X[i])/h[i]; return (2*t**3-3*t*t+1)*Y[i]+(t**3-2*t*t+t)*h[i]*m[i]+(-2*t**3+3*t*t)*Y[i+1]+(t**3-t*t)*h[i]*m[i+1]
SEC=[(0,0),(.62,0),(.86,.005),(.93,.035),(.957,.12),(.972,.28),(.990,.46),(1,.60),(.998,.66),(.985,.70),(.982,.78),(.972,.88),(.95,.945),(.905,.985),(.83,1.0),(.62,1.012),(.32,1.02),(0,1.024)]
def body(k,c,shrink=0):
    """lower body: sections along z"""
    W,L=k['W']/2,k['L']/2; n=k.get('nz',72); V=[];F=[]; sec=k.get('sec',SEC); fr,re=k.get('nose',.16),k.get('tail',.12); Z=np.concatenate([[-L],-L+re*(1-np.cos(np.linspace(.18,1.571,9)))*1.,np.linspace(-L+re,L-fr,n)[1:-1],L-fr*(1-np.cos(np.linspace(1.571,.18,9)))*1.,[L]]); full=[(sx*x,y) for sx,r in((1,sec),(-1,sec[-2:0:-1])) for x,y in r]; m=len(full)
    for z in Z:
        yt,yb=smo(k['top'],z)-shrink,smo(k['bot'],z)+shrink; w=(smo(k['plan'],z) if 'plan' in k else W*(1-.10*abs(z/L)**5))-shrink; e=0
        if z>L-fr: e=1-math.sqrt(max(0,1-((z-(L-fr))/fr)**2))
        if z<-L+re: e=1-math.sqrt(max(0,1-((-L+re-z)/re)**2))
        w-=e*(fr if z>0 else re)*.55; dy=e*(fr if z>0 else re)*.42
        for x,y in full: yy=yb+dy+(yt-yb-2*dy)*min(y,1)+(y-1)*(1 if y>1 else 0)*1.2; V.append((x*w,yy,z))
    N=len(Z)
    for i in range(N-1):
        for j in range(m): F.append((i*m+j,i*m+(j+1)%m,(i+1)*m+(j+1)%m,(i+1)*m+j))
    F+=[tuple(range(m)),tuple(range(N*m-1,(N-1)*m-1,-1))]; return obj(V,F,c)
def tower(L,c,inset=0,nc=9,crown=.03,cap=5,bulge=(0.03,.02,.02),low=None):
    """stack of rounded footprints. L: (y, rear z, front z, half width, corner radius); bulge: front, rear, side"""
    V=[];F=[]; R=[]
    def ring(y,z0,z1,w,r):
        z0+=inset; z1-=inset; w-=inset; r=max(r-inset*.5,.01); P=[]
        for sx,cz,a0 in((1,z1,0),(-1,z1,1),(-1,z0,2),(1,z0,3)):
            for i in range(nc): a=(a0+i/(nc-1))*math.pi/2; P.append((sx*(w-r)+math.cos(a)*r,(cz-r if cz==z1 else cz+r)+math.sin(a)*r))
            nx=(0,w-r) ; 
            for i in range(1,10):
                t=i/10; q=1-(2*t-1)**2
                if a0==0: P.append(((w-r)*(1-2*t),z1+bulge[0]*q))
                elif a0==1: P.append((-w-bulge[2]*q,(z1-r)*(1-t)+(z0+r)*t))
                elif a0==2: P.append((-(w-r)*(1-2*t),z0-bulge[1]*q))
                else: P.append((w+bulge[2]*q,(z0+r)*(1-t)+(z1-r)*t))
        return [(x,y,z) for x,z in P]
    for l in L: R.append(ring(*l))
    y,z0,z1,w,r=L[-1]; er=k_.get('edge',.09)
    for i in range(1,cap+1): a=i/cap*math.pi/2; s=er*(1-math.cos(a)); R.append(ring(y+crown*math.sin(a),z0+s*1.6,z1-s*1.6,w-s,max(r-s*.4,.03)))
    for t in(.25,.5,.75): R.append([(x*(1-t),y+crown+.018*(1-(1-t)**2),(z-(z0+z1)/2)*(1-t)+(z0+z1)/2) for x,_,z in R[-1-int(t*4-1)]])
    m=len(R[0]); V=[p for r_ in R for p in r_]
    for i in range(len(R)-1):
        for j in range(m): F.append((i*m+j,i*m+(j+1)%m,(i+1)*m+(j+1)%m,(i+1)*m+j))
    n=len(V); V.append(tuple(np.mean(V[-m:],0)+[0,.001,0])); F+=[tuple(range(m))]+[(n-m+j,n-m+(j+1)%m,n) for j in range(m)]; return obj(V,F,c)
PIT={}; PARTS=[]; GL=[]
def add(o,limb=0,sharp=34):
    for x in (o if isinstance(o,list) else [o]): PARTS.append((x,limb,sharp))
    return o
def wheel(x,z,r,w,limb,k):
    """tyre with shoulder and tread grooves, pressed steel rim or hub cap, nuts"""
    s=1 if x>0 else -1; o=(x,r,z); f=lambda P:[(a,b*s) for a,b in P]; ri=r*k.get('rim',.62); h=w/2; T=[(ri*.98,h*.62),(ri*1.04,h*.92),(ri+(r-ri)*.35,h*1.06),(ri+(r-ri)*.72,h*1.02),(r*.955,h*.93),(r*.985,h*.80)]
    for g in(.55,.18,-.18,-.55): T+=[(r,h*(g+.11)),(r-.007,h*(g+.045)),(r-.007,h*(g-.045)),(r,h*(g-.11))]
    T+=[(r*.985,-h*.80),(r*.955,-h*.93),(ri+(r-ri)*.5,-h*1.04),(ri,-h*.8)]; add(rev(f(T),RUB,o),limb,26); sty=k.get('wheel','steel'); c=k.get('rimc',STEEL)
    add(rev(f([(ri*1.03,h*.70),(ri*1.05,h*.90),(ri*.985,h*.93),(ri*.94,h*.84),(ri*.90,h*.45),(ri*.88,h*.30)]),c if sty!='steel' else c,o),limb)
    if sty=='cap': add(rev(f([(ri*.92,h*.62),(ri*.86,h*.86),(ri*.60,h*.98),(ri*.34,h*.90),(ri*.28,h*1.08),(ri*.12,h*1.16),(0.001,h*1.18)]),CHR if k.get('chrome') else c,o),limb)
    else:
        d=k.get('dish',.30); add(rev(f([(ri*.90,h*.42),(ri*.80,h*.52),(ri*.66,h*(d+.42)),(ri*.46,h*(d+.10)),(ri*.36,h*(d+.18)),(ri*.30,h*(d+.55)),(ri*.24,h*(d+.62)),(0.001,h*(d+.64))]),c,o),limb)
        for i in range(k.get('nuts',5)): a=i/k.get('nuts',5)*6.283+.3; q=(o[0]+s*h*(d+.13),o[1]+math.sin(a)*ri*.42,o[2]+math.cos(a)*ri*.42); add(rev(f([(.012*r/.3,0),(.012*r/.3,.016),(0.001,.018)]),CHR,q,n=6),limb,20)
        for i in range(k.get('holes',8)): a=i/k.get('holes',8)*6.283; q=(o[0]+s*h*(d+.36),o[1]+math.sin(a)*ri*.735,o[2]+math.cos(a)*ri*.735); add(rev(f([(.026*r/.3,0),(.022*r/.3,.006),(0.001,.007)]),BLK,q,n=10),limb)
    add(rev(f([(ri*.9,-h*.7),(ri*.9,h*.2),(0.001,h*.22)]),(.05,.045,.04,0),o,n=20),limb)
def seat(x,y,z,w,c,h=.58,back=.28,d=.50,head=True,face=1):
    """cushion and back with side bolsters and piping"""
    o=[box(x-w/2,x+w/2,y,y+.15,z-d*.5,z+d*.5,c,.05,4)]; 
    for s in(-1,1): o.append(box(x+s*w*.41-w*.09,x+s*w*.41+w*.09,y+.03,y+.185,z-d*.46,z+d*.46,c,.045,3))
    b=box(x-w/2,x+w/2,y+.10,y+.10+h,z-d*.5-.06,z-d*.5+.07,c,.05,4); B=[b]
    for s in(-1,1): B.append(box(x+s*w*.41-w*.08,x+s*w*.41+w*.08,y+.12,y+.06+h,z-d*.5-.04,z-d*.5+.105,c,.045,3))
    if head: B.append(box(x-.13,x+.13,y+.15+h,y+.33+h,z-d*.5-.04,z-d*.5+.06,c,.04,4)); B+= [tube([(x+s*.05,y+.08+h,z-d*.5),(x+s*.05,y+.18+h,z-d*.5)],.006,CHR,6) for s in(-1,1)]
    M=Matrix.Translation((x,y+.12,z-d*.5))@Matrix.Rotation(-back,4,'X')@Matrix.Translation((-x,-y-.12,-z+d*.5))
    for q in B: q.data.transform(M)
    if face<0:
        R=Matrix.Translation((x,0,z))@Matrix.Rotation(math.pi,4,'Y')@Matrix.Translation((-x,0,-z)); [q.data.transform(R) for q in o+B]
    return o+B
def steer(x,y,z,r,tilt,c=BLK,retro=False):
    o=[]; P=[(math.cos(a)*r,math.sin(a)*r,0) for a in np.linspace(0,2*math.pi,37)]; o.append(tube(P,.0115,c,8,False)); o.append(rev([(.001,-.030),(.03,-.027),(.052,-.016),(.056,.0),(.04,.02),(.001,.024)],c,(0,0,0),'z',20)); 
    for a in((.1,math.pi-.1,-1.571) if not retro else (-.12,math.pi+.12)): o.append(tube([(math.cos(a)*.04,math.sin(a)*.04,0),(math.cos(a)*r,math.sin(a)*r,0)],.008,STEEL,6))
    o.append(tube([(0,0,.0),(0,0,.45)],.018,BLK,8)); M=Matrix.Translation((x,y,z))@Matrix.Rotation(tilt,4,'X')
    for q in o: q.data.transform(M)
    return o
def plate(z,y,s):
    o=box(-.26,.26,y-.055,y+.055,z-.006,z+.006,(.0,.0,1,.125),.0); o['pl']=(y,s); return [box(-.27,.27,y-.065,y+.065,z-s*.012,z-s*.002,BLK,.008,2),o]
def lampround(x,y,z,r,s,hood=False):
    """chrome bezel, reflector bowl, domed lens"""
    o=[rev([(r*1.16,-.05),(r*1.18,.0),(r*1.10,.016),(r*1.0,.010),(r*.97,-.01)],CHR,(x,y,z),'z',28),rev([(r*.98,-.012),(r*.7,-.045),(r*.2,-.06),(.001,-.06)],CHR,(x,y,z),'z',28)]; o.append(rev([(r,-.004),(r*.8,.014),(r*.45,.026),(.001,.030)],LAMP,(x,y,z),'z',28)); return o
def lamprect(x0,x1,y0,y1,z,s,amb=0):
    a,b=min(x0,x1),max(x0,x1); return [box(a-.012,b+.012,y0-.012,y1+.012,z-.07,z-.006,BLK,.012,2),box(a,b,y0,y1,z-.05,z+.004,LAMP,.014,3)]+[tube([(a+(b-a)*t,y0+.008,z+.006),(a+(b-a)*t,y1-.008,z+.006)],.0018,(.8,.8,.78,0),5) for t in(.2,.35,.5,.65,.8)]
CAR=dict(
 sedan=dict(L=4.36,W=1.67,r=.305,wh=(-1.26,1.30),bot=[(-2.18,.34),(-1.9,.24),(1.9,.22),(2.18,.32)],top=[(-2.18,.90),(-2.0,.955),(-1.2,.985),(.72,.965),(1.5,.90),(2.0,.80),(2.18,.72)],cab=[(.90,-1.52,.98,.76,.14),(.99,-1.40,.86,.755,.14),(1.16,-1.16,.56,.70,.13),(1.32,-.98,.28,.645,.12),(1.375,-.92,.18,.625,.12)],crown=.05,pil=[-.36],vent=.62,lamp='rect',doors=[-.36],nose=.13,tail=.10),
 taxi=dict(L=4.12,W=1.68,r=.30,wh=(-1.18,1.26),bot=[(-2.06,.36),(-1.8,.24),(1.8,.21),(2.06,.30)],top=[(-2.06,.94),(-1.9,1.0),(-1.1,1.01),(.86,.96),(1.45,.88),(1.86,.74),(2.06,.62)],cab=[(.92,-1.60,1.12,.77,.16),(1.01,-1.48,1.02,.765,.16),(1.18,-1.22,.66,.71,.15),(1.36,-1.0,.30,.645,.14),(1.42,-.92,.18,.62,.13)],crown=.055,pil=[-.36],vent=.72,lamp='oval',doors=[-.36],nose=.24,tail=.16,rack=1,sign=1,wheel='cap',edge=.11),
 seicento=dict(L=3.24,W=1.38,r=.265,wh=(-1.0,1.0),bot=[(-1.62,.40),(-1.4,.26),(1.4,.25),(1.62,.36)],top=[(-1.62,.62),(-1.45,.84),(-1.1,.93),(.70,.90),(1.1,.84),(1.42,.74),(1.62,.56)],cab=[(.84,-1.16,.86,.63,.15),(.93,-1.06,.76,.625,.15),(1.12,-.86,.50,.585,.15),(1.27,-.66,.26,.53,.14),(1.33,-.56,.14,.50,.13)],crown=.055,pil=[-.34],vent=None,lamp='round',doors=[-.34],nose=.26,tail=.24,wheel='cap',chrome=1,small=1),
 beetle=dict(L=4.05,W=1.36,r=.315,wh=(-1.2,1.2),bot=[(-2.02,.44),(-1.6,.27),(1.5,.27),(2.02,.42)],top=[(-2.02,.56),(-1.8,.82),(-1.35,1.02),(-.9,1.02),(.62,.97),(1.1,.95),(1.55,.82),(1.9,.60),(2.02,.50)],plan=[(-2.02,.34),(-1.6,.52),(-1.0,.655),(.4,.665),(1.0,.60),(1.6,.46),(2.02,.30)],cab=[(.90,-1.42,.66,.62,.17),(.99,-1.32,.60,.615,.17),(1.18,-1.08,.44,.575,.17),(1.36,-.76,.24,.52,.16),(1.43,-.58,.12,.48,.15)],crown=.065,pil=[-.42],vent=None,lamp='wing',doors=[-.42],nose=.3,tail=.3,wheel='cap',chrome=1,wings=1,small=1),
 pickup=dict(L=4.95,W=1.72,r=.365,wh=(-1.52,1.46),bot=[(-2.47,.52),(-2.2,.44),(2.2,.42),(2.47,.52)],top=[(-2.47,1.07),(-2.3,1.10),(-1.06,1.10),(-1.0,1.11),(.98,1.10),(1.9,1.04),(2.3,.96),(2.47,.88)],cab=[(1.03,-.98,1.12,.78,.12),(1.12,-.96,1.04,.775,.12),(1.34,-.92,.76,.735,.12),(1.58,-.88,.46,.69,.11),(1.65,-.86,.38,.67,.11)],crown=.05,pil=[-.22],vent=None,lamp='rect',doors=[-.22],nose=.10,tail=.05,bed=1,holes=10,nuts=6))
def tub(x,z,y,R,s,d,c=BLK):
    q=rev([(.001,-.012*s),(R+.014,-.012*s),(R+.014,d*s),(R,d*s),(R,0),(.001,0)],c,(x,y,z),'x',36); b=box(-3,3,-2,max(.12,y*.62),z-2,z+2,BLK); boo(q,b); rm(b); add(q,0,30)
def finish(o): return o
def car(k):
    global k_; k_=k; W,L=k['W']/2,k['L']/2; r=k['r']; cab=k['cab']; belt=cab[1][0]; roof=cab[-1][0]; B=body(k,PAINT); wh=k['wh']; hw=lambda z:float(np.interp(z,[p[0] for p in sorted(k['plan'])],[p[1] for p in sorted(k['plan'])])) if 'plan' in k else W
    # cabin space, wheel arches, shut lines
    cav=[(.36 if not k.get('bed') else .56,cab[0][1]+.16,cab[0][2]-.04,min(W,hw(0))-.10,.10),(belt-.10,cab[0][1]+.14,cab[0][2]-.05,min(W,hw(0))-.095,.10),(belt+.25,cab[0][1]+.12,cab[0][2]-.10,min(W,hw(0))-.09,.10)]; k_=dict(edge=.02); cavo=tower(cav,LINE,0,5,.02,2,(0,0,0)); k_=k; boo(B,cavo)
    arch=[]
    for z in wh:
        for s in(-1,1): w=W if not k.get('wings') else hw(z); arch.append(rev([(.001,0),(r+.055,0),(r+.055,.5),(.001,.5)],BLK,(s*(w-.24) if s>0 else -(w-.24)-.5,r+.01,z),'x',40))
    boo(B,arch); sl=[]
    def slit(P,w=.0045,d=.022,both=True):
        P=[np.array(p,float) for p in P]; A=[];C=[]
        for i,p in enumerate(P):
            u=(p-P[i-1])/np.linalg.norm(p-P[i-1]) if i else None; v=(P[i+1]-p)/np.linalg.norm(P[i+1]-p) if i<len(P)-1 else None; t0=u if u is not None else v; t1=v if v is not None else u; n0=np.array([-t0[1],t0[0]]); n1=np.array([-t1[1],t1[0]]); m=n0+n1; m/=np.linalg.norm(m); m=m*w/max(.4,m@n0); A.append(p+m); C.append(p-m)
        q=A+C[::-1]; e=max(min(W,hw(p[0])) for p in P); lo=min(min(W,hw(p[0])) for p in P)
        for s in(-1,1): sl.append(prism(q,'x',s*(lo-d-.012) if s>0 else -e-.2,e+.2 if s>0 else -(lo-d-.012),BLK))
    zf=k.get('door',(cab[0][2]-.24,))[0]; sill=.33 if not k.get('bed') else .56; top=belt+.06; rz=wh[0]+r+.085; dl=[(zf,top),(zf+.02,sill+.16),(zf-.03,sill)]
    if len(k['doors']) and k['L']>4.1 and not k.get('wings'): slit(dl+[(k['pil'][0]+.0,sill),(k['pil'][0],top)]); slit([(k['pil'][0]-.02,sill),(max(rz-.12,-1.0),sill),(rz+.02,sill+.24),(rz-.14,.72),(max(cab[1][1]+.42,rz-.2),top)])
    else: slit(dl+[(k['pil'][0],sill),(k['pil'][0],top)])
    hoodz=cab[0][2]+.03; hx=min(W,hw(1.2))*.80
    if not k.get('wings'):
        for s in(-1,1): sl.append(box(s*hx-.004,s*hx+.004,.60,1.3,hoodz,L-.17 if not k.get('small') else L-.35,BLK))
        sl.append(box(-hx,hx,.60,1.3,hoodz-.004,hoodz+.004,BLK))
        if not k.get('bed'):
            tz=cab[0][1]-.04
            for s in(-1,1): sl.append(box(s*hx-.004,s*hx+.004,.55,1.3,-L+.08,tz,BLK))
            sl.append(box(-hx,hx,.6,1.3,tz-.004,tz+.004,BLK)); sl.append(box(-hx,hx,.60,.608,-L-.1,-L+.04,BLK)); [sl.append(box(s*hx-.004,s*hx+.004,.60,1.1,-L-.1,-L+.10,BLK)) for s in(-1,1)]
    if k.get('bed'): bd=box(-W+.075,W-.075,.663,1.5,-L+.062,cab[0][1]-.063,(.50,.50,.50,.25),0); boo(B,bd); rm(bd); [sl.append(box(-W-.1,W+.1,.42,1.3,cab[0][1]-.018-.006,cab[0][1]-.018+.006,BLK))]; [sl.append(box(s*(W-.115)-.004,s*(W-.115)+.004,.60,1.3,-L-.1,-L+.05,BLK)) for s in(-1,1)]
    boo(B,sl); rm(sl,arch,cavo); add(B,0,30)
    for z in wh:   # inner wheel housings
        for s in(-1,1): w=W if not k.get('wings') else hw(z); tub(s*(w-.24),z,r+.01,r+.052,s,.17 if not k.get('wings') else .12)
    if k.get('bed'):
        for s in(-1,1): add(box(min(s*(W-.30),s*(W-.076)),max(s*(W-.30),s*(W-.076)),.655,2*r+.10,wh[0]-r-.10,wh[0]+r+.10,(.5,.5,.5,.25),.05,4))
    # greenhouse
    cr=k['crown']; G=tower(cab,PAINT,0,9,cr,5); I=tower([(cab[0][0]-.1,*cab[0][1:])]+cab,LINE,.045,9,cr,5); glo=lambda a:tower(cab,GLASS,a,9,cr,5); tw=lambda y,i:float(np.interp(y,[c[0] for c in cab],[c[i] for c in cab])); y0,y1=belt+.035,roof-.045; pr=[]; se=[]; gp=[]
    def pane(P,ax,a,b,r_=.045):
        p=rnd(P,r_); pr.append(prism(p,ax,a,b,BLK)); se.append((off(p,.011),off(p,-.009),ax,a,b)); gp.append((off(p,.004),ax,a,b))
    zr=lambda y:tw(y,1); zz=lambda y:tw(y,2); ps=k['pil']; ends=[]; m0,m1=.10,.085
    segs=[(None,ps[0]-.035)]+[(ps[i]+.035,ps[i+1]-.035) for i in range(len(ps)-1)]+[(ps[-1]+.035,None)]
    if k.get('bed'): segs=[(ps[-1]+.035,None)] if False else segs
    for a,b in segs:
        P=[(a if a is not None else zr(y0)+m0+.05,y0),(b if b is not None else zz(y0)-m1-.10,y0)]; P+=[(b if b is not None else zz(y1)-m1+.0,y1),(a if a is not None else zr(y1)+m0,y1)]
        for s in(-1,1): pane(P,'x',.12*s if s>0 else -W-.2,W+.2 if s>0 else -.12)
    wf=lambda y:tw(y,3)
    for z0,z1 in((.05,L),(-L,-.05)):
        if k.get('bed') and z0<0: q0,q1=y0+.04,y1-.02
        else: q0,q1=y0-.01,y1+.012
        e=.075; pane([(-wf(q0)+e,q0),(wf(q0)-e,q0),(wf(q1)-e*.95,q1),(-wf(q1)+e*.95,q1)],'z',(z0 if z0>0 else z0),(z1 if z0>0 else z1),.06)
    # keep the windscreen prism off the side pillars: only cut where the surface faces forward/back
    fr=[(p,s) for p,s in zip(pr,se)]; boo(G,I); boo(G,[p for p in pr]); add(G,0,30); g=glo(.012); gi=glo(.0165); boo(g,gi); 
    for (P,ax,a,b) in gp: q=prism(P,ax,a,b,GLASS); h=cp(g); boo(h,q,'INTERSECT'); GL.append(h); rm(q)
    so=tower(cab,RUB,-.0035,9,cr,5); si=tower(cab,RUB,.022,9,cr,5); boo(so,si)
    for P,Q,ax,a,b in se: q=prism(P,ax,a,b,RUB); q2=prism(Q,ax,a-.1,b+.1,RUB); boo(q,q2); h=cp(so); boo(h,q,'INTERSECT'); add(h,0,40); rm(q,q2)
    rm(so,si,g,gi,I,pr)
    # wings, bumpers, grille, lamps
    if k.get('wings'):
        for z in wh:
            for s in(-1,1):
                q=rev([(r+.045,0),(r+.075,.02),(r+.10,-.05),(r+.09,-.16),(r+.02,-.26),(r-.05,-.30)],PAINT,(s*(W+.075),r+.02,z),'x',48) if s>0 else rev([(r+.045,0),(r+.075,-.02),(r+.10,.05),(r+.09,.16),(r+.02,.26),(r-.05,.30)],PAINT,(s*(W+.075),r+.02,z),'x',48); c=box(-2,2,-.5,.27,z-1,z+1,BLK); so_=q.modifiers.new('s','SOLIDIFY'); so_.thickness=.006; q.data=bpy.data.meshes.new_from_object(q.evaluated_get(bpy.context.evaluated_depsgraph_get())); q.modifiers.clear(); boo(q,c); rm(c); add(q)
        for s in(-1,1): add(box(s*(W-.02)-.09,s*(W-.02)+.09,.255,.285,-.78,.80,BLK,.012,2))
    else:
        for z in wh:
            for s in(-1,1): P=[(s*(W-.004-.04*0),r+.01+math.sin(a)*(r+.058),z+math.cos(a)*(r+.058)) for a in np.linspace(-.05,math.pi+.05,28)]; add(tube(P,.0085,PAINT,6))
    by=.44 if not k.get('bed') else .60; bc=CHR if k.get('chrome') or k.get('bed') else PLA
    for s in(-1,1):
        P=[]; w=min(W,.62 if k.get('wings') else W)-.02
        for t in np.linspace(-1,1,25): e=abs(t); P.append((t*w,by,s*(L+.045-(.02*e*e)-.20*max(0,e-.86)/.14*(.8 if not k.get('small') else .4))))
        V=[];F=[]; pf=[(-.065,.0),(-.055,.035),(-.02,.05),(.02,.05),(.055,.035),(.065,0),(.05,-.05),(-.05,-.05)] if not k.get('small') else [(-.04,0),(-.03,.02),(0,.028),(.03,.02),(.04,0),(.03,-.012),(-.03,-.012)]
        m=len(pf)
        for x,y,z in P: V+=[(x,y+a,z+s*b) for a,b in pf]
        for i in range(24):
            for j in range(m): F.append((i*m+j,i*m+(j+1)%m,(i+1)*m+(j+1)%m,(i+1)*m+j))
        F+=[tuple(range(m)),tuple(range(25*m-1,24*m-1,-1))]; add(obj(V,F,bc))
        if not k.get('chrome'): add([box(-w*.92,w*.92,by-.008,by+.008,s*(L+.09)-.006,s*(L+.09)+.006,BLK,.004,2)]) if k['lamp']=='rect' and not k.get('bed') else None
        if k.get('small'): [add(box(x-.02,x+.02,by-.07,by+.07,s*(L+.05)-.02,s*(L+.05)+.025,CHR,.015,3)) for x in(-.34,.34)]
        add(plate(s*(L+(.105 if not k.get('small') else .075)),by+(.0 if s>0 else .0),s) if not k.get('small') else plate(s*(L+.085),by-.02,s))
    ly=k.get('ly',.66 if k['lamp']=='rect' else .62); 
    if k.get('bed'): ly=.80
    if k['lamp']=='rect':
        add(box(-W*.86,W*.86,ly-.085,ly+.085,L-.06,L+.004,BLK,.01,2)); 
        for i in range(6): y=ly-.065+i*.026; add(box(-W*.44,W*.44,y-.0045,y+.0045,L-.01,L+.014,PLA if not k.get('bed') else CHR,.003,1))
        for i in range(-3,4): add(box(i*W*.125-.003,i*W*.125+.003,ly-.07,ly+.07,L-.012,L+.010,PLA,0))
        add(tube([(-W*.46,ly-.078,L+.01),(W*.46,ly-.078,L+.01),(W*.46,ly+.078,L+.01),(-W*.46,ly+.078,L+.01),(-W*.46,ly-.078,L+.01)],.006,CHR,6))
        for s in(-1,1): add(lamprect(s*W*.50,s*W*.76,ly-.062,ly+.062,L+.012,1)); add(box(min(s*W*.78,s*W*.90),max(s*W*.78,s*W*.90),ly-.062,ly+.062,L-.09,L-.004,AMB,.014,3))
    elif k['lamp']=='oval':
        add(box(-W*.34,W*.34,ly-.10,ly-.035,L-.10,L-.012,BLK,.03,4)); add(box(-W*.62,W*.62,.30,.385,L-.10,L+.052,BLK,.03,4)); [add(box(-W*.33,W*.33,ly-.092+i*.017,ly-.087+i*.017,L-.03,L-.004,CHR,.002,1)) for i in range(4)]
        for s in(-1,1):
            q=rev([(1,-.12),(1,.0),(.93,.026),(.7,.046),(.35,.056),(.001,.058)],LAMP,(0,0,0),'z',36); q.data.transform(Matrix.Translation((s*W*.66,ly+.045,L-.155))@Matrix.Rotation(s*.42,4,'Y')@Matrix.Rotation(-.34,4,'X')@Matrix.Diagonal((.185,.082,1,1))); add(q); q=rev([(1.05,-.10),(1.07,.004),(1.0,.012)],BLK,(0,0,0),'z',36); q.data.transform(Matrix.Translation((s*W*.66,ly+.045,L-.155))@Matrix.Rotation(s*.42,4,'Y')@Matrix.Rotation(-.34,4,'X')@Matrix.Diagonal((.185,.082,1,1))); add(q); add(rev([(.03,-.02),(.03,.0),(.001,.008)],AMB,(s*W*.93,.62,L-.42),'z',14)) if False else None
    elif k['lamp']=='round':
        for s in(-1,1): add(lampround(s*W*.72,.66,L-.115,.082,1)); add(rev([(.028,-.03),(.028,0),(.015,.012),(.001,.016)],AMB,(s*W*.72,.51,L-.045),'z',16))
        for s in(-1,1): add([tube([(s*.03,.60,L-.02),(s*.26,.62,L-.05)],.007,CHR,6)])
        add(rev([(.045,-.03),(.045,0),(.03,.010),(.001,.012)],CHR,(0,.61,L-.012),'z',20))
    elif k['lamp']=='wing':
        for s in(-1,1): add(lampround(s*(W-.03),.66,wh[1]+r+.115,.085,1)); add(box(s*(W-.03)-.025,s*(W-.03)+.025,.80,.83,wh[1]+.18,wh[1]+.27,AMB,.012,3))
        add(tube([(0,.97,.98),(0,.90,1.38),(0,.76,1.72),(0,.60,1.94)],.007,CHR,6))
    ty=.78 if k['lamp']!='round' else .60
    if k.get('bed'): ty=.86
    for s in(-1,1):
        if k.get('wings'): add(rev([(.055,0),(.055,-.03),(.03,-.045),(.001,-.05)],TAIL,(s*(W-.03),.62,wh[0]-r-.085),'z',20,(.8,1.35)))
        elif k.get('small'): add(box(s*W*.76-.035,s*W*.76+.035,.55,.70,-L+.03,-L+.10,TAIL,.02,3)); add(box(s*W*.76-.035,s*W*.76+.035,.70,.745,-L+.05,-L+.12,AMB,.015,3))
        elif k.get('bed'): add(box(s*(W-.055)-.05,s*(W-.055)+.05,.74,.92,-L-.012,-L+.06,TAIL,.012,2)); add(box(s*(W-.055)-.05,s*(W-.055)+.05,.92,.98,-L-.012,-L+.06,AMB,.012,2)); add(box(s*(W-.055)-.05,s*(W-.055)+.05,.68,.74,-L-.012,-L+.06,WHT,.012,2))
        else:
            q=[box(min(s*W*.52,s*W*.93),max(s*W*.52,s*W*.93),ty-.075,ty+.02,-L-.008,-L+.08,TAIL,.016,3),box(min(s*W*.52,s*W*.93),max(s*W*.52,s*W*.93),ty+.022,ty+.075,-L-.006,-L+.08,AMB,.012,3),box(min(s*W*.40,s*W*.515),max(s*W*.40,s*W*.515),ty-.075,ty+.075,-L-.006,-L+.08,WHT,.012,3)]; add(q); [add(box(min(s*W*.525,s*W*.925),max(s*W*.525,s*W*.925),ty-.06+i*.022,ty-.057+i*.022,-L-.0105,-L,(.25,.01,.01,0))) for i in range(6)]
    # trim: handles, side strip, mirrors, wipers, sill, exhaust, antenna
    for s in(-1,1):
        w=min(W,hw(0)); hs=[k['pil'][0]+.13]+([k['pil'][0]-.62] if k['L']>4.1 and not k.get('wings') and not k.get('bed') else []); hy=belt-.115
        for z in hs: add(box(s*(w-.008)-.010,s*(w-.008)+.010,hy-.026,hy+.026,z-.012,z+.115,BLK,.008,2)); add(box(s*(w+.012)-.006,s*(w+.012)+.006,hy-.010,hy+.012,z-.005,z+.105,CHR if k.get('chrome') or k.get('bed') else BLK,.006,3))
        if k['lamp'] in('rect','oval') and not k.get('bed'): add(box(s*(W-.002)-.008,s*(W-.002)+.008,.575,.615,wh[0]+r+.10,wh[1]-r-.10,BLK,.007,3))
        mz=tw(belt+.05,2)-.30; mx=s*(tw(belt+.08,3)); my=belt+.085; add(tube([(mx-s*.02,my-.02,mz),(mx+s*.09,my+.0,mz+.01)],.012,BLK,8)); mc=BLK if not k.get('chrome') else CHR
        if k.get('chrome'): add(rev([(.055,0),(.058,.012),(.045,.028),(.001,.034)],CHR,(mx+s*.12,my+.03,mz),'z',20)); add(rev([(.001,-.004),(.052,-.004),(.053,.002),(.001,.002)],(.30,.34,.38,.0625),(mx+s*.12,my+.03,mz-.001),'z',24))
        else: add(box(mx+s*.15-.085,mx+s*.15+.085,my-.045,my+.068,mz-.03,mz+.055,mc,.026,4)); add(box(mx+s*.15-.074,mx+s*.15+.074,my-.035,my+.057,mz-.034,mz-.029,(.30,.34,.38,.0625),.0))
        wz=zz(belt+.02); add(tube([(s*.30-.22,belt+.02,wz+.05),(s*.30-.10,belt+.045,wz+.028),(s*.30+.16,belt+.10,zz(belt+.10)+.030)],.0055,BLK,6)); add(tube([(s*.30-.12,belt+.055,zz(belt+.055)+.034),(s*.30+.24,belt+.13,zz(belt+.13)+.026)],.0045,BLK,5))
    add(tube([(-W*.55,.24,-L+.35),(-W*.55,.23,-L-.03)],.022,STEEL,12,False)); add(box(-W+.12,W-.12,.20,.26,-L+.4,L-.45,BLK)); 
    if not k.get('small'): add(tube([(W*.80,1.0,cab[0][2]+.10),(W*.80,1.62,cab[0][2]-.12)],.0025,BLK,5))
    if k.get('rack'): # roof rack: two rails, bars, feet and a low basket edge, as on most of the yellow taxis
        y=roof+cr+.075; zs=np.linspace(-.80,.10,5)
        for s in(-1,1): add(tube([(s*.50,y,-.88),(s*.50,y,.18)],.012,BLK,8)); add(tube([(s*.50,y+.075,-.88),(s*.50,y+.075,.18)],.010,BLK,8)); [add(tube([(s*.50,y,z),(s*.50,y+.075,z)],.007,BLK,6)) for z in(-.88,-.35,.18)]; [add(tube([(s*.55,roof+.012,z),(s*.52,y-.01,z)],.012,BLK,6)) for z in(-.72,.02)]
        for z in zs: add(tube([(-.50,y,z),(.50,y,z)],.009,BLK,8))
        for z in(-.88,.18): add(tube([(-.50,y+.075,z),(.50,y+.075,z)],.010,BLK,8))
    if k.get('sign'): y=roof+cr+.0; add(box(-.19,.19,y+.0,y+.15,.23,.36,(.82,.80,.70,.75),.03,4)); add(box(-.20,.20,y-.02,y+.012,.22,.37,BLK,.008,2)); add(letters('TAXI',(0,y+.045,.362),.085,1)); add(letters('TAXI',(0,y+.045,.228),.085,-1))
    # inside: floor tunnel, dashboard with cowl and dials, wheel, seats, door cards, parcel shelf, headliner comes from the cabin cut
    f0=.36 if not k.get('bed') else .56; w=min(W,hw(0))-.11; sc=SEAT if not k.get('bed') else SEAT2; fz=k.get('fs',.02 if not k.get('small') else -.02); add(box(-w,w,f0-.02,f0+.012,cab[0][1]+.17,cab[0][2]-.05,FLOOR)); add(box(-.10,.10,f0,f0+.16,cab[0][1]+.3,cab[0][2]-.1,FLOOR,.05,4)); dz=cab[0][2]-.24
    RT=bool(k.get('chrome')); DC=PAINT if RT else DASH
    D=[(dz+.24,belt-.02),(dz+.02,belt+.005),(dz-.05,belt-.02),(dz-.075,belt-.075),(dz-.03,belt-.17),(dz+.02,belt-.27),(dz+.24,belt-.29)]; add(prism(rnd(D,.03,4),'x',-w,w,DC)); dx=w*.50; add(prism(rnd([(dz-.10,belt-.01),(dz+.02,belt+.05),(dz+.12,belt+.045),(dz+.12,belt-.06)],.02,4),'x',dx-.19,dx+.19,DC))
    for x,q in((dx-.10,.055),(dx+.02,.055),(dx+.125,.038)): add(rev([(q,-.004),(q,-.012),(q*.9,-.012)],CHR,(x,belt-.035,dz-.076),'z',24)); add(rev([(q*.9,-.008),(.001,-.008)],(.02,.02,.02,0),(x,belt-.035,dz-.076),'z',24)); add(tube([(x,belt-.035,dz-.086),(x-q*.5,belt-.035+q*.5,dz-.086)],.0018,(.7,.15,.05,0),4)); [add(tube([(x+math.cos(a)*q*.72,belt-.035+math.sin(a)*q*.72,dz-.0855),(x+math.cos(a)*q*.86,belt-.035+math.sin(a)*q*.86,dz-.0855)],.0014,WHT,4)) for a in np.linspace(-.7,3.84,9)]
    if RT:   # painted steel dash of the 1950s and 60s: chrome strip, cream knobs, open shelf, grab handle
        add(tube([(-w+.02,belt-.075,dz-.078),(dx-.2,belt-.075,dz-.078)],.004,CHR,6)); [add(rev([(.004,.03),(.012,.0),(.013,-.012),(.001,-.018)],(.62,.57,.44,0),(x,belt-.115,dz-.085),'z',14)) for x in(-.06,-.01,.04)]; add(box(-w+.04,-.10,belt-.30,belt-.285,dz-.12,dz+.1,(.12,.08,.05,0),.004,2)); add(tube([(-w+.10,belt-.13,dz-.06),(-w+.11,belt-.13,dz-.10),(-w+.27,belt-.13,dz-.10),(-w+.28,belt-.13,dz-.06)],.008,CHR,8))
    add(box(-w,w,f0,belt-.22,cab[0][2]-.075,cab[0][2]-.055,(.045,.042,.04,0))); [add(box(dx+q-.028,dx+q+.028,f0+.10,f0+.17,dz-.02,dz-.005,BLK,.005,2)) or add(tube([(dx+q,f0+.15,dz-.0),(dx+q,f0+.30,dz+.12)],.007,STEEL,6)) for q in(.12,.02,-.09)]
    for x in(-.10,.02,-w+.09,w-.06) if not RT else (): add(box(x-.045,x+.045,belt-.095,belt-.045,dz-.078,dz-.06,BLK,.006,2)); [add(box(x-.04,x+.04,belt-.088+i*.012,belt-.084+i*.012,dz-.082,dz-.07,PLA)) for i in range(4)]
    if not RT: add(box(-.11,.09,belt-.17,belt-.11,dz-.068,dz-.03,BLK,.006,2)); add(box(-.10,.05,belt-.158,belt-.122,dz-.072,dz-.06,(.02,.05,.035,0),.003,1)); add(box(-w+.05,-.18,belt-.20,belt-.11,dz-.060,dz-.02,DASH,.012,2))
    add(steer(dx,belt-.03,dz-.22,.19 if not k.get('small') else .18,.42 if k['L']>3.5 else .55,BLK if not k.get('chrome') else (.52,.47,.36,0),bool(k.get('chrome'))),9); PIT.update(wheel=[dx,belt-.03,dz-.22,.42 if k['L']>3.5 else .55],dials=[[dx-.10,belt-.035,dz-.087,.049],[dx+.02,belt-.035,dz-.087,.049]]); add(tube([(0,f0+.12,dz-.32),(0.01,f0+.30,dz-.40),(.01,f0+.42,dz-.42)],.008,STEEL,8)); add(rev([(.001,.03),(.02,.02),(.024,0),(.016,-.022),(.001,-.026)],BLK,(.01,f0+.44,dz-.42),'y',16)); add(tube([(-.03,f0+.14,fz-.28),(-.03,f0+.24,fz-.02)],.012,BLK,8))
    for x in(-w*.50,w*.50): add(seat(x,f0+.11,fz-.02,w*.86,sc,.52,.30,.48,not k.get('small')))
    if not k.get('bed'): bz=cab[1][1]+.62 if not k.get('small') else cab[1][1]+.46; add(box(-w+.02,w-.02,f0+.08,f0+.24,bz-.24,bz+.22,sc,.05,4)); q=box(-w+.02,w-.02,f0+.20,f0+.74,bz-.32,bz-.18,sc,.05,4); q.data.transform(Matrix.Translation((0,f0+.2,bz-.24))@Matrix.Rotation(-.30,4,'X')@Matrix.Translation((0,-f0-.2,-bz+.24))); add(q); add(box(-w,w,belt-.06,belt-.035,cab[0][1]+.10,bz-.36,DASH))
    for s in(-1,1):
        for a,b in([(k['pil'][0]+.05,zf-.03)]+([(cab[1][1]+.55,k['pil'][0]-.05)] if not k.get('bed') else [])): add(box(s*(w+.0)-.014,s*(w+.0)+.014,f0+.10,belt-.05,a,b,sc if not k.get('bed') else PLA,.012,3)); add(box(s*(w-.03)-.022,s*(w-.03)+.022,belt-.30,belt-.25,a+.10,b-.16,DASH,.015,3)); add(tube([(s*(w-.02),belt-.16,b-.12),(s*(w-.05),belt-.17,b-.12),(s*(w-.05),belt-.21,b-.14)],.006,CHR,6))
    PIT.update(mirror=[0,roof-.0475,tw(roof-.05,2)-.176]); add(box(-.10,.10,roof-.075,roof-.02,tw(roof-.05,2)-.17,tw(roof-.05,2)-.155,BLK,.01,3)); add(box(-.09,.09,roof-.068,roof-.027,tw(roof-.05,2)-.172,tw(roof-.05,2)-.169,(.30,.34,.38,.0625)))
    for z in wh:
        for s,l in((1,1),(-1,2)): wheel(s*((W if not k.get('wings') else W+.06)-.085-(.01 if k.get('small') else .0)),z,r,.185 if not k.get('small') else .145,(l if z>0 else l+2),dict(k,wheel=k.get('wheel','steel')))
FONT=dict(T=[[(0,1),(1,1)],[(.5,1),(.5,0)]],A=[[(0,0),(.5,1),(1,0)],[(.2,.38),(.8,.38)]],X=[[(0,0),(1,1)],[(0,1),(1,0)]],I=[[(.5,0),(.5,1)]],**{'1':[[(.2,.75),(.55,1),(.55,0)]],'3':[[(0,.9),(.5,1),(.9,.8),(.5,.55),(.95,.25),(.5,0),(0,.12)]]})
def letters(t,o,h,s,c=(.02,.02,.02,0),w=.006):
    out=[]; n=len(t); st=h*.86
    for i,ch in enumerate(t):
        for P in FONT[ch]: out.append(tube([(o[0]+s*((i-(n-1)/2)*st+(x-.5)*h*.62),o[1]+y*h*.7,o[2]) for x,y in P],w,c,4))
    return out
BUS=dict( # stack of footprints for the whole body; side windows between belt and head; doors on the right (x<0)
 bus=dict(L=10.4,W=2.46,r=.48,wh=(-2.95,2.75),floor=.62,lev=[(.36,-5.12,5.10,1.19,.20),(.46,-5.17,5.17,1.215,.20),(.95,-5.2,5.20,1.23,.20),(1.30,-5.2,5.19,1.23,.20),(1.9,-5.18,5.13,1.215,.20),(2.55,-5.14,5.03,1.19,.20),(2.84,-5.10,4.95,1.165,.20)],belt=1.28,head=2.42,pil=[-4.62,-3.38,-2.12,-.86,.40,1.66,2.92,4.02],door=[(3.98,4.92),(-.62,.24)],ws=(1.02,2.36),crown=.12,sign=1,ac=1,rimc=(.62,.62,.60,0),seats=9,trim=None,lampy=.78),
 bluebus=dict(L=9.6,W=2.4,r=.5,wh=(-2.5,2.95),floor=.80,lev=[(.46,-4.74,4.70,1.17,.16),(.56,-4.78,4.78,1.195,.17),(1.1,-4.8,4.80,1.20,.18),(1.55,-4.8,4.78,1.20,.18),(2.1,-4.79,4.72,1.19,.18),(2.62,-4.76,4.62,1.17,.18),(2.78,-4.74,4.56,1.155,.18)],belt=1.56,head=2.42,pil=[-4.30,-3.20,-2.10,-1.0,.10,1.20,2.30,3.40],door=[(3.52,4.42)],ws=(1.34,2.44),crown=.14,sign=1,rack=1,rimc=(.72,.72,.70,0),seats=8,trim=(.80,.80,.78,0),lampy=.86),
 coaster=dict(L=6.95,W=2.04,r=.38,wh=(-1.92,2.12),floor=.62,lev=[(.38,-3.40,3.38,.99,.15),(.48,-3.45,3.45,1.01,.16),(.95,-3.47,3.47,1.02,.16),(1.28,-3.47,3.44,1.02,.17),(1.8,-3.44,3.24,1.0,.17),(2.28,-3.40,3.02,.96,.17),(2.44,-3.38,2.94,.945,.17)],belt=1.26,head=2.14,pil=[-2.98,-1.90,-.82,.26,1.34],door=[(.86,1.62)],ws=(1.24,2.18),crown=.10,rimc=(.62,.62,.60,0),seats=5,trim=(.34,.20,.10,0),lampy=.80),
 minibus=dict(L=4.62,W=1.69,r=.31,wh=(-1.30,1.48),floor=.52,lev=[(.26,-2.24,2.22,.81,.12),(.36,-2.29,2.28,.835,.13),(.75,-2.31,2.31,.845,.14),(1.06,-2.31,2.24,.845,.15),(1.45,-2.28,1.86,.80,.16),(1.82,-2.24,1.44,.745,.16),(1.90,-2.23,1.34,.73,.16)],belt=1.07,head=1.70,pil=[-1.26,-.10,.98],door=[(-.98,-.06)],ws=(1.09,1.74),crown=.07,rimc=STEEL,seats=3,trim=None,lampy=.72,small=1))
def bus(k):
    global k_; k_=k; k.setdefault('edge',.13 if not k.get('small') else .10); lev=k['lev']; L=k['L']/2; W=k['W']/2; r=k['r']; cr=k['crown']; fl=k['floor']; tw=lambda y,i:float(np.interp(y,[c[0] for c in lev],[c[i] for c in lev])); T=lambda c,i:tower(lev,c,i,9,cr,5,(.05,.02,.008)); B=T(PAINT,0); top=lev[-1][0]
    inn=[(fl,lev[0][1]+.10,lev[0][2]-.12,W-.075,.12)]+[(y,a+.055,b-.055,w-.05,q) for y,a,b,w,q in lev if y>fl+.1]; inn[-1]=(inn[-1][0],*inn[-1][1:]); I=tower(inn,(.55,.54,.50,0) if not k.get('small') else LINE,0,9,cr*.7,4,(.05,.02,.008)); ar=[]
    for z in k['wh']:
        for s in(-1,1): ar.append(rev([(.001,0),(r+.07,0),(r+.07,.8),(.001,.8)],BLK,(s*(W-.36) if s>0 else -(W-.36)-.8,r+.02,z),'x',44))
    boo(B,I); pr=[];se=[];gp=[]; doors=k['door']; y0,y1=k['belt'],k['head']; ps=k['pil']
    def pane(P,ax,a,b,r_=.05,m=.014): p=rnd(P,r_); pr.append(prism(p,ax,a,b,BLK)); se.append((off(p,m),off(p,-.012),ax,a,b)); gp.append((off(p,.004),ax,a,b))
    zf=lambda y:tw(y,2); slid=[]
    for s in(-1,1):
        E=[(ps[i]+.035,ps[i+1]-.035) for i in range(len(ps)-1)]
        if not k.get('small'): E=[(lev[3][1]+.30,ps[0]-.035)]+E if ps[0]-lev[3][1]>.75 else E; 
        else: E=[(lev[2][1]+.12,ps[0]-.035)]+E
        fz_=lambda y:zf(y)-(.42 if not k.get('small') else .10); 
        if not k.get('small') or True: E.append((ps[-1]+.035,None))
        for a,b in E:
            if s<0:
                D=[d for d in doors if not k.get('small') and a<d[1] and (b if b is not None else fz_(y1))>d[0]]
                if D:
                    d=D[0]; L_=[(a,d[0]-.05),(d[1]+.05,b)]
                    for p,q in L_:
                        q_=q if q is not None else fz_(y1)
                        if q_-p>.28: pane([(p,y0),(q if q is not None else fz_(y0),y0),(q_,y1),(p,y1)],'x',-W-.2,-.4)
                    continue
            if b is None and fz_(y1)-a<.22 and not k.get('small'): continue
            P=[(a,y0),(b if b is not None else fz_(y0)-.02,y0),(b if b is not None else max(fz_(y1)-.02,a+.12),y1),(a,y1)]; pane(P,'x',.4 if s>0 else -W-.2,W+.2 if s>0 else -.4); slid.append((s,a,b if b is not None else fz_(y0)))
    a,b=k['ws']; w0,w1=tw(a,3)-.10,tw(b,3)-.11; pane([(-w0,a),(w0,a),(w1,b),(-w1,b)],'z',.5,L+.5,.12,.022); rb=(y0+.06,y1-.04); w0=tw(rb[0],3)-.24; pane([(-w0,rb[0]),(w0,rb[0]),(w0-.03,rb[1]),(-w0+.03,rb[1])],'z',-L-.5,-.5,.10,.018)
    if k.get('sign'): pane([(-w1*.72,b+.07),(w1*.72,b+.07),(w1*.72,min(b+.30,top+.02)),(-w1*.72,min(b+.30,top+.02))],'z',.5,L+.5,.04)
    sl=[]; dw=[]
    for a,b in doors:
        yb,yt=lev[0][0]+.07,(y1+.02 if not k.get('small') else k['head']+.03)
        if not k.get('small'):
            m=(a+b)/2; hole=prism(rnd([(a,yb),(b,yb),(b,yt),(a,yt)],.03),'x',-W-.3,-W+.30,(.2,.2,.2,0)); sl.append(hole); dw.append((a,b,yb,yt))
        else:
            for P in([(a,yb),(a+.01,yb),(a+.01,yt),(a,yt)],[(b,yb),(b+.01,yb),(b+.01,yt),(b,yt)],[(a,yb),(b,yb),(b,yb+.01),(a,yb+.01)]): sl.append(prism(P,'x',-W-.1,-W+.022,BLK))
            sl.append(box(-W-.1,-W+.03,y0-.055,y0-.035,lev[2][1]+.25,a,BLK))
            for s in(-1,1): d=zf(y0)-.08; [sl.append(prism(P,'x',s*(W-.022) if s>0 else -W-.1,W+.1 if s>0 else -(W-.022),BLK)) for P in([(1.0,yb),(1.01,yb),(1.01,yt),(1.0,yt)],[(d+.02,yb+.38),(d+.03,yb+.38),(d+.0,y0+.02),(d-.01,y0+.02)])]
    for s in(-1,1):   # panel joints and lockers
        for z in np.arange(-L+.9,L-.6,1.26 if not k.get('small') else 9): sl.append(box(s*(W+.01)-.017,s*(W+.01)+.017,lev[0][0]-.05,y0-.10,z-.003,z+.003,BLK))
        if not k.get('small'): sl.append(box(s*(W+.01)-.017,s*(W+.01)+.017,.86,.866,-L+.35,L-.35,BLK)); 
        for z in(-L+.55,): [sl.append(box(s*(W+.01)-.022,s*(W+.01)+.022,.95+i*.035,.968+i*.035,z,z+.62,BLK)) for i in range(7)] if not k.get('small') else None
    sl.append(box(-W*.80,W*.80,.80 if not k.get('small') else .78,.806 if not k.get('small') else .786,-L-.1,-L+.03,BLK)); sl.append(box(-W*.62,W*.62,.62,.626,L-.03,L+.2,BLK))
    boo(B,ar+pr+sl); add(B,0,30); g=T(GLASS,.012); gi=T(GLASS,.0175); boo(g,gi); so=T(RUB,-.004); si=T(RUB,.03); boo(so,si)
    for P,ax,a,b in gp: q=prism(P,ax,a,b,GLASS); h=cp(g); boo(h,q,'INTERSECT'); GL.append(h); rm(q)
    for P,Q,ax,a,b in se: q=prism(P,ax,a,b,RUB); q2=prism(Q,ax,a-.1,b+.1,RUB); boo(q,q2); h=cp(so); boo(h,q,'INTERSECT'); add(h,0,40); rm(q,q2)
    rm(ar,pr,sl,I,g,gi,so,si)
    for z in k['wh']:
        for s in(-1,1): tub(s*(W-.36),z,r+.02,r+.066,s,.28,(.09,.09,.10,0))
    for s,a,b in slid:   # sliding panes: a rail and an overlap post
        if b-a>.6 and not k.get('small'): x=s*(tw((y0+y1)/2,3)-.008); add(box(x-.008,x+.008,y0+.02,y1-.02,(a+b)/2-.012,(a+b)/2+.012,RUB)); add(box(x-.006,x+.006,y1-.30,y1-.28,a+.02,b-.02,RUB))
    for a,b,yb,yt in dw:   # folding door: two glazed leaves, rubber edges, step wells
        m=(a+b)/2; x=-W+.03
        for p,q in((a+.012,m-.006),(m+.006,b-.012)):
            f=prism(rnd([(p,yb+.01),(q,yb+.01),(q,yt-.012),(p,yt-.012)],.03),'x',x-.018,x+.018,PAINT); w1_=rnd([(p+.06,yb+.72),(q-.06,yb+.72),(q-.06,yt-.075),(p+.06,yt-.075)],.04); w2_=rnd([(p+.06,yb+.12),(q-.06,yb+.12),(q-.06,yb+.64),(p+.06,yb+.64)],.04); h=[prism(z,'x',x-.1,x+.1,RUB) for z in(w1_,w2_)]; boo(f,h); rm(h); add(f); GL.extend([prism(off(z,.004),'x',x-.003,x+.003,GLASS) for z in(w1_,w2_)]); 
            for z in(w1_,w2_): t=prism(off(z,.012),'x',x-.022,x+.022,RUB); u=prism(off(z,-.008),'x',x-.1,x+.1,RUB); boo(t,u); rm(u); add(t,0,40)
        add(box(x-.02,x+.02,yb,yt,m-.007,m+.007,RUB)); add(tube([(x-.03,yb+.85,m-.07),(x-.045,yb+.9,m-.07),(x-.045,yb+1.25,m-.07),(x-.03,yb+1.3,m-.07)],.011,STEEL,8)); add(box(-W+.05,-W+.36,yb-.02,yb+.02,a,b,FLOOR)); add(box(-W+.36,-W+.66,yb+.2,yb+.24,a,b,FLOOR))
    # front and rear
    ly=k['lampy']; fz=L+.03
    if k.get('small'):
        for s in(-1,1): add(lamprect(s*W*.52,s*W*.80,ly-.065,ly+.065,L+.028,1)); add(box(min(s*W*.81,s*W*.93),max(s*W*.81,s*W*.93),ly-.06,ly+.06,L-.10,L-.0,AMB,.014,3))
        add(box(-W*.49,W*.49,ly-.05,ly+.05,L-.02,L+.044,BLK,.01,2)); [add(box(-W*.48,W*.48,ly-.04+i*.02,ly-.035+i*.02,L+.03,L+.052,PLA,.002,1)) for i in range(5)]
    else:
        for s in(-1,1):
            add(box(min(s*W*.50,s*W*.95),max(s*W*.50,s*W*.95),ly-.13,ly+.13,L-.13,L+.004,BLK,.05,4)); add(lampround(s*W*.61,ly,L+.012,.082,1)); add(lampround(s*W*.77,ly,L-.012,.072,1)); add(rev([(.04,-.03),(.04,0),(.02,.012),(.001,.016)],AMB,(s*W*.885,ly,L-.055),'z',18))
        add(box(-W*.42,W*.42,ly-.09,ly+.09,L-.02,L+.052,BLK,.03,3)); [add(box(-W*.40,W*.40,ly-.07+i*.03,ly-.060+i*.03,L+.03,L+.064,STEEL,.004,2)) for i in range(5)]
    by=lev[0][0]+.12; V=[]; 
    for s in(-1,1):
        P=[]; V=[];F=[]; pf=[(-.13,0),(-.11,.05),(-.03,.065),(.05,.06),(.11,.035),(.12,0),(.1,-.08),(-.1,-.08)]; pf=[(a*(1 if not k.get('small') else .7),b) for a,b in pf]; m=len(pf)
        for t in np.linspace(-1,1,27): e=abs(t); P.append((t*(W-.005),by,s*(L+.02-.04*e*e-.22*max(0,e-.88)/.12)+(.03 if s>0 else 0)))
        for x,y,z in P: V+=[(x,y+a,z+s*b) for a,b in pf]
        for i in range(26):
            for j in range(m): F.append((i*m+j,i*m+(j+1)%m,(i+1)*m+(j+1)%m,(i+1)*m+j))
        F+=[tuple(range(m)),tuple(range(27*m-1,26*m-1,-1))]; add(obj(V,F,PLA if k.get('small') else (PAINT if NAME=='bus' else PLA))); add(plate(s*(L+.10)+(.03 if s>0 else 0),by,s))
        for x in(-1,1):
            X=x*W*.86
            if s<0: add([box(X-.07,X+.07,.86 if not k.get('small') else .74,1.02 if not k.get('small') else .88,-L-.028,-L+.05,TAIL,.02,3),box(X-.07,X+.07,1.03 if not k.get('small') else .885,1.13 if not k.get('small') else .95,-L-.028,-L+.05,AMB,.02,3),box(X-.07,X+.07,.76 if not k.get('small') else .69,.85 if not k.get('small') else .735,-L-.028,-L+.05,WHT,.02,3)])
    if not k.get('small'): [add(box(-W*.55,W*.55,.62+i*.045,.645+i*.045,-L-.026,-L+.02,BLK,.004,1)) for i in range(4)]
    for s in(-1,1):   # mirrors on long arms, wipers
        if k.get('small'): mz=1.36; add(tube([(s*(W-.06),1.16,mz),(s*(W+.10),1.18,mz+.03)],.012,BLK,8)); add(box(s*(W+.14)-.07,s*(W+.14)+.07,1.10,1.32,mz-.01,mz+.06,BLK,.025,4)); add(box(s*(W+.14)-.06,s*(W+.14)+.06,1.12,1.30,mz-.014,mz-.009,(.30,.34,.38,.0625)))
        else: X=s*(W+.13); add(tube([(s*(W-.12),top-.10,L-.22),(s*(W+.02),top-.02,L+.02),(X,top-.10,L+.12),(X,top-.34,L+.13)],.014,BLK,8)); add(box(X-.10,X+.10,top-.72,top-.34,L+.09,L+.17,BLK,.035,4)); add(box(X-.085,X+.085,top-.70,top-.36,L+.085,L+.091,(.30,.34,.38,.0625)))
        a=k['ws'][0]; q=.55 if not k.get('small') else .32; z0=zf(a)+.075; z1=zf(a+q*.7)+.075; add(tube([(s*.10,a-.03,z0),(s*(.10+q*.55),a+q*.45,(z0+z1)/2+.012)],.008,BLK,6)); add(tube([(s*(.10+q*.18),a+q*.10,z0+.0),(s*(.10+q*.95),a+q*.75,z1+.004)],.006,BLK,5))
    if k.get('trim'):
        for s in(-1,1): add(box(s*W-.004 if s>0 else -W-.006,s*W+.006 if s>0 else -W+.004,.98 if NAME=='coaster' else 1.12,1.10 if NAME=='coaster' else 1.24,-L+.25,L-.30,k['trim'],.003,1))
    if k.get('ac'): add(box(-.75,.75,top+cr-.02,top+cr+.15,-2.6,-.9,WHT,.06,4)); add(box(-.35,.35,top+cr-.02,top+cr+.05,1.6,2.3,WHT,.03,3))
    if k.get('rack'):
        y=top+cr+.10; [add(tube([(s*.85,y,-L+.5),(s*.85,y,L-1.2)],.015,STEEL,8)) for s in(-1,1)]; [add(tube([(-.85,y,z),(.85,y,z)],.011,STEEL,6)) for z in np.linspace(-L+.5,L-1.2,14)]; [add(tube([(s*.85,y,z),(s*.98,top+.02,z)],.011,STEEL,6)) for z in np.linspace(-L+.7,L-1.4,6) for s in(-1,1)]
        for s in(-.28,.0): add(tube([(s,.9,-L-.06),(s,top,-L-.06),(s,y,-L+.5)],.012,STEEL,6))
        [add(tube([(-.28,y_,-L-.06),(0,y_,-L-.06)],.010,STEEL,6)) for y_ in np.arange(1.0,2.7,.24)]
    if k.get('sign'): y=k['ws'][1]+.185; add(box(-.80,.80,y-.10,y+.10,zf(y)-.09,zf(y)-.075,(.012,.012,.014,0))); 
    if NAME=='bus': add(letters('1',(0,k['ws'][1]+.13,zf(k['ws'][1]+.18)-.066),.17,1,(.95,.42,.05,.75),.010))
    # inside
    add(box(-W+.09,W-.09,fl-.02,fl+.006,-L+.12,L-.14,(.10,.10,.105,0))); sm=k.get('small'); sc=(.10,.13,.24,0) if NAME=='bus' else (.20,.11,.06,0) if NAME=='bluebus' else (.16,.16,.18,0) if not sm else (.20,.15,.10,0); f=fl; cs=(W-.10)/2
    if not sm:
        n=k['seats']; z0,z1=-L+.75,L-1.75
        for i in range(n):
            z=z0+(z1-z0)*i/(n-1)
            for s in(-1,1):
                if s<0 and any(a-.35<z<b+.35 for a,b in doors): continue
                for x in((W-.36),(W-.36-.43)) if W>1.1 else ((W-.34),): add(seat(s*x,f+.27,z,.41,sc,.50,.16,.40,False)); add(tube([(s*x-.17,f+.80,z-.27),(s*x-.17,f+.86,z-.28),(s*x+.17,f+.86,z-.28),(s*x+.17,f+.80,z-.27)],.011,CHR,6))
                add(box(s*(W-.55)-.35 if W>1.1 else s*(W-.34)-.12,s*(W-.55)+.35 if W>1.1 else s*(W-.34)+.12,f,f+.27,z-.03,z+.03,BLK))
        pc=(.60,.34,.02,0) if NAME=='bus' else CHR
        for z in np.linspace(z0+.4,z1+.5,5): [add(tube([(s*.36,f,z),(s*.36,top-.02,z)],.016,pc,8)) for s in(-1,1)]
        for s in(-1,1): add(tube([(s*.36,top-.10,z0),(s*.36,top-.10,z1+.7)],.015,pc,8))
        add(box(-W+.3,W-.3,top+cr*.4,top+cr*.4+.02,-L+.6,L-.9,(.62,.61,.57,0))); [add(box(-.10+s*.62,.10+s*.62,top-.01,top+.03,z,z+.9,(.9,.9,.84,.75),.01,2)) for s in(-1,1) for z in np.linspace(-L+1,L-2.4,4)]
    else:
        for z in(-1.55,-.72,.10): add(box(-W+.14,W-.14 if z<-1 else W-.44,f+.18,f+.32,z-.22,z+.22,sc,.05,4)); q=box(-W+.14,W-.14 if z<-1 else W-.44,f+.26,f+.86,z-.30,z-.18,sc,.05,4); q.data.transform(Matrix.Translation((0,f+.26,z-.22))@Matrix.Rotation(-.18,4,'X')@Matrix.Translation((0,-f-.26,-z+.22))); add(q)
        add(seat(-W*.48,f+.22,.86,.50,sc,.50,.2,.46))
    dz=zf(k['ws'][0])-(.42 if not sm else .34); dy=k['ws'][0]-.04; w=W-.12; D=[(dz+.36,dy+.0),(dz+.05,dy+.03),(dz-.05,dy-.02),(dz-.07,dy-.12),(dz+.06,dy-.42),(dz+.36,dy-.46)]; add(prism(rnd(D,.05,4),'x',-w,w,DASH)); dx=W*.50; add(prism(rnd([(dz-.12,dy+.0),(dz+.0,dy+.10),(dz+.18,dy+.09),(dz+.18,dy-.08)],.03,4),'x',dx-.30,dx+.30,DASH))
    for x,q in((dx-.15,.06),(dx,.06),(dx+.14,.045)): add(rev([(q,-.004),(q,-.012),(q*.9,-.012)],CHR,(x,dy-.01,dz-.08),'z',22)); add(rev([(q*.9,-.008),(.001,-.008)],(.02,.02,.02,0),(x,dy-.01,dz-.08),'z',22)); add(tube([(x,dy-.01,dz-.090),(x-q*.5,dy-.01+q*.5,dz-.090)],.002,(.7,.15,.05,0),4))
    add(steer(dx,dy+.03,dz-.26,.23 if not sm else .20,.95),9); PIT.update(wheel=[dx,dy+.03,dz-.26,.95],dials=[[dx-.15,dy-.01,dz-.091,.054],[dx,dy-.01,dz-.091,.054]]); add(seat(dx,f+.24,dz-.70,.50,sc,.56,.12,.46)); add(tube([(dx-.34,f,dz-.36),(dx-.32,f+.55,dz-.46)],.011,STEEL,8)); add(rev([(.001,.035),(.028,.02),(.03,0),(.001,-.03)],BLK,(dx-.32,f+.57,dz-.46),'y',14)); add(box(dx-.55,dx-.52,f,f+1.0,dz-1.05,dz-.95,PLA)) if not sm else None
    for z in k['wh']:
        for s,l in((1,1),(-1,2)): d=(z<0 and not sm); wheel(s*(W-.16 if not sm else W-.09),z,r,.27 if not sm else .185,(l if z>0 else l+2),dict(k,rim=.60,dish=.62 if z>0 else -.10,nuts=8 if not sm else 5,holes=8 if not sm else 6))
# ------------------------------------------------------------ export
def dump(L,glass=False):
    P=[];N=[];C=[];I=[];K=[];o=0
    for x,limb,sh in L:
        me=x.data; bm=bmesh.new(); bm.from_mesh(me); bmesh.ops.dissolve_degenerate(bm,edges=bm.edges,dist=1e-5); bm.to_mesh(me); bm.free(); me.polygons.foreach_set('use_smooth',[True]*len(me.polygons)); me.set_sharp_from_angle(angle=math.radians(sh)); me.calc_loop_triangles(); n=len(me.loops); lv=np.empty(n,int); me.loops.foreach_get('vertex_index',lv); co=np.empty(len(me.vertices)*3); me.vertices.foreach_get('co',co); co=co.reshape(-1,3)@np.array(x.matrix_world)[:3,:3].T+np.array(x.matrix_world)[:3,3]; cn=np.array([c.vector[:] for c in me.corner_normals]); t=np.array([q.loops[:] for q in me.loop_triangles]); mi=np.array([q.material_index for q in me.loop_triangles]); cols=np.array([m['c'][:] if m else BLK for m in me.materials]) if len(me.materials) else np.array([BLK])
        if not len(t): continue
        c=cols[np.clip(mi,0,len(cols)-1)]; v=co[lv[t]].reshape(-1,3); nn=cn[t].reshape(-1,3); cc=np.repeat(c,3,0)
        if 'pl' in x: y,s=x['pl']; fr=np.abs(nn[:,2]*s-1)<.2; cc=np.where(fr[:,None],np.stack([np.clip((v[:,0]*(s)+.26)/.52,0,1),np.clip((v[:,1]-y+.055)/.11,0,1),np.ones(len(v)),np.full(len(v),.125)],1),np.array(BLK))
        key,ix,inv=np.unique(np.round(np.hstack([v*2e4,nn*200,cc*999]),0),axis=0,return_index=True,return_inverse=True); f=inv.reshape(-1,3); f=f[(f[:,0]!=f[:,1])&(f[:,1]!=f[:,2])&(f[:,0]!=f[:,2])]; P.append(v[ix]);N.append(nn[ix]);C.append(cc[ix]);I.append(f+o);K.append(np.full(len(ix),limb));o+=len(ix)
    return [np.vstack(P),np.vstack(N),np.vstack(C),np.vstack(I),np.concatenate(K)]
def far(n0,big=.10,thin=.028):
    """far version: outer parts only, closed dark windows, simplified"""
    out=[]
    for o,limb,sh in PARTS:
        bb=np.array([v.co[:] for v in o.data.vertices]); s=np.ptp(bb,0) if len(bb) else np.zeros(3)
        if s.max()<big or (np.sort(s)[1]<thin): continue
        out.append((cp(o),limb,sh))
    for g in GL: out.append((cp(g),0,30))
    tot=sum(len(o.data.polygons) for o,_,_ in out)
    for o,_,_ in out:
        t=o.modifiers.new('t','TRIANGULATE'); d=o.modifiers.new('d','DECIMATE'); q=len(o.data.polygons); d.ratio=min(1,max(8/q,n0/tot*(1.6 if q>2500 else .55))); o.data=bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get())); o.modifiers.clear()
    return dump(out)
if NAME in CAR: car(CAR[NAME])
else: bus(BUS[NAME])
import json; json.dump(PIT,open(f'{OUT}/{NAME}.json','w')); n=dump(PARTS); g=dump([(o,0,30) for o in GL]); f=far(3200 if NAME in CAR else 5000); l=far(420 if NAME in CAR else 620,.44,.13); np.savez_compressed(f'{OUT}/{NAME}.npz',**{a+b:x for a,q in(('n',n),('g',g),('f',f),('l',l)) for b,x in zip('pncik',q)}); print(NAME,'near',len(n[3]),'glass',len(g[3]),'far',len(f[3]),'low',len(l[3]),n[0].min(0).round(2),n[0].max(0).round(2))
