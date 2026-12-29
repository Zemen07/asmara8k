"""Characters from the MakeHuman base mesh, targets, skins, hair and garments (bundled assets, CC0; see public/people/LICENCES.md).
Faces are shaped for this project. Usage: python 20_characters.py <makehuman data 1.3> <makehuman data 1.1.1> <out dir> [names...]"""
import numpy as np,sys,os,json,struct,glob,re
from multiprocessing import Pool
D3,D1,OUT=(sys.argv+['','',''])[1:4]
BONES=['root','spine05','spine03','spine01','neck01','head','jaw','eye.L','eye.R','orbicularis03.L','orbicularis03.R','orbicularis04.L','orbicularis04.R','oris03.L','oris03.R','oris05','oris01','temporalis01.L','temporalis01.R',
 'clavicle.L','upperarm01.L','lowerarm01.L','lowerarm02.L','wrist.L','finger1-1.L','finger1-2.L','finger2-1.L','finger2-2.L','finger3-1.L','finger3-2.L','clavicle.R','upperarm01.R','lowerarm01.R','lowerarm02.R','wrist.R','finger1-1.R','finger1-2.R','finger2-1.R','finger2-2.R','finger3-1.R','finger3-2.R',
 'upperleg01.L','lowerleg01.L','foot.L','toe1-1.L','upperleg01.R','lowerleg01.R','foot.R','toe1-1.R']
ALIAS={}
for s in 'LR':
    for f,t in(('4','3'),('5','3')): ALIAS[f'finger{f}-1.{s}']=f'finger{t}-1.{s}'; ALIAS[f'finger{f}-2.{s}']=f'finger{t}-2.{s}'
    for t in '2345': ALIAS[f'toe{t}-1.{s}']=f'toe1-1.{s}'
def base():
    V=[];T=[];F=[];FT=[];G=[];g=''
    for l in open(D3+'/3dobjs/base.obj'):
        p=l.split()
        if not p: continue
        if p[0]=='v': V.append([float(x) for x in p[1:4]])
        elif p[0]=='vt': T.append([float(x) for x in p[1:3]])
        elif p[0]=='g': g=p[1]
        elif p[0]=='f': q=[x.split('/') for x in p[1:]]; q=q+[q[0]] if len(q)==3 else q; F.append([int(x[0])-1 for x in q]); FT.append([int(x[1])-1 for x in q]); G.append(g)
    return np.array(V),np.array(T),np.array(F),np.array(FT),np.array(G)
def target(name,cache={}):
    if name not in cache:
        L=[l.split() for l in open(f'{D3}/targets/{name}.target') if l.strip() and l[0]!='#']; cache[name]=(np.array([int(l[0]) for l in L],int),np.array([[float(x) for x in l[1:4]] for l in L]).reshape(-1,3))
    return cache[name]
def shape(V,c):
    v=V.copy(); g='female' if c['f'] else 'male'; a=c['age']; ay=dict(young=max(0,1-(a-25)/65),old=max(0,(a-25)/65)) if a>=25 else dict(child=(25-a)/13.5,young=1-(25-a)/13.5)
    def add(n,w):
        if abs(w)>1e-4: i,d=target(n); v[i]+=d*w
    m,wt=c.get('muscle',0),c.get('weight',0)
    for k,w in ay.items():
        for r,rw in(('african',c['mix']),('caucasian',1-c['mix'])): add(f'macrodetails/{r}-{g}-{k}',w*rw)
        for mn,mw in((('averagemuscle',1-abs(m)),('maxmuscle',max(m,0)),('minmuscle',max(-m,0)))):
            for wn,ww in((('averageweight',1-abs(wt)),('maxweight',max(wt,0)),('minweight',max(-wt,0)))): add(f'macrodetails/universal-{g}-{k}-{mn}-{wn}',w*mw*ww)
    for n,w in c.get('face',{}).items():
        d,n=n.split('/',1)
        if n.startswith('*'): add(f'{d}/l-{n[1:]}',w); add(f'{d}/r-{n[1:]}',w)
        else: add(f'{d}/{n}',w)
    return v
def clo(path):
    """a fitted garment: vertices bound to three base vertices"""
    R=[];S={};dele=[];mode=''
    for l in open(path):
        p=l.split()
        if not p or p[0][0]=='#': continue
        if p[0] in('x_scale','y_scale','z_scale'): S[p[0][0]]=(int(p[1]),int(p[2]),float(p[3])); continue
        if p[0]=='verts': mode='v'; continue
        if p[0]=='delete_verts': mode='d'; continue
        if mode=='v':
            if len(p)==9: R.append(([int(x) for x in p[:3]],[float(x) for x in p[3:6]],[float(x) for x in p[6:]])); continue
            if len(p)==1 and p[0].isdigit(): R.append(([int(p[0])]*3,[1,0,0],[0,0,0])); continue
            continue
        if mode=='d':
            q=' '.join(p).replace(' - ','-').split()
            for x in q:
                if '-' in x: a,b=x.split('-'); dele+=range(int(a),int(b)+1)
                else: dele.append(int(x))
    z=np.load(glob.glob(os.path.splitext(path)[0]+'.npz')[0],allow_pickle=False); return dict(i=np.array([r[0] for r in R]),w=np.array([r[1] for r in R]),o=np.array([r[2] for r in R]),S=S,dele=dele,F=z['fvert'].astype(int),FT=z['fuvs'].astype(int),T=z['texco'])
def fit(g,v): sc=np.array([abs(v[g['S'][a][0],k]-v[g['S'][a][1],k])/g['S'][a][2] if a in g['S'] else 1. for k,a in enumerate('xyz')]); return (v[g['i']]*g['w'][...,None]).sum(1)+g['o']*sc
def weights(n):
    r=json.load(open(D3+'/rigs/default.mhskel')); w=json.load(open(D3+'/rigs/default_weights.mhw'))['weights']; par={k:b['parent'] for k,b in r['bones'].items()}; W=np.zeros((n,len(BONES)))
    for b,l in w.items():
        k=b
        while k not in BONES: k=ALIAS.get(k) or par.get(k) or 'root'
        l=np.array(l)
        if len(l): W[l[:,0].astype(int),BONES.index(k)]+=l[:,1]
    W/=np.maximum(W.sum(1,keepdims=True),1e-9); kp=[]
    for b in BONES:
        k=par[b]
        while k and k not in BONES: k=par[k]
        kp.append(BONES.index(k) if k else -1)
    return W,kp,{b:r['joints'][r['bones'][b]['head']] for b in BONES}
def normals(v,F):
    n=np.zeros_like(v); 
    for t in((0,1,2),(0,2,3)):
        a,b,c=(v[F[:,k]] for k in t); q=np.cross(b-a,c-a); [np.add.at(n,F[:,k],q) for k in t]
    return n/np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-12)
def prim(v,F,FT,T,W,mat,nrm=None):
    """split at texture seams, triangulate, keep four weights"""
    N=normals(v,F) if nrm is None else nrm; key=np.stack([F.ravel(),FT.ravel()],1); u,inv=np.unique(key,axis=0,return_inverse=True); q=inv.reshape(-1,4); tri=np.vstack([q[:,[0,1,2]],q[:,[0,2,3]]]); tri=tri[(tri[:,0]!=tri[:,1])&(tri[:,1]!=tri[:,2])&(tri[:,0]!=tri[:,2])]
    w=W[u[:,0]]; j=np.argsort(-w,1)[:,:4]; ww=np.take_along_axis(w,j,1); ww/=np.maximum(ww.sum(1,keepdims=True),1e-9); t=T[u[:,1]].copy(); t[:,1]=1-t[:,1]
    return dict(mat=mat,pos=v[u[:,0]],nrm=N[u[:,0]],uv=t,idx=tri,j=j,w=ww)
def islands(F,n):
    p=np.arange(n)
    for _ in range(200):
        m=p[F].min(1); q=p.copy(); [np.minimum.at(q,F[:,k],m) for k in range(4)]; q=q[q]
        if (q==p).all(): break
        p=q
    return p
def write(path,prims,joints,par):
    B=bytearray(); bv=[];ac=[]
    def acc(a,ct,ty,tgt=None,norm=False,mm=False):
        while len(B)%4: B.append(0)
        o=len(B); B.extend(a.tobytes()); bv.append(dict(buffer=0,byteOffset=o,byteLength=a.nbytes,**({'target':tgt} if tgt else {}))); d=dict(bufferView=len(bv)-1,componentType=ct,count=len(a) if ty!='SCALAR' else a.size,type=ty)
        if norm: d['normalized']=True
        if mm: d['min']=a.min(0).tolist(); d['max']=a.max(0).tolist()
        ac.append(d); return len(ac)-1
    P=[];mats=[]
    for p in prims:
        if p['mat'] not in mats: mats.append(p['mat'])
        P.append(dict(attributes=dict(POSITION=acc(p['pos'].astype('<f4'),5126,'VEC3',34962,mm=True),NORMAL=acc(p['nrm'].astype('<f4'),5126,'VEC3',34962),TEXCOORD_0=acc(p['uv'].astype('<f4'),5126,'VEC2',34962),JOINTS_0=acc(p['j'].astype('u1'),5121,'VEC4',34962),WEIGHTS_0=acc(p['w'].astype('<f4'),5126,'VEC4',34962)),indices=acc(p['idx'].astype('<u4').ravel(),5125,'SCALAR',34963),material=mats.index(p['mat'])))
    I=np.tile(np.eye(4),(len(joints),1,1)); I[:,3,:3]=-joints; ib=acc(I.astype('<f4').reshape(-1,16),5126,'MAT4'); nodes=[dict(name=b.replace('.','_'),translation=(joints[i]-(joints[par[i]] if par[i]>=0 else 0)).tolist(),children=[k for k in range(len(par)) if par[k]==i]) for i,b in enumerate(BONES)]
    for n in nodes:
        if not n['children']: del n['children']
    nodes.append(dict(name='body',mesh=0,skin=0)); js=dict(asset=dict(version='2.0',generator='asmara8k'),scene=0,scenes=[dict(nodes=[0,len(BONES)])],nodes=nodes,skins=[dict(joints=list(range(len(BONES))),inverseBindMatrices=ib,skeleton=0)],meshes=[dict(primitives=P)],materials=[dict(name=m) for m in mats],accessors=ac,bufferViews=bv,buffers=[dict(byteLength=len(B))]); j=json.dumps(js,separators=(',',':')).encode(); j+=b' '*(-len(j)%4)
    while len(B)%4: B.append(0)
    open(path,'wb').write(struct.pack('<III',0x46546C67,2,28+len(j)+len(B))+struct.pack('<II',len(j),0x4E4F534A)+j+struct.pack('<II',len(B),0x004E4942)+bytes(B))
# ---------------------------------------------------------------- the people. mix: share of the two base face types; face: signed shape weights
N0={'eyes/*eye-height2-incr':.25,'eyebrows/eyebrows-angle-up':.45,'mouth/mouth-angles-up':.25,'nose/nose-width1-decr':.35,'nose/nose-nostrils-width-decr':.35,'nose/nose-scale-horiz-decr':.25}
C=dict(
 youth=dict(f=0,age=22,mix=.62,h=1.76,weight=-.35,skin='young_m',hair='afro01',brow=1,wear=['male_casualsuit04','shoes05'],top=(.75,.75,.72),beard=.35,face={**N0,'head/head-oval':.6,'chin/chin-triangle':.3,'eyes/*eye-height2-incr':.2}),
 casual=dict(f=0,age=33,mix=.55,h=1.73,skin='young_m',crop=1,hair='short04',brow=1,wear=['male_casualsuit03','shoes01'],face={**N0,'head/head-rectangular':.4,'forehead/forehead-nubian-incr':.3,'nose/nose-hump-incr':.35}),
 worker=dict(f=0,age=41,mix=.66,h=1.70,muscle=.3,skin='mid_m',crop=1,hair='short04',brow=1,wear=['male_casualsuit01','shoes04'],beard=.55,face={'nose/nose-scale-horiz-decr':.15,'head/head-square':.5,'cheek/*cheek-bones-incr':.5,'mouth/mouth-lowerlip-volume-incr':.3}),
 jacket=dict(f=0,age=48,mix=.5,h=1.75,weight=.15,skin='mid_m',crop=1,hair='short04',brow=1,wear=['male_casualsuit05','shoes01'],beard=.85,face={**N0,'nose/nose-hump-incr':.6,'nose/nose-scale-vert-incr':.3,'head/head-rectangular':.6}),
 suit=dict(f=0,age=54,mix=.52,h=1.72,weight=.25,skin='mid_m',crop=1,hair='short04',brow=2,wear=['male_elegantsuit01','shoes03'],beard=.25,face={**N0,'head/head-round':.4,'mouth/mouth-laugh-lines-in':.4}),
 elder_m=dict(f=0,age=74,mix=.5,h=1.68,weight=-.3,skin='old_m',crop=1,hair='short04',grey=1,brow=1,wear=['male_casualsuit05','shoes01','fedora01'],beard=.32,face={**N0,'eyebrows/eyebrows-angle-up':.9,'nose/nose-hump-incr':.5,'cheek/*cheek-volume-decr':.3,'head/head-oval':.4}),
 modern_w=dict(f=1,age=34,mix=.52,h=1.63,skin='young_f',hair='ponytail01',brow=8,wear=['female_elegantsuit01','shoes03'],face={**N0,'head/head-oval':.6,'eyes/*eye-scale-incr':.2,'mouth/mouth-upperlip-volume-incr':.3}),
 braid=dict(f=1,age=24,mix=.6,h=1.65,weight=-.2,skin='young_f',hair='braid01',brow=8,wear=['female_casualsuit01','shoes06'],top=(.55,.16,.10),face={**N0,'head/head-oval':.4,'cheek/*cheek-bones-incr':.4,'eyes/*eye-scale-incr':.25}),
 zuria=dict(f=1,age=38,mix=.5,h=1.62,skin='mid_f',hair='ponytail01',brow=8,wear=['shoes03'],zuria=1,face={**N0,'head/head-oval':.6,'eyes/*eye-scale-incr':.15}),
 elder_w=dict(f=1,age=70,mix=.52,h=1.57,weight=.1,skin='old_f',hair='ponytail01',grey=.6,brow=8,wear=['shoes03'],zuria=1,face={**N0,'head/head-round':.3,'mouth/mouth-laugh-lines-in':.5}))
SKINS=dict(young_m='young_darkskinned_male',mid_m='middleage_darkskinned_male',old_m='old_darkskinned_male',young_f='young_darkskinned_female',mid_f='middleage_darkskinned_female',old_f='old_darkskinned_female')
def dress(v,F,FT,T,G,W,J,joints):
    """zuria: fitted bodice and sleeves from the garment guide mesh, and a pleated skirt to the ankle"""
    t=F[np.char.startswith(G,'helper-tights')]; n=normals(v,F[np.char.startswith(G,'helper-tights')]); waist=joints[BONES.index('spine03')][1]-.02; q=v+n*.05; ys=q[t][...,1].mean(1); wx=np.abs(q[t][...,0]).mean(1); wr=joints[BONES.index('wrist.L')]; el=joints[BONES.index('lowerarm01.L')]; keep=(ys>waist-.25)&~((wx>wr[0]-.25))
    f=t[keep]; # cylinder-mapped cloth coordinates
    nk=joints[BONES.index('neck01')]; f=f[~(((q[f][...,1].mean(1)>nk[1]-.12))&(np.abs(q[f][...,0].mean(1))<1.0))]
    uv=np.stack([q[:,0]*.09+.5,q[:,1]*.09+.5],1); top=prim(q,f,f,uv,W,'zuria',n)
    # skirt
    body=v[:13380]; m=128; rows=46; hipy=joints[BONES.index('upperleg01.L')][1]; y0=waist+.18; y1=v[:13380,1].min()+.9; P=[];U=[];WW=[]; tor=body[(np.abs(body[:,0])<2.1)]
    pel,spi,tl,tr=(BONES.index(b) for b in('root','spine05','upperleg01.L','upperleg01.R')); kl,kr=BONES.index('lowerleg01.L'),BONES.index('lowerleg01.R'); ky=joints[kl][1]
    def ring(y):
        s=tor[np.abs(tor[:,1]-y)<.12]; return (np.abs(s[:,0]).max(),s[:,2].min(),s[:,2].max()) if len(s) else None
    rs=[]; prev=None
    for r in range(rows+1):
        s=r/rows; y=y0+(y1-y0)*s; b=ring(y) if y>hipy-.6 else None
        if b: rx=b[0]+.10; zc=(b[1]+b[2])/2; rz=(b[2]-b[1])/2+.12; prev=(rx,rz,zc)
        else: rx,rz,zc=prev
        rs.append([y,rx,rz,zc])
    rs=np.array(rs); hx,hz=rs[:,1].max(),rs[:,2].max(); 
    for r in range(rows+1): t_=np.clip((y0-rs[r,0])/(y0-y1),0,1); rs[r,1]=max(rs[r,1],rs[max(r-1,0),1]) if r else rs[r,1]; rs[r,2]=max(rs[r,2],rs[max(r-1,0),2]) if r else rs[r,2]
    for r in range(rows+1):
        s=r/rows; y,rx,rz,zc=rs[r]; fl=.9*max(0,s-.12)**1.1
        for k in range(m+1):
            a=k/m*2*np.pi; pl=(.03+.17*s)*(np.sin(a*13+.8*np.sin(a*3))*.6+np.sin(a*21+2*np.sin(a*2)+s*1.4)*.4)*min(1,s*5); P.append([np.sin(a)*(rx+fl+pl),y,zc*(1-s*.4)+np.cos(a)*(rz+fl*.95+pl)]); U.append([k/m*2,1-s]); w=np.zeros(len(BONES)); sd=np.clip(.5+np.sin(a)*.9,0,1); h=np.clip((hipy+.3-y)/1.6,0,1); w[pel]=1-.55*h; w[tl]=.55*h*sd; w[tr]=.55*h*(1-sd); kk=np.clip((ky-y)/3.,0,1)*.45; w[kl]=w[tl]*kk; w[tl]*=1-kk; w[kr]=w[tr]*kk; w[tr]*=1-kk; WW.append(w)
    F2=np.array([[r*(m+1)+k,(r+1)*(m+1)+k,(r+1)*(m+1)+k+1,r*(m+1)+k+1] for r in range(rows) for k in range(m)]); P=np.array(P); nn=normals(P,F2); a=np.arange(rows+1)*(m+1); s_=nn[a]+nn[a+m]; s_/=np.linalg.norm(s_,axis=1)[:,None]; nn[a]=s_; nn[a+m]=s_
    return [top,prim(P,F2,F2,np.array(U),np.array(WW),'skirt',nn)]
def make(name):
    c=C[name]; V,T,F,FT,G=B; v=shape(V,c); W,par,JV=WT; J=np.array([v[JV[b]].mean(0) for b in BONES]); P=[]; dele=np.zeros(len(v),bool); gar=[]
    for w in c['wear']: p=glob.glob(f'{D1}/clothes/{w}/*.mhclo'); p=sorted(p)[0]; g=clo(p); gar.append((w,g)); dele[np.array([i for i in g['dele'] if i<len(v)],int)]=True
    if c.get('zuria'):
        g=clo(sorted(glob.glob(f'{D1}/clothes/female_elegantsuit01/*.mhclo'))[0]); dele[np.array(g['dele'],int)]=True; dele[:13380]|=(v[:13380,1]<J[BONES.index('spine03')][1])&(v[:13380,1]>v[:13380,1].min()+1.6)&(np.abs(v[:13380,0])<2.4)
    if 'suit' in c['wear'][0] and c['wear'][0]!='female_elegantsuit01': dele[:13380]|=v[:13380,1]<J[BONES.index('lowerleg01.L')][1]+.6
    fb=(G=='body')&~dele[F].all(1); P.append(prim(v,F[fb],FT[fb],T,W,'skin',normals(v,F[G=='body'])))
    def bound(g): x=fit(g,v); w=np.clip((W[g['i']]*np.clip(g['w'],0,None)[...,None]).sum(1),0,None); return x,w/np.maximum(w.sum(1,keepdims=True),1e-9)
    def add(g,mat): x,w=bound(g); P.append(prim(x,g['F'],g['FT'],g['T'],w,mat))
    for w,g in gar:
        x,ww=bound(g)
        if 'suit' in w and 'elegantsuit01' not in w:   # separate top and trousers, so each can be tinted
            p=islands(g['F'],len(x)); hip=J[0][1]; low=np.zeros(len(x),bool)
            for q in np.unique(p): s=p==q; low[s]=(x[s,1].min()<J[BONES.index('lowerleg01.L')][1])|(x[s,1].max()<hip+1.6)
            for k,m in((False,'top'),(True,'bottom')):
                f=low[g['F'][:,0]]==k
                if f.any(): P.append(prim(x,g['F'][f],g['FT'][f],g['T'],ww,m))
        else: P.append(prim(x,g['F'],g['FT'],g['T'],ww,'shoes' if 'shoes' in w else 'hat' if 'fedora' in w else 'suit'))
    if c.get('zuria'): P+=dress(v,F,FT,T,G,W,JV,J)
    
    if not c.get('crop'): add(clo(glob.glob(f"{D1}/hair/{c['hair']}/*.mhclo")[0]),'hair')
    add(clo(f'{D1}/eyes/high-poly/high-poly.mhclo'),'eye'); add(clo(glob.glob(f"{D1}/eyebrows/eyebrow{c['brow']:03d}/*.mhclo")[0]),'brow'); add(clo(f"{D1}/eyelashes/eyelashes0{2 if c['f'] else 1}/eyelashes0{2 if c['f'] else 1}.mhclo"),'lash'); t=clo(f'{D1}/teeth/teeth_base/teeth_base.mhclo'); x=fit(t,v); k=x[t['F']][...,2].mean(1)>x[:,2].max()-.42; t['F'],t['FT']=t['F'][k],t['FT'][k]; add(t,'teeth')
    y0=min(p['pos'][:,1].min() for p in P); y1=v[:13380,1].max(); s=c['h']/(y1-v[:13380,1].min()); off=np.array([0,y0,0])
    for p in P: p['pos']=(p['pos']-off)*s
    d=f'{OUT}/{name}_drape.npz'
    if os.path.exists(d): z=np.load(d,allow_pickle=False); P.append(prim(z['pos'],z['quad'],z['quad'],z['uv'],z['w'],'drape'))
    J=(J-off)*s; write(f'{OUT}/{name}.glb',P,J,par); return name,{p['mat']:len(p['idx']) for p in P}
B=base(); WT=weights(len(B[0]))
if __name__=='__main__':
    os.makedirs(OUT,exist_ok=True)
    with Pool(4) as p:
        for r in p.imap(make,sys.argv[4:] or list(C)): print(*r)
