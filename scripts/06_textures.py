"""Usage: 06_textures.py <work dir> <toktx> [folder of Poly Haven 1k scans, CC0]
Bake tileable PBR layers (albedo+height -> normal, roughness) and pack to KTX2 texture arrays.
Layer order is shared with src/engine/kinds.ts"""
import numpy as np,os,subprocess,sys
from PIL import Image,ImageDraw
from scipy.ndimage import gaussian_filter as G,distance_transform_edt as edt,zoom
N=1024; OUT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'../public/tex/'); W=sys.argv[1]; TOK=sys.argv[2]; os.makedirs(OUT,exist_ok=True); os.makedirs(W,exist_ok=True)
r=np.random.default_rng(3); fx=np.fft.fftfreq(N)[:,None]*N; fy=np.fft.fftfreq(N)[None]*N; f=np.hypot(fx,fy)
def nz(lo,hi,p=1.,ax=1.,ay=1.):
    q=np.hypot(fy*ax,fx*ay); s=np.where((q>=lo)&(q<=hi),1/np.maximum(q,1)**p,0); a=np.fft.ifft2(np.fft.fft2(r.normal(size=(N,N)))*s).real; a-=a.mean(); return a/(a.std()+1e-9)
def ss(a,b,x): t=np.clip((x-a)/(b-a),0,1); return t*t*(3-2*t)
def wg(s): return lambda a:G(a,s,mode='wrap')
def pts(n,rad,soft=1.):
    a=np.zeros((N,N)); a[r.integers(0,N,n),r.integers(0,N,n)]=1; return a
def cracks(n=9,w=1.2):
    im=Image.new('L',(N*3,N*3)); d=ImageDraw.Draw(im)
    for _ in range(n):
        x,y=r.uniform(0,N,2); a=r.uniform(0,6.28); P=[(x,y)]
        for _ in range(r.integers(25,90)): a+=r.normal(0,.38); x+=np.cos(a)*9; y+=np.sin(a)*9; P.append((x,y))
        for ox in range(3):
            for oy in range(3): d.line([(p[0]+ox*N,p[1]+oy*N) for p in P],fill=255,width=2)
    return np.clip(G(np.asarray(im)[N:2*N,N:2*N]/255.,w)*1.6,0,1)
def vor(n,jit=None):
    p=r.uniform(0,N,(n,2)) if jit is None else jit; P=np.concatenate([p+[i*N,j*N] for i in(-1,0,1) for j in(-1,0,1)])
    from scipy.spatial import cKDTree
    y,x=np.mgrid[:N,:N]; d,i=cKDTree(P).query(np.stack([y.ravel(),x.ravel()],-1),k=2); return d[:,0].reshape(N,N),d[:,1].reshape(N,N),(i[:,0]%n).reshape(N,N)
def grid(nx,ny,gap,off=0.):
    y,x=np.mgrid[:N,:N]/N; v=y*ny; row=np.floor(v); u=x*nx+off*(row%2); cu,cv=u%1,v%1; d=np.minimum(np.minimum(cu,1-cu)/nx,np.minimum(cv,1-cv)/ny)*N; idx=(np.floor(u)%nx+row*nx).astype(int); return d,idx,cu,cv
def C(*c): return np.array(c,float)[None,None]
PH=sys.argv[3] if len(sys.argv)>3 else None
def scan(n,rep=1):
    def L(m,sz=N//rep): return np.tile(np.asarray(Image.open(f'{PH}/{n}_{m}_1k.jpg').convert('RGB').resize((sz,sz),Image.LANCZOS),float)/255,(rep,rep,1))
    return L('diff'),L('nor_gl'),L('rough')[...,0],L('disp')[...,0]
# photographed surfaces: layer -> (scan, repeats, how much of the scan's own tone variation, roughness offset). The mean colour stays that of the painted layer, because walls are tinted at runtime
SCAN={0:('painted_plaster_wall',2,1.),3:('corrugated_iron_02',1,1.),4:('concrete_floor_worn_001',1,1.),5:('brick_wall_10',1,.9),8:('clay_roof_tiles_02',1,.9),9:('asphalt_04',1,1.),11:('brown_mud_dry',2,.9),12:('withered_grass',2,.8)}
# drawn patterns that only borrow the photographed grain
GRAIN={1:('plaster_grey_04',2,.55),10:('concrete_floor_worn_001',2,.8)}
def out(i,name,alb,h,rough,scale):
    gx=(np.roll(h,-1,1)-np.roll(h,1,1))*scale; gy=(np.roll(h,-1,0)-np.roll(h,1,0))*scale; q=np.sqrt(gx**2+gy**2+1)
    a=np.dstack([np.clip(alb,0,1),np.clip(rough,.03,1)]); n=np.dstack([-gx/q*.5+.5,gy/q*.5+.5,1/q*.5+.5])
    if PH and i in SCAN:
        f,rep,k=SCAN[i]; D,NR,RO,HT=scan(f,rep); m=alb.reshape(-1,3).mean(0); v=D/D.reshape(-1,3).mean(0); a=np.dstack([np.clip(m*(1+(v-1)*k),0,1),np.clip(RO+(np.mean(rough)-RO.mean())*.6,.05,1)]); n=NR; h=HT
        if i==5: a[...,:3]=np.clip(D*C(1.75,1.5,1.45),0,1)
        if i==8: g=D.mean(2,keepdims=True); a[...,:3]=np.clip((g+(D-g)*.68)*C(1.0,1.02,1.05),0,1)
        if i==12: w=ss(-.9,1.1,nz(1,12,1.2))[...,None]; S=scan('sparse_grass',2)[0]; g=S.mean(2,keepdims=True); a[...,:3]=np.clip((g+(S-g)*.7)*1.45*(1-w)+D*C(.80,.78,.70)*w,0,1)
        if i==3: R=scan('rusty_corrugated_iron')[0]; w=ss(.5,1.7,nz(1,60,1.1)+.35*nz(2,200,.8,1,9))[...,None]*.75; a[...,:3]=a[...,:3]*(1-w)+R*w; a[...,3]=np.clip(a[...,3]+w[...,0]*.35,0,1)
    elif PH and i in GRAIN:
        f,rep,k=GRAIN[i]; D,NR,RO,HT=scan(f,rep); g=D.mean(2); g=g/G(g,60,mode='wrap'); a[...,:3]=np.clip(a[...,:3]*(1+(g-1)*k)[...,None],0,1); a[...,3]=np.clip(a[...,3]+(RO-RO.mean())*k,.05,1); n[...,:2]=np.clip(n[...,:2]+(NR[...,:2]-.5)*k,0,1)
    Image.fromarray((a[...,:3]*255).astype('u1')).save(f'{W}/a{i:02d}.png'); lo,hi=np.percentile(h,[.5,99.5]); H=np.clip((h-lo)/(hi-lo+1e-9),0,1) # height, 1 = surface, for parallax and cavity shading
    Image.fromarray((np.dstack([n[...,0],n[...,1],a[...,3],H])*255).astype('u1')).save(f'{W}/n{i:02d}.png'); print(i,name,round(float(alb.mean()),3))
g3=lambda a:np.repeat(a[...,None],3,2)
# 0 plaster (4 m tile) neutral, tinted at runtime
c=cracks(7,.9); blot=nz(1,9,1.2); fine=nz(60,500,.3); med=nz(8,60,.8); chip=ss(1.75,2.1,nz(3,40,.9)); streak=nz(2,260,.7,1,14)
h=fine*.05+med*.12-c*1.2-chip*1.1; a=.85+blot*.03+med*.016+fine*.012+streak*.022-c*.13; al=g3(a)*C(1,.985,.96); al=al*(1-chip[...,None]*.3)+C(.62,.55,.46)*chip[...,None]*.3
out(0,'plaster',al,h,.86+.04*med+chip*.08,1.5)
# 1 travertine/ashlar base (3 m tile)
d,ix,_,_=grid(4,8,0,.5); j=1-ss(1.,4.5,d); t=r.uniform(-.06,.06,99)[ix]; vein=nz(3,200,.8,7,1); pit=ss(1.7,2.4,nz(40,260,.4,3,1)); a=.76+t+vein*.03-j*.28-pit*.22
out(1,'stone',g3(a)*C(1,.95,.86),-j*2.4-pit*1.4+vein*.1,.72+j*.2,1.2)
# 2 painted metal / wood smooth
m=nz(2,40,1.); ch=ss(1.9,2.3,nz(5,80,.7)); a=.88+m*.03+nz(80,400,.3)*.01-ch*.3; out(2,'paint',g3(a),-ch*.6+nz(20,200,.6)*.08,.5+.08*m+ch*.35,1.)
# 3 corrugated iron with rust (3 m tile)
y,x=np.mgrid[:N,:N]/N; cw=np.sin(x*2*np.pi*36); ru=ss(.1,1.5,nz(1,60,1.1)+.35*nz(2,200,.8,1,9)); a=(.62+.05*cw+nz(2,30,1)*.03)[...,None]*C(1,1,1.01); al=a*(1-ru[...,None]*.8)+C(.43,.24,.13)*(ru[...,None]*.8); seam=(np.abs(y%.5-.02)<.003); al=al*(1-.4*seam[...,None])
out(3,'corrugated',al,cw*2.1-seam*1.5,.45+.45*ru,1.1)
# 4 concrete / roof screed
c=cracks(12); st=nz(1,14,1.2); a=.62+st*.05+nz(50,500,.3)*.025-c*.25; out(4,'concrete',g3(a)*C(1,.98,.94),nz(50,500,.3)*.12+nz(6,50,.8)*.15-c*1.2,.9+st*.03,1.3)
# 5 brick (2 m tile): 8 x 28 courses
d,ix,_,_=grid(8,28,0,.5); mo=1-ss(1.2,3.6,d+nz(30,200,.5)*.5); t=r.uniform(-1,1,(300,2))[ix]; al=C(.56,.27,.18)*(1+.18*t[...,:1])+C(.05,.02,0)*t[...,1:]; al=al*(1+nz(30,400,.4)[...,None]*.05); al=al*(1-mo[...,None])+C(.66,.6,.52)*mo[...,None]
out(5,'brick',al,-mo*2+nz(40,300,.4)*.22,.85+mo*.08,1.2)
# 6 louvre shutter (1 m tile, 22 slats)
v=(y*22)%1; sl=np.where(v<.82,v/.82,0); a=.86-.42*(v>.82)+nz(2,300,.6,8,1)*.02-.12*(1-sl)*.6; out(6,'louvre',g3(a),sl*6,.62+0*a,1.2)
# 7 rolled steel shutter (1 m tile)
v=(y*14)%1; pr=np.sqrt(np.clip(1-(2*v-1)**2,0,1)); ru=ss(1.2,2.1,nz(2,80,.9)); al=g3(.72+.12*pr-.35*(v<.06)+nz(2,30,1)*.03)*(1-ru[...,None]*.4)+C(.42,.27,.17)*ru[...,None]*.4; out(7,'rollshutter',al,pr*7,.5+ru*.3,1.)
# 8 terracotta roof tile (3 m)
u=(x*14)%1; v=(y*9)%1; pr=np.sin(u*np.pi); _,ix,_,_=grid(14,9,0); t=r.uniform(-1,1,200)[ix]; al=C(.60,.31,.2)*(1+.16*t[...,None])*(.72+.3*pr[...,None])*(1-.35*(v[...,None]>.93)); al*=1+nz(3,80,.8)[...,None]*.08; out(8,'tile',al,pr*7+v*4,.86+0*u,.8)
# 9 asphalt (4 m tile): fine worn aggregate, pale stones, pin holes, a few hairlines
d1,d2,i=vor(150000); ag=r.uniform(-1,1,150000)[i]; pale=(ag>.72)*1.; dark=(ag<-.80)*1.; c=cracks(3,.55); a=.335+ag*.022+pale*.075-dark*.085+nz(1,9,1.3)*.012+nz(9,60,1.)*.010-c*.10+nz(200,512,.1)*.010; h=ss(.2,1.6,d2-d1)*.28+ag*.16-dark*.45-c*1.0+nz(4,40,1.)*.10; out(9,'asphalt',g3(a)*C(1.03,1,.955),h,.90+.04*ag-pale*.06,1.1)
# 10 pavement: 25 cm scored cement tiles, 3 m tile; every tile its own tone and a hair out of level, dirt in the joints, chipped corners
d,ix,cu,cv=grid(12,12,0); j=1-ss(1.2,3.0,d); gr=ss(.44,.485,np.maximum(np.abs(cu*3%1-.5),np.abs(cv*3%1-.5))); t=r.uniform(-1,1,200)[ix]; t2=r.uniform(-1,1,200)[ix]; t3=r.uniform(-1,1,200)[ix]; cd=np.hypot(np.minimum(cu,1-cu),np.minimum(cv,1-cv)); chip=ss(.16,.05,cd+nz(6,60,.8)*.03)*(r.uniform(0,1,200)[ix]>.80); c=cracks(4,.6); di=ss(9,1,d)*ss(-.6,1.2,nz(2,20,1.)); tilt=(cu-.5)*t2+(cv-.5)*t3; a=.585+t*.055+nz(1,14,1.2)*.03-j*.24-gr*.055*(1-j)-c*.14-chip*.13-di*.05+nz(120,512,.2)*.014
out(10,'paving',g3(a)*C(1,.965,.905)*(1-di[...,None]*C(.0,.02,.05)),-j*3.0-gr*.75-c*1.0+tilt*2.2+t*.5-chip*2.0+nz(120,500,.2)*.10,.86+.04*nz(1,10,1)-.05*t,1.1)
# 11 highland dirt
d1,d2,i=vor(9000); ag=r.uniform(0,1,9000)[i]; peb=(ag>.86)*ss(0,4,d2-d1); a=.5+nz(1,20,1.1)*.05+nz(60,500,.3)*.03+peb*.1; out(11,'dirt',g3(a)*C(1.05,.86,.66),nz(4,100,.9)*.6+peb*1.5+nz(100,500,.3)*.15,.95+0*a,1.2)
# 12 dry grass
bl=nz(60,500,.2,1,3)+nz(60,500,.2,3,1); dry=ss(-.8,1.2,nz(1,12,1.2)); al=(C(.27,.32,.13)*(1-dry[...,None])+C(.50,.43,.24)*dry[...,None])*(1+bl[...,None]*.14); out(12,'grass',al,bl*.7+nz(5,40,.8)*.6,.95+0*bl,1.2)
# 13 woven fabric / 14 skin-neutral are untextured in-engine
nL=13
for q,sz in(('1k',1024),('512',512),('256',256)):
    for k in 'an':
        F=[]
        for i in range(nL):
            p=f'{W}/{k}{i:02d}.png'
            if sz!=N: p2=f'{W}/{k}{i:02d}_{sz}.png'; Image.open(p).resize((sz,sz),Image.LANCZOS).save(p2); p=p2
            F.append(p)
        args=[TOK,'--t2','--layers',str(nL),'--genmipmap','--assign_oetf','srgb' if k=='a' else 'linear']+(['--encode','etc1s','--clevel','2','--qlevel','200'] if k=='a' else ['--encode','uastc','--uastc_quality','1','--uastc_rdo_l','1.5','--zcmp','18'])+[f'{OUT}city_{k}_{q}.ktx2']+F
        subprocess.Popen(args).wait() if False else None
        open(f'{W}/job_{k}_{q}.sh','w').write(' '.join(args))
