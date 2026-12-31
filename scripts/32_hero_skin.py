"""Hero cyclist, step 5: skin maps. The CC0 skin photograph is regraded to a natural brown, and pores, fine lines, stubble and shine are laid on in true size on the face and limbs.
Nothing that clothing hides is kept in the texture. Usage: python 32_hero_skin.py <data 1.1.1> <work folder> <rider> <out folder> <head|limbs>"""
import sys,os,json,numpy as np; from PIL import Image; from scipy.ndimage import map_coordinates,gaussian_filter,zoom,distance_transform_edt; from scipy.spatial import cKDTree
A1,WK,WHO,OUT,WHAT=sys.argv[1:6]; Q=np.load(f'{WK}/{WHO}_parts.npz'); Z=np.load(f'{WK}/{WHO}_rig.npz'); B=list(Z['bones']); J=Z['J']; j=lambda n:J[B.index(n)]; C=json.load(open(os.path.dirname(os.path.abspath(__file__))+'/heroes.json'))[WHO].get('skin',{}); rng=np.random.default_rng(C.get('seed',7))
src=np.asarray(Image.open(f'{A1}/skins/textures/young_darkskinned_male_diffuse.png').convert('RGB')).astype('f4')/255
if WHAT=='head': w,h=1280,2304; n=src.shape[0]; HU,HV=(.630,1.),(.134,.834); src=src[round((1-HV[1])*n):round((1-HV[0])*n),round(HU[0]*n):]; 
else: w=h=1536
src=np.stack([zoom(src[...,c],(h/src.shape[0],w/src.shape[1]),order=2 if WHAT=='head' else 1)[:h,:w] for c in range(3)],-1); src=np.clip(src,0,1)
p,uv,t=Q[WHAT+'_pos'],Q[WHAT+'_uv'],Q[WHAT+'_idx']; X=np.stack([uv[:,0]*w,(1-uv[:,1])*h],1); P=np.zeros((h,w,3),'f4'); M=np.zeros((h,w),bool); EX=np.load(f'{WK}/{WHO}_parts.npz')
for a in t: # draw where each texel lies on the body
    q=X[a]; x0,y0=np.maximum(np.floor(q.min(0)).astype(int)-1,0); x1,y1=np.minimum(np.ceil(q.max(0)).astype(int)+2,[w,h]); 
    if x1<=x0 or y1<=y0: continue
    gx,gy=np.meshgrid(np.arange(x0,x1)+.5,np.arange(y0,y1)+.5); d=(q[1,1]-q[2,1])*(q[0,0]-q[2,0])+(q[2,0]-q[1,0])*(q[0,1]-q[2,1])
    if abs(d)<1e-9: continue
    l0=((q[1,1]-q[2,1])*(gx-q[2,0])+(q[2,0]-q[1,0])*(gy-q[2,1]))/d; l1=((q[2,1]-q[0,1])*(gx-q[2,0])+(q[0,0]-q[2,0])*(gy-q[2,1]))/d; l2=1-l0-l1; m=(l0>-.02)&(l1>-.02)&(l2>-.02); P[y0:y1,x0:x1][m]=(l0[...,None]*p[a[0]]+l1[...,None]*p[a[1]]+l2[...,None]*p[a[2]])[m]; M[y0:y1,x0:x1]|=m
near=distance_transform_edt(~M,return_indices=True,return_distances=False); P=P[near[0],near[1]]; src=src[near[0],near[1]] # everything outside the visible skin repeats its edge
vol=rng.random((96,96,96)).astype('f4'); 
def nz(f,s=1.,axis=(1,1,1)): v=gaussian_filter(vol,s,mode='wrap'); v=(v-v.mean())/v.std(); c=(P*np.array(axis)*f).reshape(-1,3).T%96; return map_coordinates(v,c,order=1,mode='grid-wrap').reshape(h,w)
S=lambda a,b,x:(lambda q:q*q*(3-2*q))(np.clip((x-a)/(b-a),0,1)); lin=np.where(src<.04045,src/12.92,((src+.055)/1.055)**2.4); L=lin@[.2126,.7152,.0722]; x,y,z=np.abs(P[...,0]),P[...,1],P[...,2]
if WHAT=='head':
    eye=(j('eye.L')+j('eye.R'))/2; ey,ez=eye[1],eye[2]; mp=Q['mouth_pos']; T_=cKDTree(mp); on=T_.query(p)[0]<1e-6; lipv=p[on&(np.abs(p[:,0])<.045)&(p[:,2]>ez-.02)&(p[:,1]<ey-.03)]; lipv=lipv if len(lipv)>6 else p[(np.abs(p[:,0])<.02)&(p[:,1]<ey-.05)]; my=np.median(lipv[:,1]); mw=np.abs(lipv[:,0]).max(); mz=lipv[:,2].max(); print('mouth y',(ey-my).round(4),'half width',mw.round(4))
    hair=S(.030,.012,L)*np.maximum(S(ey+.045,ey+.065,y),S(ez-.055,ez-.075,z)*S(ey-.045,ey-.02,y)); hair=gaussian_filter(np.maximum(hair,S(ey+.085,ey+.10,y)),2)
    lip=S(1,.80,np.sqrt((x/(mw*1.02))**2+((y-my+.001)/(.0125*(1-.35*np.clip(x/mw,0,1)**2)))**2))*S(mz-.034,mz-.022,z)
else: ey=9; hair=lip=np.zeros((h,w)); ez=0;my=0;mz=0;mw=1
face=1-hair; gray=L[...,None]; col=lin+(gray-lin)*.22; tone=C.get('tone',1.62); hair_c=col*.55; col=col*tone; col=col*(1+.045*nz(260,1.6)[...,None])*(1+np.array([.030,.012,.0])*nz(120,2)[...,None]); mol=S(3.3,3.9,nz(420,1.7)); col*=1-.45*mol[...,None]*face[...,None]
ht=np.zeros((h,w)); pore=nz(1500,1.25); fine=nz(2600,1.0); net=nz(900,1.0,(1,.55,1)); R=.50+.03*nz(300,1.5)
if WHAT=='head':
    nose=np.exp(-(x/.022)**2)*S(my+.012,my+.03,y)*S(ey+.02,ey-.005,y)*S(ez-.005,ez+.01,z); chk=np.exp(-((x-.040)/.020)**2-((y-ey+.032)/.022)**2)*S(ez-.05,ez-.02,z); fh=S(ey+.022,ey+.034,y)*S(ey+.09,ey+.06,y)*S(ez-.05,ez-.02,z)
    col*=1+chk[...,None]*np.array([.12,.02,-.02])+nose[...,None]*np.array([.05,-.01,-.02])-fh[...,None]*.08; lc=np.array([.150,.066,.056])*tone/1.62*np.where(y>my,.80,1.12)[...,None]; col=col*(1-lip[...,None]*.72)+lc*lip[...,None]*.72*(L/np.median(L[lip>.5]) if (lip>.5).any() else 1)[...,None]**.5
    # beard shadow: jaw, chin, upper lip, along the edge of the jaw to the ear
    line=my+.004+.030*S(mw,mw+.045,x); be=S(line+.010,line-.004,y)*S(ez-.095,ez-.075,z)*S(ey-.155,ey-.13,y); mus=S(my+.022,my+.014,y)*S(my+.003,my+.008,y)*S(mw+.008,mw-.004,x)*S(mz-.03,mz-.02,z); be=np.clip(np.maximum(be*(1-.55*S(.022,.034,x)*S(my-.01,my,y)),mus)*(1-lip),0,1)*C.get('beard',.65); dots=.6*S(.4,1.3,nz(3300,1.0))+.4*S(.3,1.2,nz(2500,.9)); col*=1-(be*(.24+.50*dots))[...,None]*np.array([1,.97,.94]); ht+=be*dots*1.1e-4
    side=S(ey+.075,ey+.04,y); cur=nz(1300,1.3); hair_c=np.array([.0095,.0085,.008])*(1+.55*np.clip(cur,-1.5,1.8))[...,None]+col*(.10*side*(cur<-.2))[...,None]; edge=np.clip(hair*(1+.35*cur*(hair<.95)),0,1); col=col*(1-edge[...,None])+hair_c*edge[...,None]; ht+=edge*(cur*2.2e-4)
    pk=(.35+.9*nose+.8*chk+.45*fh)*face*(1-lip); ht-=pk*S(.75,1.8,pore)*9e-5; ht+=face*(1-lip)*(fine*.9e-5+net*1.1e-5); ht-=fh*S(.80,1,np.cos((y+.0011*nz(60,2))*2*np.pi/.0125))*7e-5*C.get('lines',.5); ht-=lip*S(.5,1.4,nz(1700,1.2,(1,.12,.4)))*9e-5
    bx=np.clip((x-.013)/.048,0,1); by=ey+.0175+.0050*np.sin(bx*2.1)-.0065*bx**3; bt=.0046*(1-.62*bx)*S(.008,.022,x)*S(.063,.050,x); d=np.abs(y-by)/np.maximum(bt,1e-4); strand=nz(3600,1.0,(1.0,.45,1)); br=np.clip(S(1.25,.25,d+.30*strand),0,1)*S(ez-.06,ez-.035,z)*(bt>.0006)*C.get('brows',.9); col=col*(1-br[...,None]*.80)+np.array([.010,.0085,.0075])*br[...,None]*.80; ht+=br*(1.2+strand)*7e-5; be=np.maximum(be,br)
    R=R+.05-.04*nose-.03*fh-.02*chk-.11*lip+.10*be+.28*edge+.05*S(.9,1.8,pore)*pk; mask=np.maximum(edge,be*.4)
else: ht+=net*2.0e-5+fine*1.2e-5-S(.9,1.9,pore)*4e-5; mask=np.zeros((h,w)); R=R+.02
hp=np.log(L+.004); ht+=np.clip(hp-gaussian_filter(hp,5),-.5,.5)*1.5e-4*(1-hair) # creases already visible in the photograph
du=np.linalg.norm(np.gradient(P,axis=1),axis=-1); dv=np.linalg.norm(np.gradient(P,axis=0),axis=-1); du,dv=[np.clip(gaussian_filter(np.where(d>.003,np.median(d),d),3),4e-5,.002) for d in(du,dv)]; nx=-np.gradient(ht,axis=1)/du; ny=np.gradient(ht,axis=0)/dv; g=np.hypot(nx,ny); c=np.minimum(1,(.55 if WHAT=='head' else .16)/np.maximum(g,1e-6)); nx,ny=nx*c,ny*c; NN=np.stack([nx,ny,np.ones_like(nx)],-1); NN/=np.linalg.norm(NN,axis=-1,keepdims=True)
sr=lambda c:np.where(c<.0031308,c*12.92,1.055*np.clip(c,1e-9,None)**(1/2.4)-.055); sv=lambda a,n,q,s=1:(lambda im:im.resize((round(w*s),round(h*s)),Image.LANCZOS) if s!=1 else im)(Image.fromarray((np.clip(a,0,1)*255+.5).astype('u1'))).save(f'{OUT}/{WHO}_{WHAT}{n}.webp',quality=q,method=4)
sv(sr(np.clip(col,0,1)),'',86); sv(NN*.5+.5,'_n',88); sv(np.stack([R,mask,lip],-1),'_r',84,.5); m=M&(hair<.1); print(WHAT,'mean colour',(sr(col[m].mean(0))*255).round(),'slope',np.abs(nx[M]).mean().round(3),[os.path.getsize(f'{OUT}/{WHO}_{WHAT}{n}.webp')>>10 for n in('','_n','_r')],'KB')
