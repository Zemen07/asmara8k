"""Skins (tone, beard, cropped hair), garments (logos removed, neutral cloth that can be tinted), hair, eyes. Usage: python 21_people_textures.py <mh 1.3 data> <mh 1.1.1 data> public/people"""
import sys,os,glob,numpy as np,cv2
from scipy import ndimage as ni
from multiprocessing import Pool
A=sys.argv; exec(open(os.path.dirname(os.path.abspath(__file__))+'/20_characters.py').read().split("if __name__")[0]); OUT=A[3]
lin=lambda c:np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4); srgb=lambda c:np.where(c<=.0031308,c*12.92,1.055*np.maximum(c,1e-6)**(1/2.4)-.055)
def rd(p): return cv2.imread(p,cv2.IMREAD_UNCHANGED).astype(np.float32)/255
def wr(n,im,q=84): os.makedirs(OUT,exist_ok=True); cv2.imwrite(f'{OUT}/{n}.webp',(np.clip(im,0,1)*255+.5).astype('u1'),[cv2.IMWRITE_WEBP_QUALITY,q])
def raster(T,FT,val,S):
    """paint per-corner values into texture space; returns image and coverage"""
    k=val.shape[-1]; o=np.zeros((S,S,k),np.float32); m=np.zeros((S,S),bool)
    for q in((0,1,2),(0,2,3)):
        for t,v in zip(T[FT[:,q]]*[S,-S]+[0,S],val[:,q]):
            lo=np.floor(t.min(0)).astype(int); hi=np.ceil(t.max(0)).astype(int)+1; lo=np.clip(lo,0,S-1); hi=np.clip(hi,1,S); d=(t[1,1]-t[2,1])*(t[0,0]-t[2,0])+(t[2,0]-t[1,0])*(t[0,1]-t[2,1])
            if abs(d)<1e-9: continue
            gx,gy=np.meshgrid(np.arange(lo[0],hi[0])+.5,np.arange(lo[1],hi[1])+.5); a=((t[1,1]-t[2,1])*(gx-t[2,0])+(t[2,0]-t[1,0])*(gy-t[2,1]))/d; b=((t[2,1]-t[0,1])*(gx-t[2,0])+(t[0,0]-t[2,0])*(gy-t[2,1]))/d; c=1-a-b; s=(a>-.02)&(b>-.02)&(c>-.02)
            y,x=np.nonzero(s); o[y+lo[1],x+lo[0]]=(a[s][:,None]*v[0]+b[s][:,None]*v[1]+c[s][:,None]*v[2]); m[y+lo[1],x+lo[0]]=True
    return o,m
def bleed(im,m): i=ni.distance_transform_edt(~m,return_distances=False,return_indices=True); return im[i[0],i[1]]
ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
TONE=dict(youth=(.235,.118,.066),casual=(.205,.098,.054),worker=(.150,.070,.040),jacket=(.225,.112,.062),suit=(.185,.088,.049),elder_m=(.240,.125,.074),modern_w=(.265,.138,.079),braid=(.185,.086,.048),zuria=(.245,.124,.070),elder_w=(.215,.108,.062))
def skin(n):
    c=C[n]; S=2048; im=rd(f"{D1}/skins/textures/{SKINS[c['skin']]}_diffuse.png")[...,:3]; im=cv2.resize(im,(S,S),interpolation=cv2.INTER_AREA); V,T,F,FT,G=B; b=G=='body'; P,m=raster(T,FT[b],V[F[b]],S); im=bleed(im,m); L=lin(im[...,::-1]); x,y,z=np.abs(P[...,0]),P[...,1],P[...,2]
    face=m&(y>6.5)&(y<7.6)&(z>1.0)&(x<.6); mean=np.median(L[face],0); t=np.array(TONE[n]); lum=L@np.array([.3,.6,.1]); hair=m&(y>6.2); hm=1-ss(.012,.045,lum)              # painted hair
    hm=np.where(hair&(y>7.0),hm,0); g=t/mean; O=L*g; K=(L/mean)@np.array([.3,.6,.1]); O=t*(np.clip(K,0,3)[...,None]**1.05)*.7+O*.3                                                      # even out the hue, keep the detail
    lips=np.exp(-((x/.31)**4+((y-6.70)/.12)**4))*(z>1.1); O=O*(1-lips[...,None]*.55)+lips[...,None]*.55*np.array(((.150,.062,.050),(.215,.070,.060))[c['f']])*np.clip(K,.4,1.8)[...,None]
    rng=np.random.default_rng(abs(hash(n))%999 if False else len(n)*7); fine=rng.random((S,S)).astype(np.float32); fine=cv2.GaussianBlur(fine,(0,0),.7); fine=(fine-fine.mean())/fine.std()
    O*=1+.035*fine[...,None]; bl=cv2.GaussianBlur(rng.random((S//32,S//32)).astype(np.float32),(0,0),1.2); bl=cv2.resize((bl-bl.mean())/bl.std(),(S,S),interpolation=cv2.INTER_CUBIC); O*=1+.05*bl[...,None]
    k=c.get('beard',0)
    if k:
        edge=y+.035*bl; cheek=ss(.10,-.06,edge-(7.16-(z-.55)*.46)); low=ss(5.98,6.14,edge); e=cheek*low*ss(.25,.55,z)*(1-lips); e*=1-.75*np.exp(-(((x)/.34)**2+((y-6.90)/.10)**2)); mo=ss(.36,.24,x)*ss(6.79,6.82,y)*ss(6.97,6.90,y)*(z>1.2); e=np.maximum(e*(1.0 if k>.5 else ss(.42,.2,x)),mo); s=np.clip(e*k*(.72+.34*fine),0,.62 if c.get('grey') else .93)[...,None]; col=np.array((.30,.285,.265) if c.get('grey') else (.016,.011,.009)); O=O*(1-s)+col*s
    if c.get('crop') and not c.get('grey'): hh=np.clip(hm*1.25,0,.95)[...,None]; O=O*(1-hh)+hh*np.array((.017,.013,.011))*(1+.55*fine[...,None])
    if c.get('grey'): hh=hm[...,None]*c['grey']; O=O*(1-hh)+hh*np.array((.27,.26,.25))*(1+.35*fine[...,None])
    keep=(y>4.55)|(x>2.2)|(y<-6.2); keep|=~m; soft=cv2.GaussianBlur((~keep).astype(np.float32),(0,0),9)[...,None]; O=O*(1-soft)+t*.95*soft                                                 # covered skin is plain
    wr('skin_'+n,srgb(O)[...,::-1],82); return n
def cloth(n):
    p=f'{D1}/clothes/{n}'; f=glob.glob(p+'/*_diffuse.png') or [p+'/materials/fedora_texture.png']; im=rd(f[0])[...,:3]; g=clo(sorted(glob.glob(p+'/*.mhclo'))[0]); S=2048; im=cv2.resize(im,(S,S)); _,m=raster(g['T'],g['FT'],np.zeros((*g['FT'].shape,1),np.float32),S); hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV); H,Sa,Va=hsv[...,0],hsv[...,1],hsv[...,2]
    if n in('male_casualsuit04','female_casualsuit01','male_casualsuit02'):
        x=g['T']; q=islands(g['F'],len(g['i'])); yv=B[0][g['i'][:,0]][:,1]; hi=np.array([yv[q==q[f[0]]].max()>4.2 for f in g['F']]); up=raster(x,g['FT'][hi],np.zeros((hi.sum(),4,1),np.float32),S)[1]
        org=up&(H<45)&(Sa>.35); gr=up&(Sa<.45)&m&(Va>.45); M=org.astype('u1'); lab,k=ni.label(ni.binary_dilation(gr|org,iterations=3))
        for i,s in enumerate(ni.find_objects(lab)):
            h,w=s[0].stop-s[0].start,s[1].stop-s[1].start
            if 120<h<520 and 120<w<520 and .7<h/w<1.4: cy,cx=(s[0].stop+s[0].start)//2,(s[1].stop+s[1].start)//2; cv2.circle(M,(cx,cy),int(max(h,w)/2)+10,1,-1)
        M=cv2.dilate(M,np.ones((9,9))); sh=up&m; med=np.median(im[sh&(M==0)&(Va<.8)],0); det=im.mean(2)/max(med.mean(),.01); hole=M>0; blur=cv2.GaussianBlur(np.where(hole|~sh,0,det),(0,0),130)/np.maximum(cv2.GaussianBlur((~hole&sh).astype(np.float32),(0,0),130),1e-3); rng=np.random.default_rng(4); weave=cv2.GaussianBlur(rng.random((S,S)).astype(np.float32),(0,0),1.1); weave=1+(weave-weave.mean())/weave.std()*.03; det=np.where(hole,blur*weave,det); im=np.where(sh[...,None],np.clip(det,.3,1.35)[...,None]*.72,im)
    im=bleed(im,m); wr(n,cv2.resize(im,(1024,1024),interpolation=cv2.INTER_AREA)); q=glob.glob(p+'/*_normal.png')+glob.glob(p+'/materials/*_normal.png')
    if q: k=rd(q[0])[...,:3]; k=cv2.resize(k,(1024,1024),interpolation=cv2.INTER_AREA); wr(n+'_n',k,88)
    return n
def misc(_):
    for h in {c['hair'] for c in C.values()}:
        im=cv2.resize(rd(glob.glob(f'{D1}/hair/{h}/*diffuse.png')[0]),(1024,1024),interpolation=cv2.INTER_AREA); l=im[...,:3].mean(2); l=l/max(l[im[...,3]>.5].mean(),.01)
        im[...,:3]=np.clip(l,0,2.4)[...,None]*np.array((.075,.080,.092)); wr('hair_'+h,im,80)
    for b in {c['brow'] for c in C.values()}: im=cv2.resize(rd(glob.glob(f'{D1}/eyebrows/eyebrow{b:03d}/*.png')[0]),(512,512),interpolation=cv2.INTER_AREA); im[...,:3]=im[...,:3]*.35+.015; wr(f'brow_{b}',im,80)
    for l in(1,2): wr(f'lash_{l}',cv2.resize(rd(glob.glob(f'{D1}/eyelashes/eyelashes0{l}/*.png')[0]),(256,256),interpolation=cv2.INTER_AREA),80)
    e=rd(f'{D1}/eyes/materials/brown_eye.png'); e[...,:3]*=np.where(e[...,:3].mean(2,keepdims=True)>.55,.80,.85); wr('eye',cv2.resize(e,(512,512),interpolation=cv2.INTER_AREA),86); wr('teeth',cv2.resize(rd(f'{D1}/teeth/materials/teeth.png')[...,:3],(256,256),interpolation=cv2.INTER_AREA)); return 'misc'
if __name__=='__main__':
    J=[(skin,n) for n in C]+[(cloth,w) for w in sorted({w for c in C.values() for w in c['wear']}|{'fedora01'})]+[(misc,0)]
    with Pool(4) as p: print([r.get() for r in [p.apply_async(f,(a,)) for f,a in J]])
