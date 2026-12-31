"""Hero cyclist, step 3: helmet, glasses, straps, shoes, sock and glove shapes. Our own designs, shaped as solids (signed distance fields) and fitted to the rider's head and feet.
Usage: python 30_hero_gear.py <work folder> <rider> <helmet|shoe|soft>"""
import sys,os,json,math,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from hero_lib import *; import bmesh
from mathutils import Vector,bvhtree; from skimage.measure import marching_cubes
WK,WHO,WHAT=sys.argv[1:4]; Z=np.load(f'{WK}/{WHO}_rig.npz'); v,F,G,W,J=Z['v'],Z['F'],Z['G'],Z['W'],Z['J']; ix={b:i for i,b in enumerate(Z['bones'])}; fb=F[G=='body']; bpy.ops.wm.read_factory_settings(use_empty=True); eye=(J[ix['eye.L']]+J[ix['eye.R']])/2; k=(v[np.unique(fb),1].max())/1.8
hv=v[np.unique(fb)]; hd=hv[hv[:,1]>eye[1]-.16]; bt=np.vstack([fb[:,[0,1,2]],fb[:,[0,2,3]]]); tree=bvhtree.BVHTree.FromPolygons(v.tolist(),bt.tolist())
smin=lambda a,b,r:np.minimum(a,b)-np.maximum(r-np.abs(a-b),0)**2/(4*r); smax=lambda a,b,r:-smin(-a,-b,r)
def grid(lo,hi,h): ax=[np.arange(a,b,h) for a,b in zip(lo,hi)]; return np.meshgrid(*ax,indexing='ij'),np.array(lo),h
def iso(D,lo,h): p,f,n,_=marching_cubes(D.astype('f4'),0.); return p*h+lo,f.copy()
def deci(p,f,n,name='d'):
    o=mesh(name,p,f); m=o.modifiers.new('d','DECIMATE'); m.ratio=min(1,n/len(f)); e=o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); e.calc_loop_triangles(); q=np.empty(len(e.vertices)*3,'f4'); e.vertices.foreach_get('co',q); q=q.reshape(-1,3); t=np.array([x.vertices[:] for x in e.loop_triangles]); return np.stack([q[:,0],q[:,2],-q[:,1]],1).astype(float),t
def tube(pts,a,b,up,n=8):
    pts=np.array(pts,float); P=[]; 
    for i in range(len(pts)): d=pts[min(i+1,len(pts)-1)]-pts[max(i-1,0)]; d/=np.linalg.norm(d); u=np.array(up[i] if hasattr(up[0],'__len__') else up,float); u-=d*(u@d); u/=np.linalg.norm(u); w=np.cross(d,u); [P.append(pts[i]+w*math.copysign(abs(math.cos(t))**.5,math.cos(t))*a+u*math.copysign(abs(math.sin(t))**.5,math.sin(t))*b) for t in np.linspace(0,2*np.pi,n,endpoint=False)]
    f=[[i*n+j,(i+1)*n+j,(i+1)*n+(j+1)%n,i*n+(j+1)%n] for i in range(len(pts)-1) for j in range(n)]; f=np.array(f); t=np.vstack([f[:,[0,1,2]],f[:,[0,2,3]]]); P=np.array(P); c=np.cross(P[t[:,1]]-P[t[:,0]],P[t[:,2]]-P[t[:,0]]); cen=np.repeat(pts,n,0)[t].mean(1); s=((P[t].mean(1)-cen)*c).sum(); return P,(t if s>0 else t[:,::-1])
def spline(p,n):
    p=np.array(p,float); t=np.linspace(0,len(p)-1,n); o=[]
    for x in t: i=min(int(x),len(p)-2); f=x-i; a,b,c,d=p[max(i-1,0)],p[i],p[i+1],p[min(i+2,len(p)-1)]; o.append(.5*(2*b+(c-a)*f+(2*a-5*b+4*c-d)*f*f+(3*b-a-3*c+d)*f**3))
    return np.array(o)
out={}
if WHAT=='helmet':
    sk=hd[hd[:,1]>eye[1]+.045]; ear=.09; fr,bk=sk[:,2].max(),hd[(hd[:,1]>eye[1])][:,2].min(); rx=np.abs(sk[:,0]).max(); top=hd[:,1].max(); C=np.array([0,eye[1]+.028,(fr+bk)/2]); hr=np.array([rx,top-C[1],(fr-bk)/2]); print('head radii',hr.round(3))
    (X,Y,Zz),lo,h=grid(C-[.135,.075,.175],C+[.135,.155,.185],.0016); x,y,z=X-C[0],Y-C[1],Zz-C[2]
    def ell(r,e=2.0): q=(np.abs(x/r[0])**e+np.abs(np.where(y>0,y,y*.72)/r[1])**e+np.abs(z/np.where(z<0,r[2]*1.0,r[2]))**e)**(1/e); return (q-1)*np.minimum(np.minimum(r[0],r[1]),r[2])*np.clip(1.0,0,9)
    ro=hr+[.0245,.0280,.0225]; O=ell(ro,2.15); tail=np.clip(-z/ro[2],0,1); O=O+.004*(1-tail)*0-.006*tail**2*np.clip(1-np.abs(y)/.09,0,1); I_=ell(hr+[.0045,.005,.005],2.05)
    rx_=np.abs(x); trim_front=.020; yb=np.where(z>0,.004-.008*(1-np.clip(z/ro[2],0,1))**1.5, -.004-.036*np.clip(-z/ro[2],0,1)**1.3); yb=yb-.0; T_=(yb-y) # below this line there is no helmet
    th=math.radians(16); ax=np.array([0,-math.sin(th),math.cos(th)]); up=np.array([0,math.cos(th),math.sin(th)]); az=z*ax[2]+y*ax[1]; au=y*up[1]+z*up[2]; R_=np.sqrt(x*x+y*y+z*z)+1e-9; L=np.arccos(np.clip(az/R_,-1,1)); phi=np.arctan2(rx_,au); S_=np.sin(L)*R_
    VT=[(0,24,68,.0080,.0095),(.42,20,80,.0085,.0125),(.84,24,84,.0080,.0130),(1.22,36,94,.0065,.0110),(.17,86,118,.0070,.0070),(.56,92,128,.0085,.0070),(.95,98,134,.0085,.0065),(.0,126,146,.0085,.0070),(.42,138,162,.0085,.0070),(.90,138,160,.0070,.0060),(1.28,104,136,.0060,.0060)]
    vent=np.full(X.shape,9.)
    for p,a,b,w0,w1 in VT: a,b=math.radians(a),math.radians(b); t=np.clip((L-a)/(b-a),0,1); w=w0+(w1-w0)*np.sin(np.pi*np.clip(t*.8+.1,0,1)); dl=np.where(L<a,(a-L),np.where(L>b,L-b,0))*R_; dp=(phi-p*(1+.10*(t-.5)))*S_; d=np.sqrt(dp**2+dl**2)-w; vent=np.minimum(vent,d)
    vent=smax(vent,(yb+.0165+.004*np.clip(z/ro[2],0,1))-y,.004)
    shell=smax(O,-I_,.003); shell=smax(shell,T_,.006); D=smax(shell,-vent,.0045); chan=smax(np.abs(vent-.0)-.0,O+.0,.001); rib=smax(smax(O+.0135,-I_,.003),T_,.004); keep=np.minimum(np.abs(((L*R_/.030)%1)-.5)*.030-.0052,9.); br=smax(rib,keep,.002); D=smin(D,br,.0025); groove=np.abs(O-0)+0; line=np.abs(y-yb-.017)-.0008; D=np.maximum(D,-np.maximum(line,-O-.0012)) # shell joint; foam bridges stay visible inside the vents
    p,f=iso(D,lo,h); print('raw',len(f)); hi=deci(p,f,220000,'hi'); lp,lf=deci(hi[0],hi[1],9600,'lo')
    from scipy.ndimage import map_coordinates
    dep=lambda q:-map_coordinates(O,((q-lo)/h).T,order=1,mode='nearest'); yy=lambda q:q[:,1]-C[1]-np.where(q[:,2]-C[2]>0,.004-.008*(1-np.clip((q[:,2]-C[2])/ro[2],0,1))**1.5,-.004-.036*np.clip(-(q[:,2]-C[2])/ro[2],0,1)**1.3)
    ph=lambda q:np.arctan2(np.abs(q[:,0]),(q[:,1]-C[1])*up[1]+(q[:,2]-C[2])*up[2]); at=lambda q:np.stack([dep(q)*100,yy(q)*10,ph(q)],1); out.update(hv=hi[0],hf=hi[1],lv=lp,lf=lf,la=at(lp),ha=at(hi[0]))
    # ---- glasses: one toric lens, a slim half frame, arms that run over the ears
    face=hd[(np.abs(hd[:,1]-eye[1])<.030)&(hd[:,2]>eye[2]-.03)]; zf=max(hd[(np.abs(hd[:,1]-eye[1]-.012)<.012)&(np.abs(hd[:,0])<.014)][:,2].max()+.004,eye[2]+.024); Rl=.083; wz=zf-Rl+.004; LV=[];LF=[]; nu,nv=37,9; A=1.02
    def lens(u,t,off=0): # u -1..1 across, t 0 bottom .. 1 top
        a=u*A; top_=.0185-.007*abs(u)**3; bot=-.0285+.0175*abs(u)**3.2+.0135*math.exp(-(u*A*Rl/.0105)**2*1.0)*1.35; y=bot+(top_-bot)*t; r=Rl+off-1.6*(y-.002)**2; return np.array([math.sin(a)*r,eye[1]+y,wz+math.cos(a)*r*.97-abs(u)**3*.004+y*.10])
    for s_,off in((1,0),(-1,-.0016)):
        b=len(LV); LV+= [lens(-1+2*i/(nu-1),j/(nv-1),off) for i in range(nu) for j in range(nv)]
        for i in range(nu-1):
            for j in range(nv-1): q=[b+i*nv+j,b+(i+1)*nv+j,b+(i+1)*nv+j+1,b+i*nv+j+1]; LF+=[[q[0],q[1],q[2]],[q[0],q[2],q[3]]] if s_>0 else [[q[0],q[2],q[1]],[q[0],q[3],q[2]]]
    out.update(glv=np.array(LV),glf=np.array(LF)); fr_=[]; o0=0; FV=[];FF=[]
    def addt(P,T): FV.append(P); FF.append(T+sum(len(q) for q in FV[:-1]))
    addt(*tube([lens(u,1.0,-.0008)+[0,.0006,0] for u in np.linspace(-1,1,33)],.0021,.0022,(0,1,0))); 
    for sg in(-1,1):
        a=lens(sg,.80,-.001); xe=np.abs(hv[(np.abs(hv[:,1]-eye[1]-.010)<.01)&(np.abs(hv[:,2]-(eye[2]-.075))<.012)&(np.abs(hv[:,0])<.092)][:,0]).max()+.003; pts=spline([a,a+[sg*.0035,.001,-.012],[sg*(xe+.002),eye[1]+.012,eye[2]-.045],[sg*xe,eye[1]+.010,eye[2]-.080],[sg*(xe-.002),eye[1]+.001,eye[2]-.105],[sg*(xe-.004),eye[1]-.014,eye[2]-.118]],26); addt(*tube(pts,.0022,.0013,(1,0,0)))
        n0=lens(sg*.115,.02,-.002); addt(*tube(spline([n0+[0,.014,-.003],n0+[sg*.002,.004,-.006],n0+[sg*.005,-.004,-.007]],8),.0022,.0032,(1,0,0)))
    out.update(frv=np.vstack(FV),frf=np.vstack(FF)); SV=[];SF=[]
    # ---- straps lie on the skin
    def on(p,off=.0016): h_,n,_,_=tree.find_nearest(Vector(p)); h_=np.array(h_); n=np.array(n); return h_+n*off,n
    chin=on([0,eye[1]-.135,eye[2]-.035])[0]
    for sg in(-1,1):
        yo=np.array([sg*.080,eye[1]-.056,eye[2]-.066]); 
        for A0 in([sg*(rx+.002),C[1]+.014,eye[2]-.026],[sg*(rx+.001),C[1]+.002,eye[2]-.140]):
            P0=spline([A0]+([[sg*.090,eye[1]-.004,eye[2]-.128],[sg*.076,eye[1]-.040,eye[2]-.108]] if A0[2]<eye[2]-.08 else [(np.array(A0)+yo)/2+[sg*.004,0,0]])+[yo],20); r=[on(p) for p in P0]; q=np.array([a for a,_ in r]); n=np.array([b for _,b in r]); P_,T_2=tube(q,.0062,.0007,n.tolist(),8); SV.append(P_); SF.append(T_2)
        P0=spline([yo,[sg*.064,eye[1]-.092,eye[2]-.040],[sg*.034,eye[1]-.128,eye[2]-.030],[0,eye[1]-.140,eye[2]-.028]],22); r=[on(p) for p in P0]; q=np.array([a for a,_ in r]); n=np.array([b for _,b in r]); P_,T_2=tube(q,.0062,.0008,n.tolist(),8); SV.append(P_); SF.append(T_2)
        c_,n=on(yo,.003); P_,T_2=tube([c_+[0,.0055,.0],c_-[0,.0055,0]],.0065,.0019,n,10); SV.append(P_); SF.append(T_2)
    c_,n=on([.030,eye[1]-.13,eye[2]-.03],.003); P_,T_2=tube([c_-[.013,-.006,0],c_+[.013,.006,0]],.0085,.003,n,10); SV.append(P_); SF.append(T_2); b=0; o=[]
    for P_,T_2 in zip(SV,SF): o.append(T_2+b); b+=len(P_)
    out.update(stv=np.vstack(SV),stf=np.vstack(o))
if WHAT=='shoe':
    for sd in 'LR':
        s=1 if sd=='L' else -1; a=J[ix['foot.'+sd]]; ft=v[np.unique(fb)]; ft=ft[(ft[:,1]<.09)&(ft[:,0]*s>0)]; t=J[ix['toe1-1.'+sd]]; d=t-a; yw=math.atan2(d[0],d[2]); c_,s_=math.cos(yw),math.sin(yw); loc=lambda q:np.stack([(q[:,0]-a[0])*c_-(q[:,2]-a[2])*s_,q[:,1],(q[:,0]-a[0])*s_+(q[:,2]-a[2])*c_],1); L_=loc(ft); z0,z1=L_[:,2].min(),L_[:,2].max(); 
        zs=np.linspace(z0,z1,26); lo_x=[];hi_x=[];hi_y=[]
        for q in zs: m=L_[np.abs(L_[:,2]-q)<.010]; lo_x.append(m[:,0].min()); hi_x.append(m[:,0].max()); hi_y.append(m[:,1].max())
        sm=lambda q:np.convolve(np.pad(q,2,'edge'),[.1,.2,.4,.2,.1],'valid'); lo_x,hi_x,hi_y=sm(lo_x),sm(hi_x),sm(hi_y)
        (X,Y,Zz),lo,h=grid([L_[:,0].min()-.03,-.028,z0-.030],[L_[:,0].max()+.03,.13,z1+.030],.0015); q=(Zz-z0)/(z1-z0); zi=np.clip(q*25,0,24.999); i=zi.astype(int); g=zi-i; f_=lambda A:A[i]*(1-g)+A[np.minimum(i+1,25)]*g
        xl,xr,yt=f_(lo_x)-.0050,f_(hi_x)+.0050,np.minimum(f_(hi_y),.060+.034*np.clip((.74-q)/.36,0,1))+.0045; yt=np.maximum(yt,.047-.012*np.clip((q-.7)/.35,0,1)); xl=xl-0; cx,w=(xl+xr)/2,(xr-xl)/2; toe_=np.clip((q-.82)/.225,0,1); heel=np.clip((.10-q)/.145,0,1); e=np.sqrt(np.clip(1-np.maximum(toe_,heel)**3.4,0,1)); w=np.maximum(w,.0385*np.clip((q-.55)/.2,0,1))*np.maximum(e,.02); yb=-.004+.010*np.clip((q-.72)/.3,0,1)**2; ytop=yb+(yt-yb)*(.52+.48*e); ym=(yb+ytop)/2-.004; hh=(ytop-yb)/2
        r=((np.abs(X-cx)/w)**2.5+(np.abs(Y-ym)/hh)**2.7)**(1/2.6); B=np.where(e<.16,.01,(r-1)*np.minimum(w,hh))
        an=loc(v[np.unique(fb)][(np.abs(v[np.unique(fb)][:,1]-.095)<.012)&(v[np.unique(fb)][:,0]*s>0)]); ac=(an.min(0)+an.max(0))/2; ar=(an.max(0)-an.min(0))/2; ank=(np.sqrt(((X-ac[0])/(ar[0]+.0042))**2+((Zz-ac[2]+.0)/(ar[2]+.0052))**2)-1)*ar[0]; cuff=smax(ank,np.abs(Y-.052)-.034-.10*np.clip((ac[2]-Zz),-.03,.03)-.0,.006); B=smin(B,cuff,.018); hole=smax(ank+.0062,.066-Y,.004); D=B # snug on the sock: no cavity needed
        sole=np.maximum(np.maximum(np.abs(Y-yb-.0085)-.0007,-B-.0016),.5-e); D=np.maximum(D,-sole); D=np.maximum(D,-np.maximum(np.abs(X-cx-s*.012-.10*(Zz-.05)*0)-.0010,np.maximum(-B-.0014,np.maximum(.03-Y,np.maximum(.045-Zz,Zz-.135))))) # closure line of the upper
        for zz in(.062,.106): ii=int(np.clip((zz-z0)/(z1-z0)*25,0,24)); py=min(hi_y[ii],.060+.034*min(1,max(0,(.74-ii/25)/.36)))+.0062; px=(lo_x[ii]+hi_x[ii])/2-s*.010; n=np.array([-s*.30,.93,.24]); n/=np.linalg.norm(n); u=(X-px)*n[0]+(Y-py)*n[1]+(Zz-zz)*n[2]; rr=np.sqrt(np.maximum((X-px)**2+(Y-py)**2+(Zz-zz)**2-u*u,0)); th=np.arctan2((X-px),(Zz-zz)); dial=smax(rr-.0104,np.abs(u-.001)-.0062,.0018); D=smin(D,dial,.0016)
        cl=smax(smax(np.abs(X-cx)-.016,np.abs(Zz-.105)-.030,.004),np.abs(Y+.006)-.006,.002); D=np.minimum(D,cl)
        p,f=iso(D,lo,h); hi=deci(p,f,90000,'hi'); lp,lf=deci(hi[0],hi[1],3600,'lo'); yy=lambda q:np.interp((q[:,2]-z0)/(z1-z0),[.72,1.02],[-.004,.006])
        def at(q): 
            dd=np.zeros(len(q)); 
            for zz in(.062,.106): ii=int(np.clip((zz-z0)/(z1-z0)*25,0,24)); py=min(hi_y[ii],.060+.034*min(1,max(0,(.74-ii/25)/.36)))+.0062; px=(lo_x[ii]+hi_x[ii])/2-s*.010; dd=np.maximum(dd,1-np.linalg.norm(q-[px,py+.003,zz],axis=1)/.0125)
            return np.stack([(q[:,1]-yy(q))*10,dd,q[:,2]*10],1)
        bk=lambda q:np.stack([q[:,0]*c_+q[:,2]*s_+a[0],q[:,1],-q[:,0]*s_+q[:,2]*c_+a[2]],1); out.update({sd+'hv':bk(hi[0]),sd+'hf':hi[1],sd+'lv':bk(lp),sd+'lf':lf,sd+'la':at(lp)})
np.savez_compressed(f'{WK}/{WHO}_{WHAT}.npz',**out); print(WHAT,{a:b.shape for a,b in out.items() if a.endswith('f')})
