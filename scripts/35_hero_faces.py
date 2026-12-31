"""Hero cyclist, step 8: one face for every rider. All share the topology of the first rider, so a face is only the difference: moved points and turned normals.
The people are invented. Nothing here is measured from, or meant to resemble, the athlete whose name the rider carries.
Usage: python 35_hero_faces.py <data 1.3> <data 1.1.1> <work folder> <out.npz>"""
import sys,os,json,numpy as np; from scipy.spatial import cKDTree
A3,A1,WK,OUT=sys.argv[1:5]; H=os.path.dirname(os.path.abspath(__file__)); exec(open(H+'/20_characters.py').read().split('# ---------------------------------------------------------------- the people')[0].replace("D3,D1,OUT=(sys.argv+['','',''])[1:4]","D3,D1=A3,A1").replace('import bpy','') if False else open(H+'/20_characters.py').read().split('# ---------------------------------------------------------------- the people')[0].replace("D3,D1,OUT=(sys.argv+['','',''])[1:4]","D3,D1=A3,A1"))
RID=json.load(open(H+'/heroes.json')); FC=json.load(open(H+'/hero_faces.json')); Z=np.load(f'{WK}/alpha_rig.npz'); va,F,G,J=Z['v'],Z['F'],Z['G'],Z['J']; B=list(Z['bones']); P=np.load(f'{WK}/alpha_parts.npz'); V=base()[0]
c0={**RID['base'],**RID['alpha']}; q0=shape(V,c0); s=np.linalg.norm(va[0]-va[5000])/np.linalg.norm(q0[0]-q0[5000]); fb=F[G=='body']; tr=np.vstack([fb[:,[0,1,2]],fb[:,[0,2,3]]]); eye=(J[B.index('eye.L')]+J[B.index('eye.R')])/2
def vn(x): n=np.zeros_like(x); a=np.cross(x[tr[:,1]]-x[tr[:,0]],x[tr[:,2]]-x[tr[:,0]]); [np.add.at(n,tr[:,i],a) for i in range(3)]; return n/np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-12)
N0=vn(va); y=va[:,1]-eye[1]; z=va[:,2]-eye[2]; sm=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
# the skull under the helmet and the neck in the collar stay as they are, so that both keep fitting
w=(1-sm(.026,.050,y+.25*np.clip(-z-.05,0,1)))*sm(-.180,-.135,y+.30*np.clip(-z-.03,0,.12)); w*=1-.75*sm(.075,.12,-z); eb=[np.unique(F[G==g]) for g in('helper-l-eye','helper-r-eye')]; ids=np.unique(fb); hd=ids[(y[ids]>-.21)&(y[ids]<.16)&(np.abs(va[ids,0])<.13)]; kt=cKDTree(va[hd]); O={}
for who,c in FC.items():
    if who[0]=='_': continue
    f=dict(c0); f['mix']=c.get('mix',.55); f['age']=c.get('age',26); f['weight']=c.get('weight',-.55); base_={k:v for k,v in c0['face'].items() if k.split('/')[0]=='armslegs'}; f['face']={**base_,**{k:x*1.7 for k,x in c['face'].items()}}; d=(shape(V,f)-q0)*s; e=np.mean([d[i].mean(0) for i in eb],0); d=(d-[0,e[1],e[2]]); d*=w[:,None]; v=va+d; dn=vn(v)-N0
    for p in('head','mouth','lash','teeth','strap','eye','lens','frame'):
        x=P[p+'_pos']
        if p in('lens','frame'): m=hd[(np.abs(va[hd,0])<.012)&(np.abs(y[hd]-.002)<.012)&(z[hd]>-.02)]; a=np.repeat(d[m].mean(0)[None]*[0,1,1],len(x),0); near=np.abs(x[:,0])/.07; a*=(1-np.clip(near,0,1)*.6)[:,None]; b=a*0
        elif p=='eye': a=np.where(x[:,:1]>0,d[eb[0]].mean(0),d[eb[1]].mean(0)); b=a*0
        else:
            D,i=kt.query(x,k=1 if p in('head','mouth') else 6); i=hd[i]
            if i.ndim==1: a,b=d[i],dn[i]
            else: q=1/(D+1e-4)**2; q/=q.sum(1,keepdims=True); a=(d[i]*q[...,None]).sum(1); b=a*0
        O[f'{who}.{p}']=np.c_[a,b].astype('f4')
    print(who,'largest shift',(np.abs(d[hd]).max()*1000).round(1),'mm, mean over the face',(np.linalg.norm(d[hd],axis=1)[w[hd]>.5].mean()*1000).round(2))
for p in('head','mouth','lash','teeth','strap','eye','lens','frame'): O['pos.'+p]=P[p+'_pos'].astype('f4')
import struct
with open(OUT,'wb') as h: # plain container: json line, then floats
    head={};o=0
    for k,a in O.items(): head[k]=[o,a.shape[0],a.shape[1]]; o+=a.size
    h.write((json.dumps(head)+'\n').encode()); [h.write(a.astype('<f4').tobytes()) for a in O.values()]
