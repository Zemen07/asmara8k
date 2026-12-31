"""Hero cyclist, step 1: body in rest position, 68-bone rig, weights, face and body shapes (MakeHuman base mesh and targets, CC0).
Usage: python 28_hero_rig.py <data 1.3> <data 1.1.1> <work folder> <rider>"""
import sys,os,json,math,numpy as np
A3,A1,WK,WHO=sys.argv[1:5]; H=os.path.dirname(os.path.abspath(__file__)); exec(open(H+'/20_characters.py').read().split('# ---------------------------------------------------------------- the people')[0].replace("D3,D1,OUT=(sys.argv+['','',''])[1:4]","D3,D1=A3,A1"))
s2=lambda *a:[x+'.'+s for s in 'LR' for x in a]
BONES=['root','spine05','spine04','spine03','spine02','spine01','neck01','neck02','neck03','head','eye.L','eye.R']+s2('clavicle','shoulder01','upperarm01','upperarm02','lowerarm01','lowerarm02','wrist',*[f'finger{f}-{k}' for f in range(1,6) for k in range(1,4)])+s2('pelvis','upperleg01','upperleg02','lowerleg01','lowerleg02','foot','toe1-1')
ALIAS={**{f'toe{t}-{k}.{s}':f'toe1-1.{s}' for t in range(1,6) for k in range(1,4) for s in 'LR' if (t,k)!=(1,1)}}
RID=json.load(open(H+'/heroes.json')); V,T,F,FT,G=base(); W,par,JV=weights(len(V)); c={**RID['base'],**RID[WHO]}; v=shape(V,c); J=np.array([v[JV[b]].mean(0) for b in BONES]); b_=np.unique(F[G=='body']); y0=v[b_,1].min(); s=c['h']/(v[b_,1].max()-y0); mv=lambda q:(q-[0,y0,0])*s; v=mv(v); J=mv(J)
EXP=dict(blink=[('eye-left-closure',1),('eye-right-closure',1)],squint=[('eye-left-slit',1),('eye-right-slit',1),('eyebrows-left-down',.35),('eyebrows-right-down',.35)],open=[('mouth-open',.55),('mouth-parling',.35)],strain=[('mouth-retraction',.45),('mouth-parling',.5),('nose-compression',.6),('eyebrows-left-down',.8),('eyebrows-right-down',.8),('nose-left-elevation',.5),('nose-right-elevation',.5),('neck-platysma',.5)],smile=[('mouth-corner-puller',.8),('mouth-parling',.35),('eye-left-slit',.35),('eye-right-slit',.35)],flare=[('nose-left-dilatation',1),('nose-right-dilatation',1)])
E={}
for n,l in EXP.items():
    d=np.zeros_like(v)
    for t,w in l:
        for r,rw in(('african',c['mix']),('caucasian',1-c['mix'])): i,q=target(f'expression/units/{r}/{t}'); d[i]+=q*w*rw*s
    E['x_'+n]=d
np.savez_compressed(f'{WK}/{WHO}_rig.npz',v=v,T=T,F=F,FT=FT,G=G,W=W,par=np.array(par),J=J,bones=np.array(BONES),**E)
json.dump(dict(bones=[b.replace('.','_') for b in BONES],par=[int(x) for x in par],J=J.round(5).tolist(),h=c['h']),open(f'{WK}/{WHO}_rig.json','w')); print(len(BONES),'bones',v[b_].min(0).round(3),v[b_].max(0).round(3),'groups',sorted(set(G))[:40])
