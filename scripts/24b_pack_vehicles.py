"""Collects the vehicles into one GLB and writes cockpit positions. Usage: python 24b_pack_vehicles.py <npz dir> <old vehicles.glb with the bicycles> <out.glb>"""
import numpy as np,json,struct,sys,os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from glb import write_glb
D,OLD,OUT=sys.argv[1:4]; M={}; PIT={}
for n in('sedan','taxi','seicento','beetle','pickup','minibus','coaster','bus','bluebus'):
    z=np.load(f'{D}/{n}.npz'); q=lambda a:dict(pos=z[a+'p'],nrm=z[a+'n'],col=z[a+'c'],idx=z[a+'i'],extra=dict(_LIMB=z[a+'k'].astype(float))); M[n]=q('n'); M[n+'_glass']=q('g'); M[n+'_far']=q('f'); M[n+'_low']=q('l')
    w=M[n]; k=z['nk']==9; r=np.full(len(k),-1); r[k]=np.arange(k.sum()); f=w['idx'][k[w['idx']].all(1)]; p=json.load(open(f'{D}/{n}.json')); PIT[n]={a:np.round(b,4).tolist() for a,b in p.items()}; x,y,zz,t=p['wheel']; c,s=np.cos(-t),np.sin(-t); R=np.array([[1,0,0],[0,c,-s],[0,s,c]]); M[n+'_wheel']=dict(pos=(w['pos'][k]-[x,y,zz])@R.T,nrm=w['nrm'][k]@R.T,col=w['col'][k],idx=r[f])
b=open(OLD,'rb').read(); jl=struct.unpack('<I',b[12:16])[0]; j=json.loads(b[20:20+jl]); B=b[28+jl:]
for m in j['meshes']:
    if m['name'] not in('bicycle','roadbike'): continue
    def ac(i): a=j['accessors'][i]; v=j['bufferViews'][a['bufferView']]; k={'SCALAR':1,'VEC3':3,'VEC4':4}[a['type']]; return np.frombuffer(B,{5126:'<f4',5125:'<u4'}[a['componentType']],a['count']*k,v['byteOffset']+a.get('byteOffset',0)).reshape(-1,k)
    p=m['primitives'][0]; a=p['attributes']; M[m['name']]=dict(pos=ac(a['POSITION']),nrm=ac(a['NORMAL']),col=ac(a['COLOR_0']),idx=ac(p['indices']).reshape(-1,3),extra=dict(_LIMB=ac(a['_LIMB']).ravel()))
write_glb(OUT,M); json.dump(PIT,open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'../src/data/pits.json'),'w')); print(len(M),os.path.getsize(OUT)>>10,'KB')
