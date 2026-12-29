"""Build streamed world tiles, route graph, terrain, map GeoJSON and search index from the analysed data."""
import json,os,pickle,gzip,struct,shutil,numpy as np,shapely,rasterio,collections,sys,math
from shapely.geometry import shape,Polygon,LineString,Point,box,MultiPolygon,mapping
from shapely.ops import unary_union
from shapely import STRtree
from scipy.ndimage import gaussian_filter,map_coordinates,minimum_filter
import mapbox_earcut as earcut
from multiprocessing import Pool
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import importlib; an=importlib.import_module('04_analyse'); R=an.R; MX,MY,LON0,LAT0=an.MX,an.MY,an.LON0,an.LAT0
OUT=R+'../public/world/'; T=160; CELL=8; RAD=2000
rng=np.random.default_rng(7)
D=pickle.load(open(R+'work/an.pkl','rb')); B,SG=D['B'],D['S']
# ---------- terrain: Copernicus DSM -> approximate bare earth (30 m), smoothed, resampled to 20 m
z=np.load(R+'raw/dem.npz'); a=z['a'].astype(float); t=z['t']
low=minimum_filter(a,3); g=gaussian_filter(np.minimum(low+1.0,gaussian_filter(a,1.2)),1.8)
HS=20; HN=231; H0=-(HN-1)*HS/2
ax=np.arange(HN)*HS+H0; X,Z=np.meshgrid(ax,ax); lon=LON0+X/MX; lat=LAT0-Z/MY
HT=map_coordinates(g,[(lat-t[5])/t[4]-.5,(lon-t[2])/t[0]-.5],order=3)
i0=(HN-1)//2; BASE=HT[i0,i0]; HT-=BASE
def ht(x,z):
    u=np.clip((np.asarray(x)-H0)/HS,0,HN-1.001); v=np.clip((np.asarray(z)-H0)/HS,0,HN-1.001); i=u.astype(int); j=v.astype(int); u=u-i; v=v-j
    return HT[j,i]*(1-u)*(1-v)+HT[j,i+1]*u*(1-v)+HT[j+1,i]*(1-u)*v+HT[j+1,i+1]*u*v
# ---------- streets
CAP=dict(trunk=(10,5),primary=(9.4,8.5),secondary=(9,5.5),tertiary=(8,4),residential=(7,2.6),unclassified=(7,2.4),service=(4.5,.8),unknown=(4,.6),track=(3,0),footway=(2,0),path=(1.4,0),steps=(2,0),standard_gauge=(3,0))
OVR={}
if os.path.exists(R+'overrides.json'): OVR=json.load(open(R+'overrides.json'))
for s in SG:
    cap,sw=CAP.get(s['cls'],(4,.5)); w0,w1=s['w']; tot=w0+w1
    walk=s['cls'] in('footway','path','steps','standard_gauge')
    if s['name']=='ጎደና ሓርነት': c=OVR.get('harnet_half',9.6)
    elif walk: c=cap
    else: c=min(cap*(.62 if s['oneway'] and s['cls'] not in('primary','trunk') else 1),max(3.0,min(tot,cap+2*sw)-2*min(sw,1.6 if tot>8 else .7)))
    s['c']=c; s['sw']=0 if walk else max(.6,min(sw,max(w0,w1)-c/2)); s['unp']=s['surf'] in('unpaved','dirt','gravel') or s['cls'] in('track','path')
MAIN=[s for s in SG if s['cls']!='standard_gauge' and not s['cls'] in('footway','path','steps')]
allb=unary_union([b['poly'].buffer(.02) for b in B])
def bu(ss,f): return unary_union([s['line'].buffer(f(s),cap_style='round',quad_segs=4) for s in ss]) if ss else Polygon()
paved=bu([s for s in MAIN if not s['unp']],lambda s:s['c']/2); paved=paved.buffer(2.6,quad_segs=4).buffer(-2.6,quad_segs=4).difference(allb).simplify(.06)
dirt=bu([s for s in SG if s['unp']],lambda s:s['c']/2).difference(allb).difference(paved).simplify(.1)
side=bu([s for s in MAIN if not s['unp']],lambda s:s['c']/2+s['sw']); side=side.buffer(1.5,quad_segs=2).buffer(-1.5,quad_segs=2)
foot=bu([s for s in SG if s['cls'] in('footway','steps')],lambda s:s['c']/2)
side=side.union(foot).difference(paved).difference(dirt)
def lay(tn,cl): return [an.tl(shape(f['geometry'])).buffer(0) for f in an.L(tn) if f['properties'].get('class') in cl and f['geometry']['type'] in('Polygon','MultiPolygon')]
circ=Point(0,0).buffer(RAD+T)
park=unary_union(lay('land_use',('park','garden','pitch','cemetery','meadow'))+lay('land',('grassland','grass','wood','forest'))).intersection(circ).difference(paved).difference(side).difference(dirt)
plaza=unary_union(lay('land_use',('plaza','pedestrian'))).difference(paved).difference(dirt); side=side.union(plaza.difference(park))
print('surfaces m2 road',int(paved.area),'walk',int(side.area),'dirt',int(dirt.area),'green',int(park.area))
# crossings (OSM) + Harnet estimated paint
paint=[]
rt=STRtree([s['line'] for s in SG])
def dirn(line,p):
    d=line.project(p); a=line.interpolate(max(0,d-.5)); b=line.interpolate(min(line.length,d+.5)); v=np.array([b.x-a.x,b.y-a.y]); return v/(np.hypot(*v)+1e-9)
def rect(p,v,l,w): 
    n=np.array([-v[1],v[0]]); c=np.array([p[0],p[1]]); return Polygon([c+v*l/2+n*w/2,c+v*l/2-n*w/2,c-v*l/2-n*w/2,c-v*l/2+n*w/2])
for f in an.L('infrastructure'):
    if f['properties'].get('class')=='crossing' and f['geometry']['type']=='Point':
        p=an.tl(shape(f['geometry'])); s=SG[rt.nearest(p)]; v=dirn(s['line'],p); n=np.array([-v[1],v[0]])
        for k in np.arange(-s['c'],s['c'],1.0): paint.append(rect((p.x+n[0]*k,p.y+n[1]*k),v,3.2,.5))
for s in MAIN:
    if s['cls'] in('primary','secondary','trunk','tertiary') and not s['unp'] and s['line'].distance(Point(0,0))<RAD:
        for d in np.arange(3,s['line'].length-2,6.5):
            p=s['line'].interpolate(d); v=dirn(s['line'],p); paint.append(rect((p.x,p.y),v,2.6,.12))
near=lambda g,r:g.intersection(box(-r,-r,r,r))
class Fast:
    def contains(s,p): return len(s.t.query(p,predicate='within'))>0
def subdivide(g,n=24,sz=2200):
    st=2*sz/n; bx=np.array([box(-sz+i*st,-sz+j*st,-sz+i*st+st,-sz+j*st+st) for i in range(n) for j in range(n)],object); shapely.prepare(g)
    o=[]
    for q in shapely.intersection(bx,g):
        o+= [x for x in getattr(q,'geoms',[q]) if x.geom_type=='Polygon' and not x.is_empty]
    return o
class Sub(Fast):
    def __init__(s,g): s.p=np.array(subdivide(g),object); shapely.prepare(s.p); s.t=STRtree(s.p)
    def mask(s,pts): 
        m=np.zeros(len(pts),bool); m[s.t.query(pts,predicate='within')[0]]=True; return m
F_paved=Sub(paved); F_paved6=Sub(paved.buffer(.6,quad_segs=2)); F_pavedm=Sub(paved.buffer(-.6,quad_segs=2)); F_b=Sub(allb); F_b14=Sub(allb.buffer(1.4,quad_segs=2)); F_side=Sub(side)
F_block=[Sub(paved.buffer(1.,quad_segs=2)),Sub(allb.buffer(1.6,quad_segs=2)),Sub(dirt.buffer(.5,quad_segs=2)),F_side]
paint=[p for p in paint if p.length>0]; ptree=STRtree(paint)
# ---------- buildings
bt=STRtree([b['poly'] for b in B]); mt=STRtree([s['line'] for s in MAIN])
def edges(i):
    q=shapely.geometry.polygon.orient(B[i]['poly'].simplify(.18),1); c=np.array(q.exterior.coords)[:-1]
    fl=''
    for k in range(len(c)):
        a,b=c[k],c[(k+1)%len(c)]; d=b-a; L=np.hypot(*d)
        if L<.5: fl+='0'; continue
        n=np.array([d[1],-d[0]])/L; m=(a+b)/2; hit=0
        for u in(.25,.5,.75):
            p=Point(a+d*u+n*.9); hit+=any(j!=i for j in bt.query(p,predicate='intersects'))
        if hit>=2: fl+='0'; continue
        ray=LineString([m+n*.1,m+n*17]); r=[MAIN[j]['line'].intersection(ray) for j in mt.query(ray,predicate='intersects')]; dr=min((x.distance(Point(m)) for x in r if not x.is_empty),default=99)
        db=min((B[j]['poly'].distance(Point(m)) for j in bt.query(ray,predicate='intersects') if j!=i),default=99)
        fl+='2' if dr<db else '1'
    return c,fl
def nm(b):
    d=dict(b['names']); p=b['name'] or ''
    o={k:d[k] for k in('en','ti','ar') if d.get(k)}
    if p:
        import re
        for k,rx in(('ti',r'[\u1200-\u139f]'),('ar',r'[\u0600-\u06ff]'),('en',r'[A-Za-z]')):
            if k not in o:
                w=[x for x in p.replace('/',' ').split() if re.search(rx,x)]
                if w: o[k]=' '.join(w)
        o['p']=p
    return o
def tid(x,z): return int(math.floor(x/T)),int(math.floor(z/T))
tiles=collections.defaultdict(lambda:dict(b=[],t=[],l=[],c=[]))
SUB={0:F_paved,6:Sub(dirt),1:F_side,3:Sub(park)}
PB=[]
for r in getattr(paved.boundary,'geoms',[paved.boundary]):
    c=np.array(r.coords); PB+=[LineString(c[q:q+41]) for q in range(0,len(c)-1,40)]
PBT=STRtree(PB)
def ground(key):
    tx,tz=key; x0,z0=tx*T,tz*T; bx=box(x0,z0,x0+T,z0+T); near=math.hypot(x0+T/2,z0+T/2)<RAD
    P=[];K=[];I=[];n=0
    layers=[(0,paved,0.),(6,dirt,.10),(1,side,.15),(3,park,.17)]
    loc=[(k,unary_union([q.intersection(bx) for q in SUB[k].p[SUB[k].t.query(bx)]]) if len(SUB[k].t.query(bx)) else Polygon(),y) for k,l,y in layers]
    loc=[(k,l.buffer(0),y) for k,l,y in loc]
    rest=bx
    for k,l,y in loc: rest=rest.difference(l)
    loc.append((2,rest,.15))
    cs=np.arange(0,T,CELL); cells=np.array([box(x0+i,z0+j,x0+i+CELL,z0+j+CELL) for i in cs for j in cs],object)
    for k,l,y in loc:
        if l.is_empty: continue
        shapely.prepare(l); full=shapely.contains(l,cells); part=shapely.intersects(l,cells)&~full
        gs=list(cells[full])+[x for q in shapely.intersection(cells[part],l) for x in getattr(q,'geoms',[q]) if x.geom_type=='Polygon' and x.area>.01]
        for q in gs:
            rings=[np.array(q.exterior.coords)[:-1]]+[np.array(r.coords)[:-1] for r in q.interiors]
            v=np.concatenate(rings); e=np.cumsum([len(r) for r in rings]).astype(np.uint32)
            tri=earcut.triangulate_float64(v,e).reshape(-1,3)
            if not len(tri): continue
            A=v[tri[:,1]]-v[tri[:,0]]; C=v[tri[:,2]]-v[tri[:,0]]; f=A[:,0]*C[:,1]-A[:,1]*C[:,0]>0; tri[f]=tri[f][:,[0,2,1]]
            P.append(np.column_stack([v[:,0]-x0,ht(v[:,0],v[:,1])+y,v[:,1]-z0])); K+= [k]*len(v); I.append(tri+n); n+=len(v)
    # kerbs along carriageway boundary
    for r in [PB[j].intersection(bx) for j in PBT.query(bx)]:
        for ln in getattr(r,'geoms',[r]):
            if ln.geom_type!='LineString' or ln.is_empty: continue
            ln=ln.segmentize(CELL); c=np.array(ln.coords); h=ht(c[:,0],c[:,1]); m=len(c)
            for lo,hi in((-.02,.155),):
                P.append(np.column_stack([c[:,0]-x0,h+lo,c[:,1]-z0])); P.append(np.column_stack([c[:,0]-x0,h+hi,c[:,1]-z0])); K+=[5]*(2*m)
                q=np.arange(m-1); I.append(np.concatenate([np.column_stack([n+q,n+q+m,n+q+1]),np.column_stack([n+q+1,n+q+m,n+q+m+1])])); n+=2*m
    for j in ptree.query(bx,predicate='intersects'):
        q=paint[j]
        if not bx.contains(q.centroid) or not F_paved.contains(q.centroid): continue
        c=np.array(q.exterior.coords)[:4]; P.append(np.column_stack([c[:,0]-x0,ht(c[:,0],c[:,1])+.012,c[:,1]-z0])); K+=[7]*4; I.append(np.array([[n,n+1,n+2],[n,n+2,n+3]])); n+=4
    if not n: return key,b'',b'',b'',0,0
    p=np.concatenate(P); p[:,0:3:2]=np.clip(p[:,0:3:2],-20,T+20); i=np.concatenate(I).astype('<u4')
    return key,np.round(p*100).astype('<i2').tobytes(),np.array(K,'u1').tobytes(),i.tobytes(),n,i.size
def main():
    shutil.rmtree(OUT,ignore_errors=True); os.makedirs(OUT+'t')
    with Pool(4) as pool: ed=pool.map(edges,range(len(B)),chunksize=300)
    feats=[]; index=[]; st=collections.Counter()
    for i,(b,(c,fl)) in enumerate(zip(B,ed)):
        ce=b['poly'].representative_point(); r=math.hypot(ce.x,ce.y)
        if r>RAD: continue
        if b['ht']: h,hs=float(b['ht']),1
        elif b['mh']: h,hs=b['mh'],0
        elif b['nf']: h,hs=b['nf']*3.6+.6,1
        else: h,hs=(4.2 if b['poly'].area<250 else 6.),2
        h=max(2.8,h); f=int(b['nf'] or max(1,round((h-.7)/3.75))); st[hs]+=1
        gy=ht(c[:,0],c[:,1]); k=tid(ce.x,ce.y); n=nm(b)
        rec=dict(i=i,p=np.round((c-[k[0]*T,k[1]*T])*100).astype(int).ravel().tolist(),h=round(h,1),f=f,s=b['src'],q=hs,e=fl,g=[round(float(gy.min()),2),round(float(gy.max()),2)],r=round(r))
        cls=b['cls'] or b['sub']
        if cls: rec['c']=cls
        if n: rec['n']=n; index.append(dict(n=n,x=round(ce.x,1),z=round(ce.y,1),k='building',c=cls,b=i,v=1,src=b['rid']))
        if b['src']==0 and b['rid']: rec['o']=b['rid']
        tiles[k]['b'].append(rec)
        feats.append(dict(type='Feature',id=i,properties=dict(h=h,s=b['src'],q=hs,n=n.get('en') or n.get('p') or '',t=n.get('ti') or ''),geometry=dict(type='Polygon',coordinates=[[[round(LON0+x/MX,6),round(LAT0-y/MY,6)] for x,y in np.vstack([c,c[:1]])]])))
    print('height source: measured/tagged/default',st[0],st[1],st[2])
    # vegetation: OSM trees; Harnet palms; NDVI/greenness-driven estimate
    tr=[]
    for f in an.L('land'):
        if f['properties'].get('class')=='tree': p=an.tl(shape(f['geometry'])); tr.append((p.x,p.y,1,0))
        if f['properties'].get('class')=='tree_row':
            l=an.tl(shape(f['geometry'])); tr+=[(l.interpolate(d).x,l.interpolate(d).y,1,0) for d in np.arange(0,l.length,7)]
    hs=[s for s in SG if s['name']=='ጎደና ሓርነት']; hc=unary_union([s['line'].buffer(s['c']/2) for s in hs]).buffer(3).buffer(-3)
    for ln in getattr(hc.buffer(1.1).boundary,'geoms',[hc.buffer(1.1).boundary]):
        for d in np.arange(4,ln.length,OVR.get('palm_step',9.5)):
            p=ln.interpolate(d)
            if not F_paved6.contains(p) and not F_b14.contains(p): tr.append((p.x,p.y,0,1))
    s2=rasterio.open(R+'raw/s2_tci.tif'); im=s2.read().astype(float); inv=~s2.transform
    from pyproj import Transformer; to=Transformer.from_crs(4326,32637,always_xy=True)
    pts=rng.uniform(-RAD,RAD,(60000,2)); pts=pts[np.hypot(*pts.T)<RAD]; ux,uy=to.transform(LON0+pts[:,0]/MX,LAT0-pts[:,1]/MY); cx,cy=inv*(ux,uy)
    px=im[:,np.clip(cy.astype(int),0,im.shape[1]-1),np.clip(cx.astype(int),0,im.shape[2]-1)]; gr=(px[1]-px[0])/(px.sum(0)+1); lum=px.sum(0)/3
    ok=((gr>.004)|((lum<62)&(gr>-.03)))&(rng.random(len(pts))<.55); pp=shapely.points(pts); ok&=~np.any([f.mask(pp) for f in F_block],0)
    for (x,y) in pts[ok]: tr.append((x,y,int(rng.choice([1,2,3,4],p=[.4,.25,.2,.15])),2))
    for x,y,k,s in tr: 
        if math.hypot(x,y)<RAD: tiles[tid(x,y)]['t'].append([round(x-tid(x,y)[0]*T,1),round(y-tid(x,y)[1]*T,1),round(float(ht(x,y))+.15,2),k,s,int(rng.integers(0,255))])
    print('trees',collections.Counter((t[2],t[3]) for t in tr))
    # lamps & parked cars
    lamps=[]
    for s in MAIN:
        r=s['line'].distance(Point(0,0))
        if s['unp'] or r>RAD: continue
        big=s['cls'] in('primary','secondary','trunk'); har=s['name']=='ጎደና ሓርነት'
        if s['line'].length>16 and s['cls']!='service' :
            for q,d in enumerate(np.arange(9,s['line'].length-5,30 if big else 38)):
                p=s['line'].interpolate(d); v=dirn(s['line'],p); n=np.array([-v[1],v[0]])
                for sg in((1,-1) if big or q%2 else (-1,)):
                    m=np.array([p.x,p.y])+n*sg*(s['c']/2+.55)
                    
                    if not F_paved.contains(Point(m)) and not F_b.contains(Point(m)): lamps.append((m[0],m[1],-n[0]*sg,-n[1]*sg,1 if big else 0))
        if s['cls'] in('residential','tertiary','primary','secondary') and s['c']>5 and r<1100:
            for d in np.arange(12,s['line'].length-12,6.2):
                if rng.random()<(.42 if r<600 else .2):
                    p=s['line'].interpolate(d); v=dirn(s['line'],p); n=np.array([-v[1],v[0]]); sg=1 if s['oneway'] else rng.choice([-1,1])
                    if s['oneway']: sg=min((1,-1),key=lambda q:side.distance(Point(p.x+n[0]*q*(s['c']/2),p.y+n[1]*q*(s['c']/2))))
                    m=np.array([p.x,p.y])+n*sg*(s['c']/2-1.05)
                    if F_pavedm.contains(Point(m)): tiles[tid(*m)]['c'].append([round(m[0]-tid(*m)[0]*T,2),round(m[1]-tid(*m)[1]*T,2),round(float(ht(*m)),2),round(math.atan2(v[0],v[1])+(math.pi if rng.random()<.35 else 0),3),int(rng.integers(0,255))])
    for x,y,a_,b_,k in lamps: tiles[tid(x,y)]['l'].append([round(x-tid(x,y)[0]*T,2),round(y-tid(x,y)[1]*T,2),round(float(ht(x,y))+.15,2),round(math.atan2(a_,b_),3),k])
    print('lamps',len(lamps),'parked',sum(len(t['c']) for t in tiles.values()))
    n=int(RAD//T)+2; keys=[(i,j) for i in range(-n,n) for j in range(-n,n) if math.hypot((i+.5)*T,(j+.5)*T)<RAD+T]
    man=[]; tot=0
    with Pool(4) as pool:
        for key,p,k,i,nv,ni in pool.imap_unordered(ground,keys,chunksize=4):
            q=tiles.get(key) or dict(b=[],t=[],l=[],c=[]); js=json.dumps(q,ensure_ascii=False,separators=(',',':')).encode(); js+=b' '*(-len(js)%4); pad=b'\0'*(-(len(p)+len(k))%4)
            d=gzip.compress(struct.pack('<3I',len(js),nv,ni)+js+p+k+pad+i,9); open(OUT+f't/{key[0]}_{key[1]}.bin','wb').write(d); tot+=len(d); man.append(key)
    print('tiles',len(man),'MB',tot/1e6)
    # terrain
    (np.round(HT*100).astype('<i2')).tofile(OUT+'height.bin')
    # graph
    node={}; N=[]; E=[]; names=[]; ni={}
    def nid(c,k=None):
        k=k or (round(c[0],2),round(c[1],2))
        if k not in node: node[k]=len(N); N.append([round(c[0],1),round(c[1],1)])
        return node[k]
    cn={c[0]:0 for s in SG for c in s['conn']}
    ccount=collections.Counter(c[0] for s in SG for c in s['conn'])
    for s in SG:
        if s['cls']=='standard_gauge': continue
        l=s['line']; at={float(a_):c for c,a_ in s['conn'] if ccount[c]>1 or a_ in(0,1)}; ats=sorted({0.,1.}|set(at))
        key=s['name'] or ''
        if key not in ni: ni[key]=len(names); names.append(dict(p=key,**{k:v for k,v in s['names'].items() if k in('en','ti','ar')}))
        for u,v in zip(ats,ats[1:]):
            if v-u<1e-6: continue
            q=shapely.ops.substring(l,u,v,normalized=True); c=np.array(q.coords)
            if q.length<.05: continue
            E.append([nid(c[0],at.get(u)),nid(c[-1],at.get(v)),round(q.length,1),ni[key],['trunk','primary','secondary','tertiary','residential','unclassified','service','footway','path','steps','track','unknown'].index(s['cls']) if s['cls'] in('trunk','primary','secondary','tertiary','residential','unclassified','service','footway','path','steps','track') else 11,1 if s['oneway'] else 0,round(s['c'],1),np.round(c[1:-1],1).ravel().tolist()])
    json.dump(dict(n=N,e=E,s=names),open(OUT+'graph.json','w'),ensure_ascii=False,separators=(',',':')); print('graph',len(N),len(E),len(names))
    # streets into index
    for k,nn in enumerate(names):
        if not nn['p']: continue
        es=[e for e in E if e[3]==k]; b=min(es,key=lambda e:math.hypot(*N[e[0]])); o={a_:v for a_,v in nn.items()}
        if 'ti' not in o and any('\u1200'<=ch<='\u139f' for ch in o['p']): o['ti']=o['p']
        index.append(dict(n=o,x=N[b[0]][0],z=N[b[0]][1],k='street',v=1,len=round(sum(e[2] for e in es))))
    if os.path.exists(R+'curated.json'): index+=json.load(open(R+'curated.json'))
    json.dump(index,open(OUT+'index.json','w'),ensure_ascii=False,separators=(',',':')); print('index',len(index))
    fc=lambda f:dict(type='FeatureCollection',features=f)
    json.dump(fc(feats),open(OUT+'buildings.json','w'),ensure_ascii=False,separators=(',',':'))
    json.dump(fc([dict(type='Feature',properties=dict(c=s['cls'],w=round(s['c'],1),n=s['names'].get('en') or s['name'] or '',t=s['names'].get('ti') or s['name'] or '',a=s['names'].get('ar') or ''),geometry=dict(type='LineString',coordinates=[[round(LON0+x/MX,6),round(LAT0-y/MY,6)] for x,y in s['line'].coords])) for s in SG]),open(OUT+'roads.json','w'),ensure_ascii=False,separators=(',',':'))
    json.dump(fc([dict(type='Feature',properties={},geometry=mapping(shapely.transform(park.simplify(.5),lambda c:np.round(np.column_stack([LON0+c[:,0]/MX,LAT0-c[:,1]/MY]),6))))]),open(OUT+'green.json','w'))
    # satellite layer (10 m native, resampled to lon/lat)
    from rasterio.warp import reproject,Resampling; from rasterio.transform import from_bounds
    from PIL import Image
    ex=2300; bb=(LON0-ex/MX,LAT0-ex/MY,LON0+ex/MX,LAT0+ex/MY); o=np.zeros((3,1536,1536),'uint8')
    reproject(im.astype('uint8'),o,src_transform=s2.transform,src_crs=s2.crs,dst_transform=from_bounds(*bb,1536,1536),dst_crs='EPSG:4326',resampling=Resampling.cubic)
    Image.fromarray(np.moveaxis(o,0,2)).save(OUT+'sentinel.jpg',quality=88)
    json.dump(dict(lon0=LON0,lat0=LAT0,mx=MX,my=MY,tile=T,radius=RAD,base=round(float(BASE),2),height=dict(n=HN,step=HS,origin=H0),tiles=man,sat=dict(half=ex)),open(OUT+'manifest.json','w'))
    os.system(f'du -sh {OUT}; ls -laS {OUT} | head -12')
if __name__=='__main__': main()
