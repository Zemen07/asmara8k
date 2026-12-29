"""Derive per-building heights / facade flags and per-street measured widths. Output: data/work/*.pkl"""
import json,os,pickle,numpy as np,rasterio,shapely,collections
from shapely.geometry import shape,Polygon,LineString,Point
from shapely import STRtree
from rasterio.features import rasterize
from pyproj import Transformer
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'../data/'); os.makedirs(R+'work',exist_ok=True)
LON0,LAT0=38.94028,15.33667; MX,MY=111320*np.cos(np.radians(LAT0))*1.00113,110651.0   # metres per degree at 15.34N
RAD=2050
def loc(c): c=np.asarray(c,float)[...,:2]; return np.stack([(c[...,0]-LON0)*MX,-(c[...,1]-LAT0)*MY],-1)   # x east, z south
def L(t): return json.load(open(R+f'raw/{t}.geojson'))['features']
def tl(g): return shapely.transform(g,loc)
def main():
    hr=rasterio.open(R+'raw/ob_heights.tif'); H=hr.read(2); P=hr.read(3); to=Transformer.from_crs(4326,32637,always_xy=True)
    B=[]
    for f in L('building'):
        g=shape(f['geometry'])
        for part in (g.geoms if g.geom_type=='MultiPolygon' else [g]):
            q=tl(part); 
            if not q.is_valid: q=q.buffer(0)
            if q.geom_type!='Polygon' or q.area<8 or np.hypot(q.centroid.x,q.centroid.y)>RAD: continue
            p=f['properties']; n=p.get('names') or {}
            s0=p['sources'][0]
            B.append(dict(poly=q,ll=part,src={'OpenStreetMap':0,'Google Open Buildings':1}.get(s0['dataset'],2),rid=s0.get('record_id'),
              name=n.get('primary'),names=dict(n.get('common') or []),cls=p.get('class'),sub=p.get('subtype'),nf=p.get('num_floors'),ht=p.get('height')))
    # drop ML footprints mostly covered by an OSM footprint
    tr=STRtree([b['poly'] for b in B]); drop=set()
    for i,b in enumerate(B):
        for j in tr.query(b['poly'],predicate='intersects'):
            if j<=i: continue
            c=B[j]; a=b['poly'].intersection(c['poly']).area
            if a>.35*min(b['poly'].area,c['poly'].area):
                k=i if (b['src'],-b['poly'].area)>(c['src'],-c['poly'].area) else j
                if not B[k]['name'] and not B[k]['ht']: drop.add(k)
    B=[b for i,b in enumerate(B) if i not in drop]; print('buildings',len(B),'dropped dup',len(drop))
    # heights
    def utm(c): x,y=to.transform(c[:,0],c[:,1]); return np.stack([x,y],-1)
    U=[shapely.transform(b['ll'],utm) for b in B]
    lab=rasterize(((u.buffer(-.8) if u.area>30 else u,i+1) for i,u in enumerate(U) if not (u.buffer(-.8) if u.area>30 else u).is_empty),out_shape=H.shape,transform=hr.transform,dtype='int32')
    ok=(lab>0)&(P>.25)&(H>0); o=np.argsort(lab[ok],kind='stable'); l=lab[ok][o]; h=H[ok][o]
    st=np.searchsorted(l,np.arange(1,len(B)+1)); en=np.searchsorted(l,np.arange(1,len(B)+1),side='right')
    for i,b in enumerate(B):
        v=h[st[i]:en[i]]; b['mh']=float(np.percentile(v,80)) if len(v)>12 else None
    mh=[b['mh'] for b in B if b['mh']]; print('measured heights',len(mh),np.percentile(mh,[5,25,50,75,95,99.5]))
    # roads
    tr=STRtree([b['poly'] for b in B]); polys=np.array([b['poly'] for b in B],object)
    S=[]
    for f in L('segment'):
        p=f['properties']
        if p.get('subtype')!='road' and p.get('class')!='standard_gauge': continue
        g=tl(shape(f['geometry'])); 
        if g.distance(Point(0,0))>RAD: continue
        n=p.get('names') or {}; L_=g.length; half=[[],[]]
        for d in np.arange(2.5,max(L_-1,2.6),5):
            a=g.interpolate(d); q=g.interpolate(min(d+.5,L_)); t=np.array([q.x-a.x,q.y-a.y]); 
            if np.hypot(*t)<1e-6: continue
            t/=np.hypot(*t)
            for k,s in enumerate((1,-1)):
                e=(a.x-t[1]*s*25,a.y+t[0]*s*25); ray=LineString([(a.x,a.y),e]); c=tr.query(ray,predicate='intersects')
                half[k].append(min((polys[j].distance(a) if polys[j].contains(a) else ray.intersection(polys[j]).distance(a) for j in c),default=25))
        S.append(dict(line=g,name=n.get('primary'),names=dict(n.get('common') or []),cls=p.get('class') or 'path',surf=((p.get('road_surface') or [{}])[0]).get('value'),
           oneway=any((r.get('when')or{}).get('heading')=='backward' and r['access_type']=='denied' for r in p.get('access_restrictions') or []),
           conn=[(c['connector_id'],c['at']) for c in p.get('connectors') or []],w=[float(np.percentile(x,35)) if x else 25. for x in half],rid=p['sources'][0].get('record_id')))
    print('segments',len(S))
    for n in('ጎደና ሓርነት','ጎደና ሰራየ','176-13 ጎደና','ጎደና ማታ'):
        for s in S:
            if s['name']==n: print(n,round(s['line'].length),[round(x,1) for x in s['w']],s['oneway'],s['surf'],[tuple(int(v) for v in s['line'].coords[k]) for k in(0,-1)])
    pickle.dump(dict(B=B,S=S),open(R+'work/an.pkl','wb'))
    for b in B:
        if b['name'] and np.hypot(b['poly'].centroid.x,b['poly'].centroid.y)<700: print(b['name'][:34],'h',b['mh'] and round(b['mh'],1),'floors',b['nf'],'area',int(b['poly'].area),'at',int(b['poly'].centroid.x),int(b['poly'].centroid.y))
    T=[tl(shape(f['geometry'])) for f in L('land') if f['properties'].get('class') in('tree','tree_row')]
    print('trees near Harnet',[ (int(t.centroid.x),int(t.centroid.y),t.geom_type) for t in T if t.distance(Point(0,0))<500][:60])
if __name__=='__main__': main()
