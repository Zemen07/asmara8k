"""Point-of-interest nodes/ways from the OSM API (Overture omits OSM POI nodes)."""
import urllib.request,xml.etree.ElementTree as ET,json,os
from concurrent.futures import ThreadPoolExecutor
UA={'User-Agent':'asmara-3d-map/1.0'}; out=os.path.join(os.path.dirname(os.path.abspath(__file__)),'../data/raw/osm_pois.json')
W,S,E,N=38.925,15.323,38.956,15.350; n=3; B=[(W+(E-W)*i/n,S+(N-S)*j/n,W+(E-W)*(i+1)/n,S+(N-S)*(j+1)/n) for i in range(n) for j in range(n)]
def get(b): return urllib.request.urlopen(urllib.request.Request('https://api.openstreetmap.org/api/0.6/map?bbox='+','.join('%.5f'%x for x in b),headers=UA),timeout=90).read()
P={};ND={}
with ThreadPoolExecutor(2) as ex:
    for x in ex.map(get,B):
        r=ET.fromstring(x)
        for q in r.iter('node'): ND[q.get('id')]=(float(q.get('lon')),float(q.get('lat')))
        for q in r:
            if q.tag not in('node','way'): continue
            t={k.get('k'):k.get('v') for k in q.iter('tag')}
            if not t or not any(k in t for k in('name','amenity','shop','tourism','historic','natural','highway','memorial')) : continue
            if q.tag=='way' and 'highway' in t: 
                P[('w'+q.get('id'))]=dict(id='w'+q.get('id'),t=t,hw=1); continue
            if q.tag=='way': c=[ND[k.get('ref')] for k in q.iter('nd') if k.get('ref') in ND]; ll=[sum(a[i] for a in c)/len(c) for i in(0,1)]
            else: ll=ND[q.get('id')]
            P[q.tag[0]+q.get('id')]=dict(id=q.tag[0]+q.get('id'),t=t,ll=ll)
json.dump(list(P.values()),open(out,'w'),ensure_ascii=False); print(len(P))
