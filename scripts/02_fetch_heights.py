"""Building heights + presence for central Asmara: Google Open Buildings 2.5D Temporal (CC BY 4.0), 2023 epoch."""
import json,os,urllib.request,s2sphere,rasterio
from rasterio.windows import from_bounds
from rasterio.warp import transform_bounds
from rasterio.merge import merge
BB=(38.9185,15.3155,38.9620,15.3580); B="https://storage.googleapis.com/open-buildings-temporal-data/"
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)),"../data/raw"))
tok=s2sphere.CellId.from_lat_lng(s2sphere.LatLng.from_degrees(15.3367,38.9403)).to_token(); print('s2',tok)
ub=transform_bounds('EPSG:4326','EPSG:32637',*BB)
hits=[]
for p in {tok[:2],tok[:1]+hex(int(tok[1],16)|1)[2:]}:
    try: m=json.load(urllib.request.urlopen(B+f"v1/manifests/{p}_EPSG_32637_2023_06_30.json"))
    except Exception as e: print(p,e); continue
    pre=m.get('uriPrefix','')
    print(p,list(m),pre,json.dumps(m)[:700])
    for ts in m['tilesets']:
        for s in ts['sources']:
            a=s.get('affineTransform'); d=s.get('dimensions')
            u=s['uris'][0]
            if a and d:
                x0,y0=a['translateX'],a['translateY']; x1=x0+a['scaleX']*d['width']; y1=y0+a['scaleY']*d['height']
                if x0<ub[2] and x1>ub[0] and min(y0,y1)<ub[3] and max(y0,y1)>ub[1]: hits.append((pre+u).replace('gs://open-buildings-temporal-data/',B))
print(hits)
json.dump(hits,open('height_tiles.json','w'))
