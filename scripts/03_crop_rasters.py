"""Crop height/presence raster (0.5 m grid) , Copernicus DEM and Sentinel-2 true colour to the project bbox."""
import json,os,rasterio,numpy as np
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds
from rasterio.merge import merge
from concurrent.futures import ThreadPoolExecutor
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR',CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.tif')
BB=(38.9185,15.3155,38.9620,15.3580); os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)),"../data/raw"))
ub=transform_bounds('EPSG:4326','EPSG:32637',*BB)
def heights():
    src=[rasterio.open('/vsicurl/'+u) for u in json.load(open('height_tiles.json'))]
    print(src[0].count,src[0].dtypes,src[0].descriptions,src[0].nodata,src[0].res)
    a,t=merge(src,bounds=ub); print('heights',a.shape,[ (float(np.nanmin(b)),float(np.nanpercentile(b,99)),float(np.nanmax(b))) for b in a])
    with rasterio.open('ob_heights.tif','w',driver='GTiff',width=a.shape[2],height=a.shape[1],count=a.shape[0],dtype=a.dtype,crs='EPSG:32637',transform=t,compress='deflate') as d: d.write(a)
def s2():
    out=[]
    for tile in('DS','DT'):
        import urllib.request,re
        p=f'https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/37/P/{tile}/2026/12/'
        for sc in(f'S2A_37P{tile}_20261213_0_L2A',f'S2B_37P{tile}_20261216_0_L2A'):
            try:
                d=rasterio.open('/vsicurl/'+p+sc+'/TCI.tif'); w=from_bounds(*ub,d.transform); a=d.read(window=w,boundless=True)
                print(sc,a.shape,(a.sum(0)==0).mean(),a.mean())
                if (a.sum(0)==0).mean()<.01:
                    with rasterio.open('s2_tci.tif','w',driver='GTiff',width=a.shape[2],height=a.shape[1],count=3,dtype='uint8',crs=d.crs,transform=d.window_transform(w)) as o:o.write(a)
                    return
            except Exception as e: print(sc,e)
def dem():
    d=rasterio.open('dem30.tif'); w=from_bounds(BB[0]-.01,BB[1]-.01,BB[2]+.01,BB[3]+.01,d.transform); a=d.read(1,window=w); print('dem',a.shape,a.min(),a.max())
    np.savez('dem.npz',a=a,t=np.array(d.window_transform(w))[:6])
with ThreadPoolExecutor(3) as ex: [f.result() for f in [ex.submit(x) for x in(heights,s2,dem)]]
