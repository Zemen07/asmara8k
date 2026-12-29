"""Fetch Overture Maps (OSM / Google / Microsoft derived) layers for central Asmara, straight from the public S3 bucket."""
import sys, json, os, concurrent.futures as cf
import pyarrow.dataset as ds, pyarrow.fs as fs, pyarrow.compute as pc, pyarrow.parquet as pq
from shapely import from_wkb
from shapely.geometry import mapping
REL="2026-12-16.0"; BB=(38.9185,15.3155,38.9620,15.3580)
out=os.path.join(os.path.dirname(__file__),"../data/raw"); os.makedirs(out,exist_ok=True)
s3=fs.S3FileSystem(anonymous=True,region="us-west-2",proxy_options=os.environ.get("HTTPS_PROXY"),tls_ca_file_path="/root/.ccr/ca-bundle.crt") if os.path.exists("/root/.ccr/ca-bundle.crt") else fs.S3FileSystem(anonymous=True,region="us-west-2")
W={'building':'buildings','building_part':'buildings','segment':'transportation','connector':'transportation','place':'places','land_use':'base','land':'base','water':'base','infrastructure':'base','address':'addresses'}
def groups(path):
    with s3.open_input_file(path) as f:
        p=pq.ParquetFile(f); md=p.metadata; n=[md.schema.column(i).path for i in range(md.num_columns)]
        ix=[n.index('bbox.'+k) for k in('xmin','xmax','ymin','ymax')]; hit=[]
        for g in range(md.num_row_groups):
            s=[md.row_group(g).column(i).statistics for i in ix]
            if s[0] is None or (s[0].min<=BB[2] and s[1].max>=BB[0] and s[2].min<=BB[3] and s[3].max>=BB[1]): hit.append(g)
        return p.read_row_groups(hit) if hit else None
def run(t):
    sel=fs.FileSelector(f"overturemaps-us-west-2/release/{REL}/theme={W[t]}/type={t}/")
    files=[i.path for i in s3.get_file_info(sel) if i.size]
    fe=[]
    with cf.ThreadPoolExecutor(24) as ex:
        for tb in ex.map(groups,files):
            if tb is None: continue
            b=tb['bbox'].combine_chunks()
            g=lambda k: pc.struct_field(b,k)
            m=pc.and_(pc.and_(pc.less_equal(g('xmin'),BB[2]),pc.greater_equal(g('xmax'),BB[0])),pc.and_(pc.less_equal(g('ymin'),BB[3]),pc.greater_equal(g('ymax'),BB[1])))
            for r in tb.filter(m).to_pylist():
                geo=from_wkb(r.pop('geometry')); r.pop('bbox',None)
                fe.append({"type":"Feature","geometry":mapping(geo),"properties":r})
    json.dump({"type":"FeatureCollection","features":fe},open(f"{out}/{t}.geojson","w"),default=str,ensure_ascii=False)
    print(t,len(files),'files ->',len(fe),flush=True)
for t in sys.argv[1:] or W: 
    try: run(t)
    except Exception as e: print(t,'ERR',repr(e)[:300],flush=True)
