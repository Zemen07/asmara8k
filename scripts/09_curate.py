"""Merge OSM POIs + hand-checked notes into the search index (data/curated.json is appended by 05; here we patch index.json directly)."""
import json,re,math,os
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'../'); P=json.load(open(R+'data/raw/osm_pois.json')); M=json.load(open(R+'public/world/manifest.json')); IX=[e for e in json.load(open(R+'public/world/index.json')) if e['k'] in('building','street')]
xz=lambda ll:(round((ll[0]-M['lon0'])*M['mx'],1),round((M['lat0']-ll[1])*M['my'],1))
def names(t):
    o={k:t['name:'+k] for k in('en','ti','ar') if t.get('name:'+k)}; n=t.get('name','')
    for k,rx in(('ti','[\u1200-\u139f]'),('ar','[\u0600-\u06ff]'),('en','[A-Za-z]')):
        w=' '.join(x for x in n.split() if re.search(rx,x))
        if k not in o and w: o[k]=w
    o['p']=n; return o
KIND={'hotel':'hotel pension lodging','guest_house':'pension guest house hotel lodging','cafe':'cafe coffee bar','restaurant':'restaurant food','bar':'bar cafe','pharmacy':'pharmacy','cinema':'cinema film theatre','place_of_worship':'church mosque worship','bank':'bank','school':'school'}
have={(e.get('src') or '').split('@')[0]:e for e in IX if e['k']=='building'}
tag={}
for p in P:
    t=p['t']; k=t.get('tourism') or t.get('amenity') or t.get('shop') or ''; tg=KIND.get(k,k)
    if p['id'] in have: have[p['id']]['tags']=tg; continue
    if 'hw' in p or 'll' not in p or not t.get('name') or not(k or 'historic' in t): continue
    x,z=xz(p['ll'])
    if math.hypot(x,z)>M['radius']-20: continue
    if any(e['k']!='street' and math.hypot(e['x']-x,e['z']-z)<30 and set(filter(None,(e['n'].get('en'),e['n'].get('p'))))&set(filter(None,(t.get('name:en'),t.get('name')))) for e in IX): continue
    IX.append(dict(n=names(t),x=x,z=z,k='place',c=k,v=1,tags=tg,src=p['id'],osm=p['id']))
def note(rx,star,N_en,N_ti=None,N_ar=None,**k):
    c=[e for e in IX if e['k']!='street' and re.search(rx,' '.join(map(str,e['n'].values())),re.I)]
    if not c: print('MISSING',rx); return
    e=min(c,key=lambda e:(e['k']!='building',math.hypot(e['x'],e['z']))); e['star']=star; 
    if N_en: e['note']={a:b for a,b in(('en',N_en),('ti',N_ti),('ar',N_ar)) if b}
    e['n'].update(k); print(star,e['n'].get('en'),e['x'],e['z'],e['k'])
note('Cinema Impero',1,'Cinema designed by Mario Messina and opened in 1937. It remains one of the best preserved Art Deco cinemas in Africa.','ብማርዮ መሲና ዝተነድፈ፡ ብ1937 ዝተኸፍተ ሲነማ።','سينما صمّمها ماريو ميسينا وافتُتحت عام 1937.',ti='ሲነማ ኢምፔሮ')
note("Saint Joseph|ካቴድራለ",2,None,en="Catholic Cathedral of Asmara (St Joseph's)",ti='ካቴድራለ')
note('Cinema Roma',3,None,ti='ሲነማ ሮማ'); note('Khulafa|ኵላፋ',5,None,en='Al Khulafa Al Rashidun Mosque'); note('ርእሰ ኣድባራት|St Mariam',6,None,en='Enda Mariam Orthodox Cathedral'); note('Muncipality|መዘጋጃ',7,None,en='Asmara Municipality'); note('Concord Pension',8,None,ti='ኮንኮርድ ፐንስዮን'); note('Azmaro',9,None,ti='ኣዝማሮ ፐንስዮን'); note(r'D\.A\.N',10,None,en='DAN Pension',ti='ዳን ፐንስዮን'); note('Adikeyh Pension',11,None,ti='ዓዲቐይሕ ፐንስዮን'); note('Fiat Tagliero|Tagliero',12,None)
note('Synagogue',4,None,en='Asmara Synagogue')
syn=[e for e in IX if re.search('synagog|ሲናጎግ|كنيس ',' '.join(map(str,e['n'].values())),re.I)]; print('syn',syn[:3])
for p in P:
    if re.search('synag|sinagog|jewish',json.dumps(p),re.I): print(p)
IX.append(dict(n=dict(en='Temesgen Pension',ti='ተመስገን ፐንስዮን',p='Temesgen Pension'),k='place',v=0,tags='pension hotel',note=dict(en='We searched OpenStreetMap, Overture Maps and published listings and found no record of where this pension is. It is listed so you can see that, and it is not placed in the city.',ti='ናይዚ ፐንስዮን ቦታ ኣብ ካርታታትን ዝርዝራትን ኣይተረኽበን። ስለዚ ኣብ ከተማ ኣይተቐመጠን።',ar='لم نعثر على أي سجل لموقع هذا البنسيون في الخرائط أو القوائم المنشورة، لذلك لم يوضع في المدينة.')))
# attach: point places -> containing or nearest building (<= 14 m), so their real sign lands on the right facade
import gzip,struct
from shapely.geometry import Polygon,Point; from shapely import STRtree
T=M['tile']; G=[];I=[]
for k in M['tiles']:
    d=gzip.decompress(open(R+f'data/tiles/{k[0]}_{k[1]}.bin','rb').read()); n=struct.unpack('<3I',d[:12])[0]
    for b in json.loads(d[12:12+n])['b']: G.append(Polygon([(b['p'][i]/100+k[0]*T,b['p'][i+1]/100+k[1]*T) for i in range(0,len(b['p']),2)])); I.append(b['i'])
tr=STRtree(G); c=0
for e in IX:
    if e['k']=='place' and 'x' in e:
        j=tr.query_nearest(Point(e['x'],e['z']),max_distance=14)
        if len(j): e['at']=I[j[0]]; c+=1
print('attached',c)
json.dump(IX,open(R+'public/world/index.json','w'),ensure_ascii=False,separators=(',',':')); print(len(IX))
