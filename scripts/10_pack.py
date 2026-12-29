"""Pack the 160 m tiles into 2x2 blocks (fewer files, fewer requests). Input data/tiles (moved from public/world/t), output public/world/p.
Pack layout: u32 header length, JSON {tileKey:[offset,length]}, then the gzip members."""
import os,json,struct,shutil,collections
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'../'); src=R+'public/world/t'; dst=R+'data/tiles'; out=R+'public/world/p'
if os.path.isdir(src): shutil.rmtree(dst,ignore_errors=True); shutil.move(src,dst)
shutil.rmtree(out,ignore_errors=True); os.makedirs(out); g=collections.defaultdict(list)
for f in sorted(os.listdir(dst)): x,z=map(int,f[:-4].split('_')); g[(x//2,z//2)].append(f[:-4])
for (a,b),ks in g.items():
    h={};d=b''
    for k in ks: q=open(f'{dst}/{k}.bin','rb').read(); h[k]=[len(d),len(q)]; d+=q
    j=json.dumps(h,separators=(',',':')).encode(); open(f'{out}/{a}_{b}.bin','wb').write(struct.pack('<I',len(j))+j+d)
print(len(g),'packs')
