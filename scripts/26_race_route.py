"""The race circuit, laid on the street graph of the model (OpenStreetMap geometry).
Documented: start at Bahti Meskerem square, then Nakfa, Tegadelti, Semaetat and Harnet avenues (Ministry of Information, 23 Feb 2013, Asmara Circuito).
Not documented, so chosen here and marked 0: the streets joining them and the turning point on Tegadelti Street.
Usage: python 26_race_route.py  ->  src/data/circuit.json   [x, z, half width, street, documented] every 4 m"""
import json,heapq,math,os
import numpy as np
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'); g=json.load(open(R+'/public/world/graph.json')); N,E,S=g['n'],g['e'],g['s']; adj={}
for i,e in enumerate(E): adj.setdefault(e[0],[]).append(i); adj.setdefault(e[1],[]).append(i)
nm=lambda e:S[e[3]].get('en') or S[e[3]]['p'] or ''
DOC={'Nakfa Avenue','Tegadelti Street','Sematat Avenue','Harnet Avenue'}; near=lambda x,y:min(range(len(N)),key=lambda n:math.dist(N[n],(x,y)))
def path(a,b,ban=set(),only=None):
    D={a:0};P={};H=[(0,a)]
    while H:
        d,u=heapq.heappop(H)
        if u==b: break
        if d>D[u]: continue
        for i in adj[u]:
            e=E[i]; v=e[1] if e[0]==u else e[0]
            if e[4]>5 or i in ban: continue
            back=e[5] and e[1]==u; w={0:1,1:1,2:1,3:1.1,4:1.6,5:3}[e[4]]*e[2]*(9 if back else 1)
            if only and nm(e) not in only: w*=8
            if d+w<D.get(v,1e18): D[v]=d+w; P[v]=(u,i); heapq.heappush(H,(d+w,v))
    o=[];u=b
    while u!=a: u,i=P[u]; o.append((i,u))
    return o[::-1]
W=[((611,-3),(616,-306),0),((616,-306),(-703,-12),1),((-703,-12),(-692,110),0),((-692,110),(-1512,946),1),((-1512,946),(-1522,1020),1),((-1522,1020),(-1549,1190),1),((-1549,1190),(-1522,1020),2),((-1522,1020),(-1492,967),1),((-1492,967),(-682,121),1),((-682,121),(-622,60),1),((-622,60),(611,-3),1)]
Q=[];used=set()
for a,b,k in W:
    L=path(near(*a),near(*b),set() if k!=0 else used,DOC if k else None)
    for i,u in L:
        e=E[i]; used.add(i); p=[N[e[0]],*[list(x) for x in zip(e[7][::2],e[7][1::2])],N[e[1]]]; f=e[0]==u; p=p if f else p[::-1]; two=not e[5]; n=nm(e); Q.append((p,e[6],n,int(n in DOC),two and n=='Tegadelti Street'))
P=[]
for p,w,n,d,half in Q:
    for a,b in zip(p,p[1:]):
        l=math.dist(a,b)
        if l<.05: continue
        ux,uz=(b[0]-a[0])/l,(b[1]-a[1])/l; o=w/4 if half else 0; m=max(1,round(l))
        for k in range(m): t=k/m; P.append((a[0]+(b[0]-a[0])*t-uz*o,a[1]+(b[1]-a[1])*t+ux*o,(w/4 if half else w/2),n,d))
X=np.array([q[:3] for q in P]); n=len(X); k=np.exp(-np.arange(-14,15)**2/(2*4.5**2)); k/=k.sum()
for c in range(3): X[:,c]=np.convolve(np.r_[X[-14:,c],X[:,c],X[:14,c]],k,'valid')
s=np.r_[0,np.cumsum(np.hypot(*np.diff(np.vstack([X,X[:1]])[:,:2],axis=0).T))]; L=s[-1]; m=round(L/4); names=[]; out=[]
for i in range(m):
    t=i*L/m; j=min(np.searchsorted(s,t,'right')-1,n-1); f=(t-s[j])/max(s[j+1]-s[j],1e-6); A,B=X[j],X[(j+1)%n]; q=P[j]
    if q[3] not in names: names.append(q[3])
    v=A+(B-A)*f; out.append([round(float(v[0]),2),round(float(v[1]),2),round(float(v[2]),2),names.index(q[3]),q[4]])
json.dump(dict(len=round(L,1),step=L/m,names=names,pts=out),open(R+'/src/data/circuit.json','w'),separators=(',',':'),ensure_ascii=False)
runs=[]
for o in out:
    if runs and runs[-1][0]==(names[o[3]],o[4]): runs[-1][1]+=L/m
    else: runs.append([(names[o[3]],o[4]),L/m])
print(round(L),'m; documented streets',round(100*sum(o[4] for o in out)/m),'%'); [print(a,round(b)) for a,b in runs]
