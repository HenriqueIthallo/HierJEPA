import math,time,os
from pathlib import Path
_cpu=(time.monotonic(),time.process_time())
def sensors():
    global _cpu
    now=time.monotonic(),time.process_time()
    cpu=100*(now[1]-_cpu[1])/max(.001,now[0]-_cpu[0])
    _cpu=now
    try:ram=int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')/1048576
    except Exception:ram=None
    return dict(cpu=cpu,ram=ram,temp=temperature())
def temperature():
    found=[]
    for p in Path('/sys/class/thermal').glob('thermal_zone*'):
        try:
            if not any(k in (p/'type').read_text().lower() for k in ('cpu','soc','ap-therm')):continue
            x=float((p/'temp').read_text())
            if x>1000:x/=1000
            if 1<x<150:found.append(x)
        except (OSError,ValueError):pass
    return max(found,default=None)
def spectrum(X):
    n=len(X);d=len(X[0])
    mu=[sum(a)/n for a in zip(*X)]
    y=[[a-b for a,b in zip(row,mu)] for row in X]
    def dot(a,b):return sum(i*j for i,j in zip(a,b))
    g=[[dot(a,b) for a in y] for b in y]
    var=[dot(a,a)/n for a in zip(*y)]
    cov=math.sqrt(max(0,sum(dot(r,r) for r in g)/n**2-dot(var,var)))
    for _ in range(60*n*n):
        v,i,j=max((abs(g[i][j]),i,j) for i in range(n) for j in range(i))
        if v<1e-10:break
        angle=.5*math.atan2(2*g[i][j],g[j][j]-g[i][i]);c,s=math.cos(angle),math.sin(angle)
        for r in g:r[i],r[j]=c*r[i]-s*r[j],s*r[i]+c*r[j]
        for k in range(n):g[i][k],g[j][k]=c*g[i][k]-s*g[j][k],s*g[i][k]+c*g[j][k]
    sv=sorted([math.sqrt(max(0,g[i][i])) for i in range(n)],reverse=True)[:min(n-1,d)]
    ps=[v/sum(sv) for v in sv if v>0];ent=-sum(v*math.log(v) for v in ps)
    return dict(rank=math.exp(ent) if ps else 0,entropy=ent,sv=sv,var=sum(var)/d,inactive=sum(a<1e-6 for a in var),cov=cov,frac=sum(var)*n/max(1e-12,sum(dot(a,a) for a in X)))
def geometry(X):
    def ball(x):return [a/(1+math.sqrt(sum(b*b for b in x))) for a in x]
    a,b=map(ball,X[:2])
    return math.acosh(1+2*sum((i-j)**2 for i,j in zip(a,b))/max(1e-15,(1-sum(i*i for i in a))*(1-sum(i*i for i in b))))
