"""Heurísticas de busca. Nenhuma credencial, rede, professor ou acesso ao teste."""
from jl import *
def cos(a,b):
    return sum(x*y for x,y in zip(a,b))/max(1e-15,math.sqrt(sum(x*x for x in a)*sum(y*y for y in b)))
class Planner:
    def __init__(self,m,method,budget,k):
        self.active=False;self.trace=[]
        require(method in ('auto','direct','hier','graph','branch','both'),'Plano inválido')
        if method=='auto':return
        require(m.c['hop'],'Planejamento requer um novo modelo V2 hierárquico')
        self.active=True;self.method=method;self.m=m;self.k=k;self.b=budget
        self.graph=[]
        if method in ('graph','both'):
            sp=Split(fileset(m.c['dataset'])[0],m.tok,m.kind)
            try:
                require(sp.hash==m.fingerprint,'Dados diferentes do treino')
                for i in range(min(24,len(sp.offsets))):
                    row=sp.get(i)
                    a=row[0];b=row[1] or a[len(a)//2:]
                    if not row[1]:a=a[:len(a)//2]
                    if len(b)<4:continue
                    self.graph.append([m.vector(m.tok.decode(ids),k) for ids in (a[-20:],b[:12],b[12:24] or b[-4:])])
            finally:sp.close()
            self.nodes=[x for route in self.graph for x in route]
            self.edges=[]
            for i,v in enumerate(self.nodes):
                ranked=sorted((j for j in range(len(self.nodes)) if i//3!=j//3),key=lambda j:-cos(v,self.nodes[j]))
                self.edges.append(([(1,i+1)] if i%3<2 else [])+[(2,j) for j in ranked[:3]])
    def waypoint(self,x,g):
        # Cada salto observado custa 1 e uma ligação por vizinhança custa 2.
        import heapq
        start=max(range(len(self.nodes)),key=lambda j:cos(x,self.nodes[j]))
        dest=max(range(len(self.nodes)),key=lambda j:cos(g,self.nodes[j]))
        queue=[(0,start,None)];seen=set()
        while queue:
            cost,j,first=heapq.heappop(queue)
            if j in seen:continue
            seen.add(j)
            if j==dest:return self.nodes[j if first is None else first]
            for inc,k in self.edges[j]:
                if k not in seen:heapq.heappush(queue,(cost+inc,k,k if first is None else first))
        return max(self.graph,key=lambda r:cos(x,r[0])+cos(g,r[2]))[1]
    def states(self):
        z=self.m.c['z'];buf=(F*(3*z))();state_io(self.m.ptr,0,buf)
        return buf[:z],buf[z:z*2],buf[2*z:]
    def choose(self,order,logits,sample):
        m=self.m;local,mid,goal=self.states()
        if self.method=='direct':goal=local
        via=goal
        if self.graph:
            via=self.waypoint(local,goal)
        depth=3 if self.method in ('branch','both') else 1
        candidates=list(dict.fromkeys([sample]+order))[:self.b]
        state_io(m.ptr,1,None);scores=[]
        try:
            for token in candidates:
                state_io(m.ptr,2,None)
                score=logits[token]-logits[order[0]];cur=token
                for j in range(depth):
                    if cur==EOS:break
                    y=m.logits(cur,self.k,False)
                    x,s,g=self.states()
                    score+=(cos(x,via)+cos(s,goal)+cos(g,goal))/depth
                    cur=max(order,key=y.__getitem__)
                    peak=max(y)
                    score+=.15*(y[cur]-peak-math.log(sum(math.exp(i-peak) for i in y)))/depth
                scores.append(score)
        finally:state_io(m.ptr,2,None)
        best=max(range(len(scores)),key=scores.__getitem__)
        self.trace.append(dict(scores=scores,choice=best,depth=depth))
        return candidates[best]
