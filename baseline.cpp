// Baseline de pesquisa isolada. Um bloco causal pré-RMS, uma cabeça, FFN 2d.
#include "engine.cpp"
struct Tiny {
 int d,Voc;
 deque<Param> p;mt19937 rng;
 T E,Q,K,Vv,O,A,B,n1,n2,n3;
 T w(int m,int n=0){
  p.emplace_back(m,max(n,1),n!=0);normal_distribution<float> dist(0,1/sqrt(double(max(n,1))));
  for(auto&v:p.back().x)v=n?dist(rng):1;return &p.back();
 }
 Tiny(int d,int v,int seed):d(d),Voc(v),rng(seed){
  E=w(v,d);Q=w(d,d);K=w(d,d);Vv=w(d,d);O=w(d,d);A=w(2*d,d);B=w(d,2*d);n1=w(d);n2=w(d);n3=w(d);
 }
 T att(Tape&t,T q,vector<T> ks,vector<T> vs){
  int n=ks.size(),D=d;T y=t.node(d);V a(n);F scale=1/sqrt(double(d));
  for(int i=0;i<n;i++)a[i]=dot(q->x.data(),ks[i]->x.data(),D)*scale;
  F peak=*max_element(a.begin(),a.end()),s=0;for(auto&x:a)s+=x=exp(x-peak);
  for(int i=0;i<n;i++){a[i]/=s;for(int j=0;j<D;j++)y->x[j]+=a[i]*vs[i]->x[j];}
  if(t.on)t.back.emplace_back([=](){
   F b=dot(y->x.data(),y->g.data(),D);
   for(int i=0;i<n;i++){
    F g=scale*a[i]*(dot(y->g.data(),vs[i]->x.data(),D)-b);
    for(int j=0;j<D;j++){
     q->g[j]+=g*ks[i]->x[j];ks[i]->g[j]+=g*q->x[j];vs[i]->g[j]+=a[i]*y->g[j];
    }
   }
  });
  return y;
 }
 void run(int*rows,int stride,int batch,int step,double lr,double*out){
  int nt=0,ok=0;double ce=0;
  for(auto&a:p)fill(a.g.begin(),a.g.end(),0);
  for(int i=0;i<batch;i++)nt+=rows[i*stride+3]-rows[i*stride+2];
  for(int i=0;i<batch;i++){
   auto r=rows+stride*i;Tape t(step);vector<T>ks,vs;
   for(int j=0;j<r[3]-1;j++){
    T x=t.lookup(E,r[4+j],d);
    for(int k=0;k<d;k++)x->x[k]+=.15*sin(j*pow(10000.,-2.*(k/2)/d)+(k%2)*1.570796327);
    T h=t.norm(x,n1);ks.push_back(t.mat(K,h));vs.push_back(t.mat(Vv,h));
    T u=t.add(x,t.mat(O,att(t,t.mat(Q,h),ks,vs)));
    if(j+1<r[2])continue;
    T v=t.add(u,t.mat(B,t.act(t.mat(A,t.norm(u,n2)),false)));
    T logits=t.mat(E,t.norm(v,n3));int id=r[5+j];
    ok+=max_element(logits->x.begin(),logits->x.end())-logits->x.begin()==id;
    ce+=t.ce(logits,id,1./nt);
   }
   t.backward();
  }
  out[0]=ce/nt;out[1]=double(ok)/nt;
  if(!step)return;
  double norm=0;for(auto&a:p)for(auto v:a.g)norm+=v*v;
  double f=1/max(1.,sqrt(norm)),rate=lr*sqrt(1-pow(.999,step))/(1-pow(.9,step));
  for(auto&a:p)for(size_t j=0;j<a.x.size();j++){
   double g=a.g[j]*f;a.m[j]=.9*a.m[j]+.1*g;a.v[j]=.999*a.v[j]+.001*g*g;
   a.x[j]=a.x[j]*(a.decay?1-.01*lr:1)-rate*a.m[j]/(sqrt(a.v[j])+1e-8);
  }
 }
};
extern "C" {
 Tiny* jl_tiny(int d,int v,int seed){return new Tiny(d,v,seed);}
 void jl_evaltiny(Tiny*m,int*rows,int stride,int batch,int step,double lr,double*out){m->run(rows,stride,batch,step,lr,out);}
 void jl_endtiny(Tiny*m){delete m;}
}
#include "roll.hpp"
