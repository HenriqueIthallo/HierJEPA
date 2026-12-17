// JEPA Language Lab - CPU FP32. Autodiff reverso por vetores. Sem dependências.
#include <algorithm>
#include <thread>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <deque>
#include <random>
#include <functional>
#include <vector>
#include <stdexcept>
#include <string>
using namespace std;
#ifdef CHECK64
using F=double;
#else
using F=float;
#endif
using V=vector<F>;
struct Node {
 V x,g,scales;vector<uint8_t> packed;int bits=0;
 F read(int i)const{
  if(!bits)return x[i];
  int code=bits==8?packed[i]:(packed[i/2]>>(4*(i%2)))&15;
  return (code-(1<<(bits-1)))*scales[i/32];
 }
 void quant(int nbits){
  int n=x.size(),offset=1<<(nbits-1);bits=nbits;
  packed.assign((n*bits+7)/8,0);scales.clear();
  for(int j=0;j<n;j+=32){
   F peak=0;for(int i=j;i<min(n,j+32);i++)peak=max(peak,abs(x[i]));
   F scale=max(F(1e-15),peak/(offset-1));scales.push_back(scale);
   for(int i=j;i<min(n,j+32);i++){
    int code=offset+lround(x[i]/scale);
    if(bits==8)packed[i]=code;else packed[i/2]|=code<<(4*(i%2));
   }
  }
 }
  Node(int n):x(n),g(n){}};
using T=Node*;
struct Param: Node {
 V m,v; bool decay; int rows,cols;
 Param(int r,int c,bool w):Node(r*c),m(r*c),v(r*c),decay(w),rows(r),cols(c){}
};
#include "sadl.hpp"
#if defined(__aarch64__) && !defined(CHECK64)
#include <arm_neon.h>
#endif
static F dot(const F* a,const F* b,int n){
#if defined(__aarch64__) && !defined(CHECK64)
 float32x4_t v=vdupq_n_f32(0);int k=0;
 for(;k+3<n;k+=4)v=vfmaq_f32(v,vld1q_f32(a+k),vld1q_f32(b+k));
 F sum=vaddvq_f32(v);for(;k<n;k++)sum+=a[k]*b[k];return sum;
#else
 F a0=0,a1=0,a2=0,a3=0; int i=0;
 for(;i+3<n;i+=4){a0+=a[i]*b[i];a1+=a[i+1]*b[i+1];a2+=a[i+2]*b[i+2];a3+=a[i+3]*b[i+3];}
 F s=(a0+a1)+(a2+a3); for(;i<n;i++)s+=a[i]*b[i]; return s;
#endif
}
struct Tape {
 bool on;
 deque<Node> buf;
 vector<function<void()>> back;
 Tape(bool active):on(active){}
 T node(int n){buf.emplace_back(n);return &buf.back();}
 void backward(){for(auto it=back.rbegin();it!=back.rend();++it)(*it)();}
 // Softmax across a selected set of residual streams (or experts).
 T readmix(T logits,vector<T> xs,vector<int> ids){
  int n=xs.front()->x.size(); T y=node(n);
  V p;F peak=logits->x[ids[0]],sum=0;
  for(int i:ids)peak=max(peak,logits->x[i]);
  for(int i:ids){p.push_back(exp(logits->x[i]-peak));sum+=p.back();}
  for(size_t k=0;k<xs.size();k++){
   p[k]/=sum;for(int j=0;j<n;j++)y->x[j]+=p[k]*xs[k]->x[j];
  }
  if(on)back.emplace_back([=](){
   for(size_t k=0;k<xs.size();k++)for(int j=0;j<n;j++){
    F h=p[k]*y->g[j];xs[k]->g[j]+=h;
    logits->g[ids[k]]+=h*(xs[k]->x[j]-y->x[j]);
   }
  });return y;
 }
 T broadcast(T x,int idx,int n){
  T out=node(n);fill(out->x.begin(),out->x.end(),x->x[idx]);
  if(on)back.emplace_back([=](){for(F g:out->g)x->g[idx]+=g;});
  return out;
 }
 // Low-rank associative memory. k_j in [-1,1], update rate 1/8.
 T delta(T old,T key,T value,T query,T& state){
  int n=value->x.size();T y=node(n),u=node(n*8);state=u;V err(n);
  for(int i=0;i<n;i++){
   err[i]=value->x[i]-dot(&old->x[i*8],key->x.data(),8);
   for(int j=0;j<8;j++){
    int a=i*8+j;
    u->x[a]=F(.98)*old->x[a]+err[i]*key->x[j]/8;
    y->x[i]+=u->x[a]*query->x[j];
   }
  }
  if(on)back.emplace_back([=](){
   for(int i=0;i<n;i++){
    F de=0;
    for(int j=0;j<8;j++){
     int a=i*8+j;query->g[j]+=u->x[a]*y->g[i];
     F du=u->g[a]+query->x[j]*y->g[i];
     old->g[a]+=F(.98)*du;key->g[j]+=du*err[i]/8;de+=du*key->x[j]/8;
    }
    value->g[i]+=de;
    for(int j=0;j<8;j++){old->g[i*8+j]-=de*key->x[j];key->g[j]-=de*old->x[i*8+j];}
   }
  });return y;
 }
 T lookup(T e,int t,int d){
  T y=node(d);int j=t*d;for(int i=0;i<d;i++)y->x[i]=e->read(i+j);
  if(on)back.emplace_back([=](){for(int i=0;i<d;i++) e->g[j+i]+=y->g[i];});
  return y;
 }
 T mat(T w,T x,T b=nullptr){
  int n=x->x.size(),o=w->bits?static_cast<Param*>(w)->rows:w->x.size()/n;T y=node(o);
  if(w->bits){
   for(int i=0;i<o;i++){
    F s=b?b->x[i]:0;
    for(int j=0;j<n;j++)s+=w->read(i*n+j)*x->x[j];
    y->x[i]=s;
   }
   return y;
  }
  for(int i=0;i<o;i++)y->x[i]=dot(&w->x[i*n],x->x.data(),n)+(b?b->x[i]:0);
  if(on)back.emplace_back([=](){
   for(int i=0;i<o;i++){
    F g=y->g[i]; if(b)b->g[i]+=g;
    F *wg=&w->g[i*n],*wx=&w->x[i*n],*xg=x->g.data(),*xx=x->x.data();
    for(int j=0;j<n;j++){wg[j]+=g*xx[j];xg[j]+=g*wx[j];}
   }
  });return y;
 }
 T add(T a,T b){
  int n=a->x.size(); T y=node(n);for(int i=0;i<n;i++)y->x[i]=a->x[i]+b->x[i];
  if(on)back.emplace_back([=](){for(int i=0;i<n;i++){a->g[i]+=y->g[i];b->g[i]+=y->g[i];}});return y;
 }
 T mul(T a,T b){
  int n=a->x.size(); T y=node(n);for(int i=0;i<n;i++)y->x[i]=a->x[i]*b->x[i];
  if(on)back.emplace_back([=](){for(int i=0;i<n;i++){a->g[i]+=b->x[i]*y->g[i];b->g[i]+=a->x[i]*y->g[i];}});return y;
 }
 T mix(T r,T a,T b){
  int n=a->x.size(); T y=node(n);
  for(int i=0;i<n;i++)y->x[i]=b->x[i]+r->x[i]*(a->x[i]-b->x[i]);
  if(on)back.emplace_back([=](){for(int i=0;i<n;i++){
   F g=y->g[i];a->g[i]+=r->x[i]*g;b->g[i]+=(1-r->x[i])*g;r->g[i]+=(a->x[i]-b->x[i])*g;
  }});return y;
 }
 T act(T x,bool sig){
  int n=x->x.size();T y=node(n);
  for(int i=0;i<n;i++)y->x[i]=sig?1/(1+exp(-x->x[i])):tanh(x->x[i]);
  if(on)back.emplace_back([=](){for(int i=0;i<n;i++){
   F p=y->x[i];x->g[i]+=y->g[i]*(sig?p*(1-p):1-p*p);
  }});return y;
 }
 T norm(T x,T w){
  int n=x->x.size();T y=node(n);F k=1/sqrt(F(1e-5)+dot(x->x.data(),x->x.data(),n)/n);
  for(int i=0;i<n;i++)y->x[i]=x->x[i]*w->x[i]*k;
  if(on)back.emplace_back([=](){
   F s=0;for(int i=0;i<n;i++)s+=y->g[i]*y->x[i];
   for(int i=0;i<n;i++){w->g[i]+=y->g[i]*x->x[i]*k;x->g[i]+=k*(y->g[i]*w->x[i]-x->x[i]*k*s/n);}
  });return y;
 }
 double ce(T logits,int id,F factor){
  auto &x=logits->x;F mx=*max_element(x.begin(),x.end());double sum=0; F ans=x[id];
  for(auto &a:x){a=exp(a-mx);sum+=a;}
  if(on){for(size_t i=0;i<x.size();i++)logits->g[i]+=F(x[i]/sum)*factor;logits->g[id]-=factor;}
  return log(sum)+mx-ans;
 }
};
struct Layer{T scale,A,a,B,b,O;};
struct Gate{T W,U,b;};
struct State{int prev=-1,older=-1;V mem;vector<V> s;V h,mid,goal,local;int pos=0;};
struct Model{
 int d,m,z,L,K,vocab; long long size=0,mainSize=0;
 deque<Param> params; mt19937 init;
 vector<Layer> layers;
 T E,P,G,c,H,C,b,nv,D,nh,Fp,fb;
 Gate reset,update,cand;
 State cache,snapshot;
 int threads=1,qat=0;bool packedOnly=false;
 long long compact(int bits){
  if(packedOnly||!(bits==4||bits==8))return -1;
  packedOnly=true;long long bytes=0;
  for(auto&p:params){
   V().swap(p.m);V().swap(p.v);V().swap(p.g);
   if(p.decay){p.quant(bits);V().swap(p.x);}
   bytes+=p.packed.size()+sizeof(F)*(p.scales.size()+p.x.size());
  }
  vector<V>().swap(ema);return bytes;
 }
 struct Fake{
  vector<pair<Param*,V>> backup;
  Fake(Model&m,int bits){
   if(bits)for(auto&p:m.params)if(p.decay){
    backup.emplace_back(&p,p.x);p.quant(bits);
    for(int i=0;i<(int)p.x.size();i++)p.x[i]=p.read(i);
    p.bits=0;
   }
  }
  ~Fake(){for(auto& pr:backup)pr.first->x.swap(pr.second);}
 };

 int hop=0,span=16,target=0;double sad=0,mtp=0;
 T sem=nullptr,plan=nullptr,feed=nullptr,nearW=nullptr;
 vector<V> ema;
 void setup(int a,int b,int method,double loss,double multi){
  hop=a;span=b;target=method;sad=loss;mtp=multi;
  if(hop){
   sem=weight(z,z);plan=weight(z,z);feed=weight(z,z);nearW=weight(z,z);
   mainSize+=4*z*z;
  }
  if(target==2)for(auto& p:params)ema.push_back(p.x);
 }
 int buckets=0,experts=0,active=0;
 T table=nullptr,ngmap=nullptr,readG=nullptr,writeG=nullptr,router=nullptr,keys=nullptr,queries=nullptr;
 vector<T> up,down;
 void extend(int gr,int ng,int ne,int top,int dm){
  long long prevSize=size;
  buckets=ng;experts=ne;active=top;
  if(ng){table=weight(2*ng,8);ngmap=weight(d,8);for(auto&v:table->x)v*=F(.12);}
  if(gr){readG=weight(4,z);writeG=weight(4,z);}
  if(dm){keys=weight(8,z);queries=weight(8,z);}
  if(ne){
   router=weight(ne,z);
   for(int j=0;j<ne;j++){up.push_back(weight(z,z));down.push_back(weight(z,z));}
  }
  mainSize+=size-prevSize;
  if(target==2)while(ema.size()<params.size())ema.push_back(params[ema.size()].x);
 }
 void swapEMA(){int i=0;for(auto& p:params)p.x.swap(ema[i++]);}
 void track(){if(target==2){int i=0;for(auto& p:params){auto& a=ema[i++];for(size_t j=0;j<a.size();j++)a[j]+=.02f*(p.x[j]-a[j]);}}}

 T weight(int r,int q=0,F fill=0){
  params.emplace_back(r,max(1,q),q!=0);auto& w=params.back();size+=w.x.size();
  if(q){normal_distribution<double> dist(0,1/sqrt(double(q)));for(auto& val:w.x)val=dist(init);}
  else std::fill(w.x.begin(),w.x.end(),fill);
  return &w;
 }
 Gate gate(){return {weight(d,d),weight(d,d),weight(d)};}
 Model(int width,int mem,int latent,int depth,int loops,int voc,int seed):
  d(width),m(mem),z(latent),L(depth),K(loops),vocab(voc),init(seed){
  E=weight(vocab,d);
  for(int i=0;i<L;i++)layers.push_back({weight(d,0,1),weight(m,d),weight(m),weight(m,d),weight(m),weight(d,m)});
  P=weight(z,d);nv=weight(z,0,1);G=weight(z,z);c=weight(z);H=weight(z,z);C=weight(z,z);b=weight(z);
  D=weight(d,z);reset=gate();update=gate();cand=gate();nh=weight(d,0,1);
  mainSize=size;Fp=weight(z,z);fb=weight(z);
 }
 struct Seq{
  Model& net;Tape t;vector<T> s;T h,mid,goal,raw=nullptr,local=nullptr,hidden=nullptr;int pos=0;
  int prev=-1,older=-1;T mem=nullptr;
  Seq(Model& net_,bool train,State* saved=nullptr):net(net_),t(train){
   if(saved){prev=saved->prev;older=saved->older;}
   if(net.keys){mem=t.node(8*net.z);if(saved&&!saved->mem.empty())mem->x=saved->mem;}
   h=t.node(net.d);mid=t.node(net.z);goal=t.node(net.z);
   if(saved && saved->pos){mid->x=saved->mid;goal->x=saved->goal;pos=saved->pos;}
   for(int i=0;i<net.L;i++)s.push_back(t.node(net.m));
   if(saved && !saved->h.empty()){h->x=saved->h;for(int i=0;i<net.L;i++)s[i]->x=saved->s[i];}
  }
  T gru(Gate g,T x,T old,bool sigmoid=true){return t.act(t.add(t.mat(g.W,x,g.b),t.mat(g.U,old)),sigmoid);}
  T step(int token,int loops,T* out=nullptr){
   auto& a=net;T e=t.lookup(a.E,token,a.d),x=e;
   for(int i=0;i<a.L;i++){
    if(i==min(1,a.L-1)&&a.buckets&&prev>=0){
     uint32_t pair=(uint32_t(prev)*0x9e3779b1u)^uint32_t(token);
     auto hash=[](uint32_t h){h^=h>>16;h*=0x7feb352du;h^=h>>15;return h;};
     T features=t.lookup(a.table,hash(pair)%a.buckets,8);
     if(older>=0)features=t.add(features,t.lookup(a.table,a.buckets+hash(pair^(uint32_t(older+1)*0x85ebca6bu))%a.buckets,8));
     x=t.add(x,t.mat(a.ngmap,features));
    }
    const auto &l=a.layers[i];T u=t.norm(x,l.scale);
    T r=t.act(t.mat(l.A,u,l.a),true),q=t.act(t.mat(l.B,u,l.b),false);
    s[i]=t.mix(r,s[i],q);x=t.add(x,t.mat(l.O,s[i]));
   }
   raw=x;T v0=t.mat(a.P,x),v=v0;
   older=prev;prev=token;
   if(a.keys){
    T key=t.act(t.mat(a.keys,v),false),query=t.act(t.mat(a.queries,v),false);
    T old=mem;v=t.add(v,t.delta(old,key,v,query,mem));
   }
   vector<T> streams;
   if(a.readG)streams.assign(4,v);
   for(int j=0;j<loops;j++){
    T u=t.norm(v,a.nv),r=t.act(t.mat(a.G,u,a.c),true);
    T q=t.act(t.add(t.mat(a.H,u,a.b),t.mat(a.C,v0)),false);
    if(a.experts){
     T logits=t.mat(a.router,u);
     vector<int> ids;for(int f=0;f<a.experts;f++)ids.push_back(f);
     partial_sort(ids.begin(),ids.begin()+a.active,ids.end(),[&](int i,int k){return logits->x[i]>logits->x[k];});
     ids.resize(a.active);vector<T> ys;
     for(int f:ids)ys.push_back(t.mat(a.down[f],t.act(t.mat(a.up[f],u),false)));
     q=t.add(q,t.readmix(logits,ys,ids));
    }
    T proposal=t.mix(r,v,q);
    if(a.readG){
     T w=t.act(t.mat(a.writeG,u),true);
     for(int b=0;b<4;b++)streams[b]=t.mix(t.broadcast(w,b,a.z),proposal,streams[b]);
     v=t.readmix(t.mat(a.readG,u),streams,{0,1,2,3});
    }else v=proposal;
   }
   local=v;
   if(a.hop){
    // Refresh on first token and at the last token of each completed block.
    ++pos;
    if(pos==1||pos%a.hop==0)
     mid=t.act(t.add(v,t.mat(a.sem,mid)),false);
    if(pos==1||pos%a.span==0)
     goal=t.act(t.add(mid,t.mat(a.plan,goal)),false);
    v=t.add(v,t.mat(a.feed,t.add(mid,goal)));
   }
   if(out){
    T y=t.add(e,t.mat(a.D,v));
    T r=gru(a.reset,y,h),u=gru(a.update,y,h);
    h=t.mix(u,h,gru(a.cand,y,t.mul(r,h),false));
    hidden=t.norm(h,a.nh);*out=t.mat(a.E,hidden);
   }
   return v;
  }
  T encode(const int *a,int n,int loops){T v=nullptr;for(int j=0;j<n;j++)v=step(a[j],loops);return v;}
 };
 void infer(int tok,int loops,F* values){
  Seq seq(*this,false,&cache); T logits;seq.step(tok,loops,&logits);
  copy(logits->x.begin(),logits->x.end(),values);cache.prev=seq.prev;cache.older=seq.older;if(seq.mem)cache.mem=seq.mem->x;cache.h=seq.h->x;cache.mid=seq.mid->x;cache.goal=seq.goal->x;cache.local=seq.local->x;cache.pos=seq.pos;
  cache.s.resize(L);for(int j=0;j<L;j++)cache.s[j]=seq.s[j]->x;
 }
 // Quadratura de Epps-Pulley sobre uma vista. Gradiente inclui a média das duas vistas.
 double sigreg(const vector<V>& x,vector<V>& grad,int M,int seed){
  int N=x.size();mt19937 rng(seed);normal_distribution<double> nd;
  double loss=0;
  for(int k=0;k<M;k++){
   V u(z);for(auto& v:u)v=nd(rng);
   F inv=1/sqrt(dot(u.data(),u.data(),z));for(auto& v:u)v*=inv;
   vector<double> y(N),cs(N),sn(N);
   for(int i=0;i<N;i++)y[i]=dot(u.data(),x[i].data(),z);
   for(int j=-8;j<=8;j++){
    double t=j*.625,phi=exp(-.5*t*t),w=.625*(abs(j)==8?.5:1)*phi/M;
    double co=0,si=0;for(int i=0;i<N;i++){co+=(cs[i]=cos(t*y[i]));si+=(sn[i]=sin(t*y[i]));}
    co=co/N-phi;si/=N;loss+=N*w*(co*co+si*si);
    for(int i=0;i<N;i++){
     F dy=w*t*(-co*sn[i]+si*cs[i]); // 2 * 1/2
     for(int a=0;a<z;a++)grad[i][a]+=dy*u[a];
    }
   }
  }
  return loss;
 }
 // rows = n, divisão entre A/B, primeiro alvo textual, limite de CE, ids...
 void batch(const int* data,int stride,int N,double text,double pred,double views,double reg,int M,int seed,int train,double* out){
  if(packedOnly)throw runtime_error("inferência somente");
  Fake quantized(*this,qat);
  if(train)for(auto &p:params)fill(p.g.begin(),p.g.end(),0);
  int nt=0;double CE=0,JP=0,R=0,VI=0;bool paired=pred||views||reg;
  int correct=0,n2=0;double aux=0,S=0,nearLoss=0,diag[3]={};
  vector<V> raw(N),gs(N,V(d)),targetB(N),shortB(N);
  for(int i=0;i<N;i++){auto a=data+i*stride;n2+=max(0,a[3]-a[2]-1);}
  vector<V> A(N),B(N),ga(N,V(z)),gb(N,V(z));
  for(int i=0;i<N;i++){
   auto a=data+i*stride;
   int n=a[0],k=a[1];nt+=a[3]-a[2];
   if(paired){
    Seq first(*this,false);A[i]=first.encode(a+4,k,K)->x;raw[i]=first.raw->x;
    B[i]=Seq(*this,false).encode(a+4+k,n-k,K)->x;
   }
  }
  if(pred){
   if(target==2)swapEMA();
   for(int i=0;i<N;i++){
    auto a=data+i*stride;int k=a[1],n=a[0]-k;
    targetB[i]=target==2?Seq(*this,false).encode(a+4+k,n,K)->x:B[i];
    if(hop)shortB[i]=Seq(*this,false).encode(a+4+k,min(n,hop),K)->x;
   }
   if(target==2)swapEMA();
  }
  if(reg)R=.5*(sigreg(A,ga,M,seed)+sigreg(B,gb,M,seed));
  if(sad&&reg&&N>1){
    vector<V> tmp(N,V(z));
    double zeroLoss=sigreg(vector<V>(N,V(z)),tmp,M,seed);
    tmp.assign(N,V(z));
    S=supply(raw,A,1-sigreg(A,tmp,M,seed)/zeroLoss,gs,diag);
  }
  if(text && nt<1)throw runtime_error("Nenhum alvo de texto");
  for(int i=0;i<N;i++){
   auto a=data+i*stride;int n=a[0],k=a[1];const int* ids=a+4;
   Seq left(*this,train);T endA=nullptr,shortPrediction=nullptr;
   for(int j=0;j<max(text?a[3]-1:0,paired?k:0);j++){
    T logits=nullptr;
    T v=left.step(ids[j],K,(text && j<a[3]-1)?&logits:nullptr);
    if(j+1==k){
     endA=v;
     if(sad&&reg)for(int u=0;u<d;u++)left.raw->g[u]+=sad*gs[i][u];
     if(hop&&pred){
      T sh=shortPrediction=left.t.mat(nearW,left.mid);
      for(int u=0;u<z;u++){
       F dx=sh->x[u]-shortB[i][u];nearLoss+=dx*dx/(N*z);sh->g[u]+=pred*2*dx/(N*z);
      }
     }
    }
    if(logits&&j+1>=a[2]){
      correct+=max_element(logits->x.begin(),logits->x.end())-logits->x.begin()==ids[j+1];
      if(mtp&&j+2<a[3])aux+=left.t.ce(left.t.mat(E,left.t.add(left.hidden,left.h)),ids[j+2],mtp/n2)/n2;
    }
    if(logits && j+1>=a[2])CE+=left.t.ce(logits,ids[j+1],text/nt);
   }
   if(paired){
    T prediction=pred?(target==3?endA:left.t.mat(Fp,endA,fb)):nullptr;
    for(int j=0;j<z;j++){
     F diff=A[i][j]-B[i][j]; VI+=diff*diff/(4.*N*z);
     endA->g[j]+=reg*ga[i][j]+views*diff/(2.*N*z);
     if(pred){
      F delta=prediction->x[j]-targetB[i][j];JP+=delta*delta/(N*z);
      prediction->g[j]+=pred*2*delta/(N*z); // alvo B constante para esta parcela
     }
    }
    if(train&&pred&&target==1){
     Seq joint(*this,true);T v=nullptr;
     for(int p=k;p<n;p++){
      v=joint.step(ids[p],K);
      if(hop&&p-k+1==min(hop,n-k)){
       T y=shortPrediction;
       for(int j=0;j<z;j++)v->g[j]+=2*pred*(v->x[j]-y->x[j])/(N*z);
      }
     }
     for(int j=0;j<z;j++)v->g[j]+=2*pred*(v->x[j]-prediction->x[j])/(N*z);
     joint.t.backward();
    }
    if(train && (views||reg)){
     Seq right(*this,true);T endB=right.encode(ids+k,n-k,K);
     for(int j=0;j<z;j++)endB->g[j]+=reg*gb[i][j]+views*(B[i][j]-A[i][j])/(2.*N*z);
     right.t.backward();
    }
   }
   if(train)left.t.backward();
  }
  CE/=max(1,nt);
  {
   out[7]=S;out[8]=nearLoss;out[9]=aux;out[10]=double(correct)/max(1,nt);
   for(int j=0;j<3;j++)out[11+j]=diag[j];
  }
  out[0]=pred*nearLoss+sad*S+mtp*aux+text*CE+pred*JP+views*VI+reg*R;out[1]=CE;out[2]=JP;out[3]=VI;out[4]=R;out[5]=nt;out[6]=0;
  if(!isfinite(out[0]))throw runtime_error("Perda não finita");
 }
 void adam(double lr,int step,double clip,double wd,bool text,bool pred,double *out){
  double norm=0;for(auto& p:params)for(F g:p.g)norm+=double(g)*g;
  if(!isfinite(norm))throw runtime_error("Gradiente não finito");
  norm=sqrt(norm);out[6]=norm;
  F fac=min(1.,clip/(norm+1e-18));
  F corr=lr*sqrt(1-pow(.999,step))/(1-pow(.9,step));
  auto worker=[&](int id){
  int index=0;
  for(auto& p:params){
   if((index++%threads)!=id)continue;
   if(!pred && (&p==Fp||&p==fb))continue;
   if(!text && (&p==D||&p==nh||&p==reset.W||&p==reset.U||&p==reset.b||&p==update.W||&p==update.U||&p==update.b||&p==cand.W||&p==cand.U||&p==cand.b))continue;
   F decay=p.decay?F(1-lr*wd):1;
   for(size_t i=0;i<p.x.size();i++){
    F g=p.g[i]*fac;
    p.m[i]=F(.9)*p.m[i]+F(.1)*g;
    p.v[i]=F(.999)*p.v[i]+F(.001)*g*g;
    p.x[i]=p.x[i]*decay-corr*p.m[i]/(sqrt(p.v[i])+F(1e-8));
   }
  }
  };
  vector<thread> pool;
  try{for(int id=1;id<threads;id++)pool.emplace_back(worker,id);}
  catch(...){for(auto& th:pool)th.join();throw;}
  worker(0);for(auto& th:pool)th.join();
 }
};
#ifndef CHECK64
extern "C" {
Model* jl_new(int d,int m,int z,int L,int K,int v,int seed){try{return new Model(d,m,z,L,K,v,seed);}catch(...){return nullptr;}}
long long jl_compact(Model*m,int bits){try{return m->compact(bits);}catch(...){return -1;}}
int jl_extend(Model*m,int gr,int ng,int n,int k,int dm){try{m->extend(gr,ng,n,k,dm);return 0;}catch(...){return -1;}}
void jl_policy(Model*m,int t,int bits){m->threads=t;m->qat=bits;}
void jl_setup(Model*m,int a,int b,int c,double d,double e){m->setup(a,b,c,d,e);}
void jl_state(Model*m,int op,F*out){
 if(op==1)m->snapshot=m->cache;
 else if(op==2)m->cache=m->snapshot;
 else if(m->cache.pos){
  int i=0;for(auto* v:{&m->cache.local,&m->cache.mid,&m->cache.goal})for(auto x:*v)out[i++]=x;
 }
}
int jl_probe(Model*m,const int*a,int n,int k,F*out){
 try{
  Model::Seq seq(*m,false);T v=seq.encode(a,n,k);
  for(T x:{seq.raw,seq.local,seq.mid,seq.goal,v}){copy(x->x.begin(),x->x.end(),out);out+=x->x.size();}
  return 0;
 }catch(...){return -1;}
}
void jl_free(Model* m){delete m;}
int jl_count(Model* m,int aux){return aux?m->size:m->mainSize;}
int jl_batch(Model* m,const int* a,int stride,int n,double ce,double pred,double pair,double reg,int slices,int seed,int step,double lr,double clip,double wd,double *out){
 try{
  m->batch(a,stride,n,ce,pred,pair,reg,slices,seed,step,out);
  if(step)m->adam(lr,step,clip,wd,ce,pred,out);
  if(step)m->track();return 0;
 }catch(...){return -1;}
}
int jl_next(Model* m,int id,int k,int reset,F* a){
 try{if(reset)m->cache=State{};m->infer(id,k,a);return 0;}catch(...){return -1;}
}
int jl_embed(Model* m,const int* a,int n,int k,F* out){
 try{
  Model::Seq seq(*m,false);T v=seq.encode(a,n,k);copy(v->x.begin(),v->x.end(),out);return 0;
 }catch(...){return -1;}
}
// x,m,v serializados em três blocos; nenhuma desserialização de código.
void jl_copy(Model* m,F *a,int i,int load){
 if(m->packedOnly)return;
 if(i==3)m->swapEMA();
 for(auto& p:m->params){auto& f=(i==0||i==3)?p.x:i==1?p.m:p.v;
  if(load)copy_n(a,f.size(),f.data());else copy(f.begin(),f.end(),a);a+=f.size();
 }
 if(i==3)m->swapEMA();
}
}
#endif
