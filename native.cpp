#include <vector>
#include <fstream>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <stdexcept>
using V=std::vector<float>;
static void norm(V& v){
 double s=0;for(float x:v)s+=x*x;
 float k=1/std::sqrt(s/v.size()+1e-5);
 for(float&x:v)x*=k;
}
static float sig(float x){return 1/(1+std::exp(-x));}
struct Matrix {
 int n,m; V scales;std::vector<uint8_t> bytes;
 Matrix(std::ifstream& f,int n,int m):n(n),m(m),scales(n*m/16),bytes(n*m/2){
  f.read((char*)scales.data(),4*scales.size());f.read((char*)bytes.data(),bytes.size());
  if(!f)throw std::runtime_error("EOF");
 }
 V row(int i)const{
  V y(m);
  for(int j=0;j<m;j++){
   int a=i*m+j;y[j]=scales[a/16]*(((bytes[a/2]>>(4*(a%2)))&15)-8);
  }
  return y;
 }
 V operator()(const V& x)const{
  V y(n);
  for(int i=0;i<n;i++){
   float total=0;
   for(int j=0;j<m;j+=16){
    float acc=0;int a=i*m+j;
    for(int k=0;k<8;k++){
     int z=bytes[a/2+k];
     acc+=((z&15)-8)*x[j+2*k]+((z>>4)-8)*x[j+2*k+1];
    }
    total+=acc*scales[a/16];
   }
   y[i]=total;
  }
  return y;
 }
};
static void soft(float* x){
 float mx=*std::max_element(x,x+16),s=0;
 for(int j=0;j<16;j++)s+=x[j]=std::exp(x[j]-mx);
 for(int j=0;j<16;j++)x[j]/=s;
}
struct Model {
 int d,n,mem,pred,loops,pos=0;
 V scales; bool bypass=false;
 V adapter,feature;std::vector<Matrix>w;std::vector<V>prev,state;
 Model(const char*path){
  std::ifstream f(path,std::ios::binary);
  uint32_t p[6]={};f.read((char*)p,24);
  d=p[1];n=p[2];mem=p[3];pred=p[4];loops=p[5];
  if(!f||p[0]!=0x31354a48||d<16||d>1024||d%16||n<1||n>12||p[3]>1||p[4]>1||loops<1||loops>4)throw std::runtime_error("header");
  scales.assign(2*n+2+loops,1.f);
  w.emplace_back(f,1024,d);
  for(int l=0;l<n;l++){
   w.emplace_back(f,4*d,d);w.emplace_back(f,d,d);
   w.emplace_back(f,4*d,d);w.emplace_back(f,d,d*2);
   prev.emplace_back(d);state.emplace_back(d*17);
  }
  for(int i=0;i<3;i++)w.emplace_back(f,d,d);
  if(f.peek()!=EOF){
   char magic[4]={}; f.read(magic,4);
   if(std::string(magic,4)!="OUT5")throw std::runtime_error("adapter");
   adapter.resize(1024*d); f.read((char*)adapter.data(),adapter.size()*4);
   if(!f)throw std::runtime_error("EOF");
   for(auto x:adapter)if(!std::isfinite(x))throw std::runtime_error("weight");
  }
  if(f.peek()!=EOF)throw std::runtime_error("size");
 }
 int step(int id,float*result,float threshold){
  if(id<0||id>=1024||pos>=131072)return -1;
  pos++;
  V h=w[0].row(id);
  int r=1;
  for(int l=0;l<n;l++){
   V a=h;norm(a);
   for(int i=0;i<d;i++){float u=a[i];a[i]+=.5f*prev[l][i];prev[l][i]=u;}
   V z=w[r++](a),v(d);
   for(int i=0;i<d;i++)z[3*d+i]=sig(z[3*d+i]);
   for(int i=0;i<d;i+=16){
    float *q=&z[i],*k=q+d,*val=k+d,*g=val+d;
    if(!mem||bypass){for(int j=0;j<16;j++)v[i+j]=val[j]*g[j];continue;}
    soft(q);soft(k);
    float sum[17]={};
    for(int j=0;j<16;j++){
     float *s=&state[l][(i+j)*17];float key=k[j]*g[j];
     for(int b=0;b<16;b++)s[b]+=key*val[b];
     s[16]+=key;
     for(int b=0;b<17;b++)sum[b]+=q[j]*s[b];
    }
    for(int j=0;j<16;j++)v[i+j]=g[j]*sum[j]/std::max(1e-6f,sum[16]);
   }
   a=w[r++](v);for(int i=0;i<d;i++)h[i]+=.5f*scales[2*l]*a[i];
   a=h;norm(a);a=w[r++](a);
   for(int i=0;i<2*d;i++)a[i]*=sig(a[i])*a[i+2*d];
   a=w[r++](a);for(int i=0;i<d;i++)h[i]+=.5f*scales[2*l+1]*a[i];
  }
  if(!result)return 0;
  norm(h);
  if(pred){
   V a=w[r](h),b=w[r+1](h);norm(a);norm(b);
   for(int i=0;i<d;i++)h[i]+=.15f*(scales[2*n]*a[i]+scales[2*n+1]*b[i]);
  }
  for(int l=1;l<=loops;l++){
   V a=h;norm(a);a=w[r+2](a);
   for(int i=0;i<d;i++)h[i]+=.25f*scales[2*n+1+l]*std::tanh(a[i]);
   if(threshold>0||l==loops){
    a=h;norm(a);feature=a;a=w[0](a);
    if(!adapter.empty())for(int i=0;i<1024;i++)for(int j=0;j<d;j++)a[i]+=adapter[i*d+j]*feature[j];
    float mx=*std::max_element(a.begin(),a.end()),s=0;
    for(float x:a)s+=std::exp(x-mx);
    if(l==loops||1/s>=threshold){std::copy(a.begin(),a.end(),result);return l;}
   }
  }
  return -1;
 }
};
extern "C" {
Model* open5(const char*p){try{return new Model(p);}catch(...){return nullptr;}}
int step5(Model*m,int id,float*out,float limit){try{return m->step(id,out,limit);}catch(...){return -1;}}
void close5(Model*m){delete m;}
}

extern "C" {
int mask5(Model*m,const float*values,int count,int local){
 if(!m||!values||count!=(int)m->scales.size())return -1;
 for(int i=0;i<count;i++)if(!(values[i]>=0 && values[i]<=1))return -1;
 std::copy_n(values,count,m->scales.begin());
 m->bypass=local!=0;
 return 0;
}
void reset5(Model*m){
 m->pos=0;
 for(auto&v:m->prev)std::fill(v.begin(),v.end(),0);
 for(auto&v:m->state)std::fill(v.begin(),v.end(),0);
}
float learn5(Model*m,int t,int target,float lr){
 try{
  float z[1024];
  if(target<0||target>=1024||m->step(t,z,0)<0)return -1;
  float mx=*std::max_element(z,z+1024),s=0,delta=mx-z[target];
  for(float&x:z)s+=x=std::exp(x-mx);
  if(lr>0){
   if(m->adapter.empty())m->adapter.resize(1024*m->d);
   for(int i=0;i<1024;i++){
    float a=lr*((i==target)-z[i]/s)/m->d;
    for(int j=0;j<m->d;j++)m->adapter[i*m->d+j]+=a*m->feature[j];
   }
  }
  return delta+std::log(s);
 }catch(...){return -1;}
}
int save5(Model*m,const char*path){
 std::ofstream f(path,std::ios::binary|std::ios::app);
 if(m->adapter.empty())return 1;
 f.write("OUT5",4);f.write((char*)m->adapter.data(),m->adapter.size()*4);
 f.close();return !f;
}
}

// Leitor HJ41 da beta-v4 para inferência.
#include <cmath>
#include <vector>
#include <fstream>
#include <cstring>
#include <algorithm>
struct Mobile {
 int d,pos=0;
 std::vector<float> w,cache,h,a;
 Mobile(const char*file){
   std::ifstream f(file,std::ios::binary);char magic[4];
   if(!f.read(magic,4)||memcmp(magic,"HJ41",4)||!f.read((char*)&d,4)||d<16||d>1856)throw 1;
   w.resize(1037*d+13*d*d);
   if(!f.read((char*)w.data(),w.size()*4)||f.peek()!=EOF)throw 1;
   for(auto x:w)if(!std::isfinite(x)||std::abs(x)>100)throw 1;
   cache.resize(8191*d);h.resize(d);a.resize(d);
   for(int i=1024*d;i<1037*d;i++)w[i]=1.f/(1.f+std::exp(-w[i]));
 }
 void scale(float*x){
   double s=0;for(int i=0;i<d;i++)s+=x[i]*x[i];
   float inv=1./std::sqrt(s/d+1.e-5);
   for(int i=0;i<d;i++)x[i]*=inv;
 }
 float dot(const float*x,const float*y){
   float s=0;
   #ifdef __clang__
   #pragma clang loop vectorize(enable)
   #endif
   for(int i=0;i<d;i++)s+=x[i]*y[i];
   return s;
 }
 int feed(int id,float*out){
   if(id<0||id>=1024||pos>=8192)return -1;
   std::copy_n(w.data()+id*d,d,h.data());
   for(int j=0;j<13;j++){
     int k=1<<j;
     float*p=cache.data()+(k-1+pos%k)*d;
     for(int i=0;i<d;i++){a[i]=h[i]+p[i]*w[(1024+j)*d+i];p[i]=h[i];}
     scale(a.data());
     for(int i=0;i<d;i++)h[i]+=.1f*std::tanh(dot(a.data(),w.data()+(1037+j*d+i)*d));
   }
   pos++;
   if(out){scale(h.data());for(int i=0;i<1024;i++)out[i]=dot(h.data(),w.data()+i*d);}
   return pos;
 }
};
extern "C" {
Mobile* hj_open(const char*p){try{return new Mobile(p);}catch(...){return nullptr;}}
int hj_step(Mobile*m,int id,float*out){return m->feed(id,out);}
void hj_close(Mobile*m){delete m;}
}
