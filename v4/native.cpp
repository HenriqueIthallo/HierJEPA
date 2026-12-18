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
