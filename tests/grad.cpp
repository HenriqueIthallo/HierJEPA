#define CHECK64
#include "../engine.cpp"
#include <iostream>
int main(){
 Model m(5,4,3,2,2,10,7);
 int a[]={6,3,1,6,1,2,3,4,5,6, 6,3,1,6,3,2,7,1,8,2, 6,3,1,6,9,1,2,3,2,5};
 double y[14];int checks=0; double worst=0;
 // Para diferenças finitas em stopgrad, use alvos calculados uma única vez.
 vector<V> anchor;
 for(int i=0;i<3;i++)anchor.push_back(Model::Seq(m,false).encode(a+i*10+7,3,m.K)->x);
 auto f=[&](int train){
   m.batch(a,10,3,1,train?.2:0,.4,.06,7,291,train,y);
   if(train)return y[0];
   double sum=0;
   for(int i=0;i<3;i++){
     Model::Seq s(m,false);T v=s.encode(a+i*10+4,3,m.K);
     T h=s.t.mat(m.Fp,v,m.fb);
     for(int j=0;j<m.z;j++)sum+=pow(h->x[j]-anchor[i][j],2);
   }
   return y[0]+.2*sum/9;
 };
 double pred=f(1);
 if(abs(pred-f(0))>1e-10)return 2;
 for(auto &p:m.params){
   for(size_t j=0;j<p.x.size();j++){
    auto &x=p.x[j];double old=x,h=1e-5;
    x=old+h;double high=f(0);x=old-h;double low=f(0);x=old;
    double num=(high-low)/(2*h),ad=p.g[j],diff=abs(ad-num);
    worst=max(worst,diff);checks++;
    if(!isfinite(ad)||!isfinite(num)||diff>1e-7+1e-4*max(abs(num),abs(ad))){
        cerr<<"FAIL: "<<checks<<" num="<<num<<" grad="<<ad<<"\n";return 1;
    }
   }
 }
 cout<<"FP64 OK. Pesos verificados: "<<checks<<". Erro absoluto máximo: "<<worst<<"\n";
}
