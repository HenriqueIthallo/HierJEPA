#define CHECK64
#include "../engine.cpp"
#include "../roll.hpp"
#include <iostream>
int main(){
 Model m(6,5,4,2,1,13,42);m.setup(4,16,0,0,0);m.extend(1,7,4,2,1);
 int a[40]={36,4,4,36};for(int i=4;i<40;i++)a[i]=(i*7)%13;
 auto loss=[&](){double out[7]={};if(jl_roll(&m,a,40,1,4,0,0,out))throw runtime_error("invalid");return out[0];};
 loss();double worst=0;int checks=0;
 for(auto& p:m.params)for(int j=0;j<(int)p.x.size();j++){
  auto&x=p.x[j];double v=x,h=1e-6;
  x=v+h;auto high=loss();x=v-h;auto low=loss();x=v;loss();
  double diff=abs(p.g[j]-(high-low)/(2*h));if(!isfinite(diff))return 1;
  worst=max(worst,diff);checks++;
 }
 cout<<"V3 FP64 checks="<<checks<<" maxerr="<<worst<<endl;
 return worst>1e-5;
}
