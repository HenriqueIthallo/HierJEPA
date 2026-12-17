#define CHECK64
#include "../engine.cpp"
#include <iostream>
#include <cassert>
int main(){
 double worst=0;
 for(int branch=0;branch<2;branch++){
  mt19937 rng(9); normal_distribution<double> R;
  vector<V> h(8,V(4)),z=h,gr=h;double diag[3];
  for(int i=0;i<8;i++)for(int j=0;j<4;j++){
    h[i][j]=R(rng)+(branch?0:3);z[i][j]=branch?R(rng):h[i][j]-3;
  }
  double l=supply(h,z,1,gr,diag);
  assert(l>0&&((diag[1]>diag[2])==branch));
  auto f=[&](){vector<V>g(8,V(4));return supply(h,z,1,g,diag);};
  for(int i=0;i<8;i++)for(int j=0;j<4;j++){
   auto&x=h[i][j];double a=x;x=a+1e-5;double p=f();x=a-1e-5;double q=f();x=a;
   worst=max(worst,abs(gr[i][j]-(p-q)/2e-5));
  }
  cout<<"SADL q exc tr "<<diag[0]<<" "<<diag[1]<<" "<<diag[2]<<" maxerr "<<worst<<endl;
 }
 assert(worst<1e-5);
 Model m(5,4,3,2,2,10,7);m.setup(2,4,1,0,.06);
 int a[]={8,4,1,8,1,2,3,4,5,6,7,8, 8,4,1,8,3,2,7,1,8,2,4,2, 8,4,1,8,9,1,2,3,2,5,4,8};
 double y[14];auto f=[&](int t){m.batch(a,12,3,1,.08,0,.01,8,45,t,y);return y[0];};
 f(1);worst=0;
 for(auto&p:m.params)for(int j=0;j<(int)p.x.size();j++){
   double&x=p.x[j];double v=x;x=v+1e-7;double u=f(0);x=v-1e-7;double b=f(0);x=v;
   worst=max(worst,abs(p.g[j]-(u-b)/2e-7));
 }
 cout<<"Joint + SIG + MTP "<<m.size<<" maxerr "<<worst<<endl;assert(worst<1e-5);
}
