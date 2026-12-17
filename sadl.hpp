// SADL, eqs. 2-10. Matrizes no espaço das amostras usando det(I+AB)=det(I+BA).
using Mat=vector<vector<double>>;
inline Mat zero(int n){return Mat(n,vector<double>(n));}
inline Mat mm(const Mat&a,const Mat&b){
 int n=a.size();Mat c=zero(n);
 for(int i=0;i<n;i++)for(int k=0;k<n;k++)for(int j=0;j<n;j++)c[i][j]+=a[i][k]*b[k][j];
 return c;
}
inline Mat inv(Mat a,double& ld){
 int n=a.size();Mat b=zero(n);ld=0;
 for(int i=0;i<n;i++)b[i][i]=1;
 for(int i=0;i<n;i++){
  int p=i;for(int k=i+1;k<n;k++)if(abs(a[k][i])>abs(a[p][i]))p=k;
  swap(a[i],a[p]);swap(b[i],b[p]);double q=a[i][i];
  if(abs(q)<1e-18)throw runtime_error("SADL singular");
  ld+=log(abs(q));
  for(int j=0;j<n;j++){a[i][j]/=q;b[i][j]/=q;}
  for(int k=0;k<n;k++)if(k!=i){
   double r=a[k][i];for(int j=0;j<n;j++){a[k][j]-=r*a[i][j];b[k][j]-=r*b[i][j];}
  }
 }
 return b;
}
struct Supply{
 static constexpr double eps=1e-8,gamma=1,rho=.01;
 int n,d;double e=0,tau=0,exc,r,den;
 Mat x,u,g,ie,ir,w;
 Supply(const vector<V>& data):n(data.size()),d(data[0].size()),g(zero(n)){
  for(auto& row:data)u.emplace_back(row.begin(),row.end());
  x=u;
  for(int j=0;j<d;j++){
   double a=0;for(auto& row:u){a+=row[j]/n;e+=row[j]*row[j]/(n*d);}
   for(auto& row:x)row[j]-=a;
  }
  for(int i=0;i<n;i++)for(int k=0;k<n;k++){
   for(int j=0;j<d;j++)g[i][k]+=x[i][j]*x[k][j]/n;
   if(i==k)tau+=g[i][k]/d;
  }
  Mat a=g,b=g;r=rho*max(tau,eps);
  for(int i=0;i<n;i++){
   for(double& v:a[i])v*=gamma/max(e,eps);
   a[i][i]+=1;b[i][i]+=r;
  }
  int m=min(n-1,d);den=m*log1p(gamma*d/m);
  double l;ie=inv(a,l);exc=max(0.,l/den);ir=inv(b,l);w=mm(g,ir);
 }
};
inline double supply(const vector<V>& H,const vector<V>& Z,double regfrac,vector<V>& grad,double* diag){
 Supply h(H),z(Z);int n=h.n,d=h.d;
 double gam=h.gamma,eps=h.eps,den=min({n-1,d,z.d})*log1p(gam);
 Mat a=mm(h.w,z.w);
 for(int i=0;i<n;i++){for(auto& x:a[i])x*=gam;a[i][i]++;}
 double ld;Mat b=inv(a,ld);
 double tr=max(0.,ld/den),k=min(tr,h.exc),q=sqrt(clamp(regfrac,0.,1.)*z.exc);
 diag[0]=q;diag[1]=h.exc;diag[2]=tr;
 if(k>=q)return 0;
 double l=log((q+eps)/(k+eps)),dl=-2*l/(k+eps);
 Mat dg;double de=0;
 if(h.exc<=tr){
  dg=h.ie;
  for(int i=0;i<n;i++)for(int j=0;j<n;j++){
   dg[i][j]*=gam/(max(h.e,eps)*h.den);
   if(h.e>eps)de-=dg[i][j]*h.g[i][j]/h.e;
  }
 }else{
  Mat dw=mm(z.w,b);dg=mm(mm(h.ir,dw),h.ir);double dr=0;
  for(int i=0;i<n;i++)for(int j=0;j<n;j++){
   dg[i][j]*=h.r*gam/den;dr-=dg[i][j]*h.g[i][j]/h.r;
  }
  if(h.tau>eps)for(int i=0;i<n;i++)dg[i][i]+=dr*h.rho/d;
 }
 for(int j=0;j<d;j++){
  vector<double> t(n);double avg=0;
  for(int i=0;i<n;i++){for(int p=0;p<n;p++)t[i]+=(dg[i][p]+dg[p][i])*h.x[p][j];avg+=t[i]/n;}
  for(int i=0;i<n;i++)grad[i][j]+=dl*(t[i]-avg+2*de*h.u[i][j]/d)/n;
 }
 return l*l;
}
