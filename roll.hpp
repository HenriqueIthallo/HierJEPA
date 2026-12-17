// Roll-Language. Two independent causal sequences. Forecast receives prefix only.
extern "C" int jl_roll(Model*m,const int* data,int stride,int N,int hops,int step,double lr,double *o){
 try{
  if(m->packedOnly || N<=0 || hops<0 || hops>8)return -1;
  for(auto&p:m->params)fill(p.g.begin(),p.g.end(),0);
  double ce=0,loss=0;int n=m->z;
  for(int i=0;i<N;i++){
   auto a=data+i*stride;int k=a[1];auto ids=a+4;
   if(k<1||a[0]!=k+32||a[0]+4>stride)return -1;
   for(int j=0;j<a[0];j++)if(ids[j]<0||ids[j]>=m->vocab)return -1;
   Model::Seq left(*m,true),right(*m,true);
   T y=nullptr,z=nullptr;
   for(int j=0;j<k+15;j++){
    T logits;T v=left.step(ids[j],m->K,&logits);
    if(j+1==k)y=v;
    if(j+1>=k)ce+=left.t.ce(logits,ids[j+1],1./(32*N))/(32*N);
   }
   for(int j=0;j<31;j++){
    T logits;T v=right.step(ids[k+j],m->K,&logits);
    if(j==15)z=v;
    if(j>=15)ce+=right.t.ce(logits,ids[k+j+1],1./(32*N))/(32*N);
   }
   if(hops){
    for(int h=0;h<hops;h++)y=left.t.act(left.t.mat(m->Fp,y,m->fb),false);
    for(int j=0;j<n;j++){
     double v=y->x[j]-z->x[j];
     loss+=v*v/(n*N);y->g[j]+=.16*v/(n*N);z->g[j]-=.16*v/(n*N);
    }
   }
   left.t.backward();right.t.backward();
  }
  o[0]=ce+.08*loss;o[1]=ce;o[2]=loss;
  if(!isfinite(o[0]))return -1;
  if(step)m->adam(lr,step,1,.01,true,hops,o);
  return 0;
 }catch(...){return -1;}
}
