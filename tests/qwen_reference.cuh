void checkQwenTiles(){
    using namespace qw;
    constexpr int n=137,size=48*128*128;
    std::vector<qw::Work> rows(n);
    std::vector<float> initial(size),ref(size),got(size),saved(size),a(n*inner),y(n*inner);
    std::mt19937 rng(113);
    auto sample=[&](){return float(int(rng()%20001)-10000)*.0001f;};
    float params[96];
    for(int h=0;h<48;h++){params[h]=-.001f*(h+1);params[48+h]=-.5f;}
    for(auto& w:rows){
        for(float& v:w.alpha)v=sample();
        for(float& v:w.beta)v=sample();
        for(float& v:w.q)v=.14f*sample();
    }
    for(float& v:initial)v=.01f*sample();
    Arena work(n*sizeof(qw::Work)),stateBuf(4*size),coeff(sizeof(params)),checkpoint(4*size);
    auto b=(qw::Work*)work.ptr;
    auto m=(float*)stateBuf.ptr,p=(float*)coeff.ptr,snap=(float*)checkpoint.ptr;
    check(cudaMemcpy(b,rows.data(),n*sizeof(qw::Work),cudaMemcpyHostToDevice));
    check(cudaMemcpy(p,params,sizeof(params),cudaMemcpyHostToDevice));
    check(cudaMemcpy(m,initial.data(),4*size,cudaMemcpyHostToDevice));
    delta<<<dim3(32,48),128>>>(b,m,p,p+48,n,snap);
    check(cudaMemcpy2D(a.data(),inner*4,b->context,sizeof(qw::Work),inner*4,n,cudaMemcpyDeviceToHost));
    check(cudaMemcpy(ref.data(),m,4*size,cudaMemcpyDeviceToHost));
    check(cudaMemcpy(saved.data(),snap,4*size,cudaMemcpyDeviceToHost));
    check(cudaMemcpy(m,initial.data(),4*size,cudaMemcpyHostToDevice));
    qw::Tensor tc;
    wy::run(tc.handle,b,m,p,p+48,n,snap,(__half*)tc.weights.ptr,(__half*)tc.inputs.ptr,(float*)tc.outputs.ptr);
    check(cudaMemcpy2D(y.data(),inner*4,b->context,sizeof(qw::Work),inner*4,n,cudaMemcpyDeviceToHost));
    auto diff=[](const auto& x,const auto& z){
        float worst=0;
        for(size_t i=0;i<x.size();i++){
            float e=fabsf(x[i]-z[i]);
            if(!std::isfinite(e))throw std::runtime_error("nonfinite WY");
            worst=std::max(worst,e);
        }
        return worst;
    };
    check(cudaMemcpy(got.data(),m,4*size,cudaMemcpyDeviceToHost));
    float contextError=diff(a,y),stateError=diff(ref,got);
    check(cudaMemcpy(got.data(),snap,4*size,cudaMemcpyDeviceToHost));
    float checkpointError=diff(saved,got);
    printf("Qwen WY C64 max_abs context=%g state=%g checkpoint=%g\n",contextError,stateError,checkpointError);
    require(contextError<.0001f&&stateError<.001f&&checkpointError<.001f,"WY drift");
    KV raw{};
    for(float& v:raw.k)v=sample();
    for(float& v:raw.v)v=sample();
    for(float& v:raw.idx)v=sample();
    PackedKV packed{};
    check(cudaMemcpy(m,&raw,sizeof(raw),cudaMemcpyHostToDevice));
    packKV<<<32,32>>>((KV*)m,(PackedKV*)snap);
    check(cudaMemcpy(&packed,snap,sizeof(packed),cudaMemcpyDeviceToHost));
    float err=0;
    for(int i=0;i<512;i++){
        err=std::max(err,fabsf(raw.k[i]-packed.k[i]*__half2float(packed.ks[i/32])));
        err=std::max(err,fabsf(raw.v[i]-packed.v[i]*__half2float(packed.vs[i/32])));
        if(i<128)require(fabsf(raw.idx[i]-__half2float(packed.idx[i]))<.0005f,"index packing");
    }
    printf("Qwen INT8 max_abs=%g\n",err);
    require(err<.0045f,"KV packing");
    // Deliberate ties and an incomplete block at the causal boundary.
    for(int tokens:{2053,7850,65535,65536}){
        int blocks=tokens/4;
        std::vector<int> order(blocks);
        std::iota(order.begin(),order.end(),0);
        auto& row=rows[0];
        for(int i=0;i<blocks;i++)row.score[i]=tokens==65536?0.f:float((i*37)%89);
        std::stable_sort(order.begin(),order.end(),[&](int x,int y){return row.score[x]>row.score[y];});
        std::sort(order.begin(),order.begin()+512);
        check(cudaMemcpy(b->score,row.score,blocks*4,cudaMemcpyHostToDevice));
        chooseBlocks<<<1,256>>>(b,tokens-1);
        check(cudaMemcpy(row.ids,b->ids,sizeof(row.ids),cudaMemcpyDeviceToHost));
        for(int j=0;j<2048;j++)require(row.ids[j]==4*order[j/4]+j%4,"index top-512");
        for(int j=0;j<tokens%4;j++)require(row.ids[2048+j]==4*blocks+j,"index tail");
    }
    // Cross a 128-query tile boundary and exercise the padded final tile.
    Arena full(n*sizeof(KV)),compressed(n*sizeof(PackedKV));
    std::vector<KV> data(n);
    for(auto& row:data){
        for(auto& v:row.k)v=sample();
        for(auto& v:row.v)v=sample();
    }
    check(cudaMemcpy(full.ptr,data.data(),n*sizeof(KV),cudaMemcpyHostToDevice));
    auto kv=(PackedKV*)compressed.ptr;
    packKV<<<dim3(32,n),32>>>((KV*)full.ptr,kv);
    packedScores<<<dim3((n+3)/4,24,n),128>>>(b,kv,0);
    packedAttend<<<dim3(24,n),256>>>(b,kv,0);
    check(cudaMemcpy2D(a.data(),inner*4,b->context,sizeof(qw::Work),inner*4,n,cudaMemcpyDeviceToHost));
    Arena partial(8*24*maxSplits*sizeof(AttnPart));
    for(int i=0;i<n;i+=8)
        decodeKV(b+i,kv,i,std::min(8,n-i),(AttnPart*)partial.ptr,nullptr);
    check(cudaMemcpy2D(y.data(),inner*4,b->context,sizeof(qw::Work),inner*4,n,cudaMemcpyDeviceToHost));
    float splitError=diff(a,y);
    printf("Qwen split KV max_abs=%g\n",splitError);
    require(splitError<.00001f,"split KV drift");
    tc.attention(b,kv,0,n);
    check(cudaMemcpy2D(y.data(),inner*4,b->context,sizeof(qw::Work),inner*4,n,cudaMemcpyDeviceToHost));
    float gqa=diff(a,y);
    printf("Qwen sparse selection through 65536 PASS, tiled INT8 GQA max_abs=%g\n",gqa);
    require(gqa<.001f,"tiled INT8 GQA drift");
    Arena sparse(7850*sizeof(PackedKV));
    for(int i=0;i<7850;i+=n)
        check(cudaMemcpy(sparse.ptr+i*sizeof(PackedKV),kv,std::min(n,7850-i)*sizeof(PackedKV),cudaMemcpyDeviceToDevice));
    auto timeline=(PackedKV*)sparse.ptr;
    for(int pos:{2047,7842}){
        scoreIndex<<<dim3(((pos+8)/4+3)/4,8),128>>>(b,timeline,(pos+8)/4);
        chooseBlocks<<<8,256>>>(b,pos);
        packedScores<<<dim3(513,24,8),128>>>(b,timeline,pos);
        packedAttend<<<dim3(24,8),256>>>(b,timeline,pos);
        check(cudaMemcpy2D(a.data(),inner*4,b->context,sizeof(qw::Work),inner*4,8,cudaMemcpyDeviceToHost));
        decodeKV(b,timeline,pos,8,(AttnPart*)partial.ptr,nullptr);
        check(cudaMemcpy2D(y.data(),inner*4,b->context,sizeof(qw::Work),inner*4,8,cudaMemcpyDeviceToHost));
        require(diff(a,y)<.001f,"sparse split KV drift");
    }
}

// Independent double-precision, unblocked recurrences and dense GQA.
void checkQwen(){
    auto cpu=std::make_unique<qw::Work>();
    auto& h=*cpu;
    Arena work(sizeof(h)),memory(48*128*128*4),params(96*4),cache(5*sizeof(qw::KV));
    auto b=(qw::Work*)work.ptr;
    float ab[96];
    for(int i=0;i<48;i++){
        h.alpha[i]=.03f*i;h.beta[i]=.8f-.08f*i;
        ab[i]=-.01f*(i+1);ab[48+i]=-.7f;
    }
    std::vector<float> m(48*128*128);
    for(int i=0;i<m.size();i++)m[i]=float(.09*sin(i));
    for(int i=0;i<10240;i++)h.q[i]=float(.12*cos(.002*i*i));
    check(cudaMemcpy(work.ptr,&h,sizeof(h),cudaMemcpyHostToDevice));
    check(cudaMemcpy(memory.ptr,m.data(),4*m.size(),cudaMemcpyHostToDevice));
    check(cudaMemcpy(params.ptr,ab,sizeof(ab),cudaMemcpyHostToDevice));
    qw::delta<<<dim3(32,48),128>>>(b,(float*)memory.ptr,(float*)params.ptr,(float*)params.ptr+48);
    check(cudaMemcpy(&h,work.ptr,sizeof(h),cudaMemcpyDeviceToHost));
    double worst=0;
    for(int a=0;a<48;a++)for(int c=0;c<128;c++){
        auto q=h.q+128*(a%16),k=q+2048,col=m.data()+(128*a+c)*128;
        double g=pow(1+exp(double(h.alpha[a])+ab[48+a]),double(ab[a]));
        double d=h.q[4096+a*128+c],y=0;
        for(int j=0;j<128;j++)d-=k[j]*g*col[j];
        for(int j=0;j<128;j++)y+=q[j]*(g*col[j]+k[j]*d/(1+exp(-double(h.beta[a]))));
        double err=fabs(y/sqrt(128.)-h.context[a*128+c]);
        require(err<2e-6,"Qwen GDN mismatch");worst=std::max(worst,err);
    }
    qw::KV rows[5]{};
    for(int i=0;i<5;i++)for(int j=0;j<512;j++){
        rows[i].k[j]=float(cos(i-j));rows[i].v[j]=float(sin(i+j*.5));
    }
    check(cudaMemcpy(cache.ptr,rows,sizeof(rows),cudaMemcpyHostToDevice));
    qw::attentionScores<<<dim3(2,24),128>>>(b,(qw::KV*)cache.ptr,5,false);
    qw::attend<<<24,256>>>(b,(qw::KV*)cache.ptr,5,false);
    check(cudaMemcpy(&h,work.ptr,sizeof(h),cudaMemcpyDeviceToHost));
    for(int a=0;a<24;a++){
        double prob[5],total=0;
        auto q=h.q+512*a;int base=(a/12)*256;
        for(int i=0;i<5;i++){
            double z=0;
            for(int j=0;j<256;j++)z+=double(q[j])*rows[i].k[base+j];
            total+=(prob[i]=exp(z/16));
        }
        for(int j=0;j<256;j++){
            double y=0;
            for(int i=0;i<5;i++)y+=prob[i]*rows[i].v[base+j];
            double err=fabs(y/total/(1+exp(-double(q[256+j])))-h.context[256*a+j]);
            require(err<2e-6,"Qwen attention mismatch");worst=std::max(worst,err);
        }
    }
    std::cout<<"Qwen delta/GQA FP64 max abs "<<worst<<"\n";
}
