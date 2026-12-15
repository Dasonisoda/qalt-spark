#include "../src/core.cu"
#include <iostream>
// Read-only replay of the audited three-tap validation trajectories.
// Compare every anchor after a discarded suffix with the same anchor
// after a pure teacher-forced prefix, including after a context reset.
int main() try {
    require(getenv("TC_MODEL_DIR"),"use tests/eagle_replay.py");
    auto index=std::make_unique<Index>(getenv("TC_MODEL_DIR"));
    constexpr size_t bytes=V*size_t(3520);
    Arena emb(bytes,true),head(bytes),norms(D*sizeof(float)),state(sizeof(State));
    auto load=[&](const char* name,size_t n){
        auto& t=index->dir.at(name);
        require(t.bytes==n,"wrong tensor size");
        index->read({t.file,t.type,t.off,t.bytes},emb.ptr);
    };
    load("output.weight",bytes);check(cudaMemcpy(head.ptr,emb.ptr,bytes,cudaMemcpyHostToDevice));
    load("output_norm.weight",4*D);check(cudaMemcpy(norms.ptr,emb.ptr,4*D,cudaMemcpyHostToDevice));
    load("token_embd.weight",bytes);
    Stream s;
    eagle::Draft draft(emb.ptr,head.ptr,(float*)norms.ptr,s);
    auto d=(State*)state.ptr;
    std::ifstream f("eagle/eval_v2.raw",std::ios::binary);
    std::vector<HiddenWriter::MultiRecord> data(1042);
    require(bool(f.read((char*)data.data(),data.size()*sizeof(data[0]))),"missing validation rows");
    int start=0,prompt,n;
    std::vector<float> h(3*D);
    while(std::cin>>prompt>>n){
        int len=prompt+n-1;
        require(prompt>=2&&len+4<CTX&&start+len<=data.size(),"bad lengths");
        std::vector<int> reference(len);
        std::vector<float> confidence(len);
        int matched=0;
        for(int pass=0;pass<2;pass++){
            draft.reset();
            for(int i=0;i<len;i++){
                auto& row=data[start+i];
                if(i>=prompt-1){
                    int ids[4];float probs[4];
                    int count=draft.propose(i,row.input,pass?4:1,0,ids,probs);
                    require(count>0,"empty draft");
                    if(pass){
                        require(ids[0]==reference[i]&&probs[0]==confidence[i],"KV rollback mismatch");
                        matched+=ids[0]==row.target;
                    }else{reference[i]=ids[0];confidence[i]=probs[0];}
                }
                for(int j=0;j<3*D;j++)h[j]=float(row.features[j]);
                check(cudaMemcpyAsync(d->taps,h.data(),2*D*4,cudaMemcpyHostToDevice,s));
                check(cudaMemcpyAsync(d->x,h.data()+2*D,D*4,cudaMemcpyHostToDevice,s));
                draft.commit(d,i,row.input);
                check(cudaStreamSynchronize(s));
            }
        }
        std::cout<<"native matched "<<matched<<"/"<<n<<" rollback PASS\n";
        start+=len;
    }
    require(start==1042,"incomplete coverage");
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
