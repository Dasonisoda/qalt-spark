#pragma once
#include <fstream>
#include <filesystem>
#include <vector>
#include <unordered_map>
#include <array>
#include <string>
#include <stdexcept>
#include <cstdint>
#include <algorithm>
#include <cmath>
namespace tc {
constexpr int D=5120,H=2304,N=384,L=40,K=6,B=8,U=B*K;
constexpr size_t unit=8110080; // largest compressed matrix, Q5_K
inline void require(bool test,const std::string& s){if(!test)throw std::runtime_error(s);}
struct Tensor { int file,type; uint64_t off,bytes; std::vector<uint64_t> shape; };
struct Ref { int file,type; uint64_t off,bytes; };
struct Index {
    std::array<std::ifstream,4> files;
    std::unordered_map<std::string,Tensor> dir;
    std::array<Ref,L> router;
    std::array<std::array<Ref,3>,L> expert,shared;
    std::array<std::array<float,N>,L> bias;
    std::array<std::array<float,D>,L> norm;
    template<class T> static T num(std::istream& s){T v{};s.read((char*)&v,sizeof v);return v;}
    static std::string str(std::istream& s){
        auto n=num<uint64_t>(s); require(n>0&&n<=512,"invalid GGUF string");
        std::string t(n,' ');s.read(t.data(),n);return t;
    }
    static size_t stride(int type){
        switch(type){case 13:return 176;case 16:return 66;case 17:return 74;case 18:return 98;case 19:return 50;case 22:return 82;case 29:return 56;}
        throw std::runtime_error("unsupported expert quantization");
    }
    void parse(const std::filesystem::path& path){
        auto& s=files[0];s.exceptions(std::ios::failbit|std::ios::badbit);s.open(path,std::ios::binary);
        auto size=std::filesystem::file_size(path);
        char magic[8];s.read(magic,8);
        require(std::string(magic,8)==std::string("5090V24\0",8)&&num<uint32_t>(s)==1,"expected .5090v24 version 1");
        auto n=num<uint32_t>(s);
        require(n==1042&&num<uint32_t>(s)==L&&num<uint32_t>(s)==N,"unexpected model layout");
        uint64_t limit=262144;
        for(unsigned i=0;i<n;i++){
            auto key=str(s); Tensor t{};
            t.type=int(num<uint32_t>(s));
            auto rank=num<uint32_t>(s);t.file=int(num<uint32_t>(s));
            require(rank>=1&&rank<=4&&num<uint32_t>(s)==0,"bad tensor record");
            t.off=num<uint64_t>(s);t.bytes=num<uint64_t>(s);
            while(rank--)t.shape.push_back(num<uint64_t>(s));
            bool remote=key.find("_exps.")!=std::string::npos;
            require(t.file==int(remote)&&t.bytes&&dir.emplace(key,t).second,"invalid tensor "+key);
            if(remote)require(t.off==0,"bad expert descriptor");
            else{
                require(t.off%4096==0&&t.off>=limit&&t.off<size&&t.bytes<=size-t.off,"invalid dense extent");
                limit=t.off+t.bytes;
            }
        }
        require(s.tellg()<=262144&&limit==size,"unexpected container size");
    }
    void read(Ref r,void* dst){
        require(r.file==0,"routed weights require two NVMe shards");auto& s=files.at(r.file);s.seekg(r.off);s.read((char*)dst,r.bytes);
    }
    explicit Index(const char* folder){
        auto root=std::filesystem::u8path(folder);
        if(root.filename().empty())root=root.parent_path();
        parse(std::filesystem::is_regular_file(root)?root:root/(root.filename().string()+".5090v24"));
        for(int l=0;l<L;l++){
            std::string prefix="blk."+std::to_string(l)+".";
            auto get=[&](std::string key,std::vector<uint64_t> dims,int type,uint64_t bytes){
                const auto& t=dir.at(prefix+key);
                require(t.shape==dims && t.type==type && t.bytes==bytes,"shape, format or extent mismatch "+prefix+key);
                return Ref{t.file,type,t.off,bytes};
            };
            int kind=dir.at(prefix+"ffn_gate_inp.weight").type;
            require(kind==0||kind==30,"expected F32/BF16 router");
            router[l]=get("ffn_gate_inp.weight",{D,N},kind,(kind==0?4:2)*D*N);
            read(get("exp_probs_b.bias",{N},0,4*N),bias[l].data());
            read(get("ffn_norm.weight",{D},0,4*D),norm[l].data());
            for(int r=0;r<3;r++){
                std::string root=r==0?"ffn_gate":r==1?"ffn_up":"ffn_down";
                uint64_t a=r==2?H:D,b=r==2?D:H;
                auto name=root+"_exps.weight";
                int type=dir.at(prefix+name).type;
                size_t bytes=a*b/256*stride(type);
                require(type!=13 && bytes<=unit,"unsupported routed matrix");
                auto t=get(name,{a,b,N},type,bytes*N);t.bytes=bytes;
                expert[l][r]=t;
                shared[l][r]=get(root+"_shexp.weight",{a,b},13,unit);
            }
        }
    }
    Ref matrix(int layer,int id,int role)const{
        if(id==N)return shared[layer][role];
        auto t=expert[layer][role];t.off+=id*t.bytes;return t;
    }
};
}