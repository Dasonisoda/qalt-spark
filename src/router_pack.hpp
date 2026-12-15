#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace tc {
// Some GGUF packs expand BF16 router weights to F32. Only remove zero low
// halves. Check the whole matrix first so a fallback never sees partial data.
inline bool packRouter(void* storage,size_t count){
    auto p=static_cast<unsigned char*>(storage);
    for(size_t i=0;i<count;i++){
        uint32_t bits;
        std::memcpy(&bits,p+4*i,4);
        if(bits&65535u)return false;
    }
    for(size_t i=0;i<count;i++){
        uint32_t bits;
        std::memcpy(&bits,p+4*i,4);
        uint16_t hi=uint16_t(bits>>16);
        std::memcpy(p+2*i,&hi,2);
    }
    return true;
}
}
