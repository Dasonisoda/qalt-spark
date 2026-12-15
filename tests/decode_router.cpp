// Host-only. The representation must survive bitwise round trips, including -0.
#include "../src/router_pack.hpp"
#include <array>
#include <cassert>
int main(){
    std::array<uint32_t,65536> values;
    for(uint32_t i=0;i<values.size();i++)values[i]=i<<16;
    values.back()|=1;
    auto before=values;
    assert(!tc::packRouter(values.data(),values.size()));
    assert(values==before);
    values.back()^=1;
    assert(tc::packRouter(values.data(),values.size()));
    for(uint32_t i=0;i<values.size();i++){
        uint16_t packed;
        std::memcpy(&packed,reinterpret_cast<const char*>(values.data())+2*i,2);
        assert(packed==i);
    }
}
