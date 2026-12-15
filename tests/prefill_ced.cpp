// CPU-only scheduling regression test. No model, CUDA toolkit or server needed.
#include "../src/ced_prefill.hpp"
#include <cassert>
#include <algorithm>
int main(){
    constexpr int chunk=2048;
    using tc::cedSplit;
    static_assert(cedSplit(0,4096,chunk)==0);
    static_assert(cedSplit(0,4608,chunk)==2048);
    static_assert(cedSplit(0,151803,chunk)==147456);
    static_assert(cedSplit(152719,165825,chunk)==161792);
    static_assert(cedSplit(152719,154000,chunk)==152719);
    for(int start: {0,1,127,2047,2048,10683,152719,1041000})
        for(int n=1;n<=18000&&start+n<=1048576;++n){
            int end=start+n, split=cedSplit(start,end,chunk);
            assert(split>=start&&split<end);
            if(split==start)continue;
            assert(split%chunk==0);
            // A possible 128-token rewind must not reach any contaminated row.
            assert(end-split>=19*127+1+128);
            assert(end-split<2560+chunk);
        }
}
