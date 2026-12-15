#pragma once
namespace tc {
// Layers 21..39 use the bank produced at layer 20 and their local SWA.
// Keep whole trailing chunks and enough extra history for a live rewind.
// A segment ends at the next state we publish, including a snapshot.
constexpr int cedSplit(int start,int end,int chunk){
    constexpr int tail=2560;
    int aligned=end>=tail?(end-tail)/chunk*chunk:0;
    return aligned>start?aligned:start;
}
}
