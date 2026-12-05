// Experimental portable Zstd encoder: sparse earliest-position hash, segmented
// greedy parse, raw literals, predefined FSE sequence coding and GPU packing.
// No intermediate sequences leave the GPU. Each frame has independent blocks.
#ifndef BLOCK
#define BLOCK 32768u
#endif
#define FRAME 262144u
#ifndef SEG
#define SEG 512u
#endif
#define PARTS (BLOCK / SEG)
#define BLOCKS (FRAME / BLOCK)
#define OUT_BLOCKS (FRAME / SEG)
#ifndef HASH_BITS
#define HASH_BITS 13u
#endif
#define HASH_SIZE (1u << HASH_BITS)
#define MAX_SEQ (SEG / 4u)
#define SLOT (SEG * 2u + 32u)

// All block bases are 32-bit aligned. Explicit aligned loads also avoid
// the Rusticl unaligned vector-load miscompilation observed on Renoir.
inline uint load4(__global const uchar *base,uint pos) {
    __global const uint *words=(__global const uint*)base;
    uint shift=(pos&3u)*8u, a=words[pos>>2];
    return shift?(a>>shift)|(words[(pos>>2)+1]<<(32u-shift)):a;
}
#ifdef LOCAL_INPUT
inline uint local_load4(__local const uint *words,uint pos){
    uint shift=(pos&3u)*8u,a=words[pos>>2];
    return shift?(a>>shift)|(words[(pos>>2)+1]<<(32u-shift)):a;
}
#define MATCH_LOAD(p) local_load4(local_src,p)
#define MATCH_BYTE(p) ((uchar)(local_src[(p)>>2]>>(((p)&3u)*8u)))
#else
#define MATCH_LOAD(p) load4(src,p)
#define MATCH_BYTE(p) src[p]
#endif
#ifdef OPEN_HASH
// Store a fingerprint and the earliest exact matching byte position.
// Bounded linear probing resolves collisions instead of silently dropping
// every word after the first occupant of a bucket.
inline uint hash_word(uint v){
    v^=v>>16;v*=0x7feb352du;v^=v>>15;v*=0x846ca68bu;return v^(v>>16);
}
#ifndef HASH_PROBES
#define HASH_PROBES 8u
#endif
#ifdef POSITION_BANKS
#define BANK_SIZE (HASH_SIZE/POSITION_BANKS)
#define BANK_WIDTH (BLOCK/POSITION_BANKS)
#define HASH_INDEX(h,p,probe) (((p)/BANK_WIDTH)*BANK_SIZE+(((h)+(probe))&(BANK_SIZE-1u)))
#else
#define HASH_INDEX(h,p,probe) (((h)+(probe))&(HASH_SIZE-1u))
#endif
#ifdef ORDERED_BUCKETS
// Bounded sorting network of atomic minima. Every slot monotonically
// improves; displace the larger distinct tagged entry to the next way.
// Exact equality is always checked before emitting a match.
#define BUCKET_BASE(h) (((h)&(HASH_SIZE/ORDERED_BUCKETS-1u))*ORDERED_BUCKETS)
#define HASH_INSERT(v,p) do { \
    uint h=hash_word(v),entry=(h&0xffff0000u)|(p),base=BUCKET_BASE(h); \
    for(uint way=0;way<ORDERED_BUCKETS;way++){ \
        uint old=atomic_min((volatile __local uint*)&heads[base+way],entry); \
        if(old==0xffffffffu)break; \
        if((old&0xffff0000u)==(entry&0xffff0000u)&&MATCH_LOAD(old&65535u)==MATCH_LOAD(entry&65535u))break; \
        entry=max(old,entry); \
    } \
}while(0)
#define HASH_FIND(v,at,prev) do { \
    uint h=hash_word(v),tag=h&0xffff0000u,base=BUCKET_BASE(h); \
    for(uint way=0;way<ORDERED_BUCKETS;way++){ \
        uint entry=heads[base+way],candidate=entry&65535u; \
        if((entry&0xffff0000u)>tag)break; \
        if((entry&0xffff0000u)==tag&&candidate<(at)&&MATCH_LOAD(candidate)==(v)){ \
            (prev)=candidate;break; \
        } \
    } \
}while(0)
#else
#define HASH_INSERT(v,p) do { \
    uint h=hash_word(v),tag=h&0xffff0000u,entry=tag|(p); \
    for(uint probe=0;probe<HASH_PROBES;probe++){ \
        volatile __local uint *slot=&heads[HASH_INDEX(h,p,probe)]; \
        uint old=atomic_cmpxchg(slot,0xffffffffu,entry); \
        if(old==0xffffffffu)break; \
        if((old&0xffff0000u)==tag&&MATCH_LOAD(old&65535u)==(v)){ \
            atomic_min(slot,entry);break; \
        } \
    } \
}while(0)
#ifdef POSITION_BANKS
#define HASH_FIND(v,at,prev) do { \
    uint h=hash_word(v),tag=h&0xffff0000u; \
    for(int bank=(int)((at)/BANK_WIDTH);bank>=0;bank--){ \
        for(uint probe=0;probe<HASH_PROBES;probe++){ \
            uint entry=heads[HASH_INDEX(h,(uint)bank*BANK_WIDTH,probe)]; \
            if(entry==0xffffffffu)break; \
            uint candidate=entry&65535u; \
            if((entry&0xffff0000u)==tag&&candidate<(at)&&MATCH_LOAD(candidate)==(v)){ \
                (prev)=candidate;break; \
            } \
        } \
        if((prev)!=0xffffffffu)break; \
    } \
}while(0)
#else
#define HASH_FIND(v,at,prev) do { \
    uint h=hash_word(v),tag=h&0xffff0000u; \
    for(uint probe=0;probe<HASH_PROBES;probe++){ \
        uint entry=heads[(h+probe)&(HASH_SIZE-1u)]; \
        if(entry==0xffffffffu)break; \
        uint candidate=entry&65535u; \
        if((entry&0xffff0000u)==tag&&candidate<(at)&&MATCH_LOAD(candidate)==(v)){ \
            (prev)=candidate;break; \
        } \
    } \
}while(0)
#endif
#endif
#endif // ORDERED_BUCKETS
#ifdef LONG_HASH
#define LONG_SIZE (HASH_SIZE/2u)
#define HEAD_SIZE (HASH_SIZE+LONG_SIZE)
#define LONG_KEY(p) hash_word(MATCH_LOAD(p)^rotate(MATCH_LOAD((p)+4u),17u))
#define LONG_EQUAL(a,b) (MATCH_LOAD(a)==MATCH_LOAD(b)&&MATCH_LOAD((a)+4u)==MATCH_LOAD((b)+4u))
#define LONG_INSERT(p) do { \
    uint h=LONG_KEY(p),tag=h&0xffff0000u,entry=tag|(p); \
    for(uint probe=0;probe<HASH_PROBES;probe++){ \
        volatile __local uint *slot=&heads[HASH_SIZE+((h+probe)&(LONG_SIZE-1u))]; \
        uint old=atomic_cmpxchg(slot,0xffffffffu,entry); \
        if(old==0xffffffffu)break; \
        if((old&0xffff0000u)==tag&&LONG_EQUAL(old&65535u,p)){atomic_min(slot,entry);break;} \
    } \
}while(0)
#define LONG_FIND(at,prev) do { \
    uint h=LONG_KEY(at),tag=h&0xffff0000u; \
    for(uint probe=0;probe<HASH_PROBES;probe++){ \
        uint entry=heads[HASH_SIZE+((h+probe)&(LONG_SIZE-1u))]; \
        if(entry==0xffffffffu)break; \
        uint candidate=entry&65535u; \
        if((entry&0xffff0000u)==tag&&candidate<(at)&&LONG_EQUAL(candidate,at)){(prev)=candidate;break;} \
    } \
}while(0)
#else
#define HEAD_SIZE HASH_SIZE
#endif
inline uint key(uint v) {
#ifdef TWO_HASHES
    return (v * 2654435761u) >> (33u-HASH_BITS);
#else
    return (v * 2654435761u) >> (32u-HASH_BITS);
#endif
}
#ifdef TWO_HASHES
inline uint key2(uint v) {
    return HASH_SIZE/2u+((rotate(v,13u)*2246822519u)>>(33u-HASH_BITS));
}
#endif

__kernel void match_parse(__global const uchar *input, __global const uint *sizes,
                         __global uint2 *seqs, __global uint *counts,
                         uint stride) {
    uint block=get_group_id(0), lane=get_local_id(0), frame=block/BLOCKS;
    uint begin=(block%BLOCKS)*BLOCK;
    uint n=min(BLOCK,sizes[frame]>begin?sizes[frame]-begin:0u);
    __global const uchar *src=input+frame*FRAME+begin;
    __local uint heads[HEAD_SIZE];
#ifdef LOCAL_INPUT
    __local uint local_src[BLOCK/4];
    // Load the complete padded match domain cooperatively. Both history
    // and hash probes then use low-latency shared memory, not global gathers.
    for(uint i=lane;i<BLOCK/4;i+=get_local_size(0))
        local_src[i]=((__global const uint*)src)[i];
#endif
    for(uint i=lane;i<HEAD_SIZE;i+=get_local_size(0)) heads[i]=0xffffffffu;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint p=lane*stride;p+4<=n;p+=get_local_size(0)*stride){
        uint v=MATCH_LOAD(p);
#ifdef LONG_HASH
        if(p+8<=n && !(p>=stride&&LONG_EQUAL(p-stride,p)))LONG_INSERT(p);
#endif
        // Long repeated runs need only their first occurrence in the table.
        if(p>=stride && MATCH_LOAD(p-stride)==v) continue;
#ifdef OPEN_HASH
        HASH_INSERT(v,p);
#else
        atomic_min((volatile __local uint*)&heads[key(v)],p);
#ifdef TWO_HASHES
        atomic_min((volatile __local uint*)&heads[key2(v)],p);
#endif
#endif
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if(lane>=PARTS) return;
    uint first=lane*SEG, end=min(first+SEG,n);
    uint at=first, count=0;
#ifdef RECENT_MATCH
    uint recent1=0,recent2=0,recent3=0;
#endif
    __global uint2 *out=seqs+block*PARTS*MAX_SEQ+lane;
    while(at+4<=end){
        uint v=MATCH_LOAD(at), prev=0xffffffffu;
        // Nearby repeating data can avoid a hash lookup altogether.
        if(at>=1 && MATCH_LOAD(at-1)==v) prev=at-1;
        else if(at>=4 && MATCH_LOAD(at-4)==v) prev=at-4;
        else if(at>=8 && MATCH_LOAD(at-8)==v) prev=at-8;
        else {
#ifdef OPEN_HASH
            HASH_FIND(v,at,prev);
#else
            uint candidate=heads[key(v)];
            if(candidate<at && MATCH_LOAD(candidate)==v) prev=candidate;
#ifdef TWO_HASHES
            candidate=heads[key2(v)];
            if(candidate<at && MATCH_LOAD(candidate)==v && (prev==0xffffffffu||candidate>prev))prev=candidate;
#endif
#endif
        }
#ifdef LONG_HASH
        // An eight-byte key prevents common four-byte prefixes from
        // hiding much longer matches. Preserve short matches when absent.
        if(at+8<=end&&(prev==0xffffffffu||!LONG_EQUAL(prev,at))){
            uint candidate=0xffffffffu;
            LONG_FIND(at,candidate);
            if(candidate!=0xffffffffu)prev=candidate;
        }
#endif
        uint len=0;
        if(prev!=0xffffffffu){
            len=4;
            while(at+len+4<=end && MATCH_LOAD(at+len)==MATCH_LOAD(prev+len)) len+=4;
            while(at+len<end && MATCH_BYTE(at+len)==MATCH_BYTE(prev+len)) len++;
        }
#ifdef RECENT_MATCH
        // Repeated distances are often cheap to encode and improve match
        // quality on interleaved records. Test only established history.
        uint recent[3]={recent1,recent2,recent3};
        for(uint i=0;i<3;i++){
            uint d=recent[i];
            if(!d||d>at||at-d==prev||len==end-at)continue;
            uint candidate=at-d;
            if(MATCH_LOAD(candidate)!=v)continue;
            if(len>=4 && MATCH_BYTE(candidate+len)!=MATCH_BYTE(at+len))continue;
            uint l=4;
            while(at+l+4<=end&&MATCH_LOAD(at+l)==MATCH_LOAD(candidate+l))l+=4;
            while(at+l<end&&MATCH_BYTE(at+l)==MATCH_BYTE(candidate+l))l++;
            if(l>len||(l==len&&candidate>prev)){prev=candidate;len=l;}
        }
#endif
        if(!len){at++;continue;}
        uint distance=at-prev;
#ifdef RECENT_MATCH
        if(distance!=recent1){if(distance!=recent2)recent3=recent2;recent2=recent1;recent1=distance;}
#endif
        out[count*PARTS]=(uint2)(at|(len<<16),distance);count++;
        at+=len;
    }
    counts[block*PARTS+lane]=count;
}

__kernel void find_candidates(__global const uchar *input, __global const uint *sizes,
                         __global ushort *candidates,
                         uint stride) {
    uint block=get_group_id(0), lane=get_local_id(0), frame=block/BLOCKS;
    uint begin=(block%BLOCKS)*BLOCK;
    uint n=min(BLOCK,sizes[frame]>begin?sizes[frame]-begin:0u);
    __global const uchar *src=input+frame*FRAME+begin;
    __local uint heads[HEAD_SIZE];
#ifdef LOCAL_INPUT
    __local uint local_src[BLOCK/4];
    // Load the complete padded match domain cooperatively. Both history
    // and hash probes then use low-latency shared memory, not global gathers.
    for(uint i=lane;i<BLOCK/4;i+=get_local_size(0))
        local_src[i]=((__global const uint*)src)[i];
#endif
    for(uint i=lane;i<HEAD_SIZE;i+=get_local_size(0)) heads[i]=0xffffffffu;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint p=lane*stride;p+4<=n;p+=get_local_size(0)*stride){
        uint v=MATCH_LOAD(p);
#ifdef LONG_HASH
        if(p+8<=n && !(p>=stride&&LONG_EQUAL(p-stride,p)))LONG_INSERT(p);
#endif
        // Long repeated runs need only their first occurrence in the table.
        if(p>=stride && MATCH_LOAD(p-stride)==v) continue;
#ifdef OPEN_HASH
        HASH_INSERT(v,p);
#else
        atomic_min((volatile __local uint*)&heads[key(v)],p);
#ifdef TWO_HASHES
        atomic_min((volatile __local uint*)&heads[key2(v)],p);
#endif
#endif
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    __global ushort *out=candidates+block*BLOCK;
    for(uint at=lane;at+4<=n;at+=get_local_size(0)){
        uint v=MATCH_LOAD(at), prev=0xffffffffu;
        // Nearby repeating data can avoid a hash lookup altogether.
        if(at>=1 && MATCH_LOAD(at-1)==v) prev=at-1;
        else if(at>=4 && MATCH_LOAD(at-4)==v) prev=at-4;
        else if(at>=8 && MATCH_LOAD(at-8)==v) prev=at-8;
        else {
#ifdef OPEN_HASH
            HASH_FIND(v,at,prev);
#else
            uint candidate=heads[key(v)];
            if(candidate<at && MATCH_LOAD(candidate)==v) prev=candidate;
#ifdef TWO_HASHES
            candidate=heads[key2(v)];
            if(candidate<at && MATCH_LOAD(candidate)==v && (prev==0xffffffffu||candidate>prev))prev=candidate;
#endif
#endif
        }
        out[at]=(ushort)(prev==0xffffffffu?0u:at-prev);
    }
}

#include "predecessor.cl"

__kernel void parse_candidates(__global const uchar *input,__global const uint *sizes,
                               __global const ushort *candidates,
                               __global uint2 *seqs,__global uint *counts,
                               uint total_parts){
    uint part=get_global_id(0);
    if(part>=total_parts)return;
    uint block=part/PARTS,lane=part%PARTS,frame=block/BLOCKS,begin=(block%BLOCKS)*BLOCK;
    uint n=min(BLOCK,sizes[frame]>begin?sizes[frame]-begin:0u);
    __global const uchar *src=input+frame*FRAME+begin;
    __global const ushort *cand=candidates+block*BLOCK;
    uint first=lane*SEG,end=min(first+SEG,n),at=first,count=0;
    __global uint2 *out=seqs+block*PARTS*MAX_SEQ+lane;
    while(at+4<=end){
        uint distance=cand[at];
        if(distance==0){
            // Skip a pair of empty candidates at once on aligned positions.
            if(!(at&1u)&&at+5<=end&&((__global const uint*)cand)[at>>1]==0){at+=2;continue;}
            at++;continue;
        }
        uint prev=at-distance,len=4;
        while(at+len+4<=end&&load4(src,at+len)==load4(src,prev+len))len+=4;
        while(at+len<end&&src[at+len]==src[prev+len])len++;
        out[count*PARTS]=(uint2)(at|(len<<16),distance);count++;at+=len;
    }
    counts[part]=count;
}

inline void putle(__global uchar *p,uint v,uint n){
    for(uint i=0;i<n;i++) p[i]=(uchar)(v>>(i*8));
}
inline void putbits(__global uchar *p,uint *pos,uint *acc,uint *used,uint v,uint n){
    if(n==0)return;
    *acc|=(v&((1u<<n)-1u))<<*used;
    *used+=n;
    while(*used>=8){p[(*pos)++]=(uchar)*acc;*acc>>=8;*used-=8;}
}
inline uint code_for(uint value,__constant uint *base,uint count,uint direct){
    if(value<direct)return value;
    uint lo=direct,hi=count;
    while(lo+1<hi){uint mid=(lo+hi)/2;if(base[mid]<=value)lo=mid;else hi=mid;}
    return lo;
}
#ifdef ADAPT_FSE
#define FSE_ADDR __global
#else
#define FSE_ADDR __constant
#endif
inline uint fse_init(uint symbol,FSE_ADDR const int2 *tt,FSE_ADDR const uint *table){
    int2 t=tt[symbol];uint nb=(uint)(t.x+32768)>>16;
    uint v=(nb<<16)-(uint)t.x;
    return table[(int)(v>>nb)+t.y];
}
inline uint fse_step(uint symbol,uint state,FSE_ADDR const int2 *tt,FSE_ADDR const uint *table,
                     __global uchar *p,uint *pos,uint *acc,uint *used){
    int2 t=tt[symbol];uint nb=(state+(uint)t.x)>>16;
    putbits(p,pos,acc,used,state,nb);
    return table[(int)(state>>nb)+t.y];
}
inline uint lit_header(__global uchar *p,uint n){
    if(n<=31){p[0]=(uchar)(n<<3);return 1;}
    if(n<=4095){putle(p,(n<<4)|4u,2);return 2;}
    putle(p,(n<<4)|12u,3);return 3;
}
inline uint seq_header(__global uchar *p,uint n){
    if(n<128){p[0]=(uchar)n;return 1;}
    // Maximum here is 8192 sequences (one per four input bytes).
    p[0]=(uchar)((n>>8)+128u);p[1]=(uchar)n;return 2;
}

// Repeat-offset history is unknown at each independently emitted block's
// start. Explicit offsets establish it locally, after which repeat codes
// are valid irrespective of preceding compressed/raw blocks.
#ifdef REPEAT_OFFSETS
inline uint offset_value(uint distance,uint literals,uint *r1,uint *r2,uint *r3){
    uint a=*r1,b=*r2,c=*r3;
    if(literals){
        if(distance==a)return 1;
        if(distance==b){*r1=b;*r2=a;return 2;}
        if(distance==c){*r1=c;*r2=a;*r3=b;return 3;}
    }else{
        if(distance==b){*r1=b;*r2=a;return 1;}
        if(distance==c){*r1=c;*r2=a;*r3=b;return 2;}
        if(a>1&&distance==a-1){*r1=a-1;*r2=a;*r3=b;return 3;}
    }
    *r1=distance;*r2=a;*r3=b;
    return distance+3;
}
#endif

#ifdef ADAPT_FSE
#include "adaptive_fse.cl"
#define FSE_ARGS ,__global const uint *states,__global const int2 *transforms, \
    __global const uint *header_sizes,__global uint *mode_offsets
#else
#define FSE_ARGS
#endif

#ifdef ADAPT_HUF
// Choose the best static tree using the exact literal histogram, excluding
// match-covered bytes. One local histogram and parallel reductions per frame.
__kernel void choose_huffman(__global const uchar *input,__global const uint *sizes,
                              __global const uint2 *seqs,__global const uint *counts,
                              __global uint *choices){
    uint f=get_group_id(0),lane=get_local_id(0),width=get_local_size(0);
    __local uint hist[256],cost[128];
    for(uint i=lane;i<256;i+=width)hist[i]=0;
    barrier(CLK_LOCAL_MEM_FENCE);
    uint n=sizes[f];
    __global const uchar *src=input+f*FRAME;
    for(uint part=lane;part<(n+SEG-1)/SEG;part+=width){
        uint b=f*OUT_BLOCKS+part,first=(part%PARTS)*SEG;
        uint base=(part/PARTS)*BLOCK,prev=first,end=min(first+SEG,n-base);
        __global const uint2 *q=seqs+(b/PARTS)*PARTS*MAX_SEQ+(b%PARTS);
        for(uint i=0;i<counts[b];i++){
            uint v=q[i*PARTS].x,at=v&65535u;
            for(uint k=prev;k<at;k++)atomic_inc((volatile __local uint*)&hist[src[base+k]]);
            prev=at+(v>>16);
        }
        for(uint k=prev;k<end;k++)atomic_inc((volatile __local uint*)&hist[src[base+k]]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    uint best=0xffffffffu,selected=0;
    for(uint t=0;t<HUF_BANK_COUNT;t++){
        uint c=0;
        for(uint v=lane;v<256;v+=width)c+=hist[v]*HUF_BANK_BITS[t*256+v];
        cost[lane]=c;
        barrier(CLK_LOCAL_MEM_FENCE);
        for(uint step=width/2;step;step/=2){
            if(lane<step)cost[lane]+=cost[lane+step];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if(lane==0&&cost[0]+8*HUF_BANK_SIZE[t]<best){
            best=cost[0]+8*HUF_BANK_SIZE[t];selected=t;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(lane==0)choices[f]=selected;
}
#define HUF_ARGS ,__global const uint *choices
#define HUF_SETUP(f) uint tree=choices[f],tree_size=HUF_BANK_SIZE[tree]; \
    __constant uchar *hbits=HUF_BANK_BITS+tree*256; \
    __constant ushort *hcode=HUF_BANK_CODE+tree*256; \
    __constant uchar *htree=HUF_BANK_TREE+tree*HUF_TREE_STRIDE
#else
#define HUF_ARGS
#ifdef STATIC_HUF
#define HUF_SETUP(f) uint tree_size=HUF_TREE_SIZE; \
    __constant uchar *hbits=HUF_BITS; \
    __constant ushort *hcode=HUF_CODE; \
    __constant uchar *htree=HUF_TREE
#endif
#endif

// Each independently encoded segment can still reference earlier bytes in
// its 32 KiB match domain. More, shorter standard Zstd blocks provide enough
// independent entropy states to fill the GPU without exposing scratch to host.
__kernel void emit_blocks(__global const uchar *input,__global const uint *sizes,
                          __global uint2 *seqs,__global const uint *counts,
                          __global uchar *encoded,__global uint *block_sizes,
                          uint total_blocks HUF_ARGS FSE_ARGS){
    uint b=get_global_id(0);
    if(b>=total_blocks)return;
    uint f=b/OUT_BLOCKS, begin=(b%OUT_BLOCKS)*SEG;
    uint n=min(SEG,sizes[f]>begin?sizes[f]-begin:0u);
    uint matches=counts[b];
#ifdef ADAPT_FSE
    mode_offsets[b]=0;
    uint fi=f*3u;
    __global const uint *ll_state=states+fi*FSE_STATES;
    __global const uint *of_state=states+(fi+1u)*FSE_STATES;
    __global const uint *ml_state=states+(fi+2u)*FSE_STATES;
    __global const int2 *ll_tt=transforms+fi*FSE_SYMBOLS;
    __global const int2 *of_tt=transforms+(fi+1u)*FSE_SYMBOLS;
    __global const int2 *ml_tt=transforms+(fi+2u)*FSE_SYMBOLS;
#else
    __constant uint *ll_state=LL_STATE,*of_state=OF_STATE,*ml_state=ML_STATE;
    __constant int2 *ll_tt=LL_TT,*of_tt=OF_TT,*ml_tt=ML_TT;
#endif
    if(n==0){block_sizes[b]=0;return;}
#ifndef STATIC_HUF
    if(matches==0){block_sizes[b]=0;return;}
#endif
    uint first=(b%PARTS)*SEG;
    __global const uchar *src=input+f*FRAME+begin-first;
    __global uchar *dst=encoded+b*SLOT;
    __global uint2 *q=seqs+(b/PARTS)*PARTS*MAX_SEQ+(b%PARTS);
    uint matched=0;
    for(uint i=0;i<matches;i++)matched+=q[i*PARTS].x>>16;
    uint literals=n-matched;
    uint op=0,flag=0;
#ifdef STATIC_HUF
    HUF_SETUP(f);
    uint litbits=1,prev=first;
    for(uint i=0;i<matches;i++){
        uint v=q[i*PARTS].x,at=v&65535u;
        for(uint k=prev;k<at;k++)litbits+=hbits[src[k]];
        prev=at+(v>>16);
    }
    for(uint k=prev;k<first+n;k++)litbits+=hbits[src[k]];
    uint hbytes=(litbits+7)/8;
#ifndef REUSE_HUF
    hbytes+=tree_size;
#endif
    uint raw_header=literals<=31?1u:literals<=4095?2u:3u;
    if(literals<1024 && hbytes+tree_size<1024 && hbytes+3<literals+raw_header){
#ifdef REUSE_HUF
        putle(dst,3u|(literals<<4)|(hbytes<<14),3);
        flag=0x80000000u;
        op=3;
#else
        putle(dst,2u|(literals<<4)|(hbytes<<14),3);
        op=3;
        for(uint i=0;i<tree_size;i++)dst[op++]=htree[i];
#endif
        uint acc=0,used=0,tail=first+n;
        for(int i=(int)matches-1;i>=0;i--){
            uint v=q[(uint)i*PARTS].x,at=v&65535u,end=at+(v>>16);
            while(tail>end){
                uchar x=src[--tail];
                putbits(dst,&op,&acc,&used,hcode[x],hbits[x]);
            }
            tail=at;
        }
        while(tail>first){
            uchar x=src[--tail];
            putbits(dst,&op,&acc,&used,hcode[x],hbits[x]);
        }
        putbits(dst,&op,&acc,&used,1,1);
        if(used)dst[op++]=(uchar)acc;
    }
#endif
    if(op==0){
        op=lit_header(dst,literals);
        uint prev_end=first;
        for(uint i=0;i<matches;i++){
            uint v=q[i*PARTS].x,at=v&65535u;
            for(uint k=prev_end;k<at;k++)dst[op++]=src[k];
            prev_end=at+(v>>16);
        }
        for(uint k=prev_end;k<first+n;k++)dst[op++]=src[k];
    }
    op+=seq_header(dst+op,matches);
    if(matches==0){block_sizes[b]=op<n?(op|flag):0;
#ifdef REUSE_HUF
        if(flag&&op+tree_size>min(sizes[f],131072u))block_sizes[b]=0;
#endif
        return;}
#ifdef ADAPT_FSE
    mode_offsets[b]=op;
    dst[op++]=0xfc; // Repeat_Mode, first table installed after emission
#else
    dst[op++]=0;
#endif
#if defined(REPEAT_OFFSETS) && !defined(ADAPT_FSE)
    uint r1=0,r2=0,r3=0,previous=first;
    for(uint i=0;i<matches;i++){
        uint2 v=q[i*PARTS];
        uint at=v.x&65535u;
        q[i*PARTS].y=offset_value(v.y,at-previous,&r1,&r2,&r3);
        previous=at+(v.x>>16);
    }
#endif
    uint stll=0,stof=0,stml=0,acc=0,used=0;
    for(int i=(int)matches-1;i>=0;i--){
        uint2 v=q[(uint)i*PARTS];uint at=v.x&65535u,ml=(v.x>>16)-3u;
#ifdef REPEAT_OFFSETS
        uint of=v.y;
#else
        uint of=v.y+3u;
#endif
        uint before=first;
        if(i>0){uint p=q[((uint)i-1)*PARTS].x;before=(p&65535u)+(p>>16);}
        uint ll=at-before;
        uint lc=code_for(ll,LL_BASE,36,16),mc=code_for(ml,ML_BASE,53,32),oc=31u-clz(of);
        if((uint)i==matches-1){
            stll=fse_init(lc,ll_tt,ll_state);stof=fse_init(oc,of_tt,of_state);stml=fse_init(mc,ml_tt,ml_state);
        }else{
            stof=fse_step(oc,stof,of_tt,of_state,dst,&op,&acc,&used);
            stml=fse_step(mc,stml,ml_tt,ml_state,dst,&op,&acc,&used);
            stll=fse_step(lc,stll,ll_tt,ll_state,dst,&op,&acc,&used);
        }
        putbits(dst,&op,&acc,&used,ll,LL_BITS[lc]);
        putbits(dst,&op,&acc,&used,ml,ML_BITS[mc]);
        putbits(dst,&op,&acc,&used,of,oc);
    }
    putbits(dst,&op,&acc,&used,stml,6);
#ifdef ADAPT_FSE
    putbits(dst,&op,&acc,&used,stof,6);
#else
    putbits(dst,&op,&acc,&used,stof,5);
#endif
    putbits(dst,&op,&acc,&used,stll,6);putbits(dst,&op,&acc,&used,1,1);
    if(used)dst[op++]=(uchar)acc;
    block_sizes[b]=op<n?(op|flag):0;
    uint reserve=0;
#ifdef ADAPT_FSE
    reserve=header_sizes[fi]+header_sizes[fi+1u]+header_sizes[fi+2u];
#endif
#ifdef REUSE_HUF
    if(flag)reserve+=tree_size;
#endif
    if(op+reserve>min(min(sizes[f],131072u),SLOT))block_sizes[b]=0;
}

#ifdef REUSE_HUF
// Install the fixed tree exactly once, in the first compressed literal
// block. Following blocks retain their treeless literal headers. Raw
// blocks and predefined FSE sequences do not change the Huffman table.
__kernel void install_tree(__global const uint *sizes,
                           __global uint *block_sizes,__global uchar *encoded HUF_ARGS){
    uint f=get_group_id(0),lane=get_local_id(0),width=get_local_size(0);
    uint n=sizes[f],blocks=(n+SEG-1)/SEG;
    HUF_SETUP(f);
    __global uint *bs=block_sizes+f*OUT_BLOCKS;
    __local uint earliest[128];
    uint first=0xffffffffu;
    for(uint i=lane;i<blocks;i+=width)
        if(bs[i]&0x80000000u){first=i;break;}
    earliest[lane]=first;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint step=width/2;step;step/=2){
        if(lane<step)earliest[lane]=min(earliest[lane],earliest[lane+step]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    first=earliest[0];
    for(uint i=lane;i<blocks;i+=width)bs[i]&=0x7fffffffu;
    barrier(CLK_GLOBAL_MEM_FENCE);
    if(lane==0&&first!=0xffffffffu){
        uint c=bs[first];
        // Short single-segment frames cannot hold a block larger than the
        // frame's declared window. In this case there is no later block.
        if(c+tree_size>min(n,131072u)){bs[first]=0;return;}
        __global uchar *dst=encoded+(f*OUT_BLOCKS+first)*SLOT;
        uint h=(uint)dst[0]|((uint)dst[1]<<8)|((uint)dst[2]<<16);
        // HUF candidates leave enough space for the tree in their slot.
        for(uint i=c;i>3;i--)dst[i-1+tree_size]=dst[i-1];
        for(uint i=0;i<tree_size;i++)dst[3+i]=htree[i];
        putle(dst,((h&~3u)|2u)+(tree_size<<14),3);
        bs[first]=c+tree_size;
    }
}
#endif

// Independent frame sizes in parallel; the serial prefix now walks only
// frame metadata, rather than every compressed block in the batch.
inline uint physical_size(uint n,uint zstd){
#ifdef CAS_OUTPUT
    return min(n,zstd)+8u;
#else
    return zstd;
#endif
}

__kernel void measure_frames(__global const uint *sizes,
                             __global const uint *block_sizes,
                             __global uint2 *meta){
    uint f=get_group_id(0),lane=get_local_id(0),width=get_local_size(0);
    uint n=sizes[f],blocks=(n+SEG-1)/SEG,total=0;
    __local uint partial[128];
    for(uint i=lane;i<blocks;i+=width){
        uint c=block_sizes[f*OUT_BLOCKS+i];
        total+=3+(c?c:min(SEG,n-i*SEG));
    }
    partial[lane]=total;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint step=width/2;step;step/=2){
        if(lane<step)partial[lane]+=partial[lane+step];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(lane==0)meta[f]=(uint2)(0,physical_size(n,partial[0]+(n<256?6u:n<65792?7u:9u)));
}
__kernel void prefix_frames(__global uint2 *meta,uint count){
    if(get_global_id(0)!=0)return;
    uint offset=0;
    for(uint f=0;f<count;f++){
        uint total=meta[f].y;
        meta[f].x=offset;
        offset+=(total+3u)&~3u;
    }
}

// Reserve disjoint word-aligned output frames in deterministic input order.
// A tiny prefix pass avoids atomics and cross-workgroup byte-store sharing.
__kernel void layout_frames(__global const uint *sizes,
                            __global const uint *block_sizes,
                            __global uint2 *meta,uint count){
    if(get_global_id(0)!=0)return;
    uint offset=0;
    for(uint f=0;f<count;f++){
        uint n=sizes[f],total=n<256?6u:n<65792?7u:9u;
        uint blocks=(n+SEG-1)/SEG;
        for(uint i=0;i<blocks;i++){
            uint raw=min(SEG,n-i*SEG),c=block_sizes[f*OUT_BLOCKS+i];
            total+=3+(c?c:raw);
        }
        total=physical_size(n,total);
        meta[f]=(uint2)(offset,total);
        offset+=(total+3u)&~3u;
    }
}

inline void copy_record(__global const uchar *src,__global uchar *output,
                        uint offset,uint len,uint lane,uint width){
    __global uchar *dst=output+offset;
    uint head=min(len,(4u-(offset&3u))&3u),words=(len-head)/4;
    if(lane==0){
        for(uint j=0;j<head;j++)dst[j]=src[j];
        for(uint j=head+words*4;j<len;j++)dst[j]=src[j];
    }
    __global uint *word_dst=(__global uint*)(dst+head);
    for(uint j=lane;j<words;j+=width)word_dst[j]=load4(src,head+j*4);
}
inline void pack_frame(__global const uchar *input,__global const uint *sizes,
                       __global const uchar *encoded,__global const uint *block_sizes,
                       __global uchar *output,__global const uint2 *meta,
                       uint f,uint base,uint lane,uint width,
                       __local uint *starts,__local uint *lens){
    uint n=sizes[f];
#ifdef CAS_OUTPUT
    uint physical=meta[f].y-8u;
    if(lane==0){
        putle(output+base,physical|(physical==n?0x80000000u:0u),4);
        putle(output+base+4u,n,4);
    }
    base+=8u;
    if(physical==n){
        copy_record(input+f*FRAME,output,base,n,lane,width);
        return;
    }
#endif
    uint blocks=(n+SEG-1)/SEG;
    if(lane==0){
        uint header=n<256?6u:n<65792?7u:9u,total=header;
        for(uint i=0;i<blocks;i++){
            uint raw=min(SEG,n-i*SEG),c=block_sizes[f*OUT_BLOCKS+i];
            starts[i]=total;lens[i]=c?c:raw;total+=3+lens[i];
        }
        __global uchar *p=output+base;
        putle(p,0xfd2fb528u,4);
        p[4]=(uchar)(n<256?0x20:n<65792?0x60:0xa0);
        putle(p+5,n<256?n:n<65792?n-256:n,header-5);
        for(uint i=0;i<blocks;i++)
            putle(p+starts[i],(lens[i]<<3)|(block_sizes[f*OUT_BLOCKS+i]?4u:0u)|(i+1==blocks?1u:0u),3);
    }
    barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE);
    for(uint i=0;i<blocks;i++){
        uint b=f*OUT_BLOCKS+i;
        __global const uchar *src=block_sizes[b]?encoded+b*SLOT:input+f*FRAME+i*SEG;
        copy_record(src,output,base+starts[i]+3,lens[i],lane,width);
    }
}
__kernel void pack_frames(__global const uchar *input,__global const uint *sizes,
                          __global const uchar *encoded,__global const uint *block_sizes,
                          __global uchar *output,__global const uint2 *meta){
    uint f=get_group_id(0);
    __local uint starts[OUT_BLOCKS],lens[OUT_BLOCKS];
    pack_frame(input,sizes,encoded,block_sizes,output,meta,f,meta[f].x,
               get_local_id(0),get_local_size(0),starts,lens);
}
#ifdef CAS_OUTPUT
__kernel void pack_complete_objects(__global const uchar *input,__global const uint *sizes,
                                    __global const uchar *encoded,__global const uint *block_sizes,
                                    __global uchar *output,__global const uint2 *frame_meta,
                                    __global const uint2 *objects,__global const uint2 *object_meta){
    uint o=get_group_id(0),lane=get_local_id(0),width=get_local_size(0);
    uint2 item=objects[o];uint base=object_meta[o].x;
    __local uint starts[OUT_BLOCKS],lens[OUT_BLOCKS];
    if(!lane){
        __global uint *header=(__global uint*)(output+base);
        header[0]=0x432d4353u;header[1]=0x5a2d5341u;
        header[2]=0x2d445453u;header[3]=0x32303030u;
        ulong logical=0;
        for(uint f=0;f<item.y;f++)logical+=sizes[item.x+f];
        header[4]=(uint)logical;header[5]=(uint)(logical>>32);
        header[6]=FRAME;header[7]=logical?item.y:0u;
    }
    uint offset=base+32;
    for(uint f=0;f<item.y;f++){
        uint index=item.x+f;
        if(!sizes[index])continue;
        pack_frame(input,sizes,encoded,block_sizes,output,frame_meta,index,offset,lane,width,starts,lens);
        offset+=frame_meta[index].y;
        // Next frame reuses local offsets; no lane can overwrite them
        // while another is still consuming the previous frame.
        barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE);
    }
}
#endif

#include "parallel_pack.cl"
