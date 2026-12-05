// Experimental portable Zstd encoder: sparse earliest-position hash, segmented
// greedy parse, raw literals, predefined FSE sequence coding and GPU packing.
// No intermediate sequences leave the GPU. Each frame has independent blocks.
#define BLOCK 32768u
#define FRAME 262144u
#define SEG 4096u
#define PARTS 8u
#define BLOCKS 8u
#define HASH_BITS 13u
#define HASH_SIZE (1u << HASH_BITS)
#define MAX_SEQ (SEG / 4u)
#define SLOT (BLOCK * 2u + 32u)

// All block bases are 32-bit aligned. Explicit aligned loads also avoid
// the Rusticl unaligned vector-load miscompilation observed on Renoir.
inline uint load4(__global const uchar *base,uint pos) {
    __global const uint *words=(__global const uint*)base;
    uint shift=(pos&3u)*8u, a=words[pos>>2];
    return shift?(a>>shift)|(words[(pos>>2)+1]<<(32u-shift)):a;
}
inline uint key(uint v) { return (v * 2654435761u) >> (32u-HASH_BITS); }

__kernel void match_parse(__global const uchar *input, __global const uint *sizes,
                         __global uint2 *seqs, __global uint *counts,
                         uint stride) {
    uint block=get_group_id(0), lane=get_local_id(0), frame=block/BLOCKS;
    uint begin=(block%BLOCKS)*BLOCK;
    uint n=min(BLOCK,sizes[frame]>begin?sizes[frame]-begin:0u);
    __global const uchar *src=input+frame*FRAME+begin;
    __local uint heads[HASH_SIZE];
    for(uint i=lane;i<HASH_SIZE;i+=get_local_size(0)) heads[i]=0xffffffffu;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint p=lane*stride;p+4<=n;p+=get_local_size(0)*stride){
        uint v=load4(src,p);
        // Long repeated runs need only their first occurrence in the table.
        if(p>=stride && load4(src,p-stride)==v) continue;
        atomic_min((volatile __local uint*)&heads[key(v)],p);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if(lane>=PARTS) return;
    uint first=lane*SEG, end=min(first+SEG,n);
    uint at=first, count=0;
    __global uint2 *out=seqs+(block*PARTS+lane)*MAX_SEQ;
    while(at+4<=end){
        uint v=load4(src,at), prev=0xffffffffu;
        // Nearby repeating data can avoid a hash lookup altogether.
        if(at>=1 && load4(src,at-1)==v) prev=at-1;
        else if(at>=4 && load4(src,at-4)==v) prev=at-4;
        else if(at>=8 && load4(src,at-8)==v) prev=at-8;
        else {
            uint candidate=heads[key(v)];
            if(candidate<at && load4(src,candidate)==v) prev=candidate;
        }
        if(prev==0xffffffffu){at++;continue;}
        uint len=4;
        while(at+len+4<=end && load4(src,at+len)==load4(src,prev+len)) len+=4;
        while(at+len<end && src[at+len]==src[prev+len]) len++;
        out[count++]=(uint2)(at|(len<<16),at-prev);
        at+=len;
    }
    counts[block*PARTS+lane]=count;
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
inline uint fse_init(uint symbol,__constant int2 *tt,__constant uint *table){
    int2 t=tt[symbol];uint nb=(uint)(t.x+32768)>>16;
    uint v=(nb<<16)-(uint)t.x;
    return table[(int)(v>>nb)+t.y];
}
inline uint fse_step(uint symbol,uint state,__constant int2 *tt,__constant uint *table,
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

__kernel void emit_blocks(__global const uchar *input,__global const uint *sizes,
                          __global const uint2 *seqs,__global const uint *counts,
                          __global uchar *encoded,__global uint *block_sizes,
                          uint total_blocks){
    uint b=get_global_id(0);
    if(b>=total_blocks)return;
    uint f=b/BLOCKS, begin=(b%BLOCKS)*BLOCK;
    uint n=min(BLOCK,sizes[f]>begin?sizes[f]-begin:0u);
    if(n==0){block_sizes[b]=0;return;}
    __global const uchar *src=input+f*FRAME+begin;
    __global uchar *dst=encoded+b*SLOT;
    uint matches=0, matched=0;
    for(uint s=0;s<PARTS;s++){
        uint count=counts[b*PARTS+s];
        matches+=count;
        __global const uint2 *q=seqs+(b*PARTS+s)*MAX_SEQ;
        for(uint i=0;i<count;i++)matched+=q[i].x>>16;
    }
    // Raw literals plus sequence metadata cannot beat a raw block if there
    // are no matches. Do not copy raw input into the intermediate slot.
    if(matches==0){block_sizes[b]=0;return;}
    uint literals=n-matched;
    uint op=lit_header(dst,literals), prev_end=0;
    // Recompute each literal run during reverse traversal from predecessor.
    for(uint s=0;s<PARTS;s++){
        __global const uint2 *q=seqs+(b*PARTS+s)*MAX_SEQ;
        for(uint i=0;i<counts[b*PARTS+s];i++){
            uint at=q[i].x&65535u;
            for(uint k=prev_end;k<at;k++)dst[op++]=src[k];
            prev_end=at+(q[i].x>>16);
        }
    }
    for(uint k=prev_end;k<n;k++)dst[op++]=src[k];
    op+=seq_header(dst+op,matches);
    dst[op++]=0; // LL/OF/ML all predefined
    uint stll=0,stof=0,stml=0,acc=0,used=0;
    bool last=true;
    for(int s=(int)PARTS-1;s>=0;s--){
        uint count=counts[b*PARTS+(uint)s];
        __global const uint2 *q=seqs+(b*PARTS+(uint)s)*MAX_SEQ;
        for(int i=(int)count-1;i>=0;i--){
            uint2 v=q[i];uint at=v.x&65535u, ml=(v.x>>16)-3u, of=v.y+3u;
            uint before=0;
            if(i>0){uint p=q[i-1].x;before=(p&65535u)+(p>>16);}
            else{
                for(int t=s-1;t>=0;t--){
                    uint c=counts[b*PARTS+(uint)t];
                    if(c){uint p=seqs[(b*PARTS+(uint)t)*MAX_SEQ+c-1].x;before=(p&65535u)+(p>>16);break;}
                }
            }
            uint ll=at-before;
            uint lc=code_for(ll,LL_BASE,36,16), mc=code_for(ml,ML_BASE,53,32), oc=31u-clz(of);
            if(last){
                stll=fse_init(lc,LL_TT,LL_STATE);stof=fse_init(oc,OF_TT,OF_STATE);stml=fse_init(mc,ML_TT,ML_STATE);
                last=false;
            }else{
                stof=fse_step(oc,stof,OF_TT,OF_STATE,dst,&op,&acc,&used);
                stml=fse_step(mc,stml,ML_TT,ML_STATE,dst,&op,&acc,&used);
                stll=fse_step(lc,stll,LL_TT,LL_STATE,dst,&op,&acc,&used);
            }
            putbits(dst,&op,&acc,&used,ll,LL_BITS[lc]);
            putbits(dst,&op,&acc,&used,ml,ML_BITS[mc]);
            putbits(dst,&op,&acc,&used,of,oc);
        }
    }
    putbits(dst,&op,&acc,&used,stml,6);putbits(dst,&op,&acc,&used,stof,5);
    putbits(dst,&op,&acc,&used,stll,6);putbits(dst,&op,&acc,&used,1,1);
    if(used)dst[op++]=(uchar)acc;
    block_sizes[b]=op<n?op:0;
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
        uint blocks=(n+BLOCK-1)/BLOCK;
        for(uint i=0;i<blocks;i++){
            uint raw=min(BLOCK,n-i*BLOCK),c=block_sizes[f*BLOCKS+i];
            total+=3+(c?c:raw);
        }
        meta[f]=(uint2)(offset,total);
        offset+=(total+3u)&~3u;
    }
}

__kernel void pack_frames(__global const uchar *input,__global const uint *sizes,
                          __global const uchar *encoded,__global const uint *block_sizes,
                          __global uchar *output,__global const uint2 *meta){
    uint f=get_group_id(0),lane=get_local_id(0),n=sizes[f],base=meta[f].x;
    __local uint starts[BLOCKS],lens[BLOCKS];
    uint blocks=(n+BLOCK-1)/BLOCK;
    if(lane==0){
        uint header=n<256?6u:n<65792?7u:9u,total=header;
        for(uint i=0;i<blocks;i++){
            uint raw=min(BLOCK,n-i*BLOCK),c=block_sizes[f*BLOCKS+i];
            starts[i]=total;lens[i]=c?c:raw;total+=3+lens[i];
        }
        __global uchar *p=output+base;
        putle(p,0xfd2fb528u,4);
        p[4]=(uchar)(n<256?0x20:n<65792?0x60:0xa0);
        putle(p+5,n<256?n:n<65792?n-256:n,header-5);
        for(uint i=0;i<blocks;i++)
            putle(p+starts[i],(lens[i]<<3)|(block_sizes[f*BLOCKS+i]?4u:0u)|(i+1==blocks?1u:0u),3);
    }
    barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE);
    for(uint i=0;i<blocks;i++){
        uint b=f*BLOCKS+i;
        __global const uchar *src=block_sizes[b]?encoded+b*SLOT:input+f*FRAME+i*BLOCK;
        uint offset=base+starts[i]+3,len=lens[i];
        __global uchar *dst=output+offset;
        uint head=min(len,(4u-(offset&3u))&3u),words=(len-head)/4;
        // Only lane zero touches partial destination words and headers.
        if(lane==0){
            for(uint j=0;j<head;j++)dst[j]=src[j];
            for(uint j=head+words*4;j<len;j++)dst[j]=src[j];
        }
        __global uint *word_dst=(__global uint*)(dst+head);
        for(uint j=lane;j<words;j+=get_local_size(0))word_dst[j]=load4(src,head+j*4);
    }
}
