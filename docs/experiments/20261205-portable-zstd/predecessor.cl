// Compact inverted index: count, exclusive scan, scatter, query.
// No insertion retries. An exact 4-byte comparison always guards a match.
// Candidate width is bounded for highly repetitive or adversarial buckets.
#ifdef PREDECESSOR
#define PB (1u << PRED_BITS)
inline uint pred_hash(uint v){
    v^=v>>16;v*=0x7feb352du;v^=v>>15;v*=0x846ca68bu;return v^(v>>16);
}
#ifdef PRED_SEPARATE
__kernel void build_predecessors(__global const uchar *input,__global const uint *sizes,
                                __global ushort *candidates,__global uint *scratch,
                                uint stride,__global uint *ends){
#else
__kernel void find_predecessors(__global const uchar *input,__global const uint *sizes,
                                __global ushort *candidates,__global uint *scratch,
                                uint stride){
#endif
    uint block=get_group_id(0),lane=get_local_id(0),width=get_local_size(0);
    uint frame=block/BLOCKS,begin=(block%BLOCKS)*BLOCK;
    uint n=min(BLOCK,sizes[frame]>begin?sizes[frame]-begin:0u);
    __global const uchar *src=input+frame*FRAME+begin;
    __global ushort *out=candidates+block*BLOCK;
    __local uint heads[PB];
#ifdef LOCAL_INPUT
    __local uint local_src[BLOCK/4];
    for(uint i=lane;i<BLOCK/4;i+=width)local_src[i]=((__global const uint*)src)[i];
#endif
#ifdef PRED_LOCAL
#if defined(PRED_SORT) || defined(PRED_TAGGED)
    __local uint index[BLOCK];
#else
    __local ushort index[BLOCK];
#endif
#else
    __global uint *index=scratch+block*BLOCK;
#endif
    for(uint i=lane;i<PB;i+=width)heads[i]=0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint p=lane*stride;p+4<=n;p+=width*stride){
        uint v=MATCH_LOAD(p);
        if(p>=stride&&MATCH_LOAD(p-stride)==v){
#if defined(PRED_SORT) || defined(PRED_SEPARATE)
            out[p]=(ushort)stride;
#endif
            continue;
        }
        atomic_inc((volatile __local uint*)&heads[pred_hash(v)&(PB-1)]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // Work-efficient Blelloch scan over bucket lengths.
    for(uint step=1;step<PB;step*=2){
        for(uint i=(lane+1)*step*2-1;i<PB;i+=width*step*2)heads[i]+=heads[i-step];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(lane==0)heads[PB-1]=0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint step=PB/2;step;step/=2){
        for(uint i=(lane+1)*step*2-1;i<PB;i+=width*step*2){
            uint t=heads[i-step];heads[i-step]=heads[i];heads[i]+=t;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for(uint p=lane*stride;p+4<=n;p+=width*stride){
        uint v=MATCH_LOAD(p);
        if(p>=stride&&MATCH_LOAD(p-stride)==v)continue;
        uint h=pred_hash(v);
        uint at=atomic_inc((volatile __local uint*)&heads[h&(PB-1)]);
#if defined(PRED_LOCAL) && !defined(PRED_SORT) && !defined(PRED_TAGGED)
        index[at]=(ushort)p;
#else
        index[at]=(h&0xffff0000u)|p;
#endif
    }
    barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE);
#ifdef PRED_SEPARATE
    for(uint i=lane;i<PB;i+=width)ends[block*PB+i]=heads[i];
#else
#ifdef PRED_SORT
    // Each small bucket is sorted once. Entries share the lower hash
    // bits, and order by (fingerprint, position). Adjacent equal keys
    // therefore give their predecessor without repeated bucket walks.
    // Large buckets use the bounded parallel query below.
    for(uint b=lane;b<PB;b+=width){
        uint lo=b?heads[b-1]:0,hi=heads[b];
        if(hi-lo>PRED_SORT)continue;
        for(uint i=lo+1;i<hi;i++){
            uint v=index[i],j=i;
            while(j>lo&&index[j-1]>v){index[j]=index[j-1];j--;}
            index[j]=v;
        }
        for(uint i=lo;i<hi;i++){
            uint v=index[i],at=v&65535u,word=MATCH_LOAD(at),best=0xffffffffu;
            for(uint j=i;j>lo;){
                uint p=index[--j];
                if((p&0xffff0000u)!=(v&0xffff0000u))break;
                if(MATCH_LOAD(p&65535u)==word){best=p&65535u;break;}
            }
            // Skipped runs can have nearer predecessors than their
            // sole indexed representative.
            if(at>=1&&MATCH_LOAD(at-1)==word)best=at-1;
            else if(at>=2&&MATCH_LOAD(at-2)==word)best=at-2;
            else if(at>=3&&MATCH_LOAD(at-3)==word)best=at-3;
            else if(at>=4&&MATCH_LOAD(at-4)==word)best=at-4;
            else if(at>=8&&MATCH_LOAD(at-8)==word)best=at-8;
            out[at]=(ushort)(best==0xffffffffu?0u:at-best);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE);
#endif
    for(uint at=lane;at+4<=n;at+=width){
        uint v=MATCH_LOAD(at),best=0xffffffffu;
#ifdef PRED_SORT
        uint b=pred_hash(v)&(PB-1);
        uint begin=b?heads[b-1]:0;
        if(heads[b]-begin<=PRED_SORT)continue;
#endif
        // Nearby repeating data can be handled without a bucket walk.
        if(at>=1&&MATCH_LOAD(at-1)==v)best=at-1;
        else if(at>=2&&MATCH_LOAD(at-2)==v)best=at-2;
        else if(at>=3&&MATCH_LOAD(at-3)==v)best=at-3;
        else if(at>=4&&MATCH_LOAD(at-4)==v)best=at-4;
        else if(at>=8&&MATCH_LOAD(at-8)==v)best=at-8;
        else{
            uint h=pred_hash(v),bucket=h&(PB-1);
            uint lo=bucket?heads[bucket-1]:0,hi=heads[bucket];
            // Bounded work even for buckets dominated by one key.
            // Sample across the complete bucket if it exceeds the budget.
            uint step=max(1u,(hi-lo+PRED_LIMIT-1)/PRED_LIMIT);
            for(uint i=lo;i<hi;i+=step){
                uint entry=index[i],p=entry&65535u;
#if !defined(PRED_LOCAL) || defined(PRED_SORT) || defined(PRED_TAGGED)
                if((entry&0xffff0000u)!=(h&0xffff0000u))continue;
#endif
                if(p<at&&(best==0xffffffffu||p>best)&&MATCH_LOAD(p)==v)best=p;
            }
        }
        out[at]=(ushort)(best==0xffffffffu?0u:at-best);
    }
#endif // PRED_SEPARATE
}
#ifdef PRED_SEPARATE
__kernel void query_predecessors(__global const uchar *input,__global const uint *sizes,
                                 __global ushort *candidates,__global const uint *scratch,
                                 __global const uint *ends,uint total){
    uint i=get_global_id(0);
    if(i>=total)return;
    uint block=i/BLOCK,k=i%BLOCK,frame=block/BLOCKS,begin=(block%BLOCKS)*BLOCK;
    uint n=min(BLOCK,sizes[frame]>begin?sizes[frame]-begin:0u);
    __global const uchar *src=input+frame*FRAME+begin;
    __global const uint *index=scratch+block*BLOCK,*heads=ends+block*PB;
#ifdef PRED_BUCKET_ORDER
    if(k>=heads[PB-1])return;
    uint at=index[k]&65535u;
#else
    uint at=k;
    if(at+4>n)return;
#endif
    uint v=load4(src,at),best=0xffffffffu;
    if(at>=1&&load4(src,at-1)==v)best=at-1;
    else if(at>=2&&load4(src,at-2)==v)best=at-2;
    else if(at>=3&&load4(src,at-3)==v)best=at-3;
    else if(at>=4&&load4(src,at-4)==v)best=at-4;
    else if(at>=8&&load4(src,at-8)==v)best=at-8;
    else{
        uint h=pred_hash(v),bucket=h&(PB-1);
        uint lo=bucket?heads[bucket-1]:0,hi=heads[bucket];
        uint step=max(1u,(hi-lo+PRED_LIMIT-1)/PRED_LIMIT);
        uint j=lo;
#ifdef PRED_VECTOR
        // Bucket-ordered lanes often consume identical cache lines.
        // Test four fingerprints in parallel before any exact source
        // loads; retain exact verification even for a tag collision.
        if(step==1u){
            for(;j+4<=hi;j+=4){
                uint4 entries=vload4(0,index+j),positions=entries&65535u;
                int4 valid=((entries&0xffff0000u)==(h&0xffff0000u))&(positions<at);
                if(best!=0xffffffffu)valid&=(positions>best);
                if(!any(valid))continue;
                for(uint k=0;k<4;k++){
                    uint p=positions[k];
                    if(valid[k]&&(best==0xffffffffu||p>best)&&load4(src,p)==v)best=p;
                }
            }
        }
#endif
        for(;j<hi;j+=step){
            uint entry=index[j],p=entry&65535u;
            if((entry&0xffff0000u)!=(h&0xffff0000u))continue;
            if(p<at&&(best==0xffffffffu||p>best)&&load4(src,p)==v)best=p;
        }
    }
    candidates[block*BLOCK+at]=(ushort)(best==0xffffffffu?0u:at-best);
}
#endif

#endif

#ifdef TEMPORAL
#define TB (1u << PRED_BITS)
#define BANK_WIDTH (BLOCK/TEMPORAL)
#define PER_BANK (TB/TEMPORAL)
inline uint temporal_hash(uint v){
    // Fast reversible mixing; no key tag is trusted for a match.
    v^=v>>16;v*=0x7feb352du;return v^(v>>15);
}
__kernel void find_temporal(__global const uchar *input,__global const uint *sizes,
                            __global ushort *candidates,__global uint *scratch,
                            uint stride){
    uint block=get_group_id(0),lane=get_local_id(0),width=get_local_size(0);
    uint frame=block/BLOCKS,begin=(block%BLOCKS)*BLOCK;
    uint n=min(BLOCK,sizes[frame]>begin?sizes[frame]-begin:0u);
    __global const uchar *src=input+frame*FRAME+begin;
    __global ushort *out=candidates+block*BLOCK;
    __local uint first[TB],latest[TB];
#ifdef LOCAL_INPUT
    __local uint local_src[BLOCK/4];
    for(uint i=lane;i<BLOCK/4;i+=width)local_src[i]=((__global const uint*)src)[i];
#endif
    for(uint i=lane;i<TB;i+=width){first[i]=0xffffffffu;latest[i]=0;}
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint p=lane*stride;p+4<=n;p+=width*stride){
        uint v=MATCH_LOAD(p);
        if(p>=stride&&MATCH_LOAD(p-stride)==v)continue;
        uint h=temporal_hash(v);
        atomic_min((volatile __local uint*)&first[h&(TB-1)],p);
        atomic_max((volatile __local uint*)&latest[(p/BANK_WIDTH)*PER_BANK+(h&(PER_BANK-1))],p+1);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint at=lane;at+4<=n;at+=width){
        uint v=MATCH_LOAD(at),best=0xffffffffu;
        if(at>=1&&MATCH_LOAD(at-1)==v)best=at-1;
        else if(at>=2&&MATCH_LOAD(at-2)==v)best=at-2;
        else if(at>=3&&MATCH_LOAD(at-3)==v)best=at-3;
        else if(at>=4&&MATCH_LOAD(at-4)==v)best=at-4;
        else if(at>=8&&MATCH_LOAD(at-8)==v)best=at-8;
        else{
            uint h=temporal_hash(v),index=h&(PER_BANK-1);
            for(int bank=(int)(at/BANK_WIDTH);bank>=0;bank--){
                uint p=latest[(uint)bank*PER_BANK+index]-1u;
                if(p<at&&MATCH_LOAD(p)==v){best=p;break;}
            }
            if(best==0xffffffffu){
                uint p=first[h&(TB-1)];
                if(p<at&&MATCH_LOAD(p)==v)best=p;
            }
        }
        out[at]=(ushort)(best==0xffffffffu?0u:at-best);
    }
}
#endif
