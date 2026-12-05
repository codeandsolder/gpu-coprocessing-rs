// Compact inverted index: count, exclusive scan, scatter, query.
// No insertion retries. An exact 4-byte comparison always guards a match.
// Candidate width is bounded for highly repetitive or adversarial buckets.
#ifdef PREDECESSOR
#define PB (1u << PRED_BITS)
#ifdef PRED_PACKED_HEADS
#define HEAD_WORDS (PB/2u)
#define HEAD_AT(i) ((heads[(i)>>1]>>(((i)&1u)*16u))&65535u)
#else
#define HEAD_WORDS PB
#define HEAD_AT(i) heads[i]
#endif
#ifdef PRED_FULL_KEY
#define POS_MASK (BLOCK-1u)
#else
#define POS_MASK 65535u
#endif
#define TAG_MASK (~POS_MASK)
#ifndef PRED_INDEX_STRIDE
#define PRED_INDEX_STRIDE 1u
#endif
#define INDEX_SLOTS ((BLOCK+PRED_INDEX_STRIDE-1u)/PRED_INDEX_STRIDE)
#ifdef PRED_PACKED_POS
typedef ushort pred_entry;
#else
typedef uint pred_entry;
#endif
inline uint pred_hash(uint v){
    v^=v>>16;v*=0x7feb352du;v^=v>>15;v*=0x846ca68bu;return v^(v>>16);
}
#ifdef PRED_SEPARATE
__kernel void build_predecessors(__global const uchar *input,__global const uint *sizes,
                                __global ushort *candidates,__global pred_entry *scratch,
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
    __local uint heads[HEAD_WORDS];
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
#ifdef PRED_SEPARATE
    __global pred_entry *index=scratch+block*INDEX_SLOTS;
#else
    __global uint *index=scratch+block*BLOCK;
#endif
#endif
    for(uint i=lane;i<HEAD_WORDS;i+=width)heads[i]=0;
    barrier(CLK_LOCAL_MEM_FENCE);
#ifdef PRED_RUN_FILTER
#define NEAR(p,v) ((p)>=1u&&MATCH_LOAD((p)-1u)==(v)?1u:(p)>=2u&&MATCH_LOAD((p)-2u)==(v)?2u:(p)>=3u&&MATCH_LOAD((p)-3u)==(v)?3u:(p)>=4u&&MATCH_LOAD((p)-4u)==(v)?4u:(p)>=8u&&MATCH_LOAD((p)-8u)==(v)?8u:0u)
#endif
    for(uint p=lane*stride;p+4<=n;p+=width*stride){
        uint v=MATCH_LOAD(p);
#ifdef PRED_RUN_FILTER
        uint near=NEAR(p,v);
        if(near){out[p]=(ushort)near;continue;}
#else
        if(p>=stride&&MATCH_LOAD(p-stride)==v){
#if defined(PRED_SORT) || defined(PRED_SEPARATE)
            out[p]=(ushort)stride;
#endif
            continue;
        }
#endif
        uint bucket=pred_hash(v)&(PB-1);
#ifdef PRED_PACKED_HEADS
        // At most BLOCK-3 valid positions, hence no carry between
        // adjacent 16-bit counters (even at the 64 KiB history limit).
        atomic_add((volatile __local uint*)&heads[bucket>>1],1u<<((bucket&1u)*16u));
#else
        atomic_inc((volatile __local uint*)&heads[bucket]);
#endif
    }
    barrier(CLK_LOCAL_MEM_FENCE);
#ifdef PRED_PACKED_HEADS
    // Keep each pair's original even-bucket count in the low half,
    // and scan the pair total in the high half. All prefix sums fit.
    for(uint i=lane;i<HEAD_WORDS;i+=width){
        uint v=heads[i],lo=v&65535u;
        heads[i]=lo|((lo+(v>>16))<<16);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint step=1;step<HEAD_WORDS;step*=2){
        for(uint i=(lane+1)*step*2-1;i<HEAD_WORDS;i+=width*step*2)
            heads[i]+=heads[i-step]&0xffff0000u;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(!lane)heads[HEAD_WORDS-1]&=65535u;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint step=HEAD_WORDS/2;step;step/=2){
        for(uint i=(lane+1)*step*2-1;i<HEAD_WORDS;i+=width*step*2){
            uint t=heads[i-step]&0xffff0000u;
            heads[i-step]=(heads[i-step]&65535u)|(heads[i]&0xffff0000u);
            heads[i]+=t;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for(uint i=lane;i<HEAD_WORDS;i+=width){
        uint v=heads[i],prefix=v>>16;
        heads[i]=prefix|((prefix+(v&65535u))<<16);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
#elif defined(PRED_CHUNK_SCAN)
    // Each lane owns contiguous buckets, so only the lane totals
    // need a cooperative scan. Bucket count is divisible by width.
    __local uint lane_totals[128];
    uint per=PB/width,first=lane*per,sum=0;
    for(uint k=0;k<per;k++){
        uint count=heads[first+k];heads[first+k]=sum;sum+=count;
    }
    lane_totals[lane]=sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint step=1;step<width;step*=2){
        uint i=(lane+1)*step*2-1;
        if(i<width)lane_totals[i]+=lane_totals[i-step];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(!lane)lane_totals[width-1]=0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint step=width/2;step;step/=2){
        uint i=(lane+1)*step*2-1;
        if(i<width){uint t=lane_totals[i-step];lane_totals[i-step]=lane_totals[i];lane_totals[i]+=t;}
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    uint base=lane_totals[lane];
    for(uint k=0;k<per;k++)heads[first+k]+=base;
    barrier(CLK_LOCAL_MEM_FENCE);
#else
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
#endif
    for(uint p=lane*stride;p+4<=n;p+=width*stride){
        uint v=MATCH_LOAD(p);
#ifdef PRED_RUN_FILTER
        if(NEAR(p,v))continue;
#else
        if(p>=stride&&MATCH_LOAD(p-stride)==v)continue;
#endif
        uint h=pred_hash(v);
#ifdef PRED_PACKED_HEADS
        uint bucket=h&(PB-1),shift=(bucket&1u)*16u;
        uint at=(atomic_add((volatile __local uint*)&heads[bucket>>1],1u<<shift)>>shift)&65535u;
#else
        uint at=atomic_inc((volatile __local uint*)&heads[h&(PB-1)]);
#endif
#if (defined(PRED_LOCAL) && !defined(PRED_SORT) && !defined(PRED_TAGGED)) || defined(PRED_PACKED_POS)
        index[at]=(ushort)p;
#else
        index[at]=(h&TAG_MASK)|p;
#endif
    }
    barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE);
#ifdef PRED_SEPARATE
    for(uint i=lane;i<HEAD_WORDS;i+=width)ends[block*HEAD_WORDS+i]=heads[i];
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
#ifdef PRED_RUN_FILTER
#undef NEAR
#endif
}
#ifdef PRED_SEPARATE
__kernel void query_predecessors(__global const uchar *input,__global const uint *sizes,
                                 __global ushort *candidates,__global const pred_entry *scratch,
                                 __global const uint *ends,uint total){
#ifdef PRED_QUERY_TILES
    uint group=get_group_id(0),lane=get_local_id(0),width=get_local_size(0);
    uint block=group/PRED_QUERY_TILES,tile=group%PRED_QUERY_TILES;
#else
    uint i=get_global_id(0);
    if(i>=total)return;
    uint block=i/BLOCK;
#endif
    uint frame=block/BLOCKS,begin=(block%BLOCKS)*BLOCK;
    uint n=min(BLOCK,sizes[frame]>begin?sizes[frame]-begin:0u);
    __global const uchar *src=input+frame*FRAME+begin;
    __global const pred_entry *index=scratch+block*INDEX_SLOTS;
#ifdef PRED_QUERY_TILES
    __local uint local_src[BLOCK/4];
    for(uint i=lane;i<BLOCK/4;i+=width)local_src[i]=((__global const uint*)src)[i];
#ifdef PRED_QUERY_LOCAL_HEADS
    __local uint local_heads[HEAD_WORDS];
    for(uint i=lane;i<HEAD_WORDS;i+=width)local_heads[i]=ends[block*HEAD_WORDS+i];
    __local const uint *heads=local_heads;
#else
    __global const uint *heads=ends+block*HEAD_WORDS;
#endif
    barrier(CLK_LOCAL_MEM_FENCE);
#define QUERY_LOAD(p) local_load4(local_src,p)
    for(uint k=tile*width+lane;k<BLOCK;k+=PRED_QUERY_TILES*width){
#else
    __global const uint *heads=ends+block*HEAD_WORDS;
#define QUERY_LOAD(p) load4(src,p)
    uint k=i%BLOCK;
    {
#endif
#ifdef PRED_BUCKET_ORDER
    if(k>=HEAD_AT(PB-1))return;
    uint at=index[k]&POS_MASK;
#else
    uint at=k;
    if(at+4>n)return;
#endif
#ifdef PRED_TAG_FIRST
    // A fingerprint narrows candidates, but can never authorize a match.
    // First reduce to the latest earlier position by tag alone; normally
    // one exact source load suffices. Rare tag collisions trigger a
    // bounded exact fallback over the same sampled positions.
    uint v=QUERY_LOAD(at),best=0xffffffffu;
    uint h=pred_hash(v),bucket=h&(PB-1);
    uint lo=bucket?HEAD_AT(bucket-1):0,hi=HEAD_AT(bucket);
    uint step=max(1u,(hi-lo+PRED_LIMIT-1)/PRED_LIMIT);
    uint latest=0;
    for(uint j=lo;j<hi;j+=step){
        uint entry=index[j],p=entry&POS_MASK;
        if((entry&TAG_MASK)==(h&TAG_MASK)&&p<at)latest=max(latest,p+1u);
    }
    if(latest){
        if(QUERY_LOAD(latest-1u)==v)best=latest-1u;
        else for(uint j=lo;j<hi;j+=step){
            uint entry=index[j],p=entry&POS_MASK;
            if((entry&TAG_MASK)==(h&TAG_MASK)&&p<latest-1u&&(best==0xffffffffu||p>best)&&QUERY_LOAD(p)==v)best=p;
        }
    }
#ifndef PRED_RUN_FILTER
    // Preserve nearby run shortcuts when they improve the selected
    // predecessor. A nearer exact match is always legal.
    uint distance=best==0xffffffffu?0xffffffffu:at-best;
    if(distance>1&&at>=1&&QUERY_LOAD(at-1)==v)best=at-1;
    else if(distance>2&&at>=2&&QUERY_LOAD(at-2)==v)best=at-2;
    else if(distance>3&&at>=3&&QUERY_LOAD(at-3)==v)best=at-3;
    else if(distance>4&&at>=4&&QUERY_LOAD(at-4)==v)best=at-4;
    else if(distance>8&&at>=8&&QUERY_LOAD(at-8)==v)best=at-8;
#endif
#else
    uint v=QUERY_LOAD(at),best=0xffffffffu;
#ifndef PRED_RUN_FILTER
    if(at>=1&&QUERY_LOAD(at-1)==v)best=at-1;
    else if(at>=2&&QUERY_LOAD(at-2)==v)best=at-2;
    else if(at>=3&&QUERY_LOAD(at-3)==v)best=at-3;
    else if(at>=4&&QUERY_LOAD(at-4)==v)best=at-4;
    else if(at>=8&&QUERY_LOAD(at-8)==v)best=at-8;
    else
#endif
    {
        uint h=pred_hash(v),bucket=h&(PB-1);
        uint lo=bucket?HEAD_AT(bucket-1):0,hi=HEAD_AT(bucket);
        uint step=max(1u,(hi-lo+PRED_LIMIT-1)/PRED_LIMIT);
        uint j=lo;
#ifdef PRED_VECTOR
        // Bucket-ordered lanes often consume identical cache lines.
        // Test four fingerprints in parallel before any exact source
        // loads; retain exact verification even for a tag collision.
        if(step==1u){
            for(;j+4<=hi;j+=4){
                uint4 entries=vload4(0,index+j),positions=entries&POS_MASK;
                int4 valid=((entries&TAG_MASK)==(h&TAG_MASK))&(positions<at);
                if(best!=0xffffffffu)valid&=(positions>best);
                if(!any(valid))continue;
                for(uint k=0;k<4;k++){
                    uint p=positions[k];
                    if(valid[k]&&(best==0xffffffffu||p>best)&&QUERY_LOAD(p)==v)best=p;
                }
            }
        }
#endif
        for(;j<hi;j+=step){
            uint entry=index[j],p=entry&POS_MASK;
#ifndef PRED_PACKED_POS
            if((entry&TAG_MASK)!=(h&TAG_MASK))continue;
#endif
            if(p<at&&(best==0xffffffffu||p>best)&&QUERY_LOAD(p)==v)best=p;
        }
    }
#endif
    candidates[block*BLOCK+at]=(ushort)(best==0xffffffffu?0u:at-best);
    }
#undef QUERY_LOAD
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
