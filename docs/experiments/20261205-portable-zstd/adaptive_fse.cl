// Included after code_for, putbits and offset_value.
// Frame-local normalized FSE tables: actual emitted literal lengths,
// match lengths and offsets, not a corpus-derived static training table.
#define FSE_SYMBOLS 53u
#define FSE_STATES 64u
#define FSE_HEADER_STRIDE 64u

inline void build_fse(__local const uint *hist,uint alphabet,
                      __global uint *states,__global int2 *tt,
                      __global uchar *header,__global uint *size){
    uint norm[FSE_SYMBOLS],spread[FSE_STATES],cumul[FSE_SYMBOLS];
    uint total=0,distinct=0,last=0;
    for(uint i=0;i<alphabet;i++){
        total+=hist[i];norm[i]=0;
        if(hist[i]){distinct++;last=i;}
    }
    if(distinct<2){
        // A legal nondegenerate table even for a frame with no sequences
        // or with only one observed symbol.
        norm[last]=63;norm[last==0?1:0]=1;
    }else{
        uint sum=0;
        for(uint i=0;i<alphabet;i++){
            if(hist[i])norm[i]=max(1u,(hist[i]*64u)/total);
            sum+=norm[i];
        }
        while(sum<64){
            int best=-2147483647;uint selected=0;
            for(uint i=0;i<alphabet;i++)if(hist[i]){
                int residual=(int)(hist[i]*64u)-(int)(norm[i]*total);
                if(residual>best){best=residual;selected=i;}
            }
            norm[selected]++;sum++;
        }
        while(sum>64){
            int best=-2147483647;uint selected=0;
            for(uint i=0;i<alphabet;i++)if(norm[i]>1){
                int excess=(int)(norm[i]*total)-(int)(hist[i]*64u);
                if(excess>best){best=excess;selected=i;}
            }
            norm[selected]--;sum--;
        }
    }

    uint pos=0,offset=0;
    for(uint sym=0;sym<alphabet;sym++){
        uint v=norm[sym];
        cumul[sym]=offset;
        if(v){
            uint nb=v==1?6u:6u-(31u-clz(v-1u));
            tt[sym]=(int2)((int)((nb<<16)-(v<<nb)),(int)offset-(int)v);
            for(uint j=0;j<v;j++){
                spread[pos]=sym;pos=(pos+43u)&63u;
            }
        }
        offset+=v;
    }
    for(uint i=0;i<64;i++)states[cumul[spread[i]]++]=64u+i;

    // RFC 8878 normalized-count header. Positive frequencies only,
    // with the standard zero-run coding and variable-width counts.
    uint op=0,acc=0,used=0,remaining=65,threshold=64,nbits=7,i=0;
    bool zero=false;
    putbits(header,&op,&acc,&used,1,4); // accuracyLog = 6
    while(remaining>1){
        if(zero){
            uint k=0;
            while(i<alphabet&&!norm[i]){i++;k++;}
            while(k>=3){putbits(header,&op,&acc,&used,3,2);k-=3;}
            putbits(header,&op,&acc,&used,k,2);
        }
        uint count=norm[i++];
        uint maximum=2u*threshold-1u-remaining;
        remaining-=count;
        uint value=count+1u;
        if(value>=threshold)value+=maximum;
        putbits(header,&op,&acc,&used,value,nbits-(value<maximum));
        zero=count==0;
        while(remaining<threshold){nbits--;threshold>>=1;}
    }
    if(used)header[op++]=(uchar)acc;
    *size=op;
}

__kernel void prepare_fse(__global const uint *sizes,__global uint2 *seqs,
                          __global const uint *counts,__global uint *states,
                          __global int2 *tt,__global uchar *headers,
                          __global uint *header_sizes){
    uint f=get_group_id(0),lane=get_local_id(0),width=get_local_size(0);
    __local uint hist[3*64];
    for(uint i=lane;i<3*64;i+=width)hist[i]=0;
    barrier(CLK_LOCAL_MEM_FENCE);
    uint n=sizes[f];
    for(uint part=lane;part<(n+SEG-1)/SEG;part+=width){
        uint b=f*OUT_BLOCKS+part,previous=(part%PARTS)*SEG;
        __global uint2 *q=seqs+(b/PARTS)*PARTS*MAX_SEQ+(b%PARTS);
        uint r1=0,r2=0,r3=0;
        for(uint i=0;i<counts[b];i++){
            uint2 v=q[i*PARTS];
            uint at=v.x&65535u,ll=at-previous,ml=(v.x>>16)-3u;
            uint of=offset_value(v.y,ll,&r1,&r2,&r3);
            q[i*PARTS].y=of;
            uint lc=code_for(ll,LL_BASE,36,16),mc=code_for(ml,ML_BASE,53,32),oc=31u-clz(of);
            atomic_inc((volatile __local uint*)&hist[lc]);
            atomic_inc((volatile __local uint*)&hist[64+oc]);
            atomic_inc((volatile __local uint*)&hist[128+mc]);
            previous=at+(v.x>>16);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE|CLK_GLOBAL_MEM_FENCE);
    if(lane<3){
        uint t=f*3+lane,alphabet=lane==0?36u:lane==1?29u:53u;
        build_fse(hist+64*lane,alphabet,states+t*FSE_STATES,
                  tt+t*FSE_SYMBOLS,headers+t*FSE_HEADER_STRIDE,header_sizes+t);
    }
}

// Install custom FSE tables in the first actual compressed block that
// contains sequences. The remaining blocks use Repeat_Mode. The emitter
// reserves sufficient room for both these and any initial Huffman header.
__kernel void install_fse(__global const uint *sizes,__global uint *block_sizes,
                          __global uchar *encoded,__global const uint *mode_offsets,
                          __global const uchar *headers,__global const uint *header_sizes){
    uint f=get_group_id(0),lane=get_local_id(0),width=get_local_size(0);
    uint n=sizes[f],blocks=(n+SEG-1)/SEG;
    __local uint earliest[128];
    uint first=0xffffffffu;
    for(uint i=lane;i<blocks;i+=width){
        uint b=f*OUT_BLOCKS+i;
        if(mode_offsets[b]&&(block_sizes[b]&0x7fffffffu)){first=i;break;}
    }
    earliest[lane]=first;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint step=width/2;step;step/=2){
        if(lane<step)earliest[lane]=min(earliest[lane],earliest[lane+step]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(lane||earliest[0]==0xffffffffu)return;
    uint b=f*OUT_BLOCKS+earliest[0],value=block_sizes[b];
    uint c=value&0x7fffffffu,mode=mode_offsets[b],start=mode+1;
    uint total=header_sizes[f*3]+header_sizes[f*3+1]+header_sizes[f*3+2];
    __global uchar *dst=encoded+b*SLOT;
    for(uint i=c;i>start;i--)dst[i-1+total]=dst[i-1];
    dst[mode]=0xa8; // LL/OF/ML FSE_Compressed_Mode
    for(uint t=0;t<3;t++)
        for(uint i=0;i<header_sizes[f*3+t];i++)
            dst[start++]=headers[(f*3+t)*FSE_HEADER_STRIDE+i];
    block_sizes[b]=(c+total)|(value&0x80000000u);
}
