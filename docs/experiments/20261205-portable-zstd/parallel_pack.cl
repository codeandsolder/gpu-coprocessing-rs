// Parallel physical-frame packing: every output word has exactly one
// writer, including words straddling variable-length entropy blocks.
// This permits independent workgroups without byte-store races.
#ifdef PARALLEL_PACK
inline uint frame_prefix(uint n){
    uint header=n<256?6u:n<65792?7u:9u;
#ifdef CAS_OUTPUT
    header+=8u;
#endif
    return header;
}
inline uint block_payload(uint f,uint i,uint n,__global const uint *bs){
    uint c=bs[f*OUT_BLOCKS+i];
    return c?c:min(SEG,n-i*SEG);
}
inline uint block_header(uint f,uint i,uint n,__global const uint *bs){
    uint c=bs[f*OUT_BLOCKS+i];
    return (block_payload(f,i,n,bs)<<3)|(c?4u:0u)|(i+1==(n+SEG-1)/SEG?1u:0u);
}
inline uchar packed_block_byte(uint f,uint i,uint j,uint n,
                                __global const uchar *input,__global const uchar *encoded,
                                __global const uint *bs){
    if(j<3)return (uchar)(block_header(f,i,n,bs)>>(8*j));
    uint c=bs[f*OUT_BLOCKS+i];
    uint encoded_at=(f*OUT_BLOCKS+i)*SLOT+j-3, input_at=f*FRAME+i*SEG+j-3;
    // Read one aligned word from the selected buffer; no cross-descriptor
    // pointer PHI and no unaligned byte-addressed buffer access.
    if(c){
        uint v=((__global const uint*)encoded)[encoded_at>>2];
        return (uchar)(v>>((encoded_at&3u)*8u));
    }
    uint v=((__global const uint*)input)[input_at>>2];
    return (uchar)(v>>((input_at&3u)*8u));
}
inline uchar packed_prefix_byte(uint n,uint physical,uint j){
#ifdef CAS_OUTPUT
    if(j<4)return (uchar)((physical-8u|((physical-8u==n)?0x80000000u:0u))>>(8*j));
    if(j<8)return (uchar)(n>>(8*(j-4)));
    j-=8;
#endif
    if(j<4)return (uchar)(0xfd2fb528u>>(8*j));
    if(j==4)return (uchar)(n<256?0x20:n<65792?0x60:0xa0);
    uint v=n<256?n:n<65792?n-256:n;
    return (uchar)(v>>(8*(j-5)));
}
__kernel void scan_pack_blocks(__global const uchar *input,__global const uint *sizes,
                                __global const uchar *encoded,__global const uint *bs,
                                __global const uint2 *meta,__global uint *offsets,
                                __global uint *output){
    uint f=get_group_id(0),lane=get_local_id(0),width=get_local_size(0),n=sizes[f];
    uint2 m=meta[f];
#ifdef CAS_OUTPUT
    if(m.y==n+8u){
        if(!lane){output[m.x/4]=n|0x80000000u;output[m.x/4+1]=n;}
        return;
    }
#endif
    uint blocks=(n+SEG-1)/SEG,header=frame_prefix(n);
    __local uint scan[OUT_BLOCKS];
    for(uint i=lane;i<OUT_BLOCKS;i+=width)
        scan[i]=i<blocks?3+block_payload(f,i,n,bs):0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint step=1;step<OUT_BLOCKS;step*=2){
        for(uint i=(lane+1)*step*2-1;i<OUT_BLOCKS;i+=width*step*2)scan[i]+=scan[i-step];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(!lane)scan[OUT_BLOCKS-1]=0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint step=OUT_BLOCKS/2;step;step/=2){
        for(uint i=(lane+1)*step*2-1;i<OUT_BLOCKS;i+=width*step*2){
            uint t=scan[i-step];scan[i-step]=scan[i];scan[i]+=t;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for(uint i=lane;i<blocks;i+=width)offsets[f*OUT_BLOCKS+i]=header+scan[i];
    // Header owns every word that begins before the first block.
    if(!lane)for(uint at=0;at<header;at+=4){
        uint v=0;
        for(uint b=0;b<4;b++){
            uint j=at+b;
            if(j<m.y)v|=(uint)(j<header?packed_prefix_byte(n,m.y,j):packed_block_byte(f,0,j-header,n,input,encoded,bs))<<(8*b);
        }
        output[(m.x+at)/4]=v;
    }
}

#ifndef PACK_LANES
#define PACK_LANES 16u
#endif
__kernel void parallel_pack_blocks(__global const uchar *input,__global const uint *sizes,
                                   __global const uchar *encoded,__global const uint *bs,
                                   __global const uint2 *meta,__global const uint *offsets,
                                   __global uint *output,uint total){
    uint id=get_global_id(0),b=id/PACK_LANES,lane=id%PACK_LANES;
    if(b>=total)return;
    uint f=b/OUT_BLOCKS,i=b%OUT_BLOCKS,n=sizes[f],begin=i*SEG;
    if(begin>=n)return;
    uint2 m=meta[f];
#ifdef CAS_OUTPUT
    if(m.y==n+8u){
        uint len=min(SEG,n-begin);
        for(uint j=lane*4u;j<len;j+=PACK_LANES*4u){
            uint v=load4(input+f*FRAME,begin+j);
            uint tail=min(4u,len-j);
            if(tail<4)v&=(1u<<(tail*8u))-1u;
            output[(m.x+8u+begin+j)/4]=v;
        }
        return;
    }
#endif
    uint start=offsets[b],len=block_payload(f,i,n,bs)+3u,end=start+len;
    uint c=bs[b];

    // Words are owned by the block in which their first byte lies.
    // The final word may read up to three bytes of the next header.
    for(uint at=((start+3u)&~3u)+lane*4u;at<end;at+=PACK_LANES*4u){
        uint j=at-start,v=0;
        // Choose the loaded value, not a pointer spanning two distinct
        // storage-buffer descriptors. This also exposes fixed aligned
        // allocation bases to OpenCL-to-Vulkan compilers.
        if(j>=3&&j+4<=len)v=c?load4(encoded,b*SLOT+j-3):load4(input,f*FRAME+begin+j-3);
        else for(uint k=0;k<4;k++){
            uint off=j+k;
            if(off<len)v|=(uint)packed_block_byte(f,i,off,n,input,encoded,bs)<<(8*k);
            else if(at+k<m.y)v|=(uint)packed_block_byte(f,i+1,off-len,n,input,encoded,bs)<<(8*k);
        }
        output[(m.x+at)/4]=v;
    }
}
#endif
