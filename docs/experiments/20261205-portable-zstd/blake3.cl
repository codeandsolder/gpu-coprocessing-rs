// Unkeyed BLAKE3, 32-byte output. Each lane handles one 1024-byte chunk.
// Adjacent subtree reductions retain the left-balanced BLAKE3 tree.
// Input frames are padded with zeroes to 256 KiB by the encoder.
#define B3_START 1u
#define B3_END 2u
#define B3_PARENT 4u
#define B3_ROOT 8u
#define B3_CHUNKS (FRAME/1024u)
#define B3_IV ((uint8)(0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u))
#define B3_G(a,b,c,d,x,y) do { \
    a+=b+x;d=rotate(d^a,16u);c+=d;b=rotate(b^c,20u); \
    a+=b+y;d=rotate(d^a,24u);c+=d;b=rotate(b^c,25u); \
}while(0)
inline uint8 b3_compress(uint8 cv,uint16 m,uint2 counter,uint len,uint flags){
    uint16 s=(uint16)(cv,B3_IV.lo,counter,len,flags);
    #pragma unroll
    for(uint r=0;r<7;r++){
        B3_G(s.s0,s.s4,s.s8,s.sc,m.s0,m.s1);
        B3_G(s.s1,s.s5,s.s9,s.sd,m.s2,m.s3);
        B3_G(s.s2,s.s6,s.sa,s.se,m.s4,m.s5);
        B3_G(s.s3,s.s7,s.sb,s.sf,m.s6,m.s7);
        B3_G(s.s0,s.s5,s.sa,s.sf,m.s8,m.s9);
        B3_G(s.s1,s.s6,s.sb,s.sc,m.sa,m.sb);
        B3_G(s.s2,s.s7,s.s8,s.sd,m.sc,m.sd);
        B3_G(s.s3,s.s4,s.s9,s.se,m.se,m.sf);
        m=m.s263a704d1bc59ef8;
    }
    return s.lo^s.hi;
}
inline uint8 b3_parent(uint8 l,uint8 r,uint flags){
    return b3_compress(B3_IV,(uint16)(l,r),(uint2)(0),64,B3_PARENT|flags);
}
// plan per frame: 64-bit chunk counter base, total frame count in object, reserved.
__kernel void b3_chunks(__global const uint *input,__global const uint *sizes,
                        __global const uint4 *plan,__global uint8 *leaves,uint count){
    uint id=get_global_id(0),f=id/B3_CHUNKS,c=id%B3_CHUNKS;
    if(f>=count)return;
    uint n=sizes[f],start=c*1024u;
    if(start>=n&&c!=0)return;
    uint len=min(1024u,n-start),blocks=max(1u,(len+63u)/64u);
    uint8 cv=B3_IV;
    __global const uint *src=input+f*(FRAME/4)+c*256u;
    uint2 counter=(uint2)(plan[f].x+c,plan[f].y+(plan[f].x+c<plan[f].x));
    for(uint i=0;i<blocks;i++){
        uint width=min(64u,len-i*64u);
        uint flags=(i==0?B3_START:0)|(i+1==blocks?B3_END:0);
        if(n<=1024u&&plan[f].z==1u&&i+1==blocks)flags|=B3_ROOT;
        uint16 m=vload16(0,src+i*16u);
        // Padding after the logical end is zero, including empty input.
        cv=b3_compress(cv,m,counter,width,flags);
    }
    leaves[id]=cv;
}
__kernel void b3_frames(__global const uint *sizes,__global const uint4 *plan,
                        __global const uint8 *leaves,__global uint8 *frames){
    uint f=get_group_id(0),lane=get_local_id(0),width=get_local_size(0);
    uint n=max(1u,(sizes[f]+1023u)/1024u);
    __local uint8 tree[B3_CHUNKS];
    for(uint i=lane;i<n;i+=width)tree[i]=leaves[f*B3_CHUNKS+i];
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint stride=1;stride<n;stride*=2){
        for(uint i=lane*2u*stride;i+stride<n;i+=width*2u*stride){
            uint flags=(plan[f].z==1u&&2u*stride>=n)?B3_ROOT:0u;
            tree[i]=b3_parent(tree[i],tree[i+stride],flags);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(lane==0)frames[f]=tree[0];
}
// Objects contain contiguous whole frames, except the final short frame.
// A single workgroup handles each object's frame-root reduction.
__kernel void b3_objects(__global const uint2 *objects,__global const uint8 *frames,
                         __global uint8 *digests){
    uint o=get_group_id(0),lane=get_local_id(0),width=get_local_size(0);
    uint2 item=objects[o];uint n=item.y;
    __local uint8 tree[512];
    for(uint i=lane;i<n;i+=width)tree[i]=frames[item.x+i];
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint stride=1;stride<n;stride*=2){
        for(uint i=lane*2u*stride;i+stride<n;i+=width*2u*stride)
            tree[i]=b3_parent(tree[i],tree[i+stride],2u*stride>=n?B3_ROOT:0u);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(lane==0)digests[o]=tree[0];
}

// Fuse chunk compression and frame reduction. A workgroup owns a whole
// frame and all intermediate chaining values remain in local memory.
__kernel void b3_fused(__global const uint *input,__global const uint *sizes,
                       __global const uint4 *plan,__global uint8 *frames){
    uint f=get_group_id(0),lane=get_local_id(0),width=get_local_size(0);
    uint n=sizes[f],chunks=max(1u,(n+1023u)/1024u);
    __local uint8 tree[B3_CHUNKS];
    for(uint c=lane;c<chunks;c+=width){
        uint len=min(1024u,n-c*1024u),blocks=max(1u,(len+63u)/64u);
        uint8 cv=B3_IV;
        __global const uint *src=input+f*(FRAME/4)+c*256u;
        uint2 counter=(uint2)(plan[f].x+c,plan[f].y+(plan[f].x+c<plan[f].x));
        for(uint i=0;i<blocks;i++){
            uint flags=(i==0?B3_START:0)|(i+1==blocks?B3_END:0);
            if(chunks==1&&plan[f].z==1u&&i+1==blocks)flags|=B3_ROOT;
            cv=b3_compress(cv,vload16(0,src+i*16u),counter,min(64u,len-i*64u),flags);
        }
        tree[c]=cv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for(uint stride=1;stride<chunks;stride*=2){
        for(uint i=lane*2u*stride;i+stride<chunks;i+=width*2u*stride)
            tree[i]=b3_parent(tree[i],tree[i+stride],
                              plan[f].z==1u&&2u*stride>=chunks?B3_ROOT:0u);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if(lane==0)frames[f]=tree[0];
}

// One independent update per active logical object. Each descriptor
// supplies the first resident frame, count, stable slot and frame ordinal.
// Only the 32-CV frontier survives between submissions. The last subtree
// folds the frontier right-to-left, applying ROOT exactly once.
__kernel void b3_stream_update(__global const uint4 *updates,
                                __global const uint4 *plan,
                                __global const uint8 *frames,
                                __global uint8 *frontiers,
                                __global uint8 *digests,uint count){
    uint i=get_global_id(0);
    if(i>=count)return;
    uint4 u=updates[i];uint total=plan[u.x].z;
    __global uint8 *stack=frontiers+u.z*32u;
    for(uint k=0;k<u.y;k++){
        uint ordinal=u.w+k,remaining=ordinal,level=0;
        uint8 cv=frames[u.x+k];
        if(ordinal+1u==total){
            // A one-frame object is already rooted in the fused kernel.
            while(remaining){
                if(remaining&1u)cv=b3_parent(stack[level],cv,remaining==1u?B3_ROOT:0u);
                remaining>>=1;level++;
            }
            digests[u.z]=cv;
        }else{
            while(remaining&1u){
                cv=b3_parent(stack[level],cv,0);
                remaining>>=1;level++;
            }
            stack[level]=cv;
        }
    }
}
