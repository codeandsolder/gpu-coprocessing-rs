// Final physical object assembly. Source records are word-aligned in the
// frame staging arena; output objects are word-aligned, but their interior
// frame boundaries are exact canonical byte offsets (no padding).
#define FRAME 262144u
__kernel void measure_objects(__global const uint2 *objects,
                              __global const uint2 *frame_meta,
                              __global const uint *sizes,
                              __global uint2 *object_meta,uint count){
    uint i=get_global_id(0);
    if(i>=count)return;
    uint2 o=objects[i];uint bytes=32;
    for(uint f=0;f<o.y;f++)if(sizes[o.x+f])bytes+=frame_meta[o.x+f].y;
    object_meta[i]=(uint2)(0,bytes);
}
__kernel void prefix_objects(__global uint2 *meta,uint count){
    if(get_global_id(0))return;
    uint offset=0;
    for(uint i=0;i<count;i++){
        uint bytes=meta[i].y;
        meta[i].x=offset;offset+=(bytes+3u)&~3u;
    }
}
inline uint aligned_word(__global const uint *src,uint at){
    uint a=src[at>>2],shift=(at&3u)*8u;
    return shift?(a>>shift)|(src[(at>>2)+1]<<(32u-shift)):a;
}
__kernel void pack_objects(__global const uchar *input,__global const uint2 *frame_meta,
                           __global const uint *sizes,__global const uint2 *objects,
                           __global const uint2 *object_meta,__global uchar *output){
    uint o=get_group_id(0),lane=get_local_id(0),width=get_local_size(0);
    uint2 item=objects[o];uint base=object_meta[o].x;
    __global uint *header=(__global uint*)(output+base);
    if(!lane){
        // ASCII "SC-CAS-ZSTD-0002", little endian words.
        header[0]=0x432d4353u;header[1]=0x5a2d5341u;
        header[2]=0x2d445453u;header[3]=0x32303030u;
        ulong logical=0;
        for(uint f=0;f<item.y;f++)logical+=sizes[item.x+f];
        header[4]=(uint)logical;header[5]=(uint)(logical>>32);
        header[6]=FRAME;header[7]=logical?item.y:0u;
    }
    uint offset=base+32;
    for(uint f=0;f<item.y;f++){
        if(!sizes[item.x+f])continue;
        uint2 m=frame_meta[item.x+f];
        __global const uchar *src=input+m.x;
        __global uchar *dst=output+offset;
        uint head=min(m.y,(4u-(offset&3u))&3u),words=(m.y-head)/4;
        if(!lane){
            for(uint j=0;j<head;j++)dst[j]=src[j];
            for(uint j=head+words*4;j<m.y;j++)dst[j]=src[j];
        }
        __global uint *word_dst=(__global uint*)(dst+head);
        for(uint j=lane;j<words;j+=width)
            word_dst[j]=aligned_word((__global const uint*)src,head+j*4);
        offset+=m.y;
    }
}
