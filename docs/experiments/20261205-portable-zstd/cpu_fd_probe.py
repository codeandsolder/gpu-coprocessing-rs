"""CPU Zstd1 + BLAKE3 baseline using persistent native input and memfd output.

Same canonical 256 KiB frames and exact range TCP transport as GPU probe.
No intermediate Python frame bytes or userspace packed-output copies.
"""
import argparse
import ctypes as C
import mmap
import os
import struct
import sys
import time
from pathlib import Path
import blake3
from runtime import P,N,I,CHUNK,bind,z,bound,zcheck,newctx,freectx
from zero_copy_cas import fill
from cas_probe import MAGIC,RAW,verify
from socket_transport import transport

compress_ctx=bind(z,'ZSTD_compressCCtx',N,P,P,N,P,N,I)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('corpus',type=Path)
    parser.add_argument('--rounds',type=int,default=5)
    parser.add_argument('--files',nargs='+')
    parser.add_argument('--synchronized',action='store_true')
    parser.add_argument('--transport',choices=['none','send','sendfile','vmsplice','sendv','zerocopy'],default='sendfile')
    a=parser.parse_args()
    paths=sorted(a.corpus.glob('*.bin')) if not a.files else [a.corpus/f for f in a.files];objects=[p.read_bytes() for p in paths]
    assert paths
    cap=sum(max(1,(len(x)+CHUNK-1)//CHUNK) for x in objects)
    nbytes=sum(map(len,objects));input_size=cap*CHUNK
    # Reserve one maximum expansion guard, reused on each compression attempt.
    capacity=cap*(CHUNK+48)+bound(CHUNK)-CHUNK
    ctx=newctx();assert ctx
    fd=os.memfd_create('cpu-cas',os.MFD_CLOEXEC)
    os.ftruncate(fd,capacity)
    try:
        with mmap.mmap(-1,input_size,flags=mmap.MAP_PRIVATE|mmap.MAP_ANONYMOUS) as inp,mmap.mmap(fd,capacity) as out,transport(capacity,a.transport,'tcp') as tx:
            input_address=C.addressof(C.c_char.from_buffer(inp));output_address=C.addressof(C.c_char.from_buffer(out))
            print('mode,round,input_bytes,wall_ms,cpu_ms,ingress_ms,gpu_ms,egress_ms,native_ms,stored_bytes,sender_cpu_ms,transport_ms,transport_sender_cpu_ms,reserved_bytes,done_ns',flush=True)
            for rnd in range(-1,a.rounds):
                if a.synchronized and rnd>=0:
                    print('READY',flush=True)
                    if sys.stdin.readline().strip()!='GO':raise EOFError('missing GO')
                t=time.perf_counter();cpu=time.process_time();sender=time.thread_time()
                sizes,plan,items=fill(input_address,paths)
                ingress=(time.perf_counter()-t)*1000
                offset=0;ranges=[];digests=[]
                for first,count in zip(items[::2],items[1::2]):
                    logical=sum(sizes[first:first+count]);base=offset
                    struct.pack_into('<16sQII',out,offset,MAGIC,logical,CHUNK,count if logical else 0)
                    offset+=32
                    with memoryview(inp) as v:digests.append(blake3.blake3(v[first*CHUNK:first*CHUNK+logical]).digest())
                    for i in range(first,first+count):
                        n=sizes[i]
                        if not n:continue
                        assert offset+8+bound(n)<=capacity
                        stored=zcheck(compress_ctx(ctx,output_address+offset+8,bound(n),input_address+i*CHUNK,n,1))
                        if stored>=n:
                            C.memmove(output_address+offset+8,input_address+i*CHUNK,n)
                            struct.pack_into('<II',out,offset,n|RAW,n);stored=n
                        else:struct.pack_into('<II',out,offset,stored,n)
                        offset+=8+stored
                    ranges.append((base,offset-base))
                    offset=(offset+3)&~3
                total=max(base+n for base,n in ranges)
                ready=(time.perf_counter()-t)*1000
                transport_wall=transport_cpu=0
                if tx is not None:
                    tx_t=time.perf_counter();tx_cpu=time.thread_time()
                    data=tx.send(output_address,fd,ranges,total)
                    transport_wall=(time.perf_counter()-tx_t)*1000
                    transport_cpu=(time.thread_time()-tx_cpu)*1000
                wall=(time.perf_counter()-t)*1000;cpums=(time.process_time()-cpu)*1000;sender_ms=(time.thread_time()-sender)*1000
                done=time.perf_counter_ns()
                row=('cpu:'+a.transport,rnd,nbytes,*[round(v,5) for v in (wall,cpums,ingress,ready-ingress,wall-ready,0,total,sender_ms,transport_wall,transport_cpu,input_size+capacity)],done)
                if rnd>=0 and a.synchronized:
                    print(*row,sep=',',flush=True)
                    if sys.stdin.readline().strip()!='VERIFY':raise EOFError('missing VERIFY')
                if tx is None:physical=[os.pread(fd,n,base) for base,n in ranges]
                else:
                    physical=[];pos=0
                    for _,n in ranges:physical.append(bytes(data[pos:pos+n]));pos+=n
                    data.release()
                verify(objects,physical,digests)
                if rnd>=0 and a.synchronized:print('VERIFIED',flush=True)
                elif rnd>=0:print(*row,sep=',',flush=True)
    finally:
        freectx(ctx);os.close(fd)
if __name__=='__main__':main()
