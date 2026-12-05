"""Full CAS file ingress/egress: ordinary, mapped buffers, SVM and file imports."""
import argparse
import ctypes as C
from contextlib import contextmanager
import mmap
import os
import time
from pathlib import Path
from runtime import Runtime,P,U,CHUNK,check,finish,set_arg,release_mem,bind,N,I,read
from svm_probe import alloc,free,map_svm,unmap_svm,set_svm
from probe import Encoder
from hash_probe import Hash
from cas_probe import Cas,verify
import blake3
from socket_transport import transport

class SharedRuntime(Runtime):
    def __init__(self,profile=False):
        super().__init__(profile)
        self.svm=set()
        self.backing=[]
        self.host_addresses={}
    def shared(self,size,mode,backing=None):
        if mode=='svm':
            p=alloc(self.ctx,1,size,0)
            if not p:raise RuntimeError('SVM allocation failed')
            self.svm.add(p)
            self.reserved_bytes+=size
            return p
        if mode in ('use','private'):
            m=mmap.mmap(-1,size,flags=mmap.MAP_PRIVATE|mmap.MAP_ANONYMOUS) if mode=='private' else mmap.mmap(-1,size) if backing is None else backing
            if backing is None:self.backing.append(m)
            addr=C.addressof(C.c_char.from_buffer(m))
            b=self.buffer(size,9,addr)
            self.host_addresses[b]=addr
            return b
        return self.buffer(size,17 if mode=='alloc' else 1)
    def run(self,kernel,groups,local,*args):
        # Runtime.run uses clSetKernelArg for all arguments; SVM requires
        # clSetKernelArgSVMPointer instead for the shared allocations only.
        from runtime import N,ndrange
        for i,arg in enumerate(args):
            if isinstance(arg,P) and arg.value in self.svm:
                check(set_svm(kernel,i,arg))
            else:check(set_arg(kernel,i,C.sizeof(arg),C.byref(arg)))
        glob=N(groups*local);loc=N(local);event=P()
        check(ndrange(self.q,kernel,1,None,C.byref(glob),C.byref(loc),0,None,C.byref(event) if self.profile else None))
        if self.profile:self.events.append((self.kernel_names[kernel],event))
    def map(self,b,size,flags):
        if b in self.svm:
            check(map_svm(self.q,1,flags,b,size,0,None,None))
            return b
        addr=super().map(b,size,flags)
        if b in self.host_addresses and addr!=self.host_addresses[b]:
            super().unmap(b,addr)
            raise RuntimeError("mapped pointer differs from imported host address")
        return addr
    def unmap(self,b,p):
        if b in self.svm:check(unmap_svm(self.q,b,0,None,None))
        else:super().unmap(b,p)
    def close(self):
        check(finish(self.q))
        from runtime import release_kernel
        for k in self.kernels:check(release_kernel(k))
        self.kernels.clear()
        for p in self.svm:free(self.ctx,p)
        self.svm.clear()
        super().close()
        for m in self.backing:m.close()

def view(addr,n):
    return memoryview((C.c_ubyte*n).from_address(addr)).cast('B')

def fill(addr,paths,copy=True):
    sizes=[];plan=[];items=[]
    for path in paths:
        size=path.stat().st_size
        count=max(1,(size+CHUNK-1)//CHUNK)
        items.extend([len(sizes),count])
        from contextlib import nullcontext
        with (path.open('rb',buffering=0) if copy else nullcontext()) as f:
            for i in range(count):
                n=min(CHUNK,size-i*CHUNK);base=addr+len(sizes)*CHUNK
                if copy:
                    with view(base,n) as v:
                        pos=0
                        while pos<n:
                            got=f.readinto(v[pos:])
                            if not got:raise EOFError(path)
                            pos+=got
                    if n<CHUNK:C.memset(base+n,0,CHUNK-n)
                sizes.append(n);plan.extend([i*256,0,count,0])
    return sizes,plan,items

libc=C.CDLL(None,use_errno=True)
map_file=bind(libc,'mmap',P,P,N,I,I,I,C.c_int64)
unmap_file=bind(libc,'munmap',I,P,N)
MAP_FAILED=P(-1).value

@contextmanager
def file_input(r,paths,size):
    # Reserve our own address range. Overlay only page-aligned portions
    # inside it; untouched anonymous pages provide zero-filled frame tails.
    # MAP_PRIVATE + PROT_WRITE allows drivers that pin writable user pages;
    # all device kernels receive the imported buffer as read-only.
    addr=map_file(None,size,3,0x22,-1,0)
    if addr==MAP_FAILED:raise OSError(C.get_errno(),'reserve input VA')
    buf=None
    try:
        offset=0
        for path in paths:
            n=path.stat().st_size
            if n:
                fd=os.open(path,os.O_RDONLY)
                try:
                    got=map_file(addr+offset,n,3,0x12,fd,0)
                    if got!=addr+offset:raise OSError(C.get_errno(),'map input file')
                finally:os.close(fd)
            offset+=max(1,(n+CHUNK-1)//CHUNK)*CHUNK
        assert offset==size
        buf=r.buffer(size,12,addr)
        yield buf
    finally:
        if buf is not None:
            check(finish(r.q))
            check(release_mem(buf));r.allocations.remove(buf);r.reserved_bytes-=size
        if unmap_file(addr,size):raise OSError(C.get_errno(),'release input VA')

def put_words(r,b,words):
    a=(U*len(words))(*words)
    r.put(b,a,C.sizeof(a))

def run(enc,h,cas,mode,paths,inp,outp,sink,backing=None,tx=None):
    r=enc.r;r.timings.clear();count=sum(max(1,(p.stat().st_size+CHUNK-1)//CHUNK) for p in paths)
    size=count*CHUNK
    t=time.perf_counter();cpu=time.process_time();sender_cpu=time.thread_time()
    if mode in ('mmap','mmap-full'):
        with file_input(r,paths,size) as b:
            enc.input=b
            sizes,plan,items=fill(0,paths,copy=False)
            result=execute(enc,h,cas,mode,paths,outp,sink,backing,count,sizes,plan,items,t,cpu,sender_cpu,tx)
            retirement_start=time.perf_counter();retirement_cpu=time.process_time();retirement_sender=time.thread_time()
        enc.input=None
        metrics,physical,digests=result
        retire=(time.perf_counter()-retirement_start)*1000
        values=list(metrics)
        values[4]+=retire;values[5]+=(time.process_time()-retirement_cpu)*1000
        values[8]=retire
        values[9]+=(time.thread_time()-retirement_sender)*1000
        return values,physical,digests
    addr=C.addressof(inp) if mode=='copy' else r.map(enc.input,size,2 if mode=="svm" else 4)
    try:sizes,plan,items=fill(addr,paths)
    finally:
        if mode!='copy':r.unmap(enc.input,addr)
    if mode=='copy':r.put(enc.input,inp,size)
    return execute(enc,h,cas,mode,paths,outp,sink,backing,count,sizes,plan,items,t,cpu,sender_cpu,tx)

def execute(enc,h,cas,mode,paths,outp,sink,backing,count,sizes,plan,items,t,cpu,sender_cpu,tx):
    r=enc.r
    put_words(r,enc.sizes,sizes);put_words(r,h.plan,plan);put_words(r,h.object_plan,items)
    ingress=(time.perf_counter()-t)*1000
    h.enqueue(count,len(paths),128);enc.encode_resident(count,False);cas.enqueue(len(paths))
    fused=mode.endswith('-full')
    digestbuf=None
    if fused:
        # Metadata and hash are small; enqueue reads without waiting.
        # Full-capacity map is the single host acquisition fence.
        digestbuf=C.create_string_buffer(len(paths)*32)
        try:
            check(read(r.q,cas.meta,0,0,len(paths)*8,cas.hmeta,0,None,None))
            check(read(r.q,h.digests,0,0,len(digestbuf),digestbuf,0,None,None))
            addr=r.map(cas.output,enc.capacity*(CHUNK+48),1)
        except BaseException:
            check(finish(r.q))
            raise
    else:r.get(cas.meta,cas.hmeta,len(paths)*8)
    total=max(cas.hmeta[i*2]+cas.hmeta[i*2+1] for i in range(len(paths)))
    if not 0<total<=enc.capacity*(CHUNK+48):
        if fused:r.unmap(cas.output,addr)
        raise ValueError('invalid physical output extent')
    ready=(time.perf_counter()-t)*1000
    if mode=='copy':
        r.get(cas.output,outp,total);addr=C.addressof(outp)
    elif not fused:addr=r.map(cas.output,total,1)
    mapped=(time.perf_counter()-t)*1000
    wire=None;verification_wall=verification_cpu=verification_sender=0
    transport_wall=transport_cpu=0;payload=sum(cas.hmeta[i*2+1] for i in range(len(paths)))
    try:
        if tx is not None:
            ranges=[tuple(cas.hmeta[i*2:i*2+2]) for i in range(len(paths))]
            tx_start=time.perf_counter();tx_cpu=time.thread_time()
            wire=tx.send(addr,sink.fileno(),ranges,total)
            transport_wall=(time.perf_counter()-tx_start)*1000
            transport_cpu=(time.thread_time()-tx_cpu)*1000
        elif backing is not None:
            # CL_MEM_USE_HOST_PTR promises latest contents at map completion.
            # Require the mapped address to alias our file-backed region;
            # otherwise this isn't the intended experiment.
            assert addr==C.addressof(C.c_char.from_buffer(backing)), 'map returned different address'
            # Consume the exact physical extent while the host owns it.
            # Exclude this independent verification read from timed work.
            vtime=time.perf_counter();vcpu=time.process_time();vsender=time.thread_time()
            sink.seek(0);wire=sink.read(total)
            verification_wall=time.perf_counter()-vtime
            verification_cpu=time.process_time()-vcpu
            verification_sender=time.thread_time()-vsender
        else:
            sink.seek(0)
            with view(addr,total) as v:
                pos=0
                while pos<total:
                    got=sink.write(v[pos:])
                    if not got:raise IOError('short write')
                    pos+=got
    finally:
        if mode!='copy':r.unmap(cas.output,addr)
    if fused:
        r.collect_profile()
        digests=[digestbuf.raw[i:i+32] for i in range(0,len(digestbuf),32)]
    else:digests=h.read(len(paths))
    check(finish(r.q))
    wall=(time.perf_counter()-t-verification_wall)*1000;cpums=(time.process_time()-cpu-verification_cpu)*1000
    sender_ms=(time.thread_time()-sender_cpu-verification_sender)*1000
    if wire is None:
        sink.seek(0);wire=sink.read(total)
    elif tx is not None:
        wire=bytes(wire)
    if tx is not None:
        physical=[];pos=0
        for _,n in ranges:
            physical.append(wire[pos:pos+n]);pos+=n
        assert pos==len(wire)
    else:physical=[wire[cas.hmeta[i*2]:cas.hmeta[i*2]+cas.hmeta[i*2+1]] for i in range(len(paths))]
    return (ingress,ready-ingress,mapped-ready,wall-mapped,wall,cpums,total,sum(r.timings.values()),0,sender_ms,transport_wall,transport_cpu,payload,tx.zc_calls if tx else 0,tx.zc_copied if tx else 0,getattr(tx,"pipe_size",0)),physical,digests

def main():
    p=argparse.ArgumentParser()
    p.add_argument('corpus',type=Path);p.add_argument('--rounds',type=int,default=5)
    p.add_argument('--modes',nargs='+',choices=['copy','alloc','use','private','private-full','svm','file','mmap','file-full','mmap-full'],default=['copy','alloc','use'])
    p.add_argument('--cases',nargs='+',help='alternating mode:transport combinations')
    p.add_argument('--reuse',action='store_true',help='reuse a single context/arena across all rounds (one mode)')
    p.add_argument('--transport',choices=['none','send','sendfile','vmsplice','sendv','zerocopy'],default='none')
    p.add_argument('--protocol',choices=['tcp','unix'],default='tcp')
    p.add_argument('--boundary',action='store_true',help='populate the specified directory with deterministic boundary fixtures')
    a=p.parse_args()
    if a.boundary:
        import random
        a.corpus.mkdir(parents=True,exist_ok=True)
        rng=random.Random(631)
        data=[rng.randbytes(n) for n in (1,3,7,63,64,65,255,256,257,1023,1024,1025,4095,4096,4097,65535,65536,65537,262143,262144,262145,524291)]
        data += [bytes(n) for n in (0,1,64,1024,65536,262144,262145)]
        for i,x in enumerate(data):(a.corpus/f'{i:04d}.bin').write_bytes(x)
    paths=sorted(a.corpus.glob('*.bin'))
    assert paths
    objects=[p.read_bytes() for p in paths]
    cap=sum(max(1,(len(x)+CHUNK-1)//CHUNK) for x in objects)
    print('mode,round,input_bytes,ingress_ms,gpu_and_meta_ms,output_acquire_ms,egress_ms,wall_ms,cpu_ms,stored_bytes,native_ms,import_retire_ms,sender_cpu_ms,transport_wall_ms,transport_sender_cpu_ms,payload_bytes,zc_calls,zc_copied,pipe_size',flush=True)
    cases=[tuple(c.split(':',1)) for c in a.cases] if a.cases else [(m,a.transport) for m in a.modes]
    assert not a.reuse or len(cases)==1
    for m,method in cases:
        assert method in ('none','send','sendfile','vmsplice','sendv','zerocopy')
        if method=='sendfile':assert m.startswith(('file','mmap'))
        if method in ('vmsplice','zerocopy'):assert m.startswith('private')
    for rnd in ([-1] if a.reuse else range(-1,a.rounds)):
        modes=cases if rnd%2==0 else cases[::-1]
        for mode,method in modes:
            enc=Encoder(capacity=cap,stride=1,segment=256,history=16384,hash_bits=12,local=True,parallel_layout=True,huffman=True,reuse_huf=True,repeat_offsets=True,adaptive_huffman=True,adaptive_fse=True,split=True,predecessor=True,pred_separate=2,pred_bits=11,pred_limit=16,profile=True,alias_scratch=True,host_mode=1,cas_output=True,parallel_pack=16,runtime_factory=SharedRuntime)
            try:
                h=Hash(enc,split=False);cas=Cas(enc,h);r=enc.r
                # Dedicated physical egress allocation for every mode, keeping
                # GPU scratch geometry identical for fair comparisons.
                old=enc.input
                check(release_mem(old));r.allocations.remove(old);r.reserved_bytes-=cap*CHUNK
                enc.input=None if mode.startswith('mmap') else r.shared(cap*CHUNK,'use' if mode.startswith('file') else 'private' if mode.startswith('private') else mode)
                inp=C.create_string_buffer(cap*CHUNK) if mode=='copy' else None
                outp=C.create_string_buffer(cap*(CHUNK+48)) if mode=='copy' else None
                with transport(cap*(CHUNK+48),method,a.protocol) as tx, os.fdopen(os.memfd_create('cas-bench'),'w+b',buffering=0) as sink:
                    backing=None
                    if mode.startswith(('file','mmap')):
                        sink.truncate(cap*(CHUNK+48))
                        backing=mmap.mmap(sink.fileno(),0)
                        r.backing.append(backing)
                    cas.output=r.shared(cap*(CHUNK+48),'use' if mode.startswith(('file','mmap')) else 'private' if mode.startswith('private') else mode,backing)
                    for trial in (range(-1,a.rounds) if a.reuse else [-1,rnd]):
                        metrics,physical,digests=run(enc,h,cas,mode,paths,inp,outp,sink,backing,tx)
                        assert digests==[blake3.blake3(x).digest() for x in objects], "GPU input hash mismatch"
                        verify(objects,physical,digests)
                        if trial>=0:print(mode if method=='none' else mode+':'+method,trial,sum(map(len,objects)),*[round(v,4) for v in metrics],sep=',',flush=True)
            finally:enc.close()
if __name__=='__main__':main()
