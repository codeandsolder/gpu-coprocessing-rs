"""Full CAS pipeline with clspv-compiled Vulkan compute and native DMA-BUF.

Research only. The runtime shares the same Encoder/Hash/Cas dispatch graph
as the OpenCL baseline, with independent frame and digest verification.
"""
import argparse
import ctypes as C
import functools
import json
import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path
from runtime import P,U,I,N,CHUNK,bind,ptr
from probe import Encoder
from hash_probe import Hash
from cas_probe import Cas,verify
from zero_copy_cas import fill,put_words
from socket_transport import transport

class Program:
    def __init__(self,code,reflection):
        self.code=code;self.args={}
        self.spec={}
        for line in reflection.splitlines():
            fields=line.split(',')
            if fields[0]=='kernel':
                row=dict(zip(fields[2::2],fields[3::2]))
                self.args.setdefault(fields[1],[]).append(row)
            elif fields[0]=='spec_constant':
                self.spec[fields[1]]=int(fields[3])
            elif fields[0]!='kernel_decl':
                raise ValueError(f'unsupported reflection: {line}')
        assert self.spec=={'workgroup_size_x':0,'workgroup_size_y':1,'workgroup_size_z':2},self.spec

class VulkanRuntime:
    def __init__(self,profile,build,compiler,scratch=False):
        self.profile=profile;self.build=build;self.compiler=compiler;self.scratch=scratch
        self.reserved_bytes=0;self.timings={};self.events=[];self.regions=[];self.pipelines={};self.region_sizes={}
        with compiler.open("rb") as f:self.compiler_digest=hashlib.file_digest(f,"sha256").hexdigest()
        self.lib=C.CDLL(str(build/'libvulkan_cas_runtime.so'))
        self.open=bind(self.lib,'rt_open',None)
        self.close_native=bind(self.lib,'rt_close',None)
        self.align=bind(self.lib,'rt_alignment',N)
        self.alloc=bind(self.lib,'rt_buffer',P,N,I,I)
        self.sub=bind(self.lib,'rt_subbuffer',P,P,N,N)
        self.map_native=bind(self.lib,'rt_map',P,P,I)
        self.unmap_native=bind(self.lib,'rt_unmap',None,P)
        self.fd=bind(self.lib,'rt_fd',I,P)
        self.create_kernel=bind(self.lib,'rt_kernel',P,P,N,C.c_char_p,U,U,P,U)
        self.dispatch=bind(self.lib,'rt_run',None,P,U,P,P)
        self.wait=bind(self.lib,'rt_finish',U,P)
        self.free_kernel=bind(self.lib,'rt_free_kernel',None,P)
        self.free_region=bind(self.lib,'rt_free_region',None,P)
        self.open()
    def alignment(self):return self.align()
    def program(self,source):
        opts=['-cl-std=CL1.2','--spv-version=1.3','--pod-pushconstant','--long-vector','--int8','--inline-entry-points']
        digest=hashlib.sha256((self.compiler_digest+'\0'+' '.join(opts)+'\0'+source).encode()).hexdigest()[:20]
        base=self.build/'shaders'/digest
        base.mkdir(parents=True,exist_ok=True)
        src=base/'program.cl';raw=base/'raw.spv';code=base/'program.spv';reflection=base/'program.map'
        if not (code.exists() and reflection.exists()):
            src.write_text(source)
            with (base/'compile.log').open('wb') as log:
                subprocess.run([self.compiler,*opts,src,'-o',raw],check=True,stdout=log,stderr=log)
            subprocess.run([self.compiler.with_name('clspv-reflection'),'--target-env','vulkan1.2','-o',reflection,raw],check=True)
            subprocess.run(['spirv-opt','--strip-nonsemantic',raw,'-o',code],check=True)
            subprocess.run(['spirv-val','--target-env','vulkan1.2',code],check=True)
        return Program(code.read_bytes(),reflection.read_text())
    def kernel(self,program,name):
        return program,name
    def buffer(self,size,flags=1,host=None):
        assert host is None
        # Diagnostic placement: small plans/metadata and explicit host
        # buffers map coherently; bulk scratch optionally stays device-local.
        return self._allocate(size,not self.scratch or flags==17 or size<1024*1024,False)
    def shared(self,size,dma):return self._allocate(size,True,dma)
    def _allocate(self,size,host,dma):
        b=self.alloc(size,int(host),int(dma));assert b
        self.regions.append(b);self.region_sizes[b]=size;self.reserved_bytes+=size
        return b
    def subbuffer(self,parent,offset,size):
        b=self.sub(parent,offset,size);self.regions.append(b);self.region_sizes[b]=size;return b
    def run(self,kernel,groups,local,*args):
        program,name=kernel
        rows=program.args[name]
        descriptors=sorted((int(row['binding']),int(row['argOrdinal'])) for row in rows if row['argKind']=='buffer')
        scalars=[(int(row['offset']),int(row['argSize']),int(row['argOrdinal'])) for row in rows if row['argKind']=='pod_pushconstant']
        assert len(rows)==len(descriptors)+len(scalars)
        assert all(row.get('descriptorSet','0')=='0' for row in rows)
        push_size=max((offset+size for offset,size,_ in scalars),default=0)
        key=(kernel,local)
        if key not in self.pipelines:
            bindings=(U*len(descriptors))(*(binding for binding,_ in descriptors))
            code=C.create_string_buffer(program.code)
            self.pipelines[key]=self.create_kernel(code,len(program.code),name.encode(),local,len(descriptors),bindings,push_size)
        buffers=(P*len(descriptors))(*(args[ordinal].value for _,ordinal in descriptors))
        push=C.create_string_buffer(push_size)
        for offset,size,ordinal in scalars:
            assert C.sizeof(args[ordinal])==size
            C.memmove(C.addressof(push)+offset,C.byref(args[ordinal]),size)
        self.dispatch(self.pipelines[key],groups,buffers,push)
        self.events.append(name)
    def finish(self):
        values=(C.c_double*128)()
        n=self.wait(values)
        assert n==len(self.events),(n,self.events)
        for name,value in zip(self.events,values):
            self.timings[name]=self.timings.get(name,0)+value
        self.events.clear()
    def collect_profile(self):self.finish()
    def map(self,b,size,flags):
        assert 0<size<=self.region_sizes[b]
        self.finish()
        return self.map_native(b,int(flags!=1))
    def unmap(self,b,address):self.unmap_native(b)
    def put(self,b,data,size=None):
        size=len(data) if size is None else size
        address=self.map(b,size,2)
        try:C.memmove(address,ptr(data),size)
        finally:self.unmap(b,address)
    def get(self,b,data,size):
        if not size:return
        address=self.map(b,size,1)
        try:C.memmove(ptr(data),address,size)
        finally:self.unmap(b,address)
    def close(self):
        self.finish()
        for k in self.pipelines.values():self.free_kernel(k)
        for b in reversed(self.regions):self.free_region(b)
        self.close_native()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('corpus',type=Path);p.add_argument('build',type=Path);p.add_argument('compiler',type=Path)
    p.add_argument('--rounds',type=int,default=5)
    p.add_argument('--synchronized',action='store_true')
    p.add_argument('--files',nargs='+',help='select exact corpus filenames')
    p.add_argument('--fixed-entropy',action='store_true')
    p.add_argument('--serial-pack',action='store_true')
    p.add_argument('--direct-objects',action='store_true')
    p.add_argument('--stages',type=Path)
    p.add_argument('--pack-lanes',type=int,default=16)
    p.add_argument('--history',type=int,choices=[16384,32768,65536],default=16384)
    p.add_argument('--no-huffman',action='store_true')
    p.add_argument('--pred-chunk-scan',action='store_true')
    p.add_argument('--pred-tag-first',action='store_true')
    p.add_argument('--pred-vector',action='store_true')
    p.add_argument('--pred-run-filter',action='store_true')
    p.add_argument('--pred-packed-pos',action='store_true')
    p.add_argument('--pred-packed-heads',action='store_true')
    p.add_argument('--pred-full-key',action='store_true')
    p.add_argument('--global-input',action='store_true')
    p.add_argument('--pred-query-tiles',type=int,choices=(1,2,4,8),default=0)
    p.add_argument('--pred-query-local-heads',action='store_true')
    p.add_argument('--pred-index-stride',type=int,choices=(1,2,4,8),default=1)
    p.add_argument('--pred-bits',type=int)
    p.add_argument('--pred-limit',type=int)
    p.add_argument('--segment',type=int)
    p.add_argument('--modes',nargs='+',choices=['native','dma','dma-output','dma-scratch','native-scratch','dma-output-scratch'],default=['native','dma'])
    p.add_argument('--transport',choices=['none','send','sendfile','vmsplice','sendv','zerocopy'],default='none')
    a=p.parse_args()
    assert not a.synchronized or a.transport!='none'
    paths=sorted(a.corpus.glob('*.bin')) if not a.files else [a.corpus/f for f in a.files];objects=[p.read_bytes() for p in paths]
    assert paths
    cap=sum(max(1,(len(x)+CHUNK-1)//CHUNK) for x in objects)
    print('mode,round,input_bytes,wall_ms,cpu_ms,ingress_ms,gpu_ms,egress_ms,native_ms,stored_bytes,sender_cpu_ms,transport_ms,transport_sender_cpu_ms,reserved_bytes,done_ns',flush=True)
    for mode in a.modes:
        runtime=functools.partial(VulkanRuntime,build=a.build,compiler=a.compiler,scratch=mode.endswith('-scratch'))
        enc=Encoder(capacity=cap,stride=a.pred_index_stride,segment=a.segment or {16384:256,32768:512,65536:1024}[a.history],history=a.history,hash_bits=12,local=a.history<=32768 and not a.global_input,parallel_layout=True,huffman=not a.no_huffman,reuse_huf=not a.no_huffman,repeat_offsets=True,adaptive_huffman=not (a.fixed_entropy or a.no_huffman),adaptive_fse=not a.fixed_entropy,split=True,predecessor=True,pred_separate=1 if a.pred_index_stride>1 else 2,pred_bits=a.pred_bits or {16384:11,32768:12,65536:13}[a.history],pred_limit=a.pred_limit or (16 if a.history==16384 else 64),pred_chunk_scan=a.pred_chunk_scan,pred_tag_first=a.pred_tag_first,pred_vector=a.pred_vector,pred_run_filter=a.pred_run_filter,pred_packed_pos=a.pred_packed_pos,pred_index_stride=a.pred_index_stride,pred_query_tiles=a.pred_query_tiles,pred_query_local_heads=a.pred_query_local_heads,pred_packed_heads=a.pred_packed_heads,pred_full_key=a.pred_full_key,profile=True,alias_scratch=True,host_mode=2,cas_output=True,parallel_pack=0 if a.serial_pack or a.direct_objects else a.pack_lanes,direct_objects=a.direct_objects,runtime_factory=runtime,
            input_factory=lambda r,size:r.shared(size,mode in ('dma','dma-scratch')),
            frame_output_factory=lambda r,size:r.buffer(size))
        try:
            r=enc.r;h=Hash(enc,split=False);cas=Cas(enc,h,output_factory=lambda r,size:r.shared(size,mode.startswith("dma")))
            fd=r.fd(cas.output)
            if a.transport=='sendfile':assert fd>=0
            with transport(cap*(CHUNK+48),a.transport,'tcp') as tx:
                for rnd in range(-1,a.rounds):
                    r.timings.clear()
                    if a.synchronized and rnd>=0:
                        print('READY',flush=True)
                        if sys.stdin.readline().strip()!='GO':raise EOFError('missing GO')
                    t=time.perf_counter();cpu=time.process_time();sender=time.thread_time()
                    addr=r.map(enc.input,cap*CHUNK,4)
                    try:sizes,plan,items=fill(addr,paths)
                    finally:r.unmap(enc.input,addr)
                    put_words(r,enc.sizes,sizes);put_words(r,h.plan,plan);put_words(r,h.object_plan,items)
                    ingress=(time.perf_counter()-t)*1000
                    h.enqueue(cap,len(paths),128);enc.encode_resident(cap,False);cas.enqueue(len(paths))
                    r.finish()
                    r.get(cas.meta,cas.hmeta,len(paths)*8)
                    digests=h.read(len(paths))
                    ranges=[tuple(cas.hmeta[i*2:i*2+2]) for i in range(len(paths))]
                    total=max(base+n for base,n in ranges);assert 0<total<=cap*(CHUNK+48)
                    ready=(time.perf_counter()-t)*1000
                    addr=r.map(cas.output,total,1)
                    verify_wall=verify_cpu=verify_sender=transport_wall=transport_cpu=0
                    try:
                        if tx is not None:
                            tx_t=time.perf_counter();tx_cpu=time.thread_time()
                            data=tx.send(addr,fd,ranges,total)
                            transport_wall=(time.perf_counter()-tx_t)*1000
                            transport_cpu=(time.thread_time()-tx_cpu)*1000
                        else:
                            check_t=time.perf_counter();check_c=time.process_time();check_s=time.thread_time()
                            if fd>=0:
                                physical=[os.pread(fd,n,base) for base,n in ranges]
                            else:
                                physical=[C.string_at(addr+base,n) for base,n in ranges]
                            verify_wall=time.perf_counter()-check_t;verify_cpu=time.process_time()-check_c;verify_sender=time.thread_time()-check_s
                    finally:r.unmap(cas.output,addr)
                    wall=(time.perf_counter()-t-verify_wall)*1000
                    cpums=(time.process_time()-cpu-verify_cpu)*1000
                    sender_ms=(time.thread_time()-sender-verify_sender)*1000
                    done=time.perf_counter_ns()-round(verify_wall*1e9)
                    row=(mode if a.transport=='none' else mode+':'+a.transport,rnd,sum(map(len,objects)),*[round(v,5) for v in (wall,cpums,ingress,ready-ingress,wall-ready,sum(r.timings.values()),total,sender_ms,transport_wall,transport_cpu,r.reserved_bytes)],done)
                    if rnd>=0 and a.synchronized:
                        print(*row,sep=',',flush=True)
                        if sys.stdin.readline().strip()!='VERIFY':raise EOFError('missing VERIFY')
                    if tx is not None:
                        pos=0;physical=[]
                        for _,n in ranges:physical.append(bytes(data[pos:pos+n]));pos+=n
                        data.release()
                    for path,obj,wire,digest in zip(paths,objects,physical,digests):
                        try:verify([obj],[wire],[digest])
                        except Exception:
                            failure=a.build/'failure'
                            failure.mkdir(exist_ok=True)
                            (failure/'wire.bin').write_bytes(wire)
                            (failure/'plain.bin').write_bytes(obj)
                            print('verification failed',mode,rnd,path, 'hash',digest.hex(),file=sys.stderr)
                            raise
                    if rnd>=0:
                        if a.synchronized:print('VERIFIED',flush=True)
                        else:print(*row,sep=',',flush=True)
                        if a.stages:
                            with a.stages.open('a') as f:f.write(json.dumps(dict(mode=mode,round=rnd,history=a.history,pack_lanes=a.pack_lanes,direct=a.direct_objects,timings=r.timings))+'\n')
        finally:enc.close()
if __name__=='__main__':main()
