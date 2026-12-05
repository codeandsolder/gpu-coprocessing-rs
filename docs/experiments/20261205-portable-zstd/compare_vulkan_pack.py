"""Compare serial and parallel GPU packing on the same entropy-coded blocks."""
import sys,ctypes as C,functools,struct
from pathlib import Path
src=Path(__file__).parent
from vulkan_cas_probe import VulkanRuntime
from probe import Encoder
from runtime import P,U,CHUNK,Runtime
build=Path(sys.argv[1]);plain=Path(sys.argv[2]).read_bytes()
assert 0<len(plain)<=CHUNK
for backend in ('vulkan','opencl'):
    factory=functools.partial(VulkanRuntime,build=build,compiler=build/'clspv-tool/clspv-main-20261124/bin/clspv') if backend=='vulkan' else Runtime
    enc=Encoder(capacity=1,stride=1,segment=256,history=16384,hash_bits=12,local=True,parallel_layout=True,huffman=True,reuse_huf=True,repeat_offsets=True,adaptive_huffman=True,adaptive_fse=True,split=True,predecessor=True,pred_separate=2,pred_bits=11,pred_limit=16,profile=True,alias_scratch=True,host_mode=2,cas_output=True,parallel_pack=16,runtime_factory=factory)
    try:
        r=enc.r;enc.upload([plain]);enc.encode_resident(1,False)
        meta=(U*2)();r.get(enc.meta,meta,8);n=meta[1]
        def read(buf,n):
            data=C.create_string_buffer(n);r.get(buf,data,n);return data.raw
        parallel=read(enc.output,n)
        offsets=struct.unpack('<1024I',read(enc.pack_offsets,4096))
        bs=struct.unpack('<1024I',read(enc.blocks,4096))
        r.run(enc.pack,1,128,P(enc.input),P(enc.sizes),P(enc.encoded),P(enc.blocks),P(enc.output),P(enc.meta))
        serial=read(enc.output,n)
        diffs=[i for i,(a,b) in enumerate(zip(parallel,serial)) if a!=b]
        print(backend,n,'diff count',len(diffs),'first',diffs[:50])
        for i in diffs[:10]:
            block=max((j for j in range((len(plain)+255)//256) if offsets[j]<=i),default=-1)
            print('offset',i,'block',block,'start',offsets[block] if block>=0 else 0,'bs',bs[block] if block>=0 else 0,'parallel',parallel[max(0,i-8):i+8].hex(),'serial',serial[max(0,i-8):i+8].hex())
        assert not diffs, f'{backend}: serial/parallel packing mismatch'
    finally:enc.close()
