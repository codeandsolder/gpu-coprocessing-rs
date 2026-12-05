"""Full GPU CAS physical serialization plus resident BLAKE3.
Independent canonical format parser and libzstd/BLAKE3 verification.
"""
import argparse
import ctypes as C
import random
import struct
import time
from pathlib import Path
import blake3
from probe import Encoder
from hash_probe import Hash
from runtime import CHUNK,P,U,zcheck,decompress,ptr

MAGIC=b'SC-CAS-ZSTD-0002'
RAW=1<<31

def cpu_pack(objects,frames,encoded):
    out=[];f=0
    for data in objects:
        count=(len(data)+CHUNK-1)//CHUNK
        parts=[MAGIC+struct.pack('<QII',len(data),CHUNK,count)]
        for _ in range(count):
            plain=frames[f];z=encoded[f];f+=1
            if len(z)>=len(plain):parts.append(struct.pack('<II',len(plain)|RAW,len(plain))+plain)
            else:parts.append(struct.pack('<II',len(z),len(plain))+z)
        if not count:f+=1 # hash plan includes one dummy empty frame
        out.append(b''.join(parts))
    assert f==len(frames)
    return out

def verify(objects,physical,digests):
    assert len(objects)==len(physical)==len(digests)
    decoded=C.create_string_buffer(CHUNK)
    raw_count=compressed_count=0
    for obj,wire,digest in zip(objects,physical,digests):
        assert wire[:16]==MAGIC
        size,width,count=struct.unpack_from('<QII',wire,16)
        assert size==len(obj) and width==CHUNK and count==(size+CHUNK-1)//CHUNK
        offset=32;logical=0
        for f in range(count):
            stored,n=struct.unpack_from('<II',wire,offset)
            raw=bool(stored&RAW);stored&=~RAW
            assert n==min(CHUNK,len(obj)-logical)
            assert 0<stored<=n and offset+8+stored<=len(wire)
            p=wire[offset+8:offset+8+stored]
            if raw:
                assert stored==n
                plain=p;raw_count+=1
            else:
                assert stored<n
                length=zcheck(decompress(decoded,n,ptr(p),stored))
                assert length==n
                plain=C.string_at(decoded,n);compressed_count+=1
            assert plain==obj[logical:logical+n]
            logical+=n;offset+=8+stored
        assert logical==len(obj) and offset==len(wire)
        assert digest==blake3.blake3(obj).digest()
    return raw_count,compressed_count

class Cas:
    def __init__(self,enc,h,output_factory=None):
        self.enc=enc;self.h=h
        r=enc.r;cap=enc.capacity
        p=r.program(Path(__file__).with_name('cas_pack.cl').read_text())
        self.measure=r.kernel(p,'measure_objects')
        self.prefix=r.kernel(p,'prefix_objects')
        self.pack=enc.pack_objects if enc.direct_objects else r.kernel(p,'pack_objects')
        self.meta=r.buffer(cap*8)
        # Sequence scratch is dead after the frame-pack kernel. Its
        # 2N capacity covers canonical object headers and raw data.
        self.output_capacity=cap*(CHUNK+48)
        self.output=output_factory(r,self.output_capacity) if output_factory else enc.seq
        self.host=None if output_factory else C.create_string_buffer(self.output_capacity)
        self.hmeta=(U*(cap*2))()
    def enqueue(self,objects):
        r=self.enc.r
        r.run(self.measure,(objects+63)//64,64,P(self.h.object_plan),P(self.enc.meta),P(self.enc.sizes),P(self.meta),U(objects))
        r.run(self.prefix,1,1,P(self.meta),U(objects))
        if self.enc.direct_objects:
            r.run(self.pack,objects,128,P(self.enc.input),P(self.enc.sizes),P(self.enc.encoded),P(self.enc.blocks),P(self.output),P(self.enc.meta),P(self.h.object_plan),P(self.meta))
        else:
            r.run(self.pack,objects,128,P(self.enc.output),P(self.enc.meta),P(self.enc.sizes),P(self.h.object_plan),P(self.meta),P(self.output))
    def read(self,objects):
        r=self.enc.r
        r.get(self.meta,self.hmeta,objects*8)
        total=max(self.hmeta[i*2]+self.hmeta[i*2+1] for i in range(objects))
        assert total<=self.output_capacity
        if self.host is None:self.host=C.create_string_buffer(self.output_capacity)
        r.get(self.output,self.host,total)
        if r.profile:r.collect_profile()
        return [C.string_at(C.addressof(self.host)+self.hmeta[i*2],self.hmeta[i*2+1]) for i in range(objects)]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('corpus',type=Path)
    p.add_argument('--rounds',type=int,default=5)
    p.add_argument('--parallel',action='store_true')
    p.add_argument('--history',type=int,choices=(16384,65536),default=16384)
    args=p.parse_args()
    common=dict(capacity=128,stride=1,segment=256 if args.history==16384 else 1024,
        history=args.history,hash_bits=12,local=args.history==16384,parallel_layout=True,
        huffman=True,reuse_huf=True,repeat_offsets=True,adaptive_huffman=True,adaptive_fse=True,
        split=True,predecessor=True,pred_separate=2,pred_bits=11 if args.history==16384 else 13,
        pred_limit=16 if args.history==16384 else 64,profile=True,alias_scratch=True,host_mode=1)
    # Construct one arena per mode per run, warm up, then time; avoids
    # unnecessarily retaining two complete GPU scratch allocations.
    rng=random.Random(631)
    boundary=[rng.randbytes(n) for n in (1,3,7,63,64,65,255,256,257,1023,1024,1025,65535,65536,65537,CHUNK-1,CHUNK,CHUNK+1,2*CHUNK+3)]
    boundary += [bytes(n) for n in (0,1,64,1024,65536,CHUNK,CHUNK+1)]
    objects=[x.read_bytes() for x in sorted(args.corpus.glob('*.bin'))]
    print('mode,round,bytes,objects,frames,stored_bytes,raw_frames,compressed_frames,wall_ms,cpu_ms,pack_ms,hash_ms,reserved_bytes',flush=True)
    for rnd in range(-1,args.rounds):
        modes=['host','gpu','direct']+(['parallel'] if args.parallel else [])
        if rnd%2:modes.reverse()
        for mode in modes:
            enc=Encoder(**common,cas_output=mode!='host',direct_objects=mode=='direct',parallel_pack=16 if mode=='parallel' else 0)
            try:
                h=Hash(enc,split=False)
                cas=Cas(enc,h) if mode!='host' else None
                def run(data):
                    frames=h.prepare(data)
                    if cas:
                        h.enqueue(len(frames),len(data),128)
                        enc.encode_resident(len(frames),False)
                        cas.enqueue(len(data))
                        wire=cas.read(len(data));digests=h.read(len(data))
                    else:
                        z=enc.encode_resident(len(frames))
                        wire=cpu_pack(data,frames,z)
                        digests=[blake3.blake3(x).digest() for x in data]
                    return frames,wire,digests
                if rnd<0:verify(boundary,*run(boundary)[1:])
                verify(objects,*run(objects)[1:])
                enc.r.timings.clear()
                t=time.perf_counter();c=time.process_time()
                frames,wire,digests=run(objects)
                wall=(time.perf_counter()-t)*1000;cpu=(time.process_time()-c)*1000
                raw,compressed=verify(objects,wire,digests)
                if rnd>=0:print(mode,rnd,sum(map(len,objects)),len(objects),len(frames),sum(map(len,wire)),raw,compressed,round(wall,4),round(cpu,4),round(sum(enc.r.timings.get(k,0) for k in ('pack_frames','measure_objects','prefix_objects','pack_objects','pack_complete_objects','scan_pack_blocks','parallel_pack_blocks')),4),round(sum(enc.r.timings.get(k,0) for k in ('b3_fused','b3_objects')),4),enc.r.reserved_bytes,sep=',',flush=True)
            finally:enc.close()
if __name__=='__main__':main()
