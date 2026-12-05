"""Full GPU standard Zstd experiment on actual independent CAS frame geometry.
No sequences are downloaded; output is independently verified by libzstd.
"""
import argparse
import ctypes as C
import random
import time
from pathlib import Path
from runtime import Runtime,P,U,CHUNK,compress,decompress,bound,zcheck,ptr
from tables import generate

BLOCK=32768
BLOCKS=CHUNK//BLOCK
PARTS=8
SLOT=2*BLOCK+32

class Encoder:
    def __init__(self,capacity,stride):
        self.capacity=capacity
        self.stride=stride
        self.r=Runtime()
        r=self.r
        source=generate()+Path(__file__).with_name("encoder.cl").read_text()
        p=r.program(source)
        self.match=r.kernel(p,"match_parse")
        self.emit=r.kernel(p,"emit_blocks")
        self.layout=r.kernel(p,"layout_frames")
        self.pack=r.kernel(p,"pack_frames")
        self.input=r.buffer(capacity*CHUNK)
        self.sizes=r.buffer(capacity*4)
        self.seq=r.buffer(capacity*CHUNK*2)
        self.counts=r.buffer(capacity*BLOCKS*PARTS*4)
        self.encoded=r.buffer(capacity*BLOCKS*SLOT)
        self.blocks=r.buffer(capacity*BLOCKS*4)
        self.output=r.buffer(capacity*(CHUNK+64))
        self.meta=r.buffer(capacity*8)
        self.hmeta=(U*(capacity*2))()
        self.output_host=C.create_string_buffer(capacity*(CHUNK+64))

    def encode(self,frames):
        r=self.r
        count=len(frames)
        sizes=(U*count)(*map(len,frames))
        r.put(self.input,b"".join(v.ljust(CHUNK,b"\0") for v in frames))
        r.put(self.sizes,sizes,C.sizeof(sizes))
        r.run(self.match,count*BLOCKS,128,P(self.input),P(self.sizes),P(self.seq),P(self.counts),U(self.stride))
        r.run(self.emit,(count*BLOCKS+63)//64,64,P(self.input),P(self.sizes),P(self.seq),P(self.counts),P(self.encoded),P(self.blocks),U(count*BLOCKS))
        r.run(self.layout,1,1,P(self.sizes),P(self.blocks),P(self.meta),U(count))
        r.run(self.pack,count,128,P(self.input),P(self.sizes),P(self.encoded),P(self.blocks),P(self.output),P(self.meta))
        r.get(self.meta,self.hmeta,count*8)
        total=max(self.hmeta[2*i]+self.hmeta[2*i+1] for i in range(count))
        assert total<=len(self.output_host)
        r.get(self.output,self.output_host,total)
        raw=self.output_host.raw[:total]
        out=[]
        for i in range(count):
            base,n=self.hmeta[2*i:2*i+2]
            assert base+n<=total and n
            out.append(raw[base:base+n])
        return out

    def close(self):
        self.r.close()

def cases():
    rng=random.Random(631)
    for n in [1,3,4,7,15,16,31,32,255,256,257,4095,4096,4097,32767,32768,32769,65535,65536,65791,65792,CHUNK-1,CHUNK]:
        yield bytes([n%256])*n
        yield (b"abcde12345"* (n//10+1))[:n]
        yield rng.randbytes(n)
        pattern=rng.randbytes(1024)
        yield (pattern*(n//1024+1))[:n]
    # random lengths and shifted repetitive segments, adversarial collisions
    for _ in range(120):
        n=rng.randrange(1,CHUNK+1)
        p=rng.randbytes(rng.randrange(4,4097))
        yield (p*(n//len(p)+1))[:n]

def verify(frames,encoded):
    dec=C.create_string_buffer(CHUNK)
    assert len(frames)==len(encoded)
    for i,(plain,frame) in enumerate(zip(frames,encoded)):
        try:
            got=zcheck(decompress(dec,len(dec),ptr(frame),len(frame)))
            assert got==len(plain) and dec.raw[:got]==plain
        except Exception as e:
            raise RuntimeError(f"frame {i} raw={len(plain)} compressed={len(frame)} header={frame[:16].hex()}") from e

def main():
    p=argparse.ArgumentParser()
    p.add_argument("corpus",type=Path)
    p.add_argument("--capacity",type=int,default=32)
    p.add_argument("--stride",type=int,default=1)
    p.add_argument("--rounds",type=int,default=5)
    p.add_argument("--verify-only",action="store_true")
    args=p.parse_args()
    assert 0<args.capacity<=512 and args.stride in (1,2,4,8)
    encoder=Encoder(args.capacity,args.stride)
    try:
        frames=list(cases())
        for i in range(0,len(frames),args.capacity):
            batch=frames[i:i+args.capacity]
            verify(batch,encoder.encode(batch))
        print(f"verified {len(frames)} boundary and randomized frames",flush=True)
        if args.verify_only:return
        paths=sorted(args.corpus.glob("*.bin"))
        frames=[d[i:i+CHUNK] for path in paths for d in [path.read_bytes()] for i in range(0,len(d),CHUNK)]
        batches=[frames[i:i+args.capacity] for i in range(0,len(frames),args.capacity)]
        raw=sum(map(len,frames))
        enc=C.create_string_buffer(bound(CHUNK))
        def cpu():
            out=[]
            for v in frames:
                size=zcheck(compress(enc,len(enc),ptr(v),len(v),1))
                out.append(C.string_at(enc,size))
            return out
        def gpu():
            return [f for batch in batches for f in encoder.encode(batch)]
        print("mode,capacity,stride,round,raw_bytes,frames,stored_bytes,wall_ms,cpu_ms",flush=True)
        for rnd in range(-1,args.rounds):
            for mode,fn in ([("cpu",cpu),("gpu",gpu)] if rnd%2==0 else [("gpu",gpu),("cpu",cpu)]):
                t=time.perf_counter();c=time.process_time()
                result=fn()
                wall=(time.perf_counter()-t)*1000;cpu_ms=(time.process_time()-c)*1000
                verify(frames,result)
                stored=sum(min(len(v),len(f))+8 for v,f in zip(frames,result))+32*len(paths)
                if rnd>=0:print(f"{mode},{args.capacity},{args.stride},{rnd},{raw},{len(frames)},{stored},{wall:.6f},{cpu_ms:.6f}",flush=True)
    finally:
        encoder.close()
if __name__=="__main__":main()
