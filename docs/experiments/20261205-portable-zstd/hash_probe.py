"""Measure resident GPU BLAKE3 on complete logical objects, including tails."""
import argparse
import ctypes as C
import random
import statistics
import time
from pathlib import Path
import blake3
from probe import Encoder,verify
from runtime import CHUNK,P,U

class Hash:
    def __init__(self,enc,split=True):
        self.enc=enc
        self.r=enc.r
        r=self.r
        cap=enc.capacity
        p=r.program(f'#define FRAME {CHUNK}u\n'+Path(__file__).with_name('blake3.cl').read_text())
        self.chunks=r.kernel(p,'b3_chunks')
        self.frames=r.kernel(p,'b3_frames')
        self.fused=r.kernel(p,'b3_fused')
        self.objects=r.kernel(p,'b3_objects')
        self.leaves=r.buffer(cap*256*32) if split else None
        self.frame_cv=r.buffer(cap*32)
        self.plan=r.buffer(cap*16)
        self.object_plan=r.buffer(cap*8)
        self.digests=r.buffer(cap*32)
    def prepare(self,objects):
        frames=[];plan=[];items=[]
        for data in objects:
            parts=[data[i:i+CHUNK] for i in range(0,len(data),CHUNK)] or [b'']
            items.extend([len(frames),len(parts)])
            for i,part in enumerate(parts):
                frames.append(part)
                plan.extend([i*256,0,len(parts),0])
        assert len(frames)<=self.enc.capacity
        self.r.put(self.plan,(U*len(plan))(*plan),4*len(plan))
        self.r.put(self.object_plan,(U*len(items))(*items),4*len(items))
        self.enc.upload(frames)
        return frames
    def enqueue(self,frames,objects,fused=0):
        r=self.r
        if fused:
            r.run(self.fused,frames,fused,P(self.enc.input),P(self.enc.sizes),P(self.plan),P(self.frame_cv))
        else:
            r.run(self.chunks,frames*2,128,P(self.enc.input),P(self.enc.sizes),P(self.plan),P(self.leaves),U(frames))
            r.run(self.frames,frames,128,P(self.enc.sizes),P(self.plan),P(self.leaves),P(self.frame_cv))
        r.run(self.objects,objects,64,P(self.object_plan),P(self.frame_cv),P(self.digests))
    def read(self,objects):
        out=C.create_string_buffer(objects*32)
        self.r.get(self.digests,out,len(out))
        if self.r.profile:self.r.collect_profile()
        return [out.raw[i:i+32] for i in range(0,len(out),32)]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('corpus',type=Path)
    p.add_argument('--rounds',type=int,default=5)
    args=p.parse_args()
    enc=Encoder(capacity=128,stride=1,segment=256,history=16384,hash_bits=12,local=True,
        parallel_layout=True,huffman=True,reuse_huf=True,repeat_offsets=True,adaptive_huffman=True,
        adaptive_fse=True,split=True,predecessor=True,pred_separate=2,pred_bits=11,pred_limit=16,profile=True)
    h=Hash(enc)
    try:
        rng=random.Random(632)
        cases=[rng.randbytes(n) for n in (0,1,3,4,63,64,65,1023,1024,1025,2047,2048,2049,4095,4096,4097,262143,262144,262145,524288,524289,786433,1048576,1310721)]
        for i in range(0,len(cases),8):
            sample=cases[i:i+8];frames=h.prepare(sample)
            for fused in (0,64,128,256):
                h.enqueue(len(frames),len(sample),fused)
                assert h.read(len(sample))==[blake3.blake3(x).digest() for x in sample], [fused,*map(len,sample)]
        print('verified 24 hash boundary objects',flush=True)
        objects=[x.read_bytes() for x in sorted(args.corpus.glob('*.bin'))]
        expected=[blake3.blake3(x).digest() for x in objects]
        frames=h.prepare(objects)
        h.enqueue(len(frames),len(objects))
        assert h.read(len(objects))==expected
        print('mode,round,bytes,objects,frames,wall_ms,cpu_ms,hash_chunks_ms,hash_frames_ms,hash_objects_ms,hash_fused_ms',flush=True)
        for rnd in range(-1,args.rounds):
            modes=['cpu','gpu-resident','fused64','fused128','fused256','gpu-upload','encode','encode-cpu-hash','encode-hash','encode-fused']
            if rnd%2:modes.reverse()
            for mode in modes:
                enc.r.timings.clear()
                t=time.perf_counter();c=time.process_time()
                if mode=='cpu':digests=[blake3.blake3(x).digest() for x in objects]
                elif mode=='gpu-resident' or mode.startswith('fused'):
                    h.enqueue(len(frames),len(objects),int(mode[5:]) if mode.startswith('fused') else 0);digests=h.read(len(objects))
                elif mode=='gpu-upload':
                    h.prepare(objects);h.enqueue(len(frames),len(objects));digests=h.read(len(objects))
                else:
                    h.prepare(objects)
                    if mode in ('encode-hash','encode-fused'):h.enqueue(len(frames),len(objects),128 if mode=='encode-fused' else 0)
                    if mode=='encode-cpu-hash':digests=[blake3.blake3(x).digest() for x in objects]
                    out=enc.encode_resident(len(frames))
                    if mode in ('encode-hash','encode-fused'):digests=h.read(len(objects))
                wall=(time.perf_counter()-t)*1000;cpu=(time.process_time()-c)*1000
                if mode!='encode':assert digests==expected
                if mode.startswith('encode'):verify(frames,out)
                if rnd>=0:print(mode,rnd,sum(map(len,objects)),len(objects),len(frames),round(wall,4),round(cpu,4),*[round(enc.r.timings.get(k,0),4) for k in ('b3_chunks','b3_frames','b3_objects','b3_fused')],sep=',',flush=True)
    finally:enc.close()
if __name__=='__main__':main()
