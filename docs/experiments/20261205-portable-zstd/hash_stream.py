"""Bounded GPU BLAKE3 across arbitrary ordered, interleaved object windows.

Only per-object tree frontiers persist; input and frame CV buffers are reused.
This prototype uses an in-order queue and one update per object per window.
"""
import argparse
import ctypes as C
import random
import time
from pathlib import Path
import blake3
from probe import Encoder
from hash_probe import Hash
from runtime import CHUNK,P,U

class Stream:
    def __init__(self,enc,h,slots):
        self.enc=enc;self.h=h;self.slots=slots;self.state={}
        r=enc.r
        p=r.program(f'#define FRAME {CHUNK}u\n'+Path(__file__).with_name('blake3.cl').read_text())
        self.update=r.kernel(p,'b3_stream_update')
        self.updates=r.buffer(slots*16)
        self.frontiers=r.buffer(slots*32*32)
        self.results=r.buffer(slots*32)
    def begin(self,slot,size):
        assert 0<=slot<self.slots and slot not in self.state and size>=0
        total=max(1,(size+CHUNK-1)//CHUNK)
        assert total<=0xffffffff
        self.state[slot]=(size,total,0)
    def step(self,windows,compress=False):
        assert windows and len(windows)<=self.slots
        frames=[];plan=[];updates=[];completed=[];next_state={}
        for slot,parts in windows.items():
            size,total,ordinal=self.state[slot]
            assert parts and ordinal+len(parts)<=total
            updates.extend([len(frames),len(parts),slot,ordinal])
            for i,data in enumerate(parts):
                index=ordinal+i
                expected=min(CHUNK,max(0,size-index*CHUNK))
                assert len(data)==expected
                offset=index*256
                plan.extend([offset&0xffffffff,offset>>32,total,0])
                frames.append(data)
            next_state[slot]=(size,total,ordinal+len(parts))
            if ordinal+len(parts)==total:completed.append(slot)
        r=self.enc.r
        self.enc.upload(frames)
        r.put(self.h.plan,(U*len(plan))(*plan),len(plan)*4)
        r.put(self.updates,(U*len(updates))(*updates),len(updates)*4)
        r.run(self.h.fused,len(frames),128,P(self.enc.input),P(self.enc.sizes),P(self.h.plan),P(self.h.frame_cv))
        r.run(self.update,(len(windows)+63)//64,64,P(self.updates),P(self.h.plan),P(self.h.frame_cv),P(self.frontiers),P(self.results),U(len(windows)))
        if compress:
            # Hash before the encoder reuses input/scratch; no second upload.
            from probe import verify
            encoded=self.enc.encode_resident(len(frames))
            # The empty placeholder has no physical payload to publish.
            pairs=[(plain,z) for plain,z in zip(frames,encoded) if plain]
            if pairs:verify([p for p,_ in pairs],[z for _,z in pairs])
        self.state.update(next_state)
        if not completed:return {}
        out=C.create_string_buffer(self.slots*32)
        r.get(self.results,out,len(out))
        if r.profile:r.collect_profile()
        result={slot:C.string_at(C.addressof(out)+slot*32,32) for slot in completed}
        for slot in completed:del self.state[slot]
        return result

def run(stream,objects,window,seed,compress=False):
    rng=random.Random(seed)
    parts=[[x[i:i+CHUNK] for i in range(0,len(x),CHUNK)] or [b''] for x in objects]
    for slot,x in enumerate(objects):stream.begin(slot,len(x))
    active=set(range(len(objects)));position=[0]*len(objects);out={};batches=0
    while active:
        slots=list(active);rng.shuffle(slots);budget=window;batch={}
        for slot in slots:
            if not budget:break
            at=position[slot];n=min(budget,len(parts[slot])-at,rng.randrange(1,5))
            batch[slot]=parts[slot][at:at+n];position[slot]+=n;budget-=n
        result=stream.step(batch,compress)
        active.difference_update(result);out.update(result);batches+=1
    assert not stream.state
    return [out[i] for i in range(len(objects))],batches

def main():
    p=argparse.ArgumentParser()
    p.add_argument('corpus',type=Path)
    p.add_argument('--rounds',type=int,default=5)
    args=p.parse_args()
    enc=Encoder(capacity=64,stride=1,segment=256,history=16384,hash_bits=12,local=True,
        parallel_layout=True,huffman=True,reuse_huf=True,repeat_offsets=True,adaptive_huffman=True,
        adaptive_fse=True,split=True,predecessor=True,pred_separate=2,pred_bits=11,pred_limit=16,
        profile=True,alias_scratch=True)
    h=Hash(enc,split=False);stream=Stream(enc,h,64)
    try:
        rng=random.Random(632)
        boundary=[rng.randbytes(n) for n in (0,1,1024,1025,CHUNK-1,CHUNK,CHUNK+1,2*CHUNK,3*CHUNK+7,5*CHUNK,9*CHUNK+1,17*CHUNK+17,65*CHUNK+1)]
        for window in (1,3,7,16,64):
            got,_=run(stream,boundary,window,window)
            assert got==[blake3.blake3(x).digest() for x in boundary]
        # Slot reuse, mixed tails, compression in the same resident window.
        selected=boundary[1:9]
        got,_=run(stream,selected,7,19,True)
        assert got==[blake3.blake3(x).digest() for x in selected]
        objects=[x.read_bytes() for x in sorted(args.corpus.glob('*.bin'))]
        expected=[blake3.blake3(x).digest() for x in objects]
        print('window,round,bytes,objects,windows,wall_ms,cpu_ms,hash_ms,update_ms,frontier_bytes',flush=True)
        for rnd in range(args.rounds):
            for window in (8,32,64):
                enc.r.timings.clear()
                t=time.perf_counter();cpu=time.process_time()
                got,n=run(stream,objects,window,rnd+91)
                wall=(time.perf_counter()-t)*1000;cpu=(time.process_time()-cpu)*1000
                assert got==expected
                print(window,rnd,sum(map(len,objects)),len(objects),n,round(wall,4),round(cpu,4),round(enc.r.timings.get('b3_fused',0),4),round(enc.r.timings.get('b3_stream_update',0),4),stream.slots*1024,sep=',',flush=True)
    finally:enc.close()
if __name__=='__main__':main()
