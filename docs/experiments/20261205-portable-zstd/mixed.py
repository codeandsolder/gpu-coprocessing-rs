"""Measure additive CPU+iGPU throughput, including shared memory contention.

Fixed index-based assignments (no codec oracle); same input order, repeated
real toolchain frames, independent decoding after each timed run.
"""
import argparse
import ctypes as C
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from probe import Encoder,verify
from runtime import CHUNK,compress,bound,zcheck,ptr

def cpu_batch(frames):
    enc=C.create_string_buffer(bound(CHUNK))
    out=[]
    for i,v in frames:
        size=zcheck(compress(enc,len(enc),ptr(v),len(v),1))
        out.append((i,C.string_at(enc,size)))
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('corpus',type=Path)
    p.add_argument('--repeat',type=int,default=8)
    p.add_argument('--rounds',type=int,default=3)
    p.add_argument('--profile',choices=('old','split4','ordered2','split512','pred16','pred64','pred64-1024'),default='old')
    p.add_argument('--workers',type=int)
    p.add_argument('--share',type=int)
    args=p.parse_args()
    assert (args.workers is None)==(args.share is None)
    if args.workers is not None:assert args.workers>0 and 0<args.share<100
    base=[d[i:i+CHUNK] for path in sorted(args.corpus.glob('*.bin'))
          for d in [path.read_bytes()] for i in range(0,len(d),CHUNK)]
    frames=base*args.repeat
    indexed=list(enumerate(frames))
    raw=sum(map(len,frames))
    options=dict(capacity=64,stride=1,segment=256,history=16384,hash_bits=12,
                 local=True,parallel_layout=True,huffman=True,reuse_huf=True)
    if args.profile!='old':
        options.update(hash_bits=13,split=True,open_hash=True,repeat_offsets=True,
                       adaptive_huffman=True,adaptive_fse=True,hash_probes=4)
        if args.profile=='ordered2':options['ordered_buckets']=2
        if args.profile=='split512':options['segment']=512
    if args.profile.startswith('pred'):
        options.update(predecessor=True,open_hash=False,pred_separate=2,pred_bits=11,pred_limit=16)
        if args.profile.startswith('pred64'):
            options.update(history=65536,local=False,pred_bits=13,pred_limit=64,segment=512)
        if args.profile=='pred64-1024':options['segment']=1024
    enc=Encoder(**options)
    def gpu_batch(batch):
        return [(i,b) for k in range(0,len(batch),64)
                for (i,_),b in zip(batch[k:k+64],
                    enc.encode([v for _,v in batch[k:k+64]]))]
    print('profile,workers,gpu_percent,round,raw_bytes,gpu_bytes,stored_bytes,wall_ms,cpu_ms',flush=True)
    try:
        for workers,share in ([(args.workers,args.share)] if args.workers is not None else [(1,20),(2,10),(4,5)]):
            with ThreadPoolExecutor(max_workers=workers+1) as pool:
                for rnd in range(-1,args.rounds):
                    for gpu_percent in ([0,share] if rnd%2==0 else [share,0]):
                        gpu=[];cpu=[[] for _ in range(workers)];j=0
                        for i,v in indexed:
                            if (i*37)%100<gpu_percent:gpu.append((i,v))
                            else:cpu[j%workers].append((i,v));j+=1
                        t=time.perf_counter();c=time.process_time()
                        gf=pool.submit(gpu_batch,gpu) if gpu else None
                        fs=[pool.submit(cpu_batch,b) for b in cpu]
                        result=[v for f in fs for v in f.result()]
                        if gf:result.extend(gf.result())
                        result.sort(key=lambda x:x[0])
                        wall=(time.perf_counter()-t)*1000;cpu_ms=(time.process_time()-c)*1000
                        out=[v for _,v in result];verify(frames,out)
                        stored=sum(min(len(v),len(b))+8 for v,b in zip(frames,out))
                        if rnd>=0:print(f'{args.profile},{workers},{gpu_percent},{rnd},{raw},{sum(len(v) for _,v in gpu)},{stored},{wall:.6f},{cpu_ms:.6f}',flush=True)
    finally:enc.close()
if __name__=='__main__':main()
