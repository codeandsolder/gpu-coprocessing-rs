"""Matched GPU-only A/B runs with native kernel timestamps.

Alternate order across variants to reduce thermal/load bias. All outputs
are checked with independent libzstd after every measured execution.
"""
import argparse
import csv
import time
from pathlib import Path
from probe import Encoder,verify,cases
from runtime import CHUNK

def run(enc,frames,capacity):
    enc.r.timings.clear()
    t=time.perf_counter();cpu=time.process_time()
    out=[f for i in range(0,len(frames),capacity)
         for f in enc.encode(frames[i:i+capacity])]
    wall=(time.perf_counter()-t)*1000
    cpu_ms=(time.process_time()-cpu)*1000
    verify(frames,out)
    return wall,cpu_ms,sum(min(len(a),len(b))+8 for a,b in zip(frames,out)),dict(enc.r.timings)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('corpus',type=Path)
    p.add_argument('--rounds',type=int,default=5)
    p.add_argument('--suite',choices=('ratio','matching','final','predecessor','host','alias','pack'),default='matching')
    p.add_argument('--capacity',type=int,default=64)
    args=p.parse_args()
    paths=sorted(args.corpus.glob('*.bin'))
    frames=[d[i:i+CHUNK] for path in paths for d in [path.read_bytes()] for i in range(0,len(d),CHUNK)]
    common=dict(capacity=args.capacity,stride=1,segment=256,history=16384,hash_bits=13,local=True,parallel_layout=True,huffman=True,reuse_huf=True,profile=True)
    profiles={
        'old':dict(hash_bits=12),
        'adaptive':dict(open_hash=True,repeat_offsets=True,adaptive_huffman=True,adaptive_fse=True),
        'split':dict(open_hash=True,repeat_offsets=True,adaptive_huffman=True,adaptive_fse=True,split=True),
        'split-4probe':dict(open_hash=True,repeat_offsets=True,adaptive_huffman=True,adaptive_fse=True,split=True,hash_probes=4),
        'split-2probe':dict(open_hash=True,repeat_offsets=True,adaptive_huffman=True,adaptive_fse=True,split=True,hash_probes=2),
        'split-stride2':dict(open_hash=True,repeat_offsets=True,adaptive_huffman=True,adaptive_fse=True,split=True,stride=2),
        'split-compact':dict(hash_bits=12,history=8192,open_hash=True,repeat_offsets=True,adaptive_huffman=True,adaptive_fse=True,split=True),
        'direct-adaptive':dict(hash_bits=12,repeat_offsets=True,adaptive_huffman=True,adaptive_fse=True),
    }
    if args.suite=='ratio':
        profiles={
            'old':dict(hash_bits=12),
            'repeat':dict(hash_bits=12,repeat_offsets=True),
            'open':dict(open_hash=True,repeat_offsets=True),
            'huf':dict(open_hash=True,repeat_offsets=True,adaptive_huffman=True),
            'fse':dict(open_hash=True,repeat_offsets=True,adaptive_huffman=True,adaptive_fse=True),
            'fse-512':dict(open_hash=True,repeat_offsets=True,adaptive_huffman=True,adaptive_fse=True,segment=512),
            'fse-1024':dict(open_hash=True,repeat_offsets=True,adaptive_huffman=True,adaptive_fse=True,segment=1024),
            'fse-compact':dict(hash_bits=12,history=8192,open_hash=True,repeat_offsets=True,adaptive_huffman=True,adaptive_fse=True),
        }
    if args.suite=='final':
        adaptive=dict(open_hash=True,repeat_offsets=True,adaptive_huffman=True,adaptive_fse=True,split=True,hash_probes=4)
        profiles={
            'old':dict(hash_bits=12),
            'split-4probe':adaptive,
            'ordered-2':adaptive|dict(ordered_buckets=2),
            'split-512':adaptive|dict(segment=512),
            'ordered-512':adaptive|dict(segment=512,ordered_buckets=2),
            'split-1024':adaptive|dict(segment=1024),
        }
    if args.suite=='predecessor':
        adaptive=dict(open_hash=True,repeat_offsets=True,adaptive_huffman=True,adaptive_fse=True,split=True,hash_probes=4)
        pred=adaptive|dict(predecessor=True,open_hash=False,pred_separate=2)
        profiles={
            'old':dict(hash_bits=12),
            'split-4probe':adaptive,
            'pred-12':pred|dict(pred_bits=12),
            'pred-11-limit16':pred|dict(pred_bits=11,pred_limit=16),
            'pred-12-vector':pred|dict(pred_bits=12,pred_vector=True),
            'pred-11-vector':pred|dict(pred_bits=11,pred_vector=True),
            'pred-512':pred|dict(pred_bits=12,segment=512),
            'temporal-8':adaptive|dict(predecessor=True,open_hash=False,temporal=8,pred_bits=12),
        }
    if args.suite=='host':
        adaptive=dict(open_hash=True,repeat_offsets=True,adaptive_huffman=True,adaptive_fse=True,split=True,hash_probes=4)
        pred=adaptive|dict(predecessor=True,open_hash=False,pred_separate=2,pred_bits=11,pred_limit=16)
        longer=pred|dict(history=65536,local=False,pred_bits=13,pred_limit=64,segment=512)
        profiles={
            'split-4probe':adaptive,
            'pred-16k':pred,
            'pred-16k-direct':pred|dict(host_mode=1),
            'pred-16k-mapped':pred|dict(host_mode=2),
            'pred-64k':longer,
            'pred-64k-1024':longer|dict(segment=1024),
        }
    if args.suite=='alias':
        pred=dict(split=True,repeat_offsets=True,adaptive_huffman=True,adaptive_fse=True,predecessor=True,pred_separate=2,pred_bits=11,pred_limit=16)
        longer=pred|dict(history=65536,local=False,pred_bits=13,pred_limit=64,segment=1024)
        profiles={
            'pred16':pred,
            'pred16-alias':pred|dict(alias_scratch=True),
            'pred64':longer,
            'pred64-alias':longer|dict(alias_scratch=True),
        }
    if args.suite=='pack':
        pred=dict(split=True,repeat_offsets=True,adaptive_huffman=True,adaptive_fse=True,predecessor=True,pred_separate=2,pred_bits=11,pred_limit=16,alias_scratch=True)
        profiles={'pack-old':pred}
        profiles.update({f'pack-{lanes}':pred|dict(parallel_pack=lanes) for lanes in (4,8,16,32,64)})
    # Keep resident arenas bounded: create one profile at a time per round,
    # warm up, then collect the measured round. JIT/allocation excluded.
    import sys
    stages=['find_predecessors','build_predecessors','query_predecessors','find_temporal','find_candidates','parse_candidates','match_parse','choose_huffman','prepare_fse','emit_blocks','install_fse','install_tree','measure_frames','prefix_frames','pack_frames','scan_pack_blocks','parallel_pack_blocks']
    writer=csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow(['profile','round','raw_bytes','frames','stored_bytes','wall_ms','cpu_ms','reserved_bytes']+stages)
    for rnd in range(args.rounds):
        names=list(profiles)
        names=names[rnd%len(names):]+names[:rnd%len(names)]
        if rnd%2:names.reverse()
        for name in names:
            enc=Encoder(**(common|profiles[name]))
            try:
                if rnd==0:run(enc,list(cases()),args.capacity)
                run(enc,frames,args.capacity)
                wall,cpu,stored,stages_ms=run(enc,frames,args.capacity)
                writer.writerow([name,rnd,sum(map(len,frames)),len(frames),stored+32*len(paths),round(wall,4),round(cpu,4),enc.r.reserved_bytes]+[round(stages_ms.get(s,0),4) for s in stages])
                sys.stdout.flush()
            finally:enc.close()
if __name__=='__main__':main()
