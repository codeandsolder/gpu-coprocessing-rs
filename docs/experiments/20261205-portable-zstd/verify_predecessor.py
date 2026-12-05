"""Validate all emitted predecessor candidates, not just selected matches.

The CPU reference records the nearest exact earlier four-byte word in
each history domain. The GPU is allowed to omit candidates (bounded
search, run suppression), but every emitted candidate must be exact and
strictly backwards. The reference is diagnostic only; not used in encode.
"""
import argparse
import ctypes as C
import random
from pathlib import Path
from probe import Encoder,verify
from runtime import CHUNK

def cases():
    rng=random.Random(9217)
    for n in (1,3,4,5,16383,16384,16385,65533,65535,65536,65537,CHUNK):
        yield rng.randbytes(n)
        yield (b'abracadabra\0\xff'*((n+12)//13))[:n]
    # Repeat distant data near a 16-bit position boundary and over multiple
    # history domains; these cases catch truncation of position arithmetic.
    prefix=rng.randbytes(32000)
    yield (prefix+b'X'*1000+prefix+b'ABCD'*256)[:65536]
    yield (prefix*9)[:CHUNK]
    yield bytes(CHUNK)
    yield (b'ABCD' + rng.randbytes(12))*16384

def check_candidates(enc,frames):
    out=enc.encode(frames)
    verify(frames,out)
    cand=(C.c_uint16*(len(frames)*CHUNK))()
    enc.r.get(enc.candidates,cand,C.sizeof(cand))
    valid=available=selected=nearest=0
    for f,plain in enumerate(frames):
        for start in range(0,len(plain),enc.history):
            domain=plain[start:start+enc.history]
            last={}
            for pos in range(max(0,len(domain)-3)):
                word=domain[pos:pos+4]
                ref=last.get(word)
                distance=cand[f*CHUNK+start+pos]
                valid+=1
                if ref is not None:available+=1
                if distance:
                    assert 0<distance<=pos, (f,start,pos,distance)
                    assert domain[pos-distance:pos-distance+4]==word, (f,start,pos,distance)
                    assert ref is not None
                    selected+=1
                    nearest+=distance==pos-ref
                last[word]=pos
    return valid,available,selected,nearest

def main():
    p=argparse.ArgumentParser()
    p.add_argument('corpus',type=Path)
    args=p.parse_args()
    inputs=list(cases())
    paths=sorted(args.corpus.glob('*.bin'))
    frames=[d[i:i+CHUNK] for path in paths for d in [path.read_bytes()] for i in range(0,len(d),CHUNK)]
    inputs += [frames[i] for i in range(0,len(frames),max(1,len(frames)//8))][:8]
    common=dict(capacity=16,stride=1,segment=256,history=16384,hash_bits=12,
                local=True,parallel_layout=True,huffman=True,reuse_huf=True,
                repeat_offsets=True,adaptive_huffman=True,adaptive_fse=True,
                split=True,predecessor=True,pred_separate=2,pred_bits=11,pred_limit=16)
    profiles={
        'pred16':{},
        'pred64':dict(history=65536,local=False,segment=512,pred_bits=13,pred_limit=64),
        'pred64-1024':dict(history=65536,local=False,segment=1024,pred_bits=13,pred_limit=64),
        'pred64-mapped-vector':dict(history=65536,local=False,segment=512,pred_bits=14,pred_limit=64,host_mode=2,pred_vector=True),
    }
    print('profile,frames,positions,reference_matches,gpu_matches,nearest_matches')
    for name,options in profiles.items():
        enc=Encoder(**(common|options))
        try:
            totals=[0]*4
            for i in range(0,len(inputs),enc.capacity):
                for j,v in enumerate(check_candidates(enc,inputs[i:i+enc.capacity])):totals[j]+=v
            print(name,len(inputs),*totals,sep=',',flush=True)
        finally:enc.close()
if __name__=='__main__':main()
