"""Full GPU standard Zstd experiment on actual independent CAS frame geometry.
No sequences are downloaded; output is independently verified by libzstd.
"""
import argparse
import ctypes as C
import random
import time
from pathlib import Path
from runtime import Runtime,P,U,CHUNK,compress,decompress,bound,zcheck,ptr
from tables import generate,huffman_source,huffman_bank_source

BLOCK=32768
BLOCKS=CHUNK//BLOCK
PARTS=8
SLOT=2*BLOCK+32

class Encoder:
    def __init__(self,capacity,stride,segment=512,history=32768,hash_bits=13,local=False,split=False,parallel_layout=False,huffman=False,reuse_huf=False,two_hashes=False,repeat_offsets=False,open_hash=False,adaptive_huffman=False,long_hash=False,recent_match=False,position_banks=1,hash_probes=8,adaptive_fse=False,profile=False,ordered_buckets=0,predecessor=False,pred_bits=11,pred_limit=64,pred_local=False,pred_sort=0,pred_tagged=False,temporal=0,pred_separate=0,pred_vector=False,host_mode=0,alias_scratch=False,cas_output=False,direct_objects=False,parallel_pack=0,runtime_factory=Runtime,input_factory=None,frame_output_factory=None,pred_chunk_scan=False,pred_tag_first=False,pred_run_filter=False,pred_packed_pos=False,pred_index_stride=1,pred_query_tiles=0,pred_query_local_heads=False,pred_packed_heads=False,pred_full_key=False):
        self.capacity=capacity
        self.stride=stride
        self.segment=segment
        self.parts=history//segment
        self.history=history
        self.history_blocks=CHUNK//history
        self.blocks_per_frame=CHUNK//segment
        self.slot=2*segment+32
        self.split=split
        self.predecessor=predecessor
        self.pred_separate=pred_separate
        self.pred_query_tiles=pred_query_tiles
        self.host_mode=host_mode
        self.cas_output=cas_output
        self.direct_objects=direct_objects
        self.parallel_pack=parallel_pack
        assert not parallel_pack or (parallel_layout and not direct_objects and alias_scratch)
        assert not direct_objects or (cas_output and parallel_layout)
        self.parallel_layout=parallel_layout
        self.reuse_huf=reuse_huf
        self.adaptive_huffman=adaptive_huffman
        self.adaptive_fse=adaptive_fse
        self.r=runtime_factory(profile)
        r=self.r
        source=f"#define SEG {segment}u\n#define BLOCK {history}u\n#define HASH_BITS {hash_bits}u\n"+("#define LOCAL_INPUT\n" if local else "")+("#define TWO_HASHES\n" if two_hashes else "")+("#define REPEAT_OFFSETS\n" if repeat_offsets else "")+("#define OPEN_HASH\n" if open_hash else "")+("#define LONG_HASH\n" if long_hash else "")+("#define RECENT_MATCH\n" if recent_match else "")+((f"#define POSITION_BANKS {position_banks}u\n") if position_banks>1 else "")+f"#define HASH_PROBES {hash_probes}u\n"+("#define ADAPT_FSE\n" if adaptive_fse else "")+((f"#define ORDERED_BUCKETS {ordered_buckets}u\n") if ordered_buckets else "")+((f"#define PREDECESSOR\n#define PRED_BITS {pred_bits}u\n#define PRED_LIMIT {pred_limit}u\n"+("#define PRED_LOCAL\n" if pred_local else "")+("#define PRED_TAGGED\n" if pred_tagged else "")+(f"#define PRED_SORT {pred_sort}u\n" if pred_sort else "")) if predecessor else "")+((f"#define TEMPORAL {temporal}u\n") if temporal else "")+(("#define PRED_SEPARATE\n"+("#define PRED_BUCKET_ORDER\n" if pred_separate==2 else "")) if pred_separate else "")+("#define PRED_VECTOR\n" if pred_vector else "")+("#define CAS_OUTPUT\n" if cas_output else "")+((f"#define PARALLEL_PACK\n#define PACK_LANES {parallel_pack}u\n") if parallel_pack else "")+generate()+("#define STATIC_HUF\n"+huffman_source() if huffman else "")+("#define ADAPT_HUF\n"+huffman_bank_source() if adaptive_huffman else "")+("#define REUSE_HUF\n" if reuse_huf else "")+Path(__file__).with_name("encoder.cl").read_text()
        source=source.replace('#include "adaptive_fse.cl"',Path(__file__).with_name("adaptive_fse.cl").read_text())
        source=source.replace('#include "predecessor.cl"',Path(__file__).with_name("predecessor.cl").read_text())
        source=source.replace('#include "parallel_pack.cl"',Path(__file__).with_name("parallel_pack.cl").read_text())
        source=("#define PRED_CHUNK_SCAN\n" if pred_chunk_scan else "")+("#define PRED_TAG_FIRST\n" if pred_tag_first else "")+("#define PRED_RUN_FILTER\n" if pred_run_filter else "")+("#define PRED_PACKED_POS\n" if pred_packed_pos else "")+f"#define PRED_INDEX_STRIDE {pred_index_stride}u\n"+(f"#define PRED_QUERY_TILES {pred_query_tiles}u\n" if pred_query_tiles else "")+("#define PRED_QUERY_LOCAL_HEADS\n" if pred_query_local_heads else "")+("#define PRED_PACKED_HEADS\n" if pred_packed_heads else "")+("#define PRED_FULL_KEY\n" if pred_full_key else "")+source
        assert not pred_packed_heads or (pred_separate and history<=65536 and pred_bits>=1 and not pred_chunk_scan and (2*(1<<pred_bits)+(history if local else 0))<=65536)
        assert not pred_full_key or (pred_separate and not pred_packed_pos and history>0 and history&(history-1)==0 and (1<<pred_bits)>=history)
        assert not pred_query_tiles or (pred_separate and local and history+((2 if pred_packed_heads else 4)*(1<<pred_bits) if pred_query_local_heads else 0)<=65536)
        assert not pred_query_local_heads or pred_query_tiles
        assert not pred_packed_pos or (pred_separate and not pred_tag_first and not pred_vector)
        assert pred_index_stride==1 or (pred_separate==1 and stride==pred_index_stride and history%stride==0)
        assert not pred_run_filter or (predecessor and pred_separate==2 and stride==1)
        assert not pred_chunk_scan or (predecessor and pred_bits>=7 and self.parts<=128)
        assert not pred_tag_first or (predecessor and pred_separate)
        p=r.program(source)
        self.match=r.kernel(p,"match_parse")
        self.emit=r.kernel(p,"emit_blocks")
        if adaptive_fse:
            self.prepare_fse=r.kernel(p,"prepare_fse")
            self.install_fse=r.kernel(p,"install_fse")
            self.fse_states=r.buffer(capacity*3*64*4)
            self.fse_transforms=r.buffer(capacity*3*53*8)
            self.fse_headers=r.buffer(capacity*3*64)
            self.fse_sizes=r.buffer(capacity*3*4)
            self.fse_modes=r.buffer(capacity*self.blocks_per_frame*4)
        if adaptive_huffman:
            self.choose=r.kernel(p,"choose_huffman")
            self.choices=r.buffer(capacity*4)
        if reuse_huf:self.install=r.kernel(p,"install_tree")
        # Index+bucket counters are dead after query. Sequence scratch
        # and encoded slots are live together, but only after query.
        # The in-order queue enforces the lifetime boundary.
        index_bytes=capacity*CHUNK*(2 if pred_packed_pos else 4)//pred_index_stride
        if alias_scratch:
            assert predecessor and pred_separate and split and not (pred_local or temporal)
            align=r.alignment()
            def aligned(n):return (n+align-1)//align*align
            ends_bytes=capacity*self.history_blocks*(1<<pred_bits)*(2 if pred_packed_heads else 4)
            seq_bytes=capacity*CHUNK*2
            encoded_bytes=capacity*self.blocks_per_frame*self.slot
            scratch=r.buffer(max(aligned(index_bytes)+ends_bytes,aligned(seq_bytes)+encoded_bytes))
            self.index=r.subbuffer(scratch,0,index_bytes)
            self.ends=r.subbuffer(scratch,aligned(index_bytes),ends_bytes)
            self.seq=r.subbuffer(scratch,0,seq_bytes)
            self.encoded=r.subbuffer(scratch,aligned(seq_bytes),encoded_bytes)
        if split:
            self.find=r.kernel(p,"find_temporal" if temporal else "build_predecessors" if pred_separate else "find_predecessors" if predecessor else "find_candidates")
            if predecessor and not alias_scratch:self.index=r.buffer(4 if pred_local or temporal else index_bytes)
            if pred_separate:
                self.query=r.kernel(p,"query_predecessors")
                if not alias_scratch:self.ends=r.buffer(capacity*self.history_blocks*(1<<pred_bits)*(2 if pred_packed_heads else 4))
            self.parse=r.kernel(p,"parse_candidates")
            self.candidates=r.buffer(capacity*CHUNK*2)
        self.layout=r.kernel(p,"layout_frames")
        self.measure=r.kernel(p,"measure_frames")
        self.prefix=r.kernel(p,"prefix_frames")
        self.pack=r.kernel(p,"pack_frames")
        if parallel_pack:
            self.scan_pack=r.kernel(p,"scan_pack_blocks")
            self.pack_blocks=r.kernel(p,"parallel_pack_blocks")
            # Sequence scratch is dead before packing. It is disjoint
            # from the encoded blocks, which remain live.
            self.pack_offsets=self.seq
        if direct_objects:self.pack_objects=r.kernel(p,"pack_complete_objects")
        self.input=input_factory(r,capacity*CHUNK) if input_factory else r.buffer(capacity*CHUNK,flags=17 if host_mode==2 else 1)
        self.sizes=r.buffer(capacity*4)
        if not alias_scratch:self.seq=r.buffer(capacity*CHUNK*2)
        self.counts=r.buffer(capacity*self.blocks_per_frame*4)
        if not alias_scratch:self.encoded=r.buffer(capacity*self.blocks_per_frame*self.slot)
        self.blocks=r.buffer(capacity*self.blocks_per_frame*4)
        self.output_capacity=capacity*(CHUNK+3*self.blocks_per_frame+64)
        self.output=None if direct_objects else frame_output_factory(r,self.output_capacity) if frame_output_factory else r.buffer(self.output_capacity,flags=17 if host_mode==2 else 1)
        self.meta=r.buffer(capacity*8)
        self.hmeta=(U*(capacity*2))()
        self.output_host=None if host_mode==2 or direct_objects else C.create_string_buffer(self.output_capacity)

    def encode(self,frames):
        count=len(frames)
        assert all(frames)
        self.upload(frames)
        return self.encode_resident(count)

    def upload(self,frames):
        r=self.r
        count=len(frames)
        sizes=(U*count)(*map(len,frames))
        assert 0<count<=self.capacity and all(0<=len(v)<=CHUNK for v in frames)
        if self.host_mode==2:
            mapped=r.map(self.input,count*CHUNK,4)
            try:
                for i,v in enumerate(frames):
                    C.memmove(mapped+i*CHUNK,v,len(v))
                    if len(v)<CHUNK:C.memset(mapped+i*CHUNK+len(v),0,CHUNK-len(v))
            finally:r.unmap(self.input,mapped)
        else:
            r.put(self.input,b"".join(v.ljust(CHUNK,b"\0") for v in frames))
        r.put(self.sizes,sizes,C.sizeof(sizes))

    def encode_resident(self,count,readback=True):
        r=self.r
        if self.split:
            index_args=(P(self.index),) if self.predecessor else ()
            end_args=(P(self.ends),) if self.pred_separate else ()
            r.run(self.find,count*self.history_blocks,max(128,self.parts),P(self.input),P(self.sizes),P(self.candidates),*index_args,U(self.stride),*end_args)
            if self.pred_separate:
                r.run(self.query,count*self.history_blocks*self.pred_query_tiles if self.pred_query_tiles else (count*CHUNK+127)//128,128,P(self.input),P(self.sizes),P(self.candidates),P(self.index),P(self.ends),U(count*CHUNK))
            r.run(self.parse,(count*self.blocks_per_frame+63)//64,64,P(self.input),P(self.sizes),P(self.candidates),P(self.seq),P(self.counts),U(count*self.blocks_per_frame))
        else:
            r.run(self.match,count*self.history_blocks,max(128,self.parts),P(self.input),P(self.sizes),P(self.seq),P(self.counts),U(self.stride))
        huf_args=()
        if self.adaptive_huffman:
            r.run(self.choose,count,128,P(self.input),P(self.sizes),P(self.seq),P(self.counts),P(self.choices))
            huf_args=(P(self.choices),)
        fse_args=()
        if self.adaptive_fse:
            r.run(self.prepare_fse,count,128,P(self.sizes),P(self.seq),P(self.counts),P(self.fse_states),P(self.fse_transforms),P(self.fse_headers),P(self.fse_sizes))
            fse_args=(P(self.fse_states),P(self.fse_transforms),P(self.fse_sizes),P(self.fse_modes))
        r.run(self.emit,(count*self.blocks_per_frame+63)//64,64,P(self.input),P(self.sizes),P(self.seq),P(self.counts),P(self.encoded),P(self.blocks),U(count*self.blocks_per_frame),*huf_args,*fse_args)
        if self.adaptive_fse:r.run(self.install_fse,count,128,P(self.sizes),P(self.blocks),P(self.encoded),P(self.fse_modes),P(self.fse_headers),P(self.fse_sizes))
        if self.reuse_huf:r.run(self.install,count,128,P(self.sizes),P(self.blocks),P(self.encoded),*huf_args)
        if self.parallel_layout:
            r.run(self.measure,count,128,P(self.sizes),P(self.blocks),P(self.meta))
            if not self.direct_objects:r.run(self.prefix,1,1,P(self.meta),U(count))
        else:
            r.run(self.layout,1,1,P(self.sizes),P(self.blocks),P(self.meta),U(count))
        if self.direct_objects:
            assert not readback
            return None
        if self.parallel_pack:
            r.run(self.scan_pack,count,128,P(self.input),P(self.sizes),P(self.encoded),P(self.blocks),P(self.meta),P(self.pack_offsets),P(self.output))
            total=count*self.blocks_per_frame
            r.run(self.pack_blocks,(total*self.parallel_pack+127)//128,128,P(self.input),P(self.sizes),P(self.encoded),P(self.blocks),P(self.meta),P(self.pack_offsets),P(self.output),U(total))
        else:
            r.run(self.pack,count,128,P(self.input),P(self.sizes),P(self.encoded),P(self.blocks),P(self.output),P(self.meta))
        if not readback:return None
        return self.read_frames(count)

    def read_frames(self,count):
        r=self.r
        r.get(self.meta,self.hmeta,count*8)
        total=max(self.hmeta[2*i]+self.hmeta[2*i+1] for i in range(count))
        assert total<=self.output_capacity
        out=[]
        if self.host_mode==2:
            address=r.map(self.output,total,1)
        else:
            r.get(self.output,self.output_host,total)
            address=C.addressof(self.output_host)
        try:
            if r.profile:r.collect_profile()
            raw=C.string_at(address,total) if self.host_mode==0 else None
            for i in range(count):
                base,n=self.hmeta[2*i:2*i+2]
                assert base+n<=total and n
                out.append(raw[base:base+n] if raw is not None else C.string_at(address+base,n))
        finally:
            if self.host_mode==2:r.unmap(self.output,address)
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
    p.add_argument("--segment",type=int,default=512)
    p.add_argument("--history",type=int,default=32768)
    p.add_argument("--hash-bits",type=int,default=13)
    p.add_argument("--local",action="store_true")
    p.add_argument("--split",action="store_true")
    p.add_argument("--parallel-layout",action="store_true")
    p.add_argument("--huffman",action="store_true")
    p.add_argument("--reuse-huf",action="store_true")
    p.add_argument("--two-hashes",action="store_true")
    p.add_argument("--repeat-offsets",action="store_true")
    p.add_argument("--open-hash",action="store_true")
    p.add_argument("--adaptive-huffman",action="store_true")
    p.add_argument("--long-hash",action="store_true")
    p.add_argument("--recent-match",action="store_true")
    p.add_argument("--position-banks",type=int,choices=(1,2,4,8),default=1)
    p.add_argument("--hash-probes",type=int,choices=(1,2,4,8,16),default=8)
    p.add_argument("--adaptive-fse",action="store_true")
    p.add_argument("--ordered-buckets",type=int,choices=(0,1,2,4,8),default=0)
    p.add_argument("--predecessor",action="store_true")
    p.add_argument("--pred-bits",type=int,choices=(9,10,11,12,13,14),default=11)
    p.add_argument("--pred-limit",type=int,choices=(16,32,64,128,256),default=64)
    p.add_argument("--pred-local",action="store_true")
    p.add_argument("--pred-sort",type=int,choices=(0,8,16,32,64,128),default=0)
    p.add_argument("--pred-tagged",action="store_true")
    p.add_argument("--temporal",type=int,choices=(0,2,4,8,16),default=0)
    p.add_argument("--pred-separate",type=int,choices=(0,1,2),default=0)
    p.add_argument("--pred-vector",action="store_true")
    p.add_argument("--host-mode",type=int,choices=(0,1,2),default=0)
    p.add_argument("--alias-scratch",action="store_true")
    p.add_argument("--parallel-pack",type=int,choices=(0,4,8,16,32,64),default=0)
    p.add_argument("--rounds",type=int,default=5)
    p.add_argument("--verify-only",action="store_true")
    args=p.parse_args()
    if args.long_hash or args.position_banks>1 or args.ordered_buckets:args.open_hash=True
    assert not (args.ordered_buckets and (args.position_banks>1 or args.long_hash))
    assert not (args.split and (args.long_hash or args.recent_match))
    if args.temporal:
        args.predecessor=True
        assert 8*(1<<args.pred_bits)+(args.history if args.local else 0)<=65536
    if args.pred_vector:assert args.pred_separate
    if args.pred_separate:
        assert args.stride==1 and not (args.pred_local or args.temporal or args.pred_sort)
        args.predecessor=True
    if args.predecessor:args.split=True
    if args.pred_sort:assert args.predecessor and args.stride==1
    if args.pred_local:assert args.predecessor and args.history*(4 if args.pred_sort or args.pred_tagged else 2)+(args.history if args.local else 0)+4*(1<<args.pred_bits)<=65536
    if args.adaptive_fse:args.repeat_offsets=True
    if args.adaptive_huffman:args.reuse_huf=True
    if args.reuse_huf:args.huffman=True
    assert 0<args.capacity<=512 and args.stride in (1,2,4,8) and args.segment in (256,512,1024,2048,4096)
    assert args.history in (4096,8192,16384,32768,65536) and args.history//args.segment<=128 and args.history%args.segment==0
    assert args.history<=32768 or args.pred_separate
    if args.predecessor and not args.temporal:
        assert 4*(1<<args.pred_bits)+(args.history if args.local else 0)+(args.history*(4 if args.pred_sort or args.pred_tagged else 2) if args.pred_local else 0)<=65536
    assert 10<=args.hash_bits<=13 and ((1<<args.hash_bits)*(6 if args.long_hash else 4)+(args.history if args.local else 0)<=65536)
    encoder=Encoder(args.capacity,args.stride,args.segment,args.history,args.hash_bits,args.local,args.split,args.parallel_layout,args.huffman,args.reuse_huf,args.two_hashes,args.repeat_offsets,args.open_hash,args.adaptive_huffman,args.long_hash,args.recent_match,args.position_banks,args.hash_probes,args.adaptive_fse,ordered_buckets=args.ordered_buckets,predecessor=args.predecessor,pred_bits=args.pred_bits,pred_limit=args.pred_limit,pred_local=args.pred_local,pred_sort=args.pred_sort,pred_tagged=args.pred_tagged,temporal=args.temporal,pred_separate=args.pred_separate,pred_vector=args.pred_vector,host_mode=args.host_mode,alias_scratch=args.alias_scratch,parallel_pack=args.parallel_pack)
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
        print("mode,capacity,stride,segment,history,hash_bits,local,split,parallel_layout,huffman,reuse_huf,two_hashes,repeat_offsets,open_hash,adaptive_huffman,long_hash,recent_match,position_banks,hash_probes,adaptive_fse,ordered_buckets,predecessor,pred_bits,pred_limit,pred_local,pred_sort,pred_tagged,temporal,pred_separate,pred_vector,host_mode,alias_scratch,parallel_pack,round,raw_bytes,frames,stored_bytes,wall_ms,cpu_ms",flush=True)
        for rnd in range(-1,args.rounds):
            for mode,fn in ([("cpu",cpu),("gpu",gpu)] if rnd%2==0 else [("gpu",gpu),("cpu",cpu)]):
                t=time.perf_counter();c=time.process_time()
                result=fn()
                wall=(time.perf_counter()-t)*1000;cpu_ms=(time.process_time()-c)*1000
                verify(frames,result)
                stored=sum(min(len(v),len(f))+8 for v,f in zip(frames,result))+32*len(paths)
                if rnd>=0:print(f"{mode},{args.capacity},{args.stride},{args.segment},{args.history},{args.hash_bits},{int(args.local)},{int(args.split)},{int(args.parallel_layout)},{int(args.huffman)},{int(args.reuse_huf)},{int(args.two_hashes)},{int(args.repeat_offsets)},{int(args.open_hash)},{int(args.adaptive_huffman)},{int(args.long_hash)},{int(args.recent_match)},{args.position_banks},{args.hash_probes},{int(args.adaptive_fse)},{args.ordered_buckets},{int(args.predecessor)},{args.pred_bits},{args.pred_limit},{int(args.pred_local)},{args.pred_sort},{int(args.pred_tagged)},{args.temporal},{args.pred_separate},{int(args.pred_vector)},{args.host_mode},{int(args.alias_scratch)},{args.parallel_pack},{rnd},{raw},{len(frames)},{stored},{wall:.6f},{cpu_ms:.6f}",flush=True)
    finally:
        encoder.close()
if __name__=="__main__":main()
