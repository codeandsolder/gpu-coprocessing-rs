"""Decode CPU-produced standard Zstd frames on RTX3080, with packed DMA."""
from pathlib import Path
import json
prior=Path(__file__).resolve().parent
exec((prior/'compare.py').read_text().split("zstd=c.CDLL")[0])
z=c.CDLL('libzstd.so.1')
def typed(name,args,ret):
    f=getattr(z,name);f.argtypes=args;f.restype=ret;return f
zc=typed('ZSTD_createCCtx',[],P)();zd=typed('ZSTD_createDCtx',[],P)()
zb=typed('ZSTD_compressBound',[Z],Z)
ze=typed('ZSTD_compressCCtx',[P,P,Z,P,Z,I],Z)
zx=typed('ZSTD_decompressDCtx',[P,P,Z,P,Z],Z)
manifest=sorted(json.loads(Path(payload_path).with_name('manifest.json').read_text()),key=lambda x:x['id'])
objects=[];off=0
for row in manifest:
    if off==len(payload):break
    b=payload[off:off+row['size']];off+=len(b)
    if len(b)==row['size']:assert hashlib.sha256(b).hexdigest()==row['sha256']
    objects.append(b)
assert off==len(payload)
align=Alignment()
check(fn(nv,'nvcompBatchedZstdDecompressGetRequiredAlignments',[Opt,c.POINTER(Alignment)])(Opt(),c.byref(align)))
tmp=fn(nv,'nvcompBatchedZstdDecompressGetTempSizeAsync',[Z,Z,Opt,c.POINTER(Z),Z])
dec=fn(nv,'nvcompBatchedZstdDecompressAsync',[P,P,P,P,Z,P,Z,P,Opt,P,P])
def aligned(n,a):return (n+a-1)//a*a
print('frame,level,count,wire_bytes,packed_input,packed_output,scratch,encode_wall_ms,encode_cpu_ms,cpu_decode_wall_ms,cpu_decode_cpu_ms,gpu_resident_ms,gpu_wall_ms,gpu_cpu_ms',flush=True)
for chunk,level in [(32768,6),(65536,6)]:
    frames=[b[i:i+chunk] for b in objects for i in range(0,len(b),chunk)]
    count=len(frames)
    bound=zb(chunk);dst=c.create_string_buffer(bound)
    def encode():
        out=[]
        for frame in frames:
            n=ze(zc,dst,bound,frame,len(frame),level);assert 0<n<=bound
            out.append(dst.raw[:n])
        return out
    enc_rows=[]
    for _ in range(3 if level<15 else 2):
        t=time.perf_counter_ns();cp=time.thread_time_ns();coded=encode()
        enc_rows.append(((time.perf_counter_ns()-t)/1e6,(time.thread_time_ns()-cp)/1e6))
    enc_wall,enc_cpu=[statistics.median(v) for v in zip(*enc_rows)]
    wire=sum(min(len(b),len(f))+8 for b,f in zip(coded,frames))+32*len(objects)
    inputs=[];outputs=[];data=bytearray();outlen=0
    for b,f in zip(coded,frames):
        start=aligned(len(data),max(16,align.input))
        data+=b'\0'*(start-len(data));inputs.append(start);data+=b
        outlen=aligned(outlen,max(16,align.output));outputs.append(outlen);outlen+=len(f)
    h_in=pin(len(data));h_out=pin(outlen);h_meta=pin(count*44)
    d_in=da(len(data));d_out=da(outlen);d_meta=da(count*44)
    need=Z();check(tmp(count,chunk,Opt(),c.byref(need),len(payload)))
    ds=(need.value*3+1)//2;d_scratch=da(max(ds,1))
    c.memmove(h_in,bytes(data),len(data))
    for i,(b,f) in enumerate(zip(coded,frames)):
        U.from_address(h_meta+8*i).value=d_in+inputs[i]
        Z.from_address(h_meta+8*(count+i)).value=len(b)
        Z.from_address(h_meta+8*(2*count+i)).value=len(f)
        U.from_address(h_meta+8*(3*count+i)).value=d_out+outputs[i]
    check(h2d(d_meta,h_meta,count*32,stream))
    check(h2d(d_in,h_in,len(data),stream));check(sync(stream))
    def gpu_decode():
        check(dec(d_meta,d_meta+8*count,d_meta+16*count,d_meta+32*count,count,d_scratch,ds,d_meta+24*count,Opt(),d_meta+40*count,stream))
    def verify():
        assert all(Z.from_address(h_meta+32*count+8*i).value==len(f) and I.from_address(h_meta+40*count+4*i).value==0 for i,f in enumerate(frames))
        assert all(c.string_at(h_out+outputs[i],len(f))==f for i,f in enumerate(frames))
    resident,_=measure(gpu_decode)
    def complete():
        check(h2d(d_in,h_in,len(data),stream));gpu_decode()
        check(d2h(h_out,d_out,outlen,stream));check(d2h(h_meta+32*count,d_meta+32*count,12*count,stream))
        check(er(events[1],stream));check(es(events[1]))
    gpu_wall,gpu_cpu=wallmeasure(complete)
    verify()
    import threading
    q=fn(driver,'cuEventQuery',[P])
    cbtype=c.CFUNCTYPE(None,P)
    done=threading.Event()
    @cbtype
    def callback(_):done.set()
    launch=fn(driver,'cuLaunchHostFunc',[P,cbtype,P])
    def submit():
        check(h2d(d_in,h_in,len(data),stream));gpu_decode()
        check(d2h(h_out,d_out,outlen,stream))
        check(d2h(h_meta+32*count,d_meta+32*count,12*count,stream))
    def event_wait():
        submit();check(er(events[1],stream));check(es(events[1]))
    def sleeping_query():
        submit();check(er(events[1],stream))
        time.sleep(0.003)
        while True:
            result=q(events[1])
            if result==0:break
            if result!=600:check(result)
            time.sleep(0.00025)
    def host_callback():
        done.clear();submit()
        result=launch(stream,callback,None)
        if result!=0:
            check(sync(stream));check(result)
        if not done.wait(timeout=10):
            check(sync(stream))
            raise RuntimeError("callback timeout")
    print("wait strategy,frame,wall_ms,process_cpu_ms,caller_cpu_ms",file=sys.stderr,flush=True)
    for name,f in [("event",event_wait),("sleep_query",sleeping_query),("callback",host_callback)]:
        try:
            f();rows=[]
            for _ in range(9):
                t=time.perf_counter_ns();cp=time.process_time_ns();th=time.thread_time_ns()
                f()
                rows.append(((time.perf_counter_ns()-t)/1e6,(time.process_time_ns()-cp)/1e6,(time.thread_time_ns()-th)/1e6))
            verify()
            print(name,chunk,*[round(statistics.median(v),5) for v in zip(*rows)],sep=",",file=sys.stderr,flush=True)
        except RuntimeError as err:
            print(name,chunk,"FAILED",err,file=sys.stderr,flush=True)
    def cpu_decode():
        for i,(b,f) in enumerate(zip(coded,frames)):
            n=zx(zd,h_out+outputs[i],len(f),h_in+inputs[i],len(b));assert n==len(f)
    cpu_wall,cpu_cpu=wallmeasure(cpu_decode)
    assert all(c.string_at(h_out+outputs[i],len(f))==f for i,f in enumerate(frames))
    print(chunk,level,count,wire,len(data),outlen,ds,*[round(x,5) for x in (enc_wall,enc_cpu,cpu_wall,cpu_cpu,resident,gpu_wall,gpu_cpu)],sep=',',flush=True)
    for ptr in (h_in,h_out,h_meta):check(hf(ptr))
    for ptr in (d_in,d_out,d_meta,d_scratch):check(free(ptr))
typed('ZSTD_freeCCtx',[P],Z)(zc);typed('ZSTD_freeDCtx',[P],Z)(zd)
