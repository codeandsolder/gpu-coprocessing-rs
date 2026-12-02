"""Matched resident + pinned-host diagnostic for nvCOMP 5.3 (trusted input).
Requires 64-bit Linux CUDA driver ABI; all input/output is checked. No compiler."""
import ctypes as c, pathlib, time, statistics, csv, sys, hashlib, struct
P=c.c_void_p; U=c.c_uint64; Z=c.c_size_t; I=c.c_int
libpath,payload_path,outdir=sys.argv[1:4]
outdir=pathlib.Path(outdir);outdir.mkdir(exist_ok=True)
payload=pathlib.Path(payload_path).read_bytes()
assert hashlib.sha256(payload).hexdigest()=='d610f02802a4b90cfd3c2e72c47a284828f29ed6d710260c0981cc1044ad3999'
driver=c.CDLL('libcuda.so.1');nv=c.CDLL(libpath)
def fn(lib,name,types):
    f=getattr(lib,name);f.argtypes=types;f.restype=I;return f
def check(v):
    if v!=0:raise RuntimeError('status '+str(v))
init=fn(driver,'cuInit',[c.c_uint])
get=fn(driver,'cuDeviceGet',[c.POINTER(I),I])
retain=fn(driver,'cuDevicePrimaryCtxRetain',[c.POINTER(P),I])
current=fn(driver,'cuCtxSetCurrent',[P])
sc=fn(driver,'cuStreamCreate',[c.POINTER(P),c.c_uint])
sync=fn(driver,'cuStreamSynchronize',[P])
ec=fn(driver,'cuEventCreate',[c.POINTER(P),c.c_uint])
er=fn(driver,'cuEventRecord',[P,P])
es=fn(driver,'cuEventSynchronize',[P])
et=fn(driver,'cuEventElapsedTime',[c.POINTER(c.c_float),P,P])
alloc=fn(driver,'cuMemAlloc_v2',[c.POINTER(U),Z]);free=fn(driver,'cuMemFree_v2',[U])
ha=fn(driver,'cuMemHostAlloc',[c.POINTER(P),Z,c.c_uint]);hf=fn(driver,'cuMemFreeHost',[P])
h2d=fn(driver,'cuMemcpyHtoDAsync_v2',[U,P,Z,P])
d2h=fn(driver,'cuMemcpyDtoHAsync_v2',[P,U,Z,P])
class Attr(c.Structure):_fields_=[('order',I),('src',I*2),('dst',I*2),('flags',c.c_uint)]
batch=fn(driver,'cuMemcpyBatchAsync_v2',[c.POINTER(U),c.POINTER(U),c.POINTER(Z),Z,c.POINTER(Attr),c.POINTER(Z),Z,P])
class Opt(c.Structure):_fields_=[('algorithm',I),('reserved',c.c_char*60)]
class Alignment(c.Structure):_fields_=[('input',Z),('output',Z),('temp',Z)]
check(init(0));dev=I();check(get(c.byref(dev),0));ctx=P();check(retain(c.byref(ctx),dev));check(current(ctx));stream=P();check(sc(c.byref(stream),1))
events=[P() for _ in range(2)]
for e in events:check(ec(c.byref(e),1))
def gpu():
    t=c.c_float();check(et(c.byref(t),*events));return t.value
def da(n):
    p=U();check(alloc(c.byref(p),max(n,1)));return p.value
def pin(n):
    p=P();check(ha(c.byref(p),n,0));return p.value
def copyplan(dst,src,lengths):
    count=len(dst)
    d=(U*count)(*dst);s=(U*count)(*src);n=(Z*count)(*lengths)
    attr=Attr(1,(I*2)(0,0),(I*2)(0,0),0);first=Z(0)
    def submit():check(batch(d,s,n,count,c.byref(attr),c.byref(first),1,stream))
    return submit
def measure(f,repeats=8):
    for _ in range(2):f()
    check(sync(stream));rows=[]
    for _ in range(3):
        check(er(events[0],stream));t=time.perf_counter_ns()
        for _ in range(repeats):f()
        us=(time.perf_counter_ns()-t)/(1000*repeats)
        check(er(events[1],stream));check(es(events[1]))
        rows.append((gpu()/repeats,us))
    return [statistics.median(x) for x in zip(*rows)]
def wallmeasure(f):
    for _ in range(2):f()
    rows=[]
    for _ in range(7):
        t=time.perf_counter_ns();cp=time.process_time_ns();f()
        rows.append(((time.perf_counter_ns()-t)/1e6,(time.process_time_ns()-cp)/1e6))
    return [statistics.median(x) for x in zip(*rows)]
zstd=c.CDLL('libzstd.so.1');zstd.ZSTD_decompress.argtypes=[P,Z,P,Z];zstd.ZSTD_decompress.restype=Z
lz4=c.CDLL('liblz4.so.1');lz4.LZ4_decompress_safe.argtypes=[P,P,I,I];lz4.LZ4_decompress_safe.restype=I
print('codec,level,frame,count,raw_bytes,wire_bytes,enc_scratch,dec_scratch,enc_gpu_ms,dec_gpu_ms,enc_submit_us,dec_submit_us,enc_wall_ms,dec_wall_ms,enc_cpu_ms,dec_cpu_ms',flush=True)
profiles=[('Zstd',0,n) for n in (8192,16384,32768,65536,262144)]+[('Gdeflate',n,65536) for n in (0,1,2,4,5)]+[('LZ4',0,n) for n in (16384,65536,262144)]
for codec,level,chunk in profiles:
    raw_bytes=len(payload);count=raw_bytes//chunk
    assert raw_bytes==count*chunk
    prefix='nvcompBatched'+codec
    opt=Opt(level);dopt=Opt(0)
    b=Z();ct=Z();dd=Z();ca=Alignment();de=Alignment()
    try:
        check(fn(nv,prefix+'CompressGetRequiredAlignments',[Opt,c.POINTER(Alignment)])(opt,c.byref(ca)))
        check(fn(nv,prefix+'DecompressGetRequiredAlignments',[Opt,c.POINTER(Alignment)])(dopt,c.byref(de)))
        check(fn(nv,prefix+'CompressGetMaxOutputChunkSize',[Z,Opt,c.POINTER(Z)])(chunk,opt,c.byref(b)))
        check(fn(nv,prefix+'CompressGetTempSizeAsync',[Z,Z,Opt,c.POINTER(Z),Z])(count,chunk,opt,c.byref(ct),raw_bytes))
        check(fn(nv,prefix+'DecompressGetTempSizeAsync',[Z,Z,Opt,c.POINTER(Z),Z])(count,chunk,dopt,c.byref(dd),raw_bytes))
    except RuntimeError as err:
        print(codec,level,chunk,'QUERY_FAILED',str(err),file=sys.stderr,flush=True);continue
    comp=fn(nv,prefix+'CompressAsync',[P,P,Z,Z,P,Z,P,P,Opt,P,P])
    dec=fn(nv,prefix+'DecompressAsync',[P,P,P,P,Z,P,Z,P,Opt,P,P])
    align=max(16,ca.output,de.input);stride=(b.value+align-1)//align*align
    assert chunk%max(ca.input,de.output)==0 and max(ca.temp,de.temp)<=256
    ds=(dd.value*3+1)//2 if codec=='Zstd' else dd.value
    host=pin(raw_bytes);meta=pin(count*44);out=pin(count*stride);plain_out=pin(raw_bytes)
    raw=da(raw_bytes);encoded=da(count*stride);scratch=da(max(ct.value,ds,1));desc=da(count*44);decoded=da(raw_bytes)
    c.memmove(host,payload,raw_bytes)
    for i in range(count):
        U.from_address(meta+8*i).value=raw+chunk*i
        U.from_address(meta+8*(count+i)).value=encoded+stride*i
        Z.from_address(meta+8*(2*count+i)).value=chunk
    check(h2d(raw,host,raw_bytes,stream));check(h2d(desc,meta,count*24,stream));check(sync(stream))
    def encode():check(comp(desc,desc+16*count,chunk,count,scratch,ct.value,desc+8*count,desc+24*count,opt,desc+40*count,stream))
    enc_ms,enc_submit=measure(encode)
    check(d2h(meta+24*count,desc+24*count,20*count,stream));check(d2h(out,encoded,count*stride,stream));check(sync(stream))
    lengths=[Z.from_address(meta+24*count+8*i).value for i in range(count)]
    assert all(0<n<=b.value for n in lengths),(codec,level,'sizes')
    assert all(I.from_address(meta+40*count+4*i).value==0 for i in range(count)),(codec,level,'status')
    if codec in ('Zstd','LZ4'):
        buf=c.create_string_buffer(chunk)
        for i,n in enumerate(lengths):
            got=zstd.ZSTD_decompress(buf,chunk,out+i*stride,n) if codec=='Zstd' else lz4.LZ4_decompress_safe(out+i*stride,buf,n,chunk)
            assert got==chunk and buf.raw==payload[i*chunk:(i+1)*chunk],(codec,level,'independent decode')
    if codec=='Gdeflate':
        # Bare vendor GDeflate tiles wrapped with DirectStorage 1.0 header;
        # independent vkdeflate CPU/GPU verification follows separately.
        tiles=[c.string_at(out+i*stride,n) for i,n in enumerate(lengths)]
        offsets=[lengths[-1]];offset=0
        for n in lengths[:-1]:offset+=n;offsets.append(offset)
        (outdir/f'gdeflate-{level}.gdz').write_bytes(struct.pack('<BBHI',4,251,count,1)+struct.pack('<'+'I'*count,*offsets)+b''.join(tiles))
    download=copyplan([out+i*stride for i in range(count)],[encoded+i*stride for i in range(count)],lengths)
    def encode_wall():
        check(h2d(raw,host,raw_bytes,stream));encode()
        check(d2h(meta+24*count,desc+24*count,20*count,stream));check(sync(stream))
        download();check(sync(stream))
    enc_wall,enc_cpu=wallmeasure(encode_wall)
    for i in range(count):U.from_address(meta+8*i).value=decoded+chunk*i
    check(h2d(desc,meta,8*count,stream));check(sync(stream))
    def decode():check(dec(desc+8*count,desc+24*count,desc+16*count,desc+32*count,count,scratch,ds,desc,dopt,desc+40*count,stream))
    dec_ms,dec_submit=measure(decode)
    check(d2h(plain_out,decoded,raw_bytes,stream));check(d2h(meta+32*count,desc+32*count,12*count,stream));check(sync(stream))
    assert c.string_at(plain_out,raw_bytes)==payload,(codec,level,'roundtrip')
    assert all(Z.from_address(meta+32*count+8*i).value==chunk for i in range(count))
    assert all(I.from_address(meta+40*count+4*i).value==0 for i in range(count))
    upload=copyplan([encoded+i*stride for i in range(count)],[out+i*stride for i in range(count)],lengths)
    def decode_wall():
        upload();decode();check(d2h(plain_out,decoded,raw_bytes,stream))
        check(d2h(meta+32*count,desc+32*count,12*count,stream));check(sync(stream))
    dec_wall,dec_cpu=wallmeasure(decode_wall)
    assert c.string_at(plain_out,raw_bytes)==payload
    print(codec,level,chunk,count,raw_bytes,sum(min(chunk,n)+8 for n in lengths),ct.value,ds,*[round(x,5) for x in (enc_ms,dec_ms,enc_submit,dec_submit,enc_wall,dec_wall,enc_cpu,dec_cpu)],sep=',',flush=True)
    for p in (host,meta,out,plain_out):check(hf(p))
    for p in (raw,encoded,scratch,desc,decoded):check(free(p))
