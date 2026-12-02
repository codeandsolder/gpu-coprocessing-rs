"""GPU output packing vs exact scatter vs padded DMA, same trusted Zstd input.
Diagnostic only. Uses native CUDA driver and NVRTC; all profiles independently verified."""
from pathlib import Path
import threading
prior=Path(__file__).resolve().parent
exec((prior/'compare.py').read_text().split("zstd=c.CDLL")[0])
zstd=c.CDLL('libzstd.so.1')
zstd.ZSTD_decompress.argtypes=[P,Z,P,Z];zstd.ZSTD_decompress.restype=Z
src=b'''
extern "C" __global__ void prefix(const unsigned long long *sizes, unsigned long long *offsets, unsigned int count, unsigned long long bound) {
    __shared__ unsigned long long sums[256];
    unsigned int lane=threadIdx.x, per=(count+255)/256;
    unsigned int begin=lane*per, end=min(begin+per,count);
    unsigned long long n=0;
    for(unsigned int i=begin;i<end;i++){
        unsigned long long x=sizes[i];
        if(x>0 && x<=bound) n+=(x+15)&~15ull;
    }
    sums[lane]=n; __syncthreads();
    if(lane==0){
        unsigned long long x=0;
        for(unsigned int i=0;i<256;i++){unsigned long long y=sums[i];sums[i]=x;x+=y;}
        offsets[count]=x;
    }
    __syncthreads();
    n=sums[lane];
    for(unsigned int i=begin;i<end;i++){
        offsets[i]=n;
        unsigned long long x=sizes[i];
        if(x>0 && x<=bound) n+=(x+15)&~15ull;
    }
}
extern "C" __global__ void pack(const unsigned char *source, unsigned char *dest, const unsigned long long *sizes, const unsigned long long *offsets, unsigned int count, unsigned long long stride, unsigned long long bound) {
    unsigned int i=blockIdx.x;
    if(i>=count) return;
    unsigned long long n=sizes[i];
    if(n==0||n>bound) return;
    const unsigned char *a=source+i*stride; unsigned char *b=dest+offsets[i];
    unsigned long long words=n/16;
    for(unsigned long long j=threadIdx.x;j<words;j+=blockDim.x)
        ((uint4*)b)[j]=((const uint4*)a)[j];
    unsigned int tail=n%16;
    if(threadIdx.x<16 && tail){
        b[words*16+threadIdx.x]=threadIdx.x<tail?a[words*16+threadIdx.x]:0;
    }
}
'''
rtc=c.CDLL('libnvrtc.so.13')
rtc_create=fn(rtc,'nvrtcCreateProgram',[c.POINTER(P),c.c_char_p,c.c_char_p,I,P,P])
rtc_compile=fn(rtc,'nvrtcCompileProgram',[P,I,c.POINTER(c.c_char_p)])
rtc_size=fn(rtc,'nvrtcGetCUBINSize',[P,c.POINTER(Z)])
rtc_code=fn(rtc,'nvrtcGetCUBIN',[P,P])
rtc_log_size=fn(rtc,'nvrtcGetProgramLogSize',[P,c.POINTER(Z)])
rtc_log=fn(rtc,'nvrtcGetProgramLog',[P,P])
rtc_destroy=fn(rtc,'nvrtcDestroyProgram',[c.POINTER(P)])
attr=fn(driver,'cuDeviceGetAttribute',[c.POINTER(I),I,I])
major=I();minor=I();check(attr(c.byref(major),75,dev));check(attr(c.byref(minor),76,dev))
arch=f'--gpu-architecture=sm_{major.value}{minor.value}'.encode()
program=P();check(rtc_create(c.byref(program),src,b'pack.cu',0,None,None))
result=rtc_compile(program,1,(c.c_char_p*1)(arch))
if result!=0:
    n=Z();check(rtc_log_size(program,c.byref(n)));log=c.create_string_buffer(n.value);check(rtc_log(program,log));raise RuntimeError(log.value)
n=Z();check(rtc_size(program,c.byref(n)));binary=c.create_string_buffer(n.value);check(rtc_code(program,binary));check(rtc_destroy(c.byref(program)))
module=P();check(fn(driver,'cuModuleLoadData',[c.POINTER(P),P])(c.byref(module),binary))
get_fn=fn(driver,'cuModuleGetFunction',[c.POINTER(P),P,c.c_char_p]);prefix=P();pack=P()
check(get_fn(c.byref(prefix),module,b'prefix'));check(get_fn(c.byref(pack),module,b'pack'))
launch=fn(driver,'cuLaunchKernel',[P,c.c_uint,c.c_uint,c.c_uint,c.c_uint,c.c_uint,c.c_uint,c.c_uint,P,c.POINTER(P),P])
def kernel(f,grid,block,*args):
    ptrs=(P*len(args))(*(c.addressof(a) for a in args))
    check(launch(f,grid,1,1,block,1,1,0,stream,ptrs,None))
cbtype=c.CFUNCTYPE(None,P);done=threading.Event()
@cbtype
def callback(_):done.set()
hostfn=fn(driver,'cuLaunchHostFunc',[P,cbtype,P])
query=fn(driver,'cuEventQuery',[P])
def wait():
    done.clear();check(er(events[1],stream));check(hostfn(stream,callback,None))
    if not done.wait(timeout=10):check(sync(stream));raise RuntimeError('callback timed out')
    check(query(events[1]))
prefix_name='nvcompBatchedZstd'
bound=fn(nv,prefix_name+'CompressGetMaxOutputChunkSize',[Z,Opt,c.POINTER(Z)])
tmp=fn(nv,prefix_name+'CompressGetTempSizeAsync',[Z,Z,Opt,c.POINTER(Z),Z])
comp=fn(nv,prefix_name+'CompressAsync',[P,P,Z,Z,P,Z,P,P,Opt,P,P])
print('frame,count,codec_bytes,packed_bytes,padded_bytes,pack_gpu_ms,scatter_wall_ms,scatter_cpu_ms,packed_wall_ms,packed_cpu_ms,padded_wall_ms,padded_cpu_ms',flush=True)
for chunk in (8192,32768,65536,262144):
    raw_bytes=len(payload);count=raw_bytes//chunk
    b=Z();t=Z();check(bound(chunk,Opt(),c.byref(b)));check(tmp(count,chunk,Opt(),c.byref(t),raw_bytes));stride=(b.value+15)//16*16
    host=pin(raw_bytes);meta=pin(count*44);output=pin(count*stride);host_offsets=pin((count+1)*8)
    raw=da(raw_bytes);encoded=da(count*stride);scratch=da(t.value);desc=da(count*44);packed=da(count*stride);offsets=da((count+1)*8)
    c.memmove(host,payload,raw_bytes)
    for i in range(count):
        U.from_address(meta+8*i).value=raw+chunk*i
        U.from_address(meta+8*(count+i)).value=encoded+stride*i
        Z.from_address(meta+8*(2*count+i)).value=chunk
    check(h2d(desc,meta,count*24,stream));check(sync(stream))
    def encode():
        check(comp(desc,desc+16*count,chunk,count,scratch,t.value,desc+8*count,desc+24*count,Opt(),desc+40*count,stream))
    def pack_output():
        kernel(prefix,1,256,U(desc+24*count),U(offsets),c.c_uint(count),U(b.value))
        kernel(pack,count,128,U(encoded),U(packed),U(desc+24*count),U(offsets),c.c_uint(count),U(stride),U(b.value))
    def metadata():
        check(d2h(meta+24*count,desc+24*count,count*20,stream))
    check(h2d(raw,host,raw_bytes,stream));encode();metadata();wait()
    lengths=[Z.from_address(meta+24*count+8*i).value for i in range(count)]
    assert all(0<n<=b.value for n in lengths)
    assert all(I.from_address(meta+40*count+4*i).value==0 for i in range(count))
    scatter=copyplan([output+i*stride for i in range(count)],[encoded+i*stride for i in range(count)],lengths)
    def launch_encode():
        check(h2d(raw,host,raw_bytes,stream));encode()
    def exact():
        launch_encode();metadata();wait();scatter();wait()
    def compact():
        launch_encode();pack_output();metadata()
        check(d2h(host_offsets,offsets,(count+1)*8,stream));wait()
        total=U.from_address(host_offsets+count*8).value;assert 0<total<=count*stride
        check(d2h(output,packed,total,stream));wait()
    def padded():
        launch_encode();metadata();check(d2h(output,encoded,count*stride,stream));wait()
    pack_gpu,_=measure(pack_output)
    stats=[]
    for f in (exact,compact,padded):
        wall,cpu=wallmeasure(f);stats += [wall,cpu]
        assert all(Z.from_address(meta+24*count+8*i).value==n for i,n in enumerate(lengths))
        assert all(I.from_address(meta+40*count+4*i).value==0 for i in range(count))
        buf=c.create_string_buffer(chunk)
        for i,n in enumerate(lengths):
            off=U.from_address(host_offsets+8*i).value if f==compact else i*stride
            assert off+n<=count*stride
            got=zstd.ZSTD_decompress(buf,chunk,output+off,n)
            assert got==chunk and buf.raw==payload[i*chunk:(i+1)*chunk]
    total=U.from_address(host_offsets+count*8).value
    print(chunk,count,sum(lengths),total,count*stride,*[round(x,5) for x in [pack_gpu,*stats]],sep=',',flush=True)
    for p in (host,meta,output,host_offsets):check(hf(p))
    for p in (raw,encoded,scratch,desc,packed,offsets):check(free(p))
