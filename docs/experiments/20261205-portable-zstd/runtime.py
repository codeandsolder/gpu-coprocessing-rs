"""OpenCL 1.2 benchmark runtime and independent libzstd reference."""
import ctypes as C
import mmap
import sys
import time
from pathlib import Path

P = C.c_void_p
U = C.c_uint32
I = C.c_int32
N = C.c_size_t
L = C.c_uint64
CHUNK = 262144
SUB = 32768
SLICES = 8
cl = C.CDLL("libOpenCL.so.1")
z = C.CDLL("libzstd.so.1")

def bind(lib, name, result, *args):
    f = getattr(lib, name)
    f.restype = result
    f.argtypes = args
    return f

platforms = bind(cl, "clGetPlatformIDs", I, U, P, P)
devices = bind(cl, "clGetDeviceIDs", I, P, L, U, P, P)
info = bind(cl, "clGetDeviceInfo", I, P, U, N, P, P)
create_context = bind(cl, "clCreateContext", P, P, U, P, P, P, P)
create_queue = bind(cl, "clCreateCommandQueue", P, P, P, L, P)
create_program = bind(cl, "clCreateProgramWithSource", P, P, U, P, P, P)
build = bind(cl, "clBuildProgram", I, P, U, P, C.c_char_p, P, P)
build_info = bind(cl, "clGetProgramBuildInfo", I, P, P, U, N, P, P)
create_kernel = bind(cl, "clCreateKernel", P, P, C.c_char_p, P)
create_buffer = bind(cl, "clCreateBuffer", P, P, L, N, P, P)
create_subbuffer = bind(cl, "clCreateSubBuffer", P, P, L, U, P, P)
set_arg = bind(cl, "clSetKernelArg", I, P, U, N, P)
ndrange = bind(cl, "clEnqueueNDRangeKernel", I, P, P, U, P, P, P, U, P, P)
write = bind(cl, "clEnqueueWriteBuffer", I, P, P, U, N, N, P, U, P, P)
read = bind(cl, "clEnqueueReadBuffer", I, P, P, U, N, N, P, U, P, P)
mapping = bind(cl, "clEnqueueMapBuffer", P, P, P, U, L, N, N, U, P, P, P)
unmap = bind(cl, "clEnqueueUnmapMemObject", I, P, P, P, U, P, P)
finish = bind(cl, "clFinish", I, P)
event_info = bind(cl, "clGetEventProfilingInfo", I, P, U, N, P, P)
release_event = bind(cl, "clReleaseEvent", I, P)
release_mem = bind(cl, "clReleaseMemObject", I, P)
release_kernel = bind(cl, "clReleaseKernel", I, P)
release_program = bind(cl, "clReleaseProgram", I, P)
release_queue = bind(cl, "clReleaseCommandQueue", I, P)
release_context = bind(cl, "clReleaseContext", I, P)
compress = bind(z, "ZSTD_compress", N, P, N, P, N, I)
decompress = bind(z, "ZSTD_decompress", N, P, N, P, N)
bound = bind(z, "ZSTD_compressBound", N, N)
iserr = bind(z, "ZSTD_isError", U, N)
errname = bind(z, "ZSTD_getErrorName", C.c_char_p, N)
newctx = bind(z, "ZSTD_createCCtx", P)
freectx = bind(z, "ZSTD_freeCCtx", N, P)
reset = bind(z, "ZSTD_CCtx_reset", N, P, U)
param = bind(z, "ZSTD_CCtx_setParameter", N, P, I, I)
sequences = bind(z, "ZSTD_compressSequences", N, P, P, N, P, N, P, N)

def check(code):
    if code != 0:
        raise RuntimeError(f"OpenCL error {code}")

def zcheck(code):
    if iserr(code):
        raise RuntimeError(errname(code).decode())
    return code

def ptr(buf):
    if isinstance(buf, bytes):
        return C.cast(C.c_char_p(buf), P)
    return C.cast(buf, P)

class Runtime:
    def __init__(self,profile=False):
        self.profile=profile
        self.events=[]
        self.kernel_names={}
        self.timings={}
        count = U()
        check(platforms(0, None, C.byref(count)))
        ps = (P * count.value)()
        check(platforms(count, ps, None))
        for p in ps:
            ds = (P * 32)()
            n = U()
            if devices(p, 4, len(ds), ds, C.byref(n)) == 0 and n.value:
                self.device = P(ds[0])
                break
        else:
            raise RuntimeError("no OpenCL GPU")
        name = C.create_string_buffer(1024)
        check(info(self.device, 0x102B, len(name), name, None))
        print("OpenCL device:", name.value.decode(), file=sys.stderr)
        err = I()
        self.ctx = create_context(None, 1, C.byref(self.device), None, None, C.byref(err))
        check(err.value)
        self.q = create_queue(self.ctx, self.device, 2 if profile else 0, C.byref(err))
        check(err.value)
        self.allocations = []
        self.reserved_bytes = 0
        self.kernels = []
        self.programs = []

    def program(self, source):
        data = source.encode()
        src = C.c_char_p(data)
        size = N(len(data))
        err = I()
        p = create_program(self.ctx, 1, C.byref(src), C.byref(size), C.byref(err))
        check(err.value)
        self.programs.append(p)
        rc = build(p, 1, C.byref(self.device), b"-cl-std=CL1.2", None, None)
        if rc:
            n = N()
            check(build_info(p, self.device, 0x1183, 0, None, C.byref(n)))
            log = C.create_string_buffer(n.value)
            check(build_info(p, self.device, 0x1183, n, log, None))
            raise RuntimeError(log.value.decode())
        return p

    def kernel(self, program, name):
        err = I()
        k = create_kernel(program, name.encode(), C.byref(err))
        check(err.value)
        self.kernels.append(k)
        self.kernel_names[k]=name
        return k

    def buffer(self, size, flags=1, host=None):
        err = I()
        b = create_buffer(self.ctx, flags, size, host, C.byref(err))
        check(err.value)
        self.allocations.append(b)
        self.reserved_bytes+=size
        return b

    def subbuffer(self, parent, offset, size):
        region=(N*2)(offset,size)
        err=I()
        b=create_subbuffer(parent,1,0x1220,C.byref(region),C.byref(err))
        check(err.value)
        self.allocations.append(b)
        return b

    def alignment(self):
        bits=U()
        check(info(self.device,0x1019,C.sizeof(bits),C.byref(bits),None))
        return max(1,(bits.value+7)//8)

    def run(self, kernel, groups, local, *args):
        for i, arg in enumerate(args):
            check(set_arg(kernel, i, C.sizeof(arg), C.byref(arg)))
        glob = N(groups * local)
        loc = N(local)
        event=P()
        check(ndrange(self.q, kernel, 1, None, C.byref(glob), C.byref(loc), 0, None, C.byref(event) if self.profile else None))
        if self.profile:self.events.append((self.kernel_names[kernel],event))

    def collect_profile(self):
        # Caller has completed a blocking read on the in-order queue.
        events,self.events=self.events,[]
        try:
            for name,event in events:
                start=L();end=L()
                check(event_info(event,0x1282,C.sizeof(start),C.byref(start),None))
                check(event_info(event,0x1283,C.sizeof(end),C.byref(end),None))
                self.timings[name]=self.timings.get(name,0)+(end.value-start.value)/1e6
        finally:
            for _,event in events:check(release_event(event))

    def put(self, b, data, size=None):
        check(write(self.q, b, 1, 0, len(data) if size is None else size,
                    ptr(data), 0, None, None))

    def get(self, b, data, size):
        if size:
            check(read(self.q, b, 1, 0, size, ptr(data), 0, None, None))

    def map(self, b, size, flags):
        err = I()
        p = mapping(self.q, b, 1, flags, 0, size, 0, None, None, C.byref(err))
        check(err.value)
        return p

    def unmap(self, b, p):
        check(unmap(self.q, b, p, 0, None, None))

    def close(self):
        check(finish(self.q))
        self.collect_profile()
        for k in self.kernels:
            check(release_kernel(k))
        for b in reversed(self.allocations):
            check(release_mem(b))
        for p in self.programs:
            check(release_program(p))
        check(release_queue(self.q))
        check(release_context(self.ctx))

