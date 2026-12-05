"""Coarse-grained OpenCL SVM ownership/visibility probe, no explicit upload."""
import ctypes as C
import time
import statistics
from runtime import Runtime,P,U,I,N,L,cl,bind,check,finish,set_arg

alloc=bind(cl,"clSVMAlloc",P,P,L,N,U)
free=bind(cl,"clSVMFree",None,P,P)
map_svm=bind(cl,"clEnqueueSVMMap",I,P,U,L,P,N,U,P,P)
unmap_svm=bind(cl,"clEnqueueSVMUnmap",I,P,P,U,P,P)
set_svm=bind(cl,"clSetKernelArgSVMPointer",I,P,U,P)
nd=bind(cl,"clEnqueueNDRangeKernel",I,P,P,U,P,P,P,U,P,P)

def main():
    size=32*1024*1024
    words=size//4
    r=Runtime()
    addr=None
    try:
        addr=alloc(r.ctx,1,size,0)
        if not addr:raise RuntimeError("clSVMAlloc failed")
        p=r.program("""__kernel void change(__global uint *p,uint n){
          uint i=get_global_id(0);if(i<n)p[i]^=0x5a5a5a5au;
        }""")
        k=r.kernel(p,"change")
        check(set_svm(k,0,addr))
        count=U(words)
        check(set_arg(k,1,C.sizeof(count),C.byref(count)))
        glob=N(words);loc=N(128)
        rows=[]
        for i in range(6):
            check(map_svm(r.q,1,2,addr,size,0,None,None))
            C.memset(addr,0xa5,size)
            t=time.perf_counter()
            check(unmap_svm(r.q,addr,0,None,None))
            check(nd(r.q,k,1,None,C.byref(glob),C.byref(loc),0,None,None))
            check(map_svm(r.q,1,1,addr,size,0,None,None))
            ms=(time.perf_counter()-t)*1000
            assert C.string_at(addr,size)==b'\xff'*size
            check(unmap_svm(r.q,addr,0,None,None))
            if i:rows.append(ms)
        print(f"svm_bytes={size} verified_rounds=6 median_unmap_kernel_map_ms={statistics.median(rows):.3f}")
        print("explicit_write_buffer_calls=0 explicit_read_buffer_calls=0")
    finally:
        check(finish(r.q))
        if addr:free(r.ctx,addr)
        r.close()
if __name__=="__main__":main()
