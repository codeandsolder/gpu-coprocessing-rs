"""Loopback transport with an explicit receiver-consumed acknowledgement.

No sender may release or overwrite imported output before the ack.
This is a local benchmark, not a production protocol.
"""
import ctypes as C
import errno
import fcntl
import os
import socket
import select
import struct
import threading
from contextlib import contextmanager
from runtime import P,N,I,bind

class Iovec(C.Structure):
    _fields_=[('base',P),('length',N)]

MAX_IOV=os.sysconf("SC_IOV_MAX")
libc=C.CDLL(None,use_errno=True)
vmsplice=bind(libc,'vmsplice',C.c_ssize_t,I,P,N,C.c_uint)

def receive_exact(sock,buf):
    with memoryview(buf) as v:
        offset=0
        while offset<len(v):
            n=sock.recv_into(v[offset:])
            if not n:raise EOFError('transport closed')
            offset+=n

class Transport:
    def __init__(self,capacity,method,protocol='tcp'):
        self.method=method
        self.received=bytearray(capacity)
        self.pipe=None
        if protocol=='unix':
            self.sender,self.receiver=socket.socketpair()
        else:
            with socket.socket() as listener:
                listener.bind(('127.0.0.1',0))
                listener.listen(1)
                self.sender=socket.create_connection(listener.getsockname())
                self.receiver,_=listener.accept()
            self.sender.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
            self.receiver.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
        self.zc_next=0;self.zc_calls=0;self.zc_copied=0
        if method=='zerocopy':
            if protocol!='tcp':raise ValueError('MSG_ZEROCOPY requires TCP here')
            self.sender.setsockopt(socket.SOL_SOCKET,60,1) # SO_ZEROCOPY
        if method=='vmsplice':
            self.pipe=os.pipe2(os.O_CLOEXEC)
            try:fcntl.fcntl(self.pipe[1],fcntl.F_SETPIPE_SZ,1024*1024)
            except OSError:pass
            self.pipe_size=fcntl.fcntl(self.pipe[1],fcntl.F_GETPIPE_SZ)
        self.failure=None
        self.worker=threading.Thread(target=self._receive)
        self.worker.start()

    def _receive(self):
        try:
            header=bytearray(8)
            while True:
                receive_exact(self.receiver,header)
                size=struct.unpack('<Q',header)[0]
                if not size:return
                if size>len(self.received):raise ValueError('oversize payload')
                with memoryview(self.received) as v:receive_exact(self.receiver,v[:size])
                self.receiver.sendall(b'K')
        except EOFError:
            pass
        except BaseException as e:
            self.failure=e
        finally:
            self.receiver.close()

    @staticmethod
    def _advance(ranges,n):
        while ranges and n>=ranges[0][1]:
            n-=ranges[0][1];ranges.pop(0)
        if n:
            base,size=ranges[0];ranges[0]=(base+n,size-n)

    def _splice_ranges(self,address,ranges):
        read_fd,write_fd=self.pipe
        remaining=list(ranges)
        while remaining:
            limit=self.pipe_size;items=[]
            for base,n in remaining[:MAX_IOV]:
                n=min(n,limit)
                items.append(Iovec(address+base,n));limit-=n
                if not limit:break
            vec=(Iovec*len(items))(*items)
            count=vmsplice(write_fd,vec,len(vec),0)
            if count<=0:raise OSError(C.get_errno(),'vmsplice')
            remain=count
            while remain:
                sent=os.splice(read_fd,self.sender.fileno(),remain)
                if sent<=0:raise IOError('short splice')
                remain-=sent
            self._advance(remaining,count)

    def _sendv(self,address,ranges,zc):
        remaining=list(ranges);first=self.zc_next;inflight=0
        while remaining:
            limit=1024*1024 if zc else sum(n for _,n in remaining)
            views=[]
            for base,n in remaining[:MAX_IOV]:
                n=min(n,limit)
                views.append(memoryview((C.c_ubyte*n).from_address(address+base)).cast('B'))
                limit-=n
                if not limit:break
            try:
                try:sent=self.sender.sendmsg(views,[],0x04000000 if zc else 0)
                except OSError as e:
                    if not (zc and e.errno==errno.ENOBUFS and inflight):raise
                    self._drain_zc(first,self.zc_next)
                    first=self.zc_next;inflight=0
                    continue
            finally:
                for v in views:v.release()
            if sent<=0:raise IOError('short sendmsg')
            if zc:
                self.zc_next+=1;inflight+=sent
                # Bound registered bytes below RLIMIT_MEMLOCK.
                if inflight>=4*1024*1024:
                    self._drain_zc(first,self.zc_next)
                    first=self.zc_next;inflight=0
            self._advance(remaining,sent)
        return first,self.zc_next

    def _drain_zc(self,first,last):
        # Linux reports inclusive ranges of successful MSG_ZEROCOPY sends.
        # A COPIED notification means the kernel made a copy instead.
        pending=set(range(first,last));copied=set()
        poll=select.poll();poll.register(self.sender,select.POLLERR)
        while pending:
            if not poll.poll(10000):raise TimeoutError('missing zerocopy completion')
            _,ancillary,_,_=self.sender.recvmsg(1,256,socket.MSG_ERRQUEUE)
            for level,kind,data in ancillary:
                if level==socket.SOL_IP and kind==11 and len(data)>=16:
                    error,origin,typ,code,pad,lo,hi=struct.unpack_from('=I4BII',data)
                    if error or origin!=5:raise IOError(f'error queue notification {error}/{origin}')
                    done=set(range(lo,hi+1))&pending
                    pending-=done
                    if code==1:copied|=done
        self.zc_calls+=last-first;self.zc_copied+=len(copied)

    def send(self,address,fd,ranges,total):
        # Each object is sent by its exact physical extent, not reserved capacity.
        offset=0
        for base,n in ranges:
            if base<offset or n<=0 or base+n>total:raise ValueError('invalid physical ranges')
            offset=base+n
        if offset!=total:raise ValueError('incorrect physical extent')
        payload=sum(n for _,n in ranges)
        self.sender.sendall(struct.pack('<Q',payload))
        self.zc_calls=self.zc_copied=0
        zc_range=None
        if self.method in ('sendv','zerocopy'):
            zc_range=self._sendv(address,ranges,self.method=='zerocopy')
        elif self.method=='vmsplice':
            self._splice_ranges(address,ranges)
        else:
            for base,n in ranges:
                if self.method=='sendfile':
                    while n:
                        sent=os.sendfile(self.sender.fileno(),fd,base,n)
                        if sent<=0:raise IOError('short sendfile')
                        base+=sent;n-=sent
                else:
                    with memoryview((C.c_ubyte*n).from_address(address+base)).cast('B') as v:
                        self.sender.sendall(v)
        if self.sender.recv(1)!=b'K':
            if self.failure:raise self.failure
            raise IOError('missing receiver acknowledgement')
        if self.method=='zerocopy':self._drain_zc(*zc_range)
        return memoryview(self.received)[:payload]

    def close(self):
        try:self.sender.sendall(bytes(8))
        except OSError:pass
        self.sender.close()
        self.worker.join()
        if self.pipe:
            for fd in self.pipe:os.close(fd)
        if self.failure:raise self.failure

@contextmanager
def transport(capacity,method,protocol):
    if method=='none':
        yield None;return
    tx=Transport(capacity,method,protocol)
    try:yield tx
    finally:tx.close()
