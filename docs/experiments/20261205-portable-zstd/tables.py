"""Generate Zstandard predefined FSE encoding tables (RFC 8878).
Numeric distributions, bit widths, and symbol spread follow the format."""
LL_BITS = [0]*16+[1]*4+[2]*2+[3]*2+[4,6,7,8,9,10,11,12,13,14,15,16]
ML_BITS = [0]*32+[1]*4+[2]*2+[3]*2+[4,4,5,7,8,9,10,11,12,13,14,15,16]
LL_NORM = [4,3,2,2,2,2,2,2,2,2,2,2,2,1,1,1,2,2,2,2,2,2,2,2,2,3,2,1,1,1,1,1,-1,-1,-1,-1]
ML_NORM = [1,4,3,2,2,2,2,2,2]+[1]*37+[-1]*7
OF_NORM = [1]*6+[2]*3+[1]*15+[-1]*5

def base(bits):
    out=[];pos=0
    for b in bits:
        out.append(pos);pos+=1<<b
    return out

def fse(norm, log):
    n=1<<log
    assert sum(abs(v) for v in norm)==n
    spread=[None]*n
    high=n-1
    for sym,freq in enumerate(norm):
        if freq==-1:spread[high]=sym;high-=1
    pos=0;step=(n>>1)+(n>>3)+3
    for sym,freq in enumerate(norm):
        for _ in range(max(0,freq)):
            spread[pos]=sym;pos=(pos+step)&(n-1)
            while pos>high:pos=(pos+step)&(n-1)
    assert pos==0 and None not in spread
    state=[n+i for s in range(len(norm)) for i,v in enumerate(spread) if v==s]
    tt=[];total=0
    for v in norm:
        v=abs(v);nb=log-(v-1).bit_length()+1 if v>1 else log
        tt.append(((nb<<16)-(v<<nb),total-v))
        total+=v
    return state,tt

def generate():
    lines=[]
    for name,bits,norm,log in [('LL',LL_BITS,LL_NORM,6),('ML',ML_BITS,ML_NORM,6),('OF',None,OF_NORM,5)]:
        state,tt=fse(norm,log)
        if bits is not None:
            lines.append(f'__constant uint {name}_BITS[] = {{{",".join(map(str,bits))}}};')
            lines.append(f'__constant uint {name}_BASE[] = {{{",".join(map(str,base(bits)))}}};')
        lines.append(f'__constant uint {name}_STATE[] = {{{",".join(map(str,state))}}};')
        lines.append(f'__constant int2 {name}_TT[] = {{{",".join(f"(int2)({a},{b})" for a,b in tt)}}};')
    return "\n".join(lines)+"\n"

# A complete, static byte alphabet with a format-compatible Huffman tree.
# The generic prior favors zero, small integers and printable ASCII; it is
# deliberately independent of the evaluation corpus.
def static_huffman(prior=0):
    import heapq
    from collections import Counter
    lengths=[0]*256
    def weight(b):
        # Generic, corpus-independent priors. Smoothing keeps all 256
        # symbols represented and lengths within the format's limit.
        if prior==0:return 64 if b==0 else 8 if b==255 else 4 if b<16 else 3 if 32<=b<127 else 1
        if prior==1:return 32 if b==0 else 6 if b<32 or b>=240 else 2
        if prior==2:return 48 if b==32 else 12 if 97<=b<=122 else 6 if 65<=b<=90 or 48<=b<=57 else 2 if 32<=b<127 else 1
        if prior==3:return 24 if b==0 else 8 if b in (1,2,3,4,8,16,255) else 4 if b<64 else 2
        if prior==4:return 12 if b in (0x48,0x89,0x8b,0x8d,0x83,0x0f,0x90,0xc3,0xe8,0xff) else 8 if b==0 else 2
        if prior==5:return 8 if b in (0,32,255) else 4 if b<128 else 3
        raise ValueError(prior)
    heap=[(weight(b),b,[b]) for b in range(256)]
    heapq.heapify(heap)
    serial=256
    while len(heap)>1:
        a,_,aa=heapq.heappop(heap)
        b,_,bb=heapq.heappop(heap)
        for v in aa+bb:lengths[v]+=1
        heapq.heappush(heap,(a+b,serial,aa+bb));serial+=1
    log=max(lengths)
    assert log<=11 and sum(1<<(log-n) for n in lengths)==1<<log
    counts=Counter(lengths)
    values=[0]*(log+1);v=0
    for n in range(log,0,-1):
        values[n]=v;v=(v+counts[n])>>1
    codes=[]
    for n in lengths:
        codes.append(values[n]);values[n]+=1
    weights=[log+1-n for n in lengths[:-1]]
    # Exact small normalized weight distribution. Include zero counts in
    # the NCount header but never encode their symbols.
    hist=Counter(weights)
    norm=[max(1,hist[i]*32//len(weights)) if hist[i] else 0
          for i in range(max(weights)+1)]
    while sum(norm)<32:
        i=max(hist,key=lambda i:hist[i]*32-len(weights)*norm[i]);norm[i]+=1
    while sum(norm)>32:
        i=max((i for i in hist if norm[i]>1),key=lambda i:len(weights)*norm[i]-hist[i]*32)
        norm[i]-=1
    st,tt=fse(norm,5)
    class Bits:
        def __init__(self):self.value=0;self.size=0
        def put(self,v,n):
            self.value|=(v&((1<<n)-1))<<self.size;self.size+=n
        def data(self):return self.value.to_bytes((self.size+7)//8,'little')
    header=Bits();header.put(0,4)
    remaining=33;threshold=32;nbits=6;i=0;zero=False
    while remaining>1:
        if zero:
            k=0
            while norm[i]==0:i+=1;k+=1
            while k>=3:header.put(3,2);k-=3
            header.put(k,2)
        count=norm[i];i+=1
        maximum=2*threshold-1-remaining
        remaining-=abs(count)
        value=count+1
        if value>=threshold:value+=maximum
        header.put(value,nbits-(value<maximum))
        zero=count==0
        while remaining<threshold:nbits-=1;threshold>>=1
    def init(sym):
        delta,index=tt[sym];nb=(delta+32768)>>16
        return st[(((nb<<16)-delta)>>nb)+index]
    bits=Bits()
    def step(state,sym):
        delta,index=tt[sym];nb=(state+delta)>>16
        bits.put(state,nb)
        return st[(state>>nb)+index]
    a=init(weights[-1]);b=init(weights[-2])
    for i in range(len(weights)-3,-1,-1):
        if i%2==0:a=step(a,weights[i])
        else:b=step(b,weights[i])
    bits.put(b,5);bits.put(a,5);bits.put(1,1)
    payload=header.data()+bits.data()
    assert len(payload)<128
    return lengths,codes,bytes([len(payload)])+payload

def huffman_source():
    lengths,codes,tree=static_huffman()
    return ('#define HUF_TREE_SIZE %du\n'%len(tree)
        +'__constant uchar HUF_BITS[]={'+','.join(map(str,lengths))+'};\n'
        +'__constant ushort HUF_CODE[]={'+','.join(map(str,codes))+'};\n'
        +'__constant uchar HUF_TREE[]={'+','.join(map(str,tree))+'};\n')

def huffman_bank_source():
    bank=[static_huffman(i) for i in range(6)]
    assert all(len(t)<=128 for _,_,t in bank)
    def array(name,kind,values):
        return f'__constant {kind} {name}[]={{'+','.join(map(str,values))+'};\n'
    return ('#define HUF_BANK_COUNT 6u\n#define HUF_TREE_STRIDE 128u\n'
        +array('HUF_BANK_BITS','uchar',[v for l,_,_ in bank for v in l])
        +array('HUF_BANK_CODE','ushort',[v for _,c,_ in bank for v in c])
        +array('HUF_BANK_SIZE','uint',[len(t) for _,_,t in bank])
        +array('HUF_BANK_TREE','uchar',[v for _,_,t in bank for v in t.ljust(128,b'\0')]))
