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
