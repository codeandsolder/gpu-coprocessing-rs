"""Concurrent CPU + native Vulkan CAS, synchronized persistent workers.

Objects (not independent frames) are partitioned by input size. Each worker
retains its native arena and TCP connection. The CPU-only worker uses all
objects; paired trials alternate order. Times exclude JIT, allocation,
warmup, and independent verification; verification begins only after all concurrent lanes complete; results are
accepted only after each worker independently verifies its output. Both actual native completion timestamps and coordinator
start time use the same host monotonic clock.
"""
import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path
from matched_predecessor_vulkan import PROFILES

def divide(paths,fraction):
    # Deterministic size balancing. Assign each object to the lane whose
    # normalized fill is smaller, keeping whole objects and reproducible
    # source ordering. Do not select by codec ratio.
    gpu=[];cpu=[];g=c=0
    for p in sorted(paths,key=lambda p:(-p.stat().st_size,p.name)):
        n=p.stat().st_size
        if g/fraction<c/(1-fraction):
            gpu.append(p);g+=n
        else:
            cpu.append(p);c+=n
    assert gpu and cpu
    return sorted(cpu),sorted(gpu)

class Worker:
    def __init__(self,cmd,log):
        self.proc=subprocess.Popen([sys.executable,*cmd],text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,bufsize=1)
        self.fields=self.line().split(',')
        self.ready()
    def line(self):
        value=self.proc.stdout.readline()
        if not value:raise RuntimeError(f'worker ended, status {self.proc.poll()}')
        return value.rstrip('\n')
    def ready(self):
        if self.line()!='READY':raise RuntimeError('missing READY')
    def go(self):
        self.proc.stdin.write('GO\n');self.proc.stdin.flush()
    def result(self):
        row=next(csv.DictReader([self.line()],fieldnames=self.fields))
        assert None not in row
        return row
    def verify(self):
        self.proc.stdin.write('VERIFY\n');self.proc.stdin.flush()
    def verified(self):
        if self.line()!='VERIFIED':raise RuntimeError('missing VERIFIED')
    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:self.proc.terminate();self.proc.wait(timeout=5)
        if self.proc.returncode:raise RuntimeError(f'worker exit {self.proc.returncode}')

def measure(workers):
    start=time.perf_counter_ns()
    for w in workers:w.go()
    rows=[w.result() for w in workers]
    wall=(max(int(r['done_ns']) for r in rows)-start)/1e6
    for w in workers:w.verify()
    for w in workers:w.verified()
    return wall,rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument('corpus',type=Path);p.add_argument('build',type=Path);p.add_argument('compiler',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--rounds',type=int,default=7)
    p.add_argument('--fractions',nargs='+',type=float,default=[0.1,0.2,0.3,0.4])
    p.add_argument('--history',type=int,choices=[16384,32768,65536],default=16384)
    p.add_argument('--gpu-profile',choices=PROFILES)
    a=p.parse_args()
    here=Path(__file__).parent
    paths=sorted(a.corpus.glob('*.bin'))
    total=sum(p.stat().st_size for p in paths)
    fields=['fraction','actual_fraction','round','mode','wall_ms','cpu_ms','sender_cpu_ms','stored_bytes','gpu_wall_ms','cpu_wall_ms','gpu_native_ms','gpu_reserved_bytes']
    with a.output.open('w') as f,a.output.with_suffix('.log').open('w') as log:
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');writer.writeheader()
        for frac in a.fractions:
            cpu_paths,gpu_paths=divide(paths,frac)
            actual=sum(p.stat().st_size for p in gpu_paths)/total
            cpu_common=[str(here/'cpu_fd_probe.py'),str(a.corpus),'--rounds',str(a.rounds),'--transport','sendfile','--synchronized']
            gpu_cmd=[str(here/'vulkan_cas_probe.py'),str(a.corpus),str(a.build),str(a.compiler),'--rounds',str(a.rounds),'--modes','dma-scratch','--transport','sendfile','--synchronized','--history',str(a.history),*PROFILES.get(a.gpu_profile,[]),'--files',*[p.name for p in gpu_paths]]
            workers=[]
            try:
                base=Worker(cpu_common,log);workers.append(base)
                cpu=Worker([*cpu_common,'--files',*[p.name for p in cpu_paths]],log);workers.append(cpu)
                gpu=Worker(gpu_cmd,log);workers.append(gpu)
                for rnd in range(a.rounds):
                    cases=[('cpu',[base]),('mixed',[cpu,gpu])]
                    if rnd%2:cases.reverse()
                    for mode,group in cases:
                        wall,rows=measure(group)
                        data=dict(fraction=frac,actual_fraction=actual,round=rnd,mode=mode,wall_ms=wall,cpu_wall_ms=rows[0]['wall_ms'])
                        for k in ('cpu_ms','sender_cpu_ms','stored_bytes'):data[k]=sum(float(r[k]) for r in rows)
                        if mode=='mixed':
                            data.update(gpu_wall_ms=rows[1]['wall_ms'],gpu_native_ms=rows[1]['native_ms'],gpu_reserved_bytes=rows[1]['reserved_bytes'])
                        writer.writerow(data);f.flush()
                        if rnd+1<a.rounds:
                            for w in group:w.ready()
                    print(frac,rnd,flush=True)
            finally:
                for w in workers:w.close()
if __name__=='__main__':main()
