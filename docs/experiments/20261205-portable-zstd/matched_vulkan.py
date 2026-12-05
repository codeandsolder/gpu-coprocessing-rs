"""Rotate CPU, OpenCL and native Vulkan full-pipeline trials, independently verified."""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('corpus',type=Path);p.add_argument('build',type=Path);p.add_argument('compiler',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--repeats',type=int,default=5)
    p.add_argument('--no-opencl',action='store_true')
    a=p.parse_args()
    here=Path(__file__).parent
    common=[str(a.corpus),str(a.build),str(a.compiler),'--rounds','2']
    modes=[
        ('cpu', ['cpu_fd_probe.py',str(a.corpus),'--rounds','2','--transport','sendfile']),
        ('vk-native',['vulkan_cas_probe.py',*common,'--modes','native-scratch','--transport','sendv']),
        ('vk-dma',['vulkan_cas_probe.py',*common,'--modes','dma-scratch','--transport','sendfile']),
        ('vk-dma-output',['vulkan_cas_probe.py',*common,'--modes','dma-output-scratch','--transport','sendfile']),
        ('vk-direct',['vulkan_cas_probe.py',*common,'--modes','dma-scratch','--direct-objects','--transport','sendfile']),
    ]
    if not a.no_opencl:modes.insert(1,('cl-private',['zero_copy_cas.py',str(a.corpus),'--rounds','2','--cases','private-full:vmsplice','--reuse']))
    fields=['case','repeat','round','input_bytes','wall_ms','cpu_ms','ingress_ms','compute_ms','egress_ms','native_ms','stored_bytes','sender_cpu_ms','transport_ms','transport_sender_cpu_ms','reserved_bytes']
    with a.output.open('w') as f,a.output.with_suffix('.log').open('w') as log:
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator="\n");writer.writeheader()
        for rep in range(a.repeats):
            # Cyclic rotation prevents always measuring the same first mode.
            order=modes[rep%len(modes):]+modes[:rep%len(modes)]
            if rep%2:order.reverse()
            for label,cmd in order:
                log.write(f'\n{label} repeat={rep}\n');log.flush()
                run=subprocess.run([sys.executable,str(here/cmd[0]),*cmd[1:]],text=True,stdout=subprocess.PIPE,stderr=log,check=True)
                for row in csv.DictReader(run.stdout.splitlines()):
                    output=dict(case=label,repeat=rep)
                    for key in fields[2:]:
                        output[key]=row.get(key,'')
                    if label=='cl-private':
                        output.update(compute_ms=row['gpu_and_meta_ms'],transport_ms=row['transport_wall_ms'],transport_sender_cpu_ms=row['transport_sender_cpu_ms'])
                    else:output['compute_ms']=row['gpu_ms']
                    writer.writerow(output);f.flush()
                print(label,rep,flush=True)
if __name__=='__main__':main()
