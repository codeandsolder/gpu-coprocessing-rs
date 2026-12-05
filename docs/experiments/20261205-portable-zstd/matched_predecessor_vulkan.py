"""Rotating matched full CAS profiles, using the native DMA-BUF runtime."""
import argparse,csv,json,subprocess,sys
from pathlib import Path

PROFILES={
    '16-base':[],
    '16-scan':['--pred-chunk-scan'],
    '16-tag':['--pred-tag-first'],
    '16-vector':['--pred-vector'],
    '16-filter':['--pred-run-filter'],
    '16-combined':['--pred-chunk-scan','--pred-tag-first','--pred-run-filter'],
    '16-tile1':['--pred-query-tiles','1'],
    '16-tile2':['--pred-query-tiles','2'],
    '16-tile4':['--pred-query-tiles','4'],
    '16-tile2-heads':['--pred-query-tiles','2','--pred-query-local-heads'],
    '16-heads':['--pred-packed-heads'],
    '16-heads-pos-1024':['--pred-packed-heads','--pred-packed-pos','--segment','1024'],
    '16-heads-pos-512':['--pred-packed-heads','--pred-packed-pos','--segment','512'],
    '16-heads-pos':['--pred-packed-heads','--pred-packed-pos'],
    '16-heads12':['--pred-packed-heads','--pred-bits','12'],
    '16-fullkey':['--pred-packed-heads','--pred-bits','14','--pred-full-key'],
    '16-fullkey-global':['--pred-packed-heads','--pred-bits','14','--pred-full-key','--global-input'],
    '16-seg512':['--segment','512'],
    '16-seg1024':['--segment','1024'],
    '32-base':['--history','32768'],
    '32-heads':['--history','32768','--pred-packed-heads'],
    '32-seg1024':['--history','32768','--segment','1024'],
    '64-heads':['--history','65536','--pred-packed-heads'],
    '16-packed':['--pred-packed-pos'],
    '16-sparse2':['--pred-index-stride','2'],
    '16-sparse4':['--pred-index-stride','4','--pred-bits','10'],
    '16-sparse2-packed':['--pred-index-stride','2','--pred-packed-pos'],
    '64-sparse2':['--history','65536','--pred-index-stride','2'],
    '64-base':['--history','65536'],
    '64-combined':['--history','65536','--pred-chunk-scan','--pred-tag-first','--pred-run-filter'],
}
def main():
    p=argparse.ArgumentParser()
    p.add_argument('corpus',type=Path);p.add_argument('build',type=Path);p.add_argument('compiler',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--repeats',type=int,default=3);p.add_argument('--rounds',type=int,default=2)
    p.add_argument('--profiles',nargs='+',choices=PROFILES,default=list(PROFILES))
    a=p.parse_args()
    stages=a.output.with_suffix('.jsonl')
    with a.output.open('w') as f,a.output.with_suffix('.log').open('w') as log,stages.open('w') as sf:
        writer=None
        for rep in range(a.repeats):
            order=a.profiles[rep%len(a.profiles):]+a.profiles[:rep%len(a.profiles)]
            if rep%2:order.reverse()
            for name in order:
                path=a.build/'matched-predecessor-stages.jsonl';path.unlink(missing_ok=True)
                cmd=[sys.executable,str(Path(__file__).with_name('vulkan_cas_probe.py')),str(a.corpus),str(a.build),str(a.compiler),'--rounds',str(a.rounds),'--modes','dma-scratch','--transport','sendfile','--stages',str(path),*PROFILES[name]]
                log.write(f'{name} repeat={rep}\n');log.flush()
                run=subprocess.run(cmd,text=True,stdout=subprocess.PIPE,stderr=log,check=True)
                rows=list(csv.DictReader(run.stdout.splitlines()))
                measured=[json.loads(line) for line in path.read_text().splitlines()]
                assert len(rows)==len(measured)==a.rounds
                for row,stage in zip(rows,measured):
                    result=dict(profile=name,repeat=rep,**row)
                    if writer is None:
                        writer=csv.DictWriter(f,fieldnames=list(result),lineterminator='\n');writer.writeheader()
                    writer.writerow(result);f.flush()
                    sf.write(json.dumps(dict(profile=name,repeat=rep,**stage))+'\n');sf.flush()
                print(name,rep,flush=True)
        path.unlink(missing_ok=True)
if __name__=='__main__':main()
