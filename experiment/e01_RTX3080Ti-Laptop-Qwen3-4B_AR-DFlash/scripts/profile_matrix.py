"""Read only the eight pinned e01 GPU traces. No server or CUDA required."""
import csv, gzip, hashlib, io, json, math, shutil, statistics, tempfile
from pathlib import Path

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def output(name, header, rows):
    buf=io.StringIO()
    writer=csv.writer(buf,lineterminator='\n')
    writer.writerow(header.split())
    writer.writerows(rows)
    dest=Path('tables')/('matrix-'+name+'.csv')
    data=buf.getvalue().encode()
    if dest.exists():
        check(dest.read_bytes()==data, str(dest)+' changed')
    else:
        with dest.open('xb') as f:
            f.write(data)

def run():
    refs=json.loads(Path('metadata/measurements.json').read_text())
    rows,summary=[],[]
    for mode in ('ar','dflash'):
        stage='DECODE' if mode=='ar' else 'VERIFY'
        for bs in range(1,5):
            tag=mode if bs==1 else f'{mode}-bs{bs}'
            ref=refs[tag]
            with tempfile.TemporaryDirectory() as tmp:
                src=Path(shutil.copy(ref['path'],tmp))
                check(hashlib.sha256(src.read_bytes()).hexdigest()==ref['sha256'],tag)
                with gzip.open(src) as f:
                    events=sorted((e for e in json.load(f)['traceEvents'] if e.get('ph')=='X'),key=lambda e:e['ts'])
            spans=[e for e in events if e.get('cat')=='gpu_user_annotation' and e['name'].startswith('step['+stage+' ')]
            check([s['name'] for s in spans]==[f'step[{stage} bs={bs}]']*2,(tag,[s['name'] for s in spans]))
            for n,s in enumerate(spans,1):
                k=[e for e in events if e.get('cat')=='kernel' and e['args']['stream']==s['tid'] and s['ts']<=e['ts']<s['ts']+s['dur']]
                hits=[i for i,e in enumerate(k) if i and 'gemm' in e['name'] and any(x in k[i-1]['name'] for x in ('MergeStates','act_and_mul'))]
                check(len(hits)==72,(tag,n,len(hits)))
                for j,i in enumerate(hits):
                    e=k[i]
                    op='O' if 'MergeStates' in k[i-1]['name'] else 'Down'
                    red='splitKreduce' in k[i+1]['name']
                    check(op==('O','Down')[j%2] and 'rmsnorm' in k[i+1+red]['name'].lower(),(tag,n,j))
                    r=k[i+1]['dur'] if red else 0
                    grid=e['args']['grid']
                    rows.append([mode,bs,n,j//2,op,grid,math.prod(grid),e['dur'],r,round(e['dur']+r,3),e['name'],e['ts'],s['dur']])
            for op in ('O','Down'):
                group=[r for r in rows if r[:2]==[mode,bs] and r[4]==op]
                val=[r[9] for r in group]
                result=[mode,bs,bs*(16 if mode=='dflash' else 1),op,len(group),sorted(set(r[6] for r in group)),round(statistics.median(val),3),round(sum(val)/2000,4),round(100*sum(val)/sum(s['dur'] for s in spans),2)]
                print(*result)
                summary.append(result)
    output('layers','mode bs round layer op grid blocks main_us reduce_us total_us kernel ts_us stage_us',rows)
    output('summary','mode bs logical_M op calls blocks median_us mean_round_ms stage_pct',summary)


def pin():
    path=Path('metadata/measurements.json')
    refs=json.loads(path.read_text()) if path.exists() else {}
    for mode in ('ar','dflash'):
        for bs in range(1,5):
            tag=mode if bs==1 else f'{mode}-bs{bs}'
            if tag in refs and refs[tag]['path'].startswith('../'):
                check(hashlib.sha256(Path(refs[tag]['path']).read_bytes()).hexdigest()==refs[tag]['sha256'],tag)
                continue
            files=list(Path('traces').glob(tag+'-[0-9]*-DECODE.trace.json.gz'))
            check(len(files)==1,files)
            src=files[0]
            record=dict(path=str(src),sha256=hashlib.sha256(src.read_bytes()).hexdigest())
            check(refs.setdefault(tag,record)==record,tag+' pinned data changed')
    if not path.exists() or json.loads(path.read_text())!=refs:
        path.write_text(json.dumps(refs,indent=2)+'\n')
