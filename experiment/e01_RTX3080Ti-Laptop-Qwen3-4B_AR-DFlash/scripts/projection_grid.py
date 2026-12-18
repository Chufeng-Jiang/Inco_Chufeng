from pathlib import Path
import io, csv, gzip, hashlib, json, math, shutil, tempfile

root = Path(__file__).resolve().parents[1]

def run():
    rows, summary = [], []
    for mode, ref in json.loads((root/'metadata/measurements.json').read_text()).items():
        if mode not in ('ar','dflash'):
            continue
        src = root/ref['path']
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(shutil.copy(src,tmp))
            if hashlib.sha256(trace.read_bytes()).hexdigest()!=ref['sha256']:
                raise ValueError(src)
            with gzip.open(trace) as f:
                events = sorted((e for e in json.load(f)['traceEvents'] if e.get('ph')=='X'),key=lambda e:e['ts'])
        stage = 'DECODE' if mode=='ar' else 'VERIFY'
        spans = [e for e in events if e.get('cat')=='gpu_user_annotation' and e['name']==f'step[{stage} bs=1]' and e['tid']==13]
        assert len(spans)==2
        for n,s in enumerate(spans,1):
            kernels = [e for e in events if e.get('cat')=='kernel' and s['ts']<=e['ts']<s['ts']+s['dur']]
            k = [e for e in kernels if e['args']['stream']==13]
            hits = [i for i,e in enumerate(k) if 'gemm' in e['name'] and any(x in k[i-1]['name'] for x in ('MergeStates','act_and_mul'))]
            totals = dict(O=0.,Down=0.)
            assert len(hits)==72, (mode,n,len(hits))
            for j,i in enumerate(hits):
                e = k[i]
                op = 'O' if 'MergeStates' in k[i-1]['name'] else 'Down'
                assert op==('O','Down')[j%2]
                grid = e['args']['grid']
                red = 'splitKreduce' in k[i+1]['name']
                assert 'rmsnorm' in k[i+1+int(red)]['name'].lower()
                r = k[i+1]['dur'] if red else 0
                elapsed = e['dur']+r
                totals[op]+=elapsed
                rows.append([mode,n,j//2,op,e['ts'],e['name'],grid,math.prod(grid),e['dur'],r,round(elapsed,3)])
            count = sum('gemm' in e['name'] and math.prod(e['args']['grid'])==40 for e in kernels)
            total = sum(totals.values())
            summary.append([mode,n,count,*[round(x/1000,6) for x in (*totals.values(),total,s['dur'])],round(100*total/s['dur'],3)])
            print(summary[-1])
    for name,header,data in [('layers','mode round layer projection ts_us kernel grid blocks main_us reduction_us sum_us',rows),('rounds','mode round gemm40 O_ms Down_ms sum_ms stage_ms percent',summary)]:
        f = io.StringIO()
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(header.split())
        writer.writerows(data)
        dest = root/f'tables/projection-{name}.csv'
        dest.parent.mkdir(exist_ok=True)
        content = f.getvalue().encode()
        if dest.exists():
            if dest.read_bytes() != content:
                raise ValueError(f'Existing table differs: {dest}')
        else:
            with dest.open('xb') as out:
                out.write(content)
        print(dest, len(data), 'rows')
