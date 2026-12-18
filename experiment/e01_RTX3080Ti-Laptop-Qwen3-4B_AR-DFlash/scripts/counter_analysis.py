import ast,csv,gzip,hashlib,io,json,shutil,tempfile
from pathlib import Path

def require(ok,msg):
    if not ok: raise ValueError(msg)

def run():
    with open('raw/projection-counters.csv') as f:
        rows=csv.DictReader(f)
        units=next(rows)
        data=list(rows)
    require(units['gpu__time_duration.sum']=='ns',units)
    with open('tables/matrix-layers.csv') as f:
        calls=list(csv.DictReader(f))
    refs=json.loads(Path('metadata/measurements.json').read_text())
    out=io.StringIO()
    writer=csv.writer(out,lineterminator='\n')
    writer.writerow('mode bs logical_M op id kernel grid blocks threads ncu_main_us ncu_reduce_us active_sm_cycles_pct sm_throughput_pct dram_throughput_pct achieved_occupancy_pct dram_read_bytes dram_write_bytes sm_mhz'.split())
    j=0
    for m in (1,2,3,4,16,32,48,64):
        mode,bs=('ar',m) if m<=4 else ('dflash',m//16)
        ref=refs[mode if bs==1 else f'{mode}-bs{bs}']
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(shutil.copy(ref['path'],tmp))
            require(hashlib.sha256(src.read_bytes()).hexdigest()==ref['sha256'],src)
            with gzip.open(src) as f:
                events={e['ts']:e for e in json.load(f)['traceEvents'] if e.get('cat')=='kernel' and e['tid']==13}
        for op in ('O','Down'):
            r=data[j]
            j+=1
            name=r['Kernel Name'].split('>(')[0]
            group=[v for v in calls if v['mode']==mode and int(v['bs'])==bs and v['op']==op]
            require(len(group)==72,op)
            for v in group:
                e=events[float(v['ts_us'])]
                require(name==e['name'].split('>(')[0] and list(ast.literal_eval(r['Grid Size']))==e['args']['grid'] and list(ast.literal_eval(r['Block Size']))==e['args']['block'],(name,e['name'],r['Grid Size'],e['args']['grid']))
            red=0
            if m==1:
                require('splitKreduce' in data[j]['Kernel Name'],'missing reduction')
                red=float(data[j]['gpu__time_duration.sum'])/1000
                j+=1
            metrics=[r[k] for k in ('sm__cycles_active.avg.pct_of_peak_sustained_elapsed','sm__throughput.avg.pct_of_peak_sustained_elapsed','dram__throughput.avg.pct_of_peak_sustained_elapsed','sm__warps_active.avg.pct_of_peak_sustained_active','dram__bytes_read.sum','dram__bytes_write.sum')]
            writer.writerow([mode,bs,m,op,r['ID'],r['Kernel Name'],r['Grid Size'],r['launch__grid_size'],r['launch__block_size'],float(r['gpu__time_duration.sum'])/1000,red,*metrics,round(float(r['sm__cycles_elapsed.avg.per_second'])/1e6,2)])
    require(j==len(data),len(data))
    path=Path('tables/projection-counters.csv')
    if path.exists():require(path.read_bytes()==out.getvalue().encode(),'table changed')
    else:path.write_text(out.getvalue())
    print('Verified 16 main launches against 1152 trace events and identified two reductions.')
