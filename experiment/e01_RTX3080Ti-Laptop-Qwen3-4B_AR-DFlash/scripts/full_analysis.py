import ast,csv,gzip,hashlib,io,json,statistics,tempfile,shutil
from pathlib import Path
from profile_matrix import check
from e2e_analysis import write

OPS=['QKV','O','GateUp','Down','LMHead']
M=[1,2,3,4,16,32,48,64]

def save(name,rows):
    buf=io.StringIO()
    writer=csv.DictWriter(buf,list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    write('tables/full-'+name+'.csv',buf.getvalue().encode())

def trace(ref,m):
    stage,bs=('DECODE',m) if m<=4 else ('VERIFY',m//16)
    with tempfile.TemporaryDirectory() as tmp:
        src=Path(shutil.copy(ref['path'],tmp))
        check(hashlib.sha256(src.read_bytes()).hexdigest()==ref['sha256'],src)
        with gzip.open(src) as f:
            events=sorted((e for e in json.load(f)['traceEvents'] if e.get('ph')=='X'),key=lambda e:e['ts'])
    spans=[e for e in events if e.get('cat')=='gpu_user_annotation' and e['name']==f'step[{stage} bs={bs}]']
    check(len(spans)==2,m)
    for n,s in enumerate(spans,1):
        k=[e for e in events if e.get('cat')=='kernel' and e['args']['stream']==s['tid'] and s['ts']<=e['ts']<s['ts']+s['dur']]
        ids=[i for i,e in enumerate(k) if any(x in e['name'].lower() for x in ('gemm','gemv'))]
        check(len(ids)==145,(m,n))
        for j,i in enumerate(ids):
            op=OPS[j%4] if j<144 else 'LMHead'
            e=k[i]
            a=e['args']
            red=k[i+1:i+2]
            r=red[0]['dur'] if red and 'splitKreduce' in red[0]['name'] else 0
            if j<144:
                marker=['qknorm','mergestates','act_and_mul','act_and_mul'][j%4]
                neighbor=i-1 if j%2 else i+1+int(bool(r))
                check(marker in k[neighbor]['name'].lower(),(m,n,j,k[neighbor]['name']))
            yield dict(M=m,stage=stage,bs=bs,round=n,layer=j//4 if j<144 else '',op=op,
                       kernel=e['name'],grid=a['grid'],block=a['block'],registers=a['registers per thread'],
                       shared_bytes=a['shared memory'],ts_us=e['ts'],main_us=e['dur'],reduce_us=r,
                       total_us=round(e['dur']+r,3),stage_us=s['dur'])

def canonical(name):
    return name.replace('> >','>>').split('>(')[0].replace('false','0').replace('__nv_bfloat16 const','const __nv_bfloat16').replace('> >','>>')

def run():
    refs=json.loads(Path('metadata/measurements.json').read_text())
    with open('raw/full-gemm.csv') as f:
        reader=csv.DictReader(f)
        check(next(reader)['gpu__time_duration.sum']=='ns','units')
        rows=list(reader)
    calls=[]
    out=[]
    for m in M:
        mode,bs=('ar',m) if m<=4 else ('dflash',m//16)
        events=list(trace(refs[mode if bs==1 else f'{mode}-bs{bs}'],m))
        calls.extend(events)
        for op in OPS:
            g=[v for v in events if v['op']==op]
            r=rows.pop(0)
            red=rows.pop(0) if rows and 'splitKreduce' in rows[0]['Kernel Name'] else None
            for v in g:
                check(all(list(ast.literal_eval(r[key+' Size']))==v[key.lower()] for key in ('Grid','Block')) and
                      canonical(v['kernel'])==canonical(r['Kernel Name']) and bool(red)==bool(v['reduce_us']),(m,op,v['kernel'],r['Kernel Name']))
            total=sum(v['total_us'] for v in g)
            def pct(s,den='elapsed'):
                return float(r[s+'.avg.pct_of_peak_sustained_'+den])
            d=dict(mode=mode,bs=bs,M=m,op=op,calls=len(g),blocks=int(r['launch__grid_size']),threads=int(r['launch__block_size']),
                   trace_median_us=round(statistics.median(v['total_us'] for v in g),3),trace_ms_per_round=round(total/2000,4),
                   stage_pct=round(100*total/sum(v['stage_us'] for v in g if v['layer'] in (0,'')),2),
                   ncu_id=r['ID'],ncu_main_us=float(r['gpu__time_duration.sum'])/1000,
                   ncu_reduce_us=float(red['gpu__time_duration.sum'])/1000 if red else 0,
                   sm_active=pct('sm__cycles_active'),sm_throughput=pct('sm__throughput'),dram=pct('dram__throughput'),
                   occupancy=pct('sm__warps_active','active'),tensor_active=pct('sm__pipe_tensor_cycles_active'),
                   read_bytes=r['dram__bytes_read.sum'],write_bytes=r['dram__bytes_write.sum'],
                   sm_mhz=round(float(r['sm__cycles_elapsed.avg.per_second'])/1e6,2))
            out.append(d)
            print(m,op,*[d[x] for x in ('stage_pct','sm_active','dram','tensor_active','sm_mhz')])
    check(not rows and len(calls)==2320,'count')
    save('gemm',out)
    save('calls',calls)
    plot(out)


def plot(out):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(12,9))
    fig.subplots_adjust(top=.84,bottom=.11,wspace=.29,hspace=.41,left=.105,right=.98)
    fig.text(.035,.948,'Qwen3-4B   /   Five target projections',fontsize=20,weight='bold',color='#15334b')
    fig.text(.035,.907,'RTX 3080 Ti Laptop    ·    BF16    ·    Columns are logical M    ·    AR decode  |  DFlash verify',fontsize=12)
    for ax,(key,title,limit) in zip(axes.flat,[
        ('stage_pct','Trace   /   Share of GPU stage',50),('sm_active','Replay   /   SM active cycles',100),
        ('dram','Replay   /   DRAM throughput',100),('tensor_active','Replay   /   Tensor pipe active cycles',40)]):
        vals=[[x[key] for x in out if x['op']==op] for op in OPS]
        ax.imshow(vals,vmin=0,vmax=limit,aspect='auto',cmap='BuGn')
        ax.set_xticks(range(8),M)
        ax.set_yticks(range(5),OPS)
        ax.set_title(title+'  (%)',loc='left',weight='bold',pad=12)
        ax.axvline(3.5,c='white',lw=3)
        for i,row in enumerate(vals):
            for j,v in enumerate(row):
                ax.text(j,i,f'{v:.1f}',ha='center',va='center',color='white' if v>limit*.64 else '#102e44')
        for spine in ax.spines.values():spine.set_visible(False)
        ax.tick_params(length=0,pad=7)
    fig.text(.04,.035,'Panel scales differ. Trace includes adjacent reductions. Replay measures isolated main kernels at variable clocks.',fontsize=10)
    buf=io.BytesIO()
    fig.savefig(buf,dpi=150,format='png')
    plt.close(fig)
    write('figures/full-gemm.png',buf.getvalue())
