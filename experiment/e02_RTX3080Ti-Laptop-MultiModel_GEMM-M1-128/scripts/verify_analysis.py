import json,csv,math,ast,statistics,hashlib
from pathlib import Path as P
from analysis import table

def load(p):
    return json.loads(P(p).read_text())

def verify(tag):
    base='raw/'+tag
    cfg=load(base+'-config.json')
    with open(base+'-ncu.csv') as f:
        rows=csv.DictReader(f)
        assert next(rows)['gpu__time_duration.sum']=='ns'
        data=list(rows)
    with open(base+'-gpu.csv') as f:
        sensor=list(csv.reader(f))[1:]
    print(tag,'min free MiB',min(int(r[1]) for r in sensor),'thermal',sum(r[-1].strip()=='Active' for r in sensor),len(sensor))
    width=cfg['width']
    assert cfg['ids']==load('../../data/prompts/qwen3-4b-field-notes.json')['512A'][:32]
    outputs=[]
    results=[]
    for m in cfg['ms']:
        b=m//width
        stem=base+'-'+str(m)
        s=load(stem+'-shapes.json')
        assert s['mode']=='TARGET_VERIFY' and s['bs']==b and s['m']==m and s['logits']==[m,151936],s['logits']
        assert [a[1] for a in s['calls']]==[[m,k] for k in [2560,4096,2560,9728]*36]
        for phase in ['warm','capture']:
            batch=load(stem+'-'+phase+'.json')
            reps=batch['responses']
            assert len(reps)==b
            for i,r in enumerate(reps):
                a=r['meta_info']
                assert [a[k] for k in ['prompt_tokens','completion_tokens','cached_tokens','num_retractions']]==[32,32,0,0]
                assert len(r['output_ids'])==32 and a['spec_verify_ct']>0
                assert a['spec_num_proposed_drafts']==(width-1)*a['spec_verify_ct']
                outputs.append(dict(M=m,BS=b,width=width,phase=phase,slot=i,verify=a['spec_verify_ct'],
                   acceptance=a['spec_accept_length'],rate=a['spec_accept_rate'],output_hash=hashlib.sha256(json.dumps(r['output_ids']).encode()).hexdigest()))
        for op,k,n in [('QKV',2560,6144),('O',4096,2560),('GateUp',2560,19456),('Down',9728,2560),('LMHead',2560,151936)]:
            r=data.pop(0)
            assert int(r['Process ID'])==s['pid'] and any(x in r['Kernel Name'].lower() for x in ('gemm','gemv')),r['Kernel Name']
            red=[]
            while data and 'splitkreduce' in data[0]['Kernel Name'].lower():red.append(data.pop(0))
            def pct(metric,den='elapsed'):
                return float(r[metric+'.avg.pct_of_peak_sustained_'+den])
            results.append(dict(M=m,BS=b,width=width,op=op,K=k,N=n,id=r['ID'],grid=r['Grid Size'],blocks=math.prod(ast.literal_eval(r['Grid Size'])),
                block=r['Block Size'],sm_active=pct('sm__cycles_active'),dram=pct('dram__throughput'),tensor_active=pct('sm__pipe_tensor_cycles_active'),
                occupancy=pct('sm__warps_active','active'),sm_throughput=pct('sm__throughput'),
                read_bytes=r['dram__bytes_read.sum'],write_bytes=r['dram__bytes_write.sum'],
                sm_mhz=round(float(r['sm__cycles_elapsed.avg.per_second'])/1e6,2),
                main_us=float(r['gpu__time_duration.sum'])/1000,reduce_us=sum(float(x['gpu__time_duration.sum']) for x in red)/1000,
                kernel=r['Kernel Name'],source=tag))
    assert not data,len(data)
    return outputs,results


def run():
    cfg=load('metadata/live.json')
    req=[]
    data=[]
    for tag in cfg['runs']:
        a,b=verify(tag)
        req.extend(a)
        data.extend(b)
    ms=[8,16,32,64,128,256,512,1024]
    assert [r['M'] for r in data]==[m for m in ms for _ in range(5)]
    assert len(req)==256
    import tempfile,shutil
    from analysis import canonical
    ref=load('metadata/measurements.json')['isolated_scan']
    with tempfile.TemporaryDirectory() as tmp:
        path=P(shutil.copy(ref['path'],tmp))
        assert hashlib.sha256(path.read_bytes()).hexdigest()==ref['sha256']
        with path.open() as f:
            old={(int(r['M']),r['op']):r for r in csv.DictReader(f) if r['model']=='4B'}
    compared=[]
    for r in data:
        if r['M']>128:continue
        a=old[r['M'],r['op']]
        compared.append(dict(M=r['M'],op=r['op'],same_name=canonical(r['kernel'])==canonical(a['kernel']),
            same_grid=list(ast.literal_eval(r['grid']))==ast.literal_eval(a['grid']),
            same_block=list(ast.literal_eval(r['block']))==ast.literal_eval(a['block']),
            live_blocks=r['blocks'],isolated_blocks=a['blocks']))
    table('verify-matches',compared)
    table('verify-requests',req)
    table('verify-counters',data)
    print('Verified',len(req),'requests,',len(data),'main kernels across 8 Verify shapes')
    from analysis import write
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(13,8))
    fig.subplots_adjust(top=.83,bottom=.13,wspace=.23,hspace=.42,left=.092,right=.975)
    fig.text(.045,.94,'Qwen3-4B   /   DFlash target verification',fontsize=21,weight='bold',color='#163049')
    fig.text(.045,.89,'RTX 3080 Ti Laptop    •    BF16    •    Layer 0 and final vocabulary projection    •    Nsight Compute',fontsize=12)
    for ax,(key,title) in zip(axes.flat,[('blocks','Thread blocks'),('sm_active','SM active cycles (%)'),('dram','DRAM throughput (%)'),('tensor_active','Tensor pipe active cycles (%)')]):
        arr=[[x[key] for x in data if x['op']==op] for op in ['QKV','O','GateUp','Down','LMHead']]
        from matplotlib.colors import LogNorm,Normalize
        norm=LogNorm(1,max(max(r) for r in arr)) if key=='blocks' else Normalize(0,100)
        ax.imshow(arr,norm=norm,cmap='BuGn',aspect='auto')
        ax.set_title(title,loc='left',weight='bold')
        ax.set_xticks(range(8),['8*','16','32','64','128','256','512','1024'])
        ax.set_yticks(range(5),['QKV','O','GateUp','Down','LM Head'])
        for i,row in enumerate(arr):
            for j,v in enumerate(row):
                ax.text(j,i,str(v) if key=='blocks' else f'{v:.1f}',ha='center',va='center',fontsize=10,color='white' if norm(v)>.63 else '#102537')
        for spine in ax.spines.values():spine.set_visible(False)
        ax.tick_params(length=0,pad=6)
    fig.text(.05,.045,'Columns = verified rows M.   * Window 8 for M=8 only, otherwise 16.   Block colors use a log scale.   One observed forward per M.')
    buf=__import__('io').BytesIO()
    fig.savefig(buf,dpi=155,format='png')
    plt.close(fig)
    write('figures/verify.png',buf.getvalue())
