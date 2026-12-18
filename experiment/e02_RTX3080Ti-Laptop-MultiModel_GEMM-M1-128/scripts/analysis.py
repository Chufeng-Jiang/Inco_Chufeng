from pathlib import Path as P
import json,csv,gzip,io,statistics as st,math,ast

def write(path,data):
    p=P(path)
    if p.exists():
        if p.read_bytes()!=data:raise ValueError('Changed '+path)
    else:p.write_bytes(data)

def table(name,rows):
    f=io.StringIO()
    w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    write('tables/'+name+'.csv',f.getvalue().encode())

def read(key):
    d=json.loads(P('raw/'+key+'.json').read_text())
    n,k=d['N'],d['K']
    tests=[dict(t) for t in d['tests']]
    assert len(tests)==9 and all(sorted(t)==list(range(1,129)) for t in tests)
    with gzip.open('traces/'+key+'.json.gz') as f:
        events=sorted([e for e in json.load(f)['traceEvents'] if e.get('cat')=='kernel'],key=lambda e:e['ts'])
    groups=[]
    for e in events:
        name=e['name'].lower()
        if 'gemm' in name or 'gemv' in name:groups.append([e])
        elif 'splitkreduce' in name:groups[-1].append(e)
        else:raise ValueError((key,e['name']))
    assert len(groups)==128,(key,len(groups))
    rows=[]
    for m,group in enumerate(groups,1):
        times=[t[m] for t in tests]
        q1,us,q3=st.quantiles(times,method='inclusive')
        assert min(times)>0
        a=group[0]['args']
        sig=(group[0]['name'],a['grid'],a['block'],len(group))
        prev=rows[-1]['us'] if rows else us
        rows.append(dict(model=d['model'],op=d['op'],M=m,K=k,N=n,us=round(us,4),p25=round(q1,4),p75=round(q3,4),
            change_pct=round((us/prev-1)*100,2),dispatch_change=int(m>1 and sig!=last),
            tflops=round(2*m*n*k/us/1e6,4),effective_GBs=round(2*(m*k+k*n+m*n)/us/1e3,3),
            blocks=math.prod(a['grid']),grid=a['grid'],block=a['block'],reductions=len(group)-1,kernel=group[0]['name']))
        last=sig
    return rows

def select(rows):
    jumps=sorted((r for r in rows if r['dispatch_change']),key=lambda r:abs(r['change_pct']),reverse=True)
    pts={16,17,31,32,33,48,64}
    for r in jumps+sorted(rows[1:],key=lambda r:abs(r['change_pct']),reverse=True)[:1]:
        pts.update([r['M']-1,r['M']])
    return sorted(pts)

def run(mode):
    groups={m+'-'+op:read(m+'-'+op) for m in ['4B','8B'] for op in ['QKV','O','GateUp','Down','LMHead']}
    rows=sum(groups.values(),[])
    points={key:select(v) for key,v in groups.items()}
    table('scan',rows)
    table('transitions',[r for r in rows if r['dispatch_change'] or abs(r['change_pct'])>=20])
    write('tables/points.json',json.dumps(points,indent=2).encode())
    print(len(rows),'shapes',sum(map(len,points.values())),'counter points')
    for key,v in groups.items():
        print(key,[(r['M'],r['blocks'],r['us']) for r in v if r['M'] in points[key]])
    if mode=='offline':
        counters(groups,points)
        plot(groups)
        boundaries(groups)


def canonical(name):
    return name.replace('internal::gemvx::kernel','internal::kernel').replace('!(false)','!T7').replace('> >','>>').split('>(')[0].replace('false','0').replace('true','1').replace('__nv_bfloat16 const','const __nv_bfloat16')

def counters(groups,points):
    with open('raw/boundary.csv') as f:
        reader=csv.DictReader(f)
        assert next(reader)['gpu__time_duration.sum']=='ns'
        data=list(reader)
    result=[]
    for key,ms in points.items():
        for m in ms:
            v=groups[key][m-1]
            main=data.pop(0)
            assert canonical(main['Kernel Name'])==canonical(v['kernel']),(key,m,main['Kernel Name'],v['kernel'])
            assert list(ast.literal_eval(main['Grid Size']))==v['grid'] and list(ast.literal_eval(main['Block Size']))==v['block']
            extra=0
            for _ in range(v['reductions']):
                red=data.pop(0)
                assert 'splitKreduce' in red['Kernel Name']
                extra+=float(red['gpu__time_duration.sum'])/1000
            def pct(s,den='elapsed'):
                return float(main[s+'.avg.pct_of_peak_sustained_'+den])
            result.append(dict(series=key,M=m,blocks=v['blocks'],event_us=v['us'],id=main['ID'],
                main_us=float(main['gpu__time_duration.sum'])/1000,reduce_us=extra,
                sm_active=pct('sm__cycles_active'),dram=pct('dram__throughput'),sm_throughput=pct('sm__throughput'),
                tensor_active=pct('sm__pipe_tensor_cycles_active'),occupancy=pct('sm__warps_active','active'),
                read_bytes=main['dram__bytes_read.sum'],write_bytes=main['dram__bytes_write.sum'],
                sm_mhz=round(float(main['sm__cycles_elapsed.avg.per_second'])/1e6,2)))
    assert not data
    table('counters',result)

def plot(groups):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    for name,fields in [('latency',[('us','Latency (µs)  ·  median and IQR'),('blocks','Grid size  ·  blocks, log scale')]),
                        ('rates',[('effective_GBs','Effective GB/s  ·  logical bytes'),('tflops','Effective TFLOP/s')])]:
        fig,axes=plt.subplots(5,2,figsize=(14,13),sharex=True)
        fig.subplots_adjust(left=.12,right=.975,top=.88,bottom=.075,hspace=.27,wspace=.17)
        fig.text(.045,.952,'Qwen3   /   Small-M projection sweep',size=21,weight='bold',color='#132e43')
        fig.text(.045,.917,'RTX 3080 Ti Laptop     •     BF16     •     M = 1–128     •     Vertical guides every 16 rows',size=12)
        for i,op in enumerate(['QKV','O','GateUp','Down','LMHead']):
            for j,(field,title) in enumerate(fields):
                ax=axes[i,j]
                if not i:ax.set_title(title,loc='left',weight='bold')
                if not j:ax.set_ylabel(op,weight='bold',labelpad=8)
                for model,color in [('4B','#057580'),('8B','#d2541b')]:
                    v=groups[model+'-'+op]
                    x=list(range(1,129))
                    ax.plot(x,[r[field] for r in v],lw=1.6,color=color,label=model)
                    if field=='us':ax.fill_between(x,[r['p25'] for r in v],[r['p75'] for r in v],color=color,alpha=.14)
                if field=='blocks':
                    ax.set_yscale('log')
                    ax.axhline(58,color='#555',ls='--',lw=.9)
                else:
                    ax.set_ylim(bottom=0)
                    ax.yaxis.set_major_locator(MaxNLocator(4))
                ax.set_xticks([1]+list(range(16,129,16)))
                ax.set_xlim(1,128)
                ax.spines[['top','right']].set_visible(False)
                ax.grid(alpha=.19)
                if i==4:ax.set_xlabel('M')
        fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=2,loc='upper right',bbox_to_anchor=(.97,.979),frameon=False,fontsize=13)
        fig.text(.045,.018,'Dashed line = 58 SMs. Graph replay times include adjacent reduction kernels.' if name=='latency' else 'Rates use logical input, weight and output sizes. They are not hardware counter measurements.')
        buf=io.BytesIO()
        fig.savefig(buf,dpi=130,format='png')
        plt.close(fig)
        write('figures/'+name+'.png',buf.getvalue())

def boundaries(groups):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    import numpy as np
    fig,axes=plt.subplots(3,1,figsize=(14,11),height_ratios=[1,1,1.15])
    fig.subplots_adjust(left=.135,right=.97,top=.90,hspace=.44,bottom=.08)
    fig.text(.04,.953,'Dispatch boundaries and hardware counters',fontsize=21,weight='bold',color='#132e43')
    ax=axes[0]
    segments=[]
    for i,(key,v) in enumerate(groups.items()):
        starts=[1]+[x['M'] for x in v if x['dispatch_change']]+[129]
        for j,(a,b) in enumerate(zip(starts,starts[1:])):
            ax.barh(i,b-a,left=a-.5,color=['#147886','#91cfca'][j%2],height=.78)
            if b-a>=5:ax.text((a+b-1)/2,i,str(v[a-1]['blocks']),ha='center',va='center',color='white' if j%2==0 else '#102e44',size=8)
            segments.append(dict(series=key,first=a,last=b-1,blocks=v[a-1]['blocks'],kernel=v[a-1]['kernel'],grid=v[a-1]['grid'],block=v[a-1]['block'],reductions=v[a-1]['reductions']))
    table('segments',segments)
    ax.set_yticks(range(10),list(groups),size=9)
    ax.invert_yaxis()
    ax.set_title('Alternating bands mark launch changes   /   labels show main kernel block count',loc='left')
    ax.set_xticks([1]+list(range(16,129,16)))
    ax.set_xlim(.5,128.5)
    ax.set_xlabel('M')
    with open('tables/counters.csv') as f:rows=list(csv.DictReader(f))
    for ax,col,label in zip(axes[1:],['sm_active','dram'],['SM active cycles (%)','DRAM throughput (%)']):
        arr=np.full((10,128),np.nan)
        for r in rows:arr[list(groups).index(r['series']),int(r['M'])-1]=float(r[col])
        x=np.where(np.isfinite(arr).any(axis=0))[0]
        ax.imshow(arr[:,x],vmin=0,vmax=100,cmap='viridis',aspect='auto')
        ax.set_facecolor('#ebeff3')
        ax.set_xticks(range(len(x)),x+1,rotation=90,size=8)
        ax.set_yticks(range(10),list(groups),size=9)
        ax.set_title(label+'   /   sampled M only',loc='left')
        for i,j in zip(*np.where(np.isfinite(arr[:,x]))):
            z=arr[i,x[j]]
            ax.text(j,i,str(round(z)),ha='center',va='center',size=7,color='black' if z>60 else 'white')
    fig.text(.135,.025,'Gray = not sampled. Replay clock rates vary. See counters.csv for exact values.')
    buf=io.BytesIO()
    fig.savefig(buf,format='png',dpi=160)
    plt.close(fig)
    write('figures/boundaries.png',buf.getvalue())
