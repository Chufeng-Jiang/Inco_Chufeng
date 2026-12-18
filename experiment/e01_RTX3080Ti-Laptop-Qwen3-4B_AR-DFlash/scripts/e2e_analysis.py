"""Offline statistics for matched AR and DFlash requests; times in ms."""
import csv,hashlib,io,json,re,statistics as stats
from pathlib import Path
from collections import defaultdict
from e2e import schedule,validate,require,workload
mean=stats.mean
lengths=(512,1024,2048,4096)
sizes=range(1,5)

def write(path,content):
    p=Path(path)
    p.parent.mkdir(exist_ok=True)
    if p.exists():
        require(p.read_bytes()==content,'output changed: '+path)
    else:
        with p.open('xb') as f:f.write(content)

def table(name,items):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator='\n')
    w.writeheader()
    for row in items:
        w.writerow({k:round(v,6) if isinstance(v,float) else v for k,v in row.items()})
    write('tables/e2e-'+name+'.csv',f.getvalue().encode())

def read(mode):
    groups={}
    logs=defaultdict(list)
    for n,b in schedule():
        path=Path(f'raw/e2e-stream-{mode}-{n}-{b}.jsonl')
        rows=list(map(json.loads,path.read_text().splitlines()))
        require(len(rows)==7,str(path))
        sha=hashlib.sha256(json.dumps(workload(n)).encode()).hexdigest()
        for i,r in enumerate(rows):
            require((r['mode'],r['n'],r['bs'],r['rep'],r['input_sha'])==(mode,n,b,i-1,sha),'wrong order or input')
            validate(r)
            require([x['index'] for x in r['responses']]==list(range(b)),'slot index')
            for x in r['responses']:
                events=x['chunks']
                require(events[0]==[1,x['client_ttft']] and events[-1][0]==128 and x['client_last']<=r['wall'],'stream boundaries')
                require(all(i<=j and t<=u for (i,t),(j,u) in zip(events,events[1:])),'chunk order')
            logs[r['tag']].append(r)
        groups[n,b]=rows
    for tag,rows in logs.items():
        log=Path('logs',tag+'.log').read_text()
        require('max_total_num_tokens=17920' in log,tag)
        chunks=log.split('GET /server_info HTTP/1.1')[-1].split('POST /generate HTTP/1.1')[1:]
        require(len(chunks)==len(rows),(tag,len(chunks),len(rows)))
        import datetime,zoneinfo,bisect
        tz=zoneinfo.ZoneInfo("America/New_York")
        with open(f'raw/{tag}.csv') as f:
            source=csv.reader(f)
            next(source)
            samples=[(datetime.datetime.strptime(t,'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=tz).timestamp(),int(free),int(clock)) for t,used,free,temp,clock,flag in source]
        times=[t for t,_,_ in samples]
        for text,r in zip(chunks,rows):
            span=samples[bisect.bisect_left(times,r['start']):bisect.bisect_right(times,r['start']+r['wall'])]
            require(span,'missing GPU samples')
            r['min_free']=min(x[1] for x in span)
            r['clock_median']=stats.median(x[2] for x in span)
            text=text.split('Prefill batch,',1)[-1]
            counts=list(map(int,re.findall('Decode batch, #running-req: ([0-9]+)',text)))
            require(counts and max(counts)==r['bs'],(tag,r['n'],r['bs'],counts[:5]))
            r['full_steps']=counts.count(r['bs'])
            r['steps']=len(counts)
    return groups

def metrics(mode,n,b,rows):
    meta=[rep['meta_info'] for row in rows for rep in row['responses']]
    walls=[row['wall']*1000 for row in rows]
    replies=[rep for row in rows for rep in row['responses']]
    tt=1000*mean(x['client_ttft'] for x in replies)
    de=1000*mean(x['client_last']-x['client_ttft'] for x in replies)
    e=1000*mean(x['e2e_latency'] for x in meta)
    rounds=sum(x.get('spec_verify_ct',127) for x in meta)
    drafts=sum(x.get('spec_num_proposed_drafts',0) for x in meta)
    return dict(mode=mode,input=n,bs=b,batches=len(rows),flagged=sum(r['thermal'] for r in rows),
        client_batch_ms=mean(walls),client_median_ms=stats.median(walls),
        client_stdev_ms=stats.stdev(walls) if len(walls)>1 else '',
        server_request_ms=e,ttft_ms=tt,decode_ms=de,tpot_ms=de/127,
        aggregate_tok_s=128000*b/mean(walls),decode_tok_s_per_req=127000/de,
        round_ms=de*len(meta)/rounds,verify_count=rounds/len(meta) if drafts else '',
        accept_length=128*len(meta)/rounds if drafts else '',
        accept_rate=sum(x.get('spec_num_correct_drafts',0) for x in meta)/drafts if drafts else '')

def compute():
    modes={m:read(m) for m in ('ar','dflash')}
    summary=[]; comparison=[]; batches=[]; outputs=[]
    requests=[]
    for n in lengths:
        for b in sizes:
            groups=[v[n,b] for v in modes.values()]
            ar,df=[g[2:] for g in groups]
            for g in groups:
                for r in g:
                    v=metrics(r['mode'],n,b,[r])
                    v.update(rep=r['rep'],phase='warmup' if r['rep']<1 else 'measure',
                        min_free_mib=r['min_free'],median_sm_mhz=r['clock_median'],start=r['start'],wait_s=r['wait_s'],temp_pre=r['before']['temp'],temp_post=r['after']['temp'],
                        thermal_us=r['after']['thermal_us']-r['before']['thermal_us'],bs_match_lines=r['full_steps'],decode_lines=r['steps'])
                    batches.append(v)
                    for x in r['responses']:
                        requests.append(dict(mode=r['mode'],input=n,bs=b,rep=r['rep'],phase=v['phase'],slot=x['index'],
                            ttft_ms=x['client_ttft']*1000,last_ms=x['client_last']*1000,
                            tpot_ms=(x['client_last']-x['client_ttft'])*1000/127,events=len(x['chunks']),
                            verify_count=x['meta_info'].get('spec_verify_ct','')))
            a=metrics('ar',n,b,ar); d=metrics('dflash',n,b,df)
            summary.extend([a,d])
            diffs=[]
            for x,y in zip(ar,df,strict=True):
                for j,(u,v) in enumerate(zip(x['responses'],y['responses'],strict=True)):
                    first=next((i for i,(p,q) in enumerate(zip(u['output_ids'],v['output_ids']),1) if p!=q),0)
                    diffs.append(first)
                    outputs.append(dict(input=n,bs=b,rep=x['rep'],slot=j,first_difference_or_zero=first))
            clean=[[r for r in g if not r['thermal']] for g in (ar,df)]
            clean_speed=mean(r['wall'] for r in clean[0])/mean(r['wall'] for r in clean[1]) if all(clean) else ''
            comparison.append(dict(input=n,bs=b,e2e=a['client_batch_ms']/d['client_batch_ms'],
                decode=a['decode_ms']/d['decode_ms'],ar_ms=a['client_batch_ms'],dflash_ms=d['client_batch_ms'],
                ar_step_ms=a['round_ms'],dflash_round_ms=d['round_ms'],extra_ms=d['round_ms']-a['round_ms'],
                accept_length=d['accept_length'],accept_rate=d['accept_rate'],verify_ct=d['verify_count'],
                different=sum(bool(x) for x in diffs),total=len(diffs),ar_flag=a['flagged'],df_flag=d['flagged'],unflagged_e2e=clean_speed))
    return summary,comparison,batches,outputs,requests

def figures(comp):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm, Normalize
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'text.color':'#172c43','axes.labelcolor':'#172c43','xtick.color':'#324b61','ytick.color':'#324b61'})
    for key,title,unit in [('e2e','End-to-end speedup','Client batch time · AR / DFlash'),('decode','Decode speedup','Client time after first token · AR / DFlash'),('accept_length','DFlash acceptance length','Output tokens / verification rounds')]:
        fig,ax=plt.subplots(figsize=(8,5.9))
        fig.subplots_adjust(left=.16,right=.93,bottom=.19,top=.79)
        vals=[v[key] for v in comp]
        ratio=key!='accept_length'
        norm=TwoSlopeNorm(vmin=min(.95,min(vals)),vcenter=1.,vmax=max(1.05,max(vals))) if ratio else Normalize(min(vals)*.93,max(vals)*1.03)
        cmap=plt.get_cmap('BrBG' if ratio else 'BuGn')
        ax.imshow([vals[i:i+4] for i in range(0,16,4)],norm=norm,cmap=cmap,aspect='auto')
        for j,v in enumerate(comp):
            c=cmap(norm(v[key]))
            dark=sum(x*y for x,y in zip(c,[.299,.587,.114]))<.54
            mark=v['df_flag'] or (ratio and v['ar_flag'])
            ax.text(j%4,j//4,f"{v[key]:.2f}"+('×' if ratio else '')+('*' if mark else ''),ha='center',va='center',weight='bold',fontsize=15,color='white' if dark else '#112d40')
        for x in (.5,1.5,2.5):
            ax.axvline(x,color='white',lw=3)
            ax.axhline(x,color='white',lw=3)
        ax.set_xticks(range(4),sizes);ax.set_yticks(range(4),lengths)
        ax.set_xlabel('Batch size');ax.set_ylabel('Input tokens')
        ax.tick_params(length=0,pad=7)
        for spine in ax.spines.values():spine.set_visible(False)
        fig.text(.08,.91,title,size=19,weight='bold')
        fig.text(.08,.85,unit+'   /   Qwen3-4B   /   128 output tokens')
        fig.text(.08,.035,'* Thermal slowdown detected in at least one measured batch. All 5 batches included.',fontsize=9)
        f=io.BytesIO();fig.savefig(f,format='png',dpi=160);plt.close(fig)
        write('figures/e2e-'+key+'.png',f.getvalue())
    fig,axes=plt.subplots(2,2,figsize=(10,7),sharey=True)
    fig.subplots_adjust(top=.80,bottom=.14,wspace=.16,hspace=.36)
    for n,ax in zip(lengths,axes.flat):
        ax.set_title(f'{n} input tokens',loc='left',fontsize=12,weight='bold')
        ax.grid(axis='y',alpha=.22);ax.set_axisbelow(True)
        for field,color,label,mark in [('ar_step_ms','#176677','AR step','o'),('dflash_round_ms','#be562a','DFlash round','s')]:
            ax.plot(list(sizes),[c[field] for c in comp if c['input']==n],color=color,marker=mark,lw=2,label=label)
        ax.set_xticks(list(sizes));ax.set_ylim(bottom=0)
    fig.text(.07,.93,'Time per AR step and DFlash round',weight='bold',size=19)
    fig.text(.07,.875,'Client decode time / step count  ·  Includes scheduling and any thermal slowdown')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.97,.985),fontsize=10,frameon=False)
    fig.supxlabel('Batch size',y=.055);fig.supylabel('Milliseconds',x=.045)
    f=io.BytesIO();fig.savefig(f,format='png',dpi=160);plt.close(fig)
    write('figures/e2e-round.png',f.getvalue())

def run():
    summary,comp,batches,outputs,requests=compute()
    for name,items in [('summary',summary),('comparison',comp),('batches',batches),('outputs',outputs),('requests',requests)]:
        table(name,items)
    figures(comp)
    flagged=sum(x['flagged'] for x in summary)
    mismatch=sum(x['different'] for x in comp)
    clean=sum(not(x['ar_flag']+x['df_flag']) for x in comp)
    free={m:min(r['min_free_mib'] for r in batches if r['mode']==m and r['input']==4096 and r['bs']==4) for m in ('ar','dflash')}
    text=f"""# Qwen3-4B · AR 与 DFlash 端到端对照

RTX 3080 Ti Laptop 16 GiB，原生 SGLang，BF16，CUDA Graph，关闭前缀缓存与 Profiler。每请求固定生成 128 tokens。共 32 组，64 批预热，160 批正式测量。全部请求核对长度、零缓存和零撤回，每批核对调度日志中的实际最大解码并发。

最大配置 4096 × BS4 在两种模式各完成 7 批。按客户端起止时间匹配整卡约 200 ms 间隔采样，含预热的请求期最低空闲显存为 DFlash {free['dflash']} MiB、AR {free['ar']} MiB。采样可能漏过瞬时峰值。

## 结果

以下包含所有正式批次。比值大于 1 表示 DFlash 耗时较低。每行的热降频列分别为 AR 和 DFlash 标记批次数，各有 5 批。{flagged}/160 批出现热降频标记，{clean}/16 个配置对的全部正式批次均未标记。{mismatch}/200 对请求的输出 token 序列不同。相同输入和输出长度不保证两种解码路径相同。

| 输入 | BS | AR 批次 ms | DFlash 批次 ms | E2E 倍数 | Decode 倍数 | 接受长度 | AR 步 ms | DFlash 轮 ms | 热降频 AR/DF |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
"""
    for r in comp:
        text+='|{input}|{bs}|{ar_ms:.1f}|{dflash_ms:.1f}|{e2e:.3f}|{decode:.3f}|{accept_length:.2f}|{ar_step_ms:.2f}|{dflash_round_ms:.2f}|{ar_flag}/{df_flag}|\n'.format(**r)
    text+="""
## 图表

![端到端](../figures/e2e-e2e.png)
![解码](../figures/e2e-decode.png)
![接受长度](../figures/e2e-accept_length.png)
![每轮耗时](../figures/e2e-round.png)

## 统计口径

- E2E 倍数按 AR 与 DFlash 五次客户端批次墙钟均值之比。客户端计时从请求构建到读到流式结束标记，包含流式解析，不含冷却和服务启动。TTFT 以客户端收到首个含 token 的事件为准，服务端报告的每请求延迟单独列出。
- Decode = 客户端收到最后 token 与首 token 的时间差，TPOT = Decode / 127，解码吞吐为 127 / 平均 Decode 秒数。聚合吞吐为 128 × BS / 平均批次秒数。
- AR 每步取 Decode / 127，DFlash 每轮取全部请求 Decode 之和 / 验证轮数之和。均含服务调度，不能直接当作 GPU Kernel 时间。接受长度按完成 token 总数 / 验证次数，接受率按正确草稿数 / 提议总数，两者分母不同。
- 批前和批后的软件热降频状态或累计计数变化触发标记，所有批次保留。unflagged_e2e 只比较两边未标记批次的各自均值，任一边没有可用批次则留空。样本很少，降频和模式先后顺序都可能干扰结果。不同输入采用重复构造，不外推到其他文本。
- 批次内为相同提示，以控制输入差异。仅原生基线，无法单独归因于 M=32 的算法选择。

[复现](../instruction.md) · [32 组汇总](../tables/e2e-summary.csv) · [16 对比较](../tables/e2e-comparison.csv) · [逐批记录](../tables/e2e-batches.csv) · [逐请求时间](../tables/e2e-requests.csv) · [输出差异](../tables/e2e-outputs.csv)
"""
    write('reports/e2e.md',text.encode())
    print('Validated',len(summary),'groups,',len(batches),'batches,',flagged,'thermal flags,',mismatch,'different output pairs')

