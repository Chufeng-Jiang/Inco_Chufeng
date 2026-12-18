import time,json,random,hashlib,os
from pathlib import Path
from benchmark import inputs,telemetry,require
from profiler import request

from profiler import BASE, Request, urlopen

def stream_batch(body,t0):
    replies={}
    req=Request(BASE+'/generate',json.dumps(body).encode(),{'Content-Type':'application/json'})
    with urlopen(req,timeout=300) as f:
        for line in f:
            if not line.startswith(b'data:'):continue
            elapsed=time.perf_counter()-t0
            payload=line[5:].strip()
            if payload==b'[DONE]':break
            obj=json.loads(payload)
            m=obj['meta_info']
            n=m['completion_tokens']
            if not n:continue
            r=replies.setdefault(m['id'],dict(index=obj.get('index',len(replies)),client_ttft=elapsed,chunks=[],output_ids=[]))
            r['chunks'].append([n,elapsed])
            if len(r['output_ids'])<n:r['client_last']=elapsed
            r['meta_info']=m
            ids=obj['output_ids']
            if len(ids)==n:r['output_ids']=ids
            else:r['output_ids'].extend(ids)
    return sorted(replies.values(),key=lambda x:x['index'])

def workload(n):
    pool=inputs()
    k=512 if n<=1024 else 2048
    ids=pool[f'{k}A']*(n//k)
    require(len(ids)==n,'input')
    return ids

def schedule():
    cases=[(n,b) for n in (512,1024,2048,4096) for b in range(1,5)]
    random.Random(731).shuffle(cases)
    return cases

def validate(row):
    mode,n,b=row['mode'],row['n'],row['bs']
    require(len(row['responses'])==b and row['wall']>0,'wrong batch')
    for reply in row['responses']:
        m=reply['meta_info']
        require((m['prompt_tokens'],m['completion_tokens'],m['cached_tokens'],m['num_retractions'])==(n,128,0,0) and len(reply['output_ids'])==128,'wrong workload')
        require(reply['client_last']>reply['client_ttft']>0,'latency')
        require(bool(m.get('spec_verify_ct'))==(mode=='dflash'),'mode')
        if mode=='dflash':require(m['spec_num_proposed_drafts']==15*m['spec_verify_ct'],'draft block')

def collect(mode,tag):
    for n,b in schedule():
        dest=Path(f'raw/e2e-stream-{mode}-{n}-{b}.jsonl')
        if dest.exists():
            done=[json.loads(l) for l in dest.read_text().splitlines()]
            for row in done:validate(row)
            require(len(done)==7,'incomplete block '+str(dest))
            continue
        ids=workload(n)
        body=dict(input_ids=[ids]*b if b>1 else ids,stream=True,sampling_params=dict(temperature=0,max_new_tokens=128,ignore_eos=True))
        with dest.open('x') as out:
            for i in range(7):
                t=time.monotonic()
                before=telemetry()
                while (before['temp']>79 or before['thermal']=='Active') and time.monotonic()-t<6:
                    time.sleep(1)
                    before=telemetry()
                start=time.time()
                t0=time.perf_counter()
                resp=stream_batch(body,t0)
                wall=time.perf_counter()-t0
                after=telemetry()

                row=dict(tag=tag,mode=mode,n=n,bs=b,rep=i-1,start=start,wall=wall,wait_s=t0-t,before=before,after=after,
                         thermal=before['thermal_us']!=after['thermal_us'] or 'Active' in (before['thermal'],after['thermal']),
                         input_sha=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                         responses=resp if isinstance(resp,list) else [resp])
                print(json.dumps(row),file=out,flush=True)
                validate(row)
                print(mode,n,b,i-1,round(wall,3),before['temp'],after['temp'],row['thermal'],round(row['wait_s'],2),flush=True)

import signal,subprocess,socket,platform,sys
from profiler import save, ROOT
def run(stamp,args_fn,only=None):
    Path('raw').mkdir(exist_ok=True)
    item=json.loads(Path('metadata/data-files.json').read_text())['benchmark_prompt']
    raw=(ROOT/item['path']).read_bytes()
    require(hashlib.sha256(raw).hexdigest()==item['sha256'],'input')

    import importlib.metadata as im
    env=dict(host=platform.node(),torch=im.version('torch'),python=sys.version,commit=subprocess.check_output(['git','-C',ROOT/'sglang','rev-parse','HEAD'],text=True).strip())
    require(env['commit']==(ROOT/'env/commit').read_text().strip() and not subprocess.check_output(['git','-C',ROOT/'sglang','status','--porcelain']),'SGLang changed')
    subprocess.run(['nvidia-smi'],check=True)
    for mode in ([only] if only else ['dflash','ar']):
        if all(Path(f"raw/e2e-stream-{mode}-{n}-{b}.jsonl").exists() and len(Path(f"raw/e2e-stream-{mode}-{n}-{b}.jsonl").read_text().splitlines())==7 for n,b in schedule()):continue
        with socket.socket() as sock:
            require(sock.connect_ex(('127.0.0.1',31846))!=0,'port busy')
        tag=f'e2e-server-{mode}-{stamp}'
        args=args_fn(mode,4,1)
        for flag,value in [('--context-length','4608'),('--max-total-tokens','17920'),('--mem-fraction-static','0.79')]:
            args[args.index(flag)+1]=value
        args+=['--cuda-graph-bs-decode','1','2','3','4','--chunked-prefill-size','2048']
        save(f'metadata/{tag}.json',dict(env=env,args=args,source=item,recipe='512A or 2048A repeated 1 or 2 times, identical within batch',order=schedule(),warmup=2,repeats=5,sampling=dict(temperature=0,max_new_tokens=128,ignore_eos=True)))
        print(tag,args,flush=True)
        with open(f'logs/{tag}.log','x') as log,open(f'raw/{tag}.csv','x') as gpu:
            monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,memory.used,memory.free,temperature.gpu,clocks.sm,clocks_event_reasons.sw_thermal_slowdown','--format=csv,nounits','-lms','200'],stdout=gpu)
            proc=None
            try:
                proc=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                for _ in range(360):
                    require(proc.poll() is None,'server stopped, see '+tag)
                    try:
                        request('/health')
                        break
                    except OSError:time.sleep(1)
                else: raise TimeoutError(tag)
                cfg=json.loads(request('/server_info'))
                require(cfg['max_running_requests']==4 and cfg['disable_radix_cache'],'server config')
                collect(mode,tag)
            finally:
                monitor.terminate()
                monitor.wait()
                if proc and proc.poll() is None:
                    os.killpg(proc.pid,signal.SIGINT)
                    try:proc.wait(timeout=45)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid,signal.SIGTERM)
                        proc.wait(timeout=30)

