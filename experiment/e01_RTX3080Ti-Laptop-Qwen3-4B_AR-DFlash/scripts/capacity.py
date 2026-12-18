import json,os,signal,subprocess,time,socket,hashlib,platform,sys
from pathlib import Path
from profiler import request, save, ROOT, require

def run(stamp,args_fn,only=None):
    Path('raw').mkdir(exist_ok=True)
    item=json.loads(Path('metadata/data-files.json').read_text())['benchmark_prompt']
    raw=(ROOT/item['path']).read_bytes()
    require(hashlib.sha256(raw).hexdigest()==item['sha256'],'input')
    ids=json.loads(raw)['2048A']*2
    require(len(ids)==4096,'length')
    body=dict(input_ids=[ids]*4,stream=False,sampling_params=dict(temperature=0,max_new_tokens=128,ignore_eos=True))
    import importlib.metadata as im
    env=dict(host=platform.node(),torch=im.version('torch'),python=sys.version,commit=subprocess.check_output(['git','-C',ROOT/'sglang','rev-parse','HEAD'],text=True).strip())
    require(env['commit']==(ROOT/'env/commit').read_text().strip() and not subprocess.check_output(['git','-C',ROOT/'sglang','status','--porcelain']),'SGLang changed')
    subprocess.run(['nvidia-smi'],check=True)
    for mode in ([only] if only else ['dflash','ar']):
        with socket.socket() as sock:
            require(sock.connect_ex(('127.0.0.1',31846))!=0,'port busy')
        tag=f'capacity-{mode}-{stamp}'
        args=args_fn(mode,4,1)
        for flag,value in [('--context-length','4608'),('--max-total-tokens','17920'),('--mem-fraction-static','0.79')]:
            args[args.index(flag)+1]=value
        args+=['--cuda-graph-bs-decode','1','2','3','4','--chunked-prefill-size','2048']
        save(f'metadata/{tag}.json',dict(env=env,args=args,source=item,recipe='2048A twice per request, 4 identical requests',sampling=body['sampling_params']))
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
                print(tag,'request',time.time(),flush=True)
                data=json.loads(request('/generate',body))
                save(f'raw/{tag}.json',data)
                require(len(data)==4,'count')
                for d in data:
                    m=d['meta_info']
                    print({k:m.get(k) for k in ('prompt_tokens','completion_tokens','cached_tokens','num_retractions','spec_verify_ct','e2e_latency')})
                    require((m['prompt_tokens'],m['completion_tokens'],m['cached_tokens'],m['num_retractions'])==(4096,128,0,0) and bool(m.get('spec_verify_ct'))==(mode=='dflash'),'workload')
            finally:
                monitor.terminate()
                monitor.wait()
                if proc and proc.poll() is None:
                    os.killpg(proc.pid,signal.SIGINT)
                    try:proc.wait(timeout=45)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid,signal.SIGTERM)
                        proc.wait(timeout=30)

def offline():
    import re,csv,io,datetime
    from zoneinfo import ZoneInfo
    buf=io.StringIO()
    w=csv.writer(buf,lineterminator='\n')
    w.writerow('mode trace_tag request_count input_each output_each retractions decode_bs4_steps max_token_log peak_gpu_used_MiB min_free_MiB request_min_free_MiB sample_count'.split())
    for mode in ('dflash','ar'):
        src,=Path('raw').glob('capacity-'+mode+'-*.json')
        tag=src.stem
        data=json.loads(src.read_text())
        meta=[x['meta_info'] for x in data]
        require(len(data)==4 and all((x['prompt_tokens'],x['completion_tokens'],x['cached_tokens'],x['num_retractions'])==(4096,128,0,0) and bool(x.get('spec_verify_ct'))==(mode=='dflash') for x in meta),'invalid response')
        log=Path(f'logs/{tag}.log').read_text()
        steps=re.findall(r'Decode batch, #running-req: 4, #token: (\d+)',log)
        require(steps and 'max_total_num_tokens=17920' in log,'batch or capacity mismatch')
        with open(f'raw/{tag}.csv') as f:
            rows=list(csv.reader(f))[1:]
        start=min(x['request_received_ts'] for x in meta)
        end=max(x['request_finished_ts'] for x in meta)
        during=[int(r[2]) for r in rows if start<=datetime.datetime.strptime(r[0],'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=ZoneInfo("America/New_York")).timestamp()<=end]
        row=[mode,tag,4,4096,128,0,len(steps),max(map(int,steps)),max(int(r[1]) for r in rows),min(int(r[2]) for r in rows),min(during),len(rows)]
        w.writerow(row)
        print(*row)
    path=Path('tables/capacity.csv')
    if path.exists():require(path.read_text()==buf.getvalue(),'summary differs')
    else:path.write_text(buf.getvalue())
