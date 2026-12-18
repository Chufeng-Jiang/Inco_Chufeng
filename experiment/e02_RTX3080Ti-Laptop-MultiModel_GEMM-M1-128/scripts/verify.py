from pathlib import Path as P
import hashlib,os,sys,time,json,subprocess,platform
def run(mode):
    if mode=='verify-offline':
        import verify_analysis
        return verify_analysis.run()
    ms=list(map(int,mode.split('-')[1:]))
    width=8 if ms==[8] else 16
    assert all(m in (8,16,32,64,128,256,512,1024) and m%width==0 for m in ms)
    files=json.loads(P('metadata/data-files.json').read_text())
    for name,sha in files.items():
        if '8B' in name:continue
        with open('../../'+name,'rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=sha:raise ValueError(name)
    ids=json.loads(P('../../data/prompts/qwen3-4b-field-notes.json').read_text())['512A'][:32]
    models=P('../../data/models').absolute()
    eng=dict(model_path=str(models/'Qwen3-4B'),speculative_draft_model_path=str(models/'Qwen3-4B-DFlash-b16'),
        speculative_algorithm='DFLASH',speculative_num_draft_tokens=width,dtype='bfloat16',kv_cache_dtype='bf16',
        attention_backend='flashinfer',speculative_draft_attention_backend='flashinfer',speculative_draft_kv_cache_dtype='bf16',
        disable_prefill_cuda_graph=True,disable_decode_cuda_graph=True,disable_radix_cache=True,
        max_running_requests=max(ms)//width,mem_fraction_static=.77,watchdog_timeout=900,max_total_tokens=6144,
        chunked_prefill_size=4096,context_length=256,random_seed=731,log_level='info',decode_log_interval=1)
    tag='live-'+str(width)+'-'+str(time.time_ns())
    base=P('raw',tag).absolute()
    print(tag,flush=True)
    cmd=[os.getenv('NCU','/opt/nvidia/nsight-compute/2025.1.1/ncu')]
    metrics=next(l.split('=',1)[1] for l in P('scripts/ncu.sh').read_text().splitlines() if l.startswith('metrics='))
    args=cmd+['--target-processes','all','--profile-from-start','off','--clock-control','none','--cache-control','all',
        '--kernel-name-base','demangled','--kernel-name','regex:.*(gemm|gemv|splitKreduce).*','--metrics',metrics,'--export','traces/'+tag,sys.executable,'-B','scripts/live.py']
    cfg=dict(ms=ms,width=width,ids=ids,engine=eng,sampling=dict(temperature=0,ignore_eos=True,max_new_tokens=32),
             host=platform.node(),args=args,commit=subprocess.check_output(['git','-C','../../sglang','rev-parse','HEAD'],text=True).strip())
    P(str(base)+'-config.json').write_text(json.dumps(cfg,indent=2))
    subprocess.run(cmd+['--version'],check=True)
    subprocess.run(['nvidia-smi'],check=True)
    with open(str(base)+'-gpu.csv','x') as f:
        monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,memory.free,temperature.gpu,clocks.sm,clocks.mem,clocks_event_reasons.sw_thermal_slowdown','--format=csv,nounits','-lms','200'],stdout=f)
        try:subprocess.run(args,check=True,env=dict(os.environ,VERIFY_PREFIX=str(base),VERIFY_WIDTH=str(width)))
        finally:monitor.terminate();monitor.wait()
    with open(str(base)+'-ncu.csv','x') as f:
        subprocess.run(cmd+['--import','traces/'+tag+'.ncu-rep','--page','raw','--csv','--print-units','base'],stdout=f,check=True)
