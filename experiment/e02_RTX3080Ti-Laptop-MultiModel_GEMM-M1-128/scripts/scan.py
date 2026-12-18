import torch,random,platform,json,hashlib,time,subprocess,sys
from pathlib import Path as P
from safetensors import safe_open
from torch.nn.functional import linear

ops=['QKV','O','GateUp','Down','LMHead']
seed=731
def weights(model):
    info=json.loads(P('metadata/models.json').read_text())[model]
    root=P('../../data/models')/info['directory']
    for name,sha in info['sha256'].items():
        with (root/name).open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=sha:raise ValueError(name)
    c=json.loads((root/'config.json').read_text())
    h,i=c['hidden_size'],c['intermediate_size']
    q=c['head_dim']*c['num_attention_heads']
    kv=c['head_dim']*c['num_key_value_heads']
    shapes=[(q+2*kv,h),(h,q),(2*i,h),(h,i),(c['vocab_size'],h)]
    parts=[['self_attn.q','self_attn.k','self_attn.v'],['self_attn.o'],['mlp.gate','mlp.up'],['mlp.down'],[]]
    idx=json.loads((root/'model.safetensors.index.json').read_text())['weight_map']
    for op,p,shape in zip(ops,parts,shapes):
        keys=['model.layers.0.'+x+'_proj.weight' for x in p] or ['model.embed_tokens.weight' if c['tie_word_embeddings'] else 'lm_head.weight']
        tensors=[]
        for key in keys:
            if idx[key] not in info['sha256']:raise ValueError(key)
            with safe_open(root/idx[key],framework='pt',device='cpu') as f:tensors.append(f.get_tensor(key).cuda())
        w=torch.cat(tensors) if len(tensors)>1 else tensors[0]
        if tuple(w.shape)!=shape or w.dtype!=torch.bfloat16:raise ValueError(key)
        yield op,w

def graph(x,w):
    for _ in range(3):y=linear(x,w)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y=linear(x,w)
    g.replay()
    return g,y

def sweep(model,op,w):
    key=model+'-'+op
    path=P('raw',key+'.json')
    trace=P('traces',key+'.json.gz')
    if path.exists() or trace.exists():raise FileExistsError(key)
    n,k=w.shape
    x=torch.randn((128,k),device='cuda',dtype=w.dtype)
    order=list(range(1,129))
    rng=random.Random(seed)
    graphs={m:graph(x[:m],w) for m in order}
    torch.cuda.synchronize()
    tests=[]
    for repeat in range(9):
        rng.shuffle(order)
        ev=[torch.cuda.Event(enable_timing=True) for _ in range(129)]
        for e in ev:e.record()
        torch.cuda.synchronize()
        ev[0].record()
        for j,m in enumerate(order):
            graphs[m][0].replay()
            ev[j+1].record()
        torch.cuda.synchronize()
        tests.append([(m,ev[j].elapsed_time(ev[j+1])*1000) for j,m in enumerate(order)])
        time.sleep(.12)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
        for m in range(1,129):graphs[m][0].replay()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(trace))
    path.write_text(json.dumps(dict(model=model,op=op,N=n,K=k,tests=tests)))
    print(key,n,k,len(tests),flush=True)

def run(mode):
    torch.manual_seed(seed)
    print(platform.node(),sys.version,torch.__version__,torch.version.cuda,torch.cuda.get_device_properties(0),seed)
    subprocess.run(['nvidia-smi'],check=True)
    if mode=='probe':points=json.loads(P('tables/points.json').read_text())
    with torch.cuda.stream(torch.cuda.Stream()):
        for model in ('4B','8B'):
            for op,w in weights(model):
                if mode=='scan':
                    sweep(model,op,w)
                    time.sleep(1.5)
                else:
                    for m in points[model+'-'+op]:
                        x=torch.randn((m,w.shape[1]),device='cuda',dtype=w.dtype)
                        g,y=graph(x,w)
                        torch.cuda.synchronize()
                        print(model,op,m,flush=True)
                        torch.cuda.cudart().cudaProfilerStart()
                        g.replay()
                        torch.cuda.synchronize()
                        torch.cuda.cudart().cudaProfilerStop()
                        del g,y
