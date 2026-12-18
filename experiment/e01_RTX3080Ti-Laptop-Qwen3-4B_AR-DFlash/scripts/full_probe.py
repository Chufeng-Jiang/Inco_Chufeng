import torch, json, sys, hashlib, platform
from pathlib import Path
from safetensors import safe_open
from torch.nn.functional import linear

def main():
    torch.manual_seed(731)
    p=torch.cuda.get_device_properties(0)
    print(platform.node(),torch.__version__,torch.version.cuda,p,flush=True)
    model=json.loads(Path('metadata/models.json').read_text())['target']
    folder=Path('../../data/models')/model['directory']
    config=(folder/'config.json').read_bytes()
    assert hashlib.sha256(config).hexdigest()==model['config_sha256'] and json.loads(config)['tie_word_embeddings']
    parts={'QKV':['self_attn.q','self_attn.k','self_attn.v'],'O':['self_attn.o'],
           'GateUp':['mlp.gate','mlp.up'],'Down':['mlp.down'],'LMHead':[]}
    pieces={k:['model.layers.0.'+v+'_proj.weight' for v in vs] or ['model.embed_tokens.weight'] for k,vs in parts.items()}
    names=set(sum(pieces.values(),[]))
    weights={}
    for filename,sha in model['weights_sha256'].items():
        path=folder/filename
        with safe_open(path,framework='pt',device='cpu') as f:
            keys=set(names)&set(f.keys())
            if not keys: continue
            with path.open('rb') as fp:
                if hashlib.file_digest(fp,'sha256').hexdigest()!=sha: raise ValueError(filename)
            print(filename,sha,flush=True)
            for name in keys:
                weights[name]=f.get_tensor(name).cuda()
        if names==weights.keys():break
    matrices={k:torch.cat([weights[v] for v in vs]) if len(vs)>1 else weights[vs[0]] for k,vs in pieces.items()}
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for m in (1,2,3,4,16,32,48,64):
            for name,(N,K) in zip(parts,[(6144,2560),(2560,4096),(19456,2560),(2560,9728),(151936,2560)]):
                w=matrices[name]
                assert w.dtype==torch.bfloat16 and w.shape==(N,K)
                x=torch.randn((m,K),device='cuda',dtype=w.dtype)
                for _ in range(5): y=linear(x,w)
                stream.synchronize()
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    y=linear(x,w)
                graph.replay()
                stream.synchronize()
                print(m,name,flush=True)
                torch.cuda.cudart().cudaProfilerStart()
                graph.replay()
                stream.synchronize()
                torch.cuda.cudart().cudaProfilerStop()
if __name__=='__main__':
    main()
