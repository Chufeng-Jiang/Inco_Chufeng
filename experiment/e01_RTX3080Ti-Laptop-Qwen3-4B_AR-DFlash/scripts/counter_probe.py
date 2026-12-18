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
    names=['model.layers.0.'+s+'.weight' for s in ('self_attn.o_proj','mlp.down_proj')]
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
        if len(weights)==2:break
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for m in (1,2,3,4,16,32,48,64):
            for name,K in zip(names,(4096,9728)):
                w=weights[name]
                assert w.dtype==torch.bfloat16 and w.shape==(2560,K)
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
