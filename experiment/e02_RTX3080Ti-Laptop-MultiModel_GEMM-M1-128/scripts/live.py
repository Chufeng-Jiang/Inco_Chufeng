"""SGLang Engine launcher. Only instrument target Verify inside this process tree."""
import sys,os,json,time,importlib.machinery
from pathlib import Path
base=Path(os.environ['VERIFY_PREFIX'])
def dest(s):return Path(str(base)+s)
seen=set()

def observe(cls):
    import torch
    original=cls.forward
    def forward(self,input_ids,positions,forward_batch,*args,**kwargs):
        def execute():return original(self,input_ids,positions,forward_batch,*args,**kwargs)
        if not forward_batch.forward_mode.is_target_verify():return execute()
        marker=dest('.arm')
        if not marker.exists():return execute()
        want=int(marker.read_text())
        m=input_ids.numel()
        bs=int(forward_batch.batch_size)
        if (m!=want or m in seen or bs*int(os.environ['VERIFY_WIDTH'])!=m):return execute()
        seen.add(m)
        calls=[]
        def record(module,inputs):
            calls.append([type(module).__name__,list(inputs[0].shape)])
        handles=[]
        for layer in self.model.layers:
            for mod in [layer.self_attn.qkv_proj,layer.self_attn.o_proj,layer.mlp.gate_up_proj,layer.mlp.down_proj]:
                handles.append(mod.register_forward_pre_hook(record))
        def pause(module,inputs,output):
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
        def resume(module,inputs,output):
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
        handles.append(self.model.layers[0].mlp.down_proj.register_forward_hook(pause))
        handles.append(self.model.layers[-1].mlp.down_proj.register_forward_hook(resume))
        torch.cuda.synchronize()
        print('CAPTURE BEGIN',m,bs,flush=True)
        torch.cuda.cudart().cudaProfilerStart()
        try:
            out=execute()
            torch.cuda.synchronize()
        finally:
            torch.cuda.cudart().cudaProfilerStop()
            for h in handles:h.remove()
        data=dict(m=m,bs=bs,mode=forward_batch.forward_mode.name,pid=os.getpid(),calls=calls,
                  logits=list(out.next_token_logits.shape))
        dest(f'-{m}-shapes.json').write_text(json.dumps(data))
        print('CAPTURE END',m,len(calls),data['logits'],flush=True)
        return out
    cls.forward=forward

class Observer:
    def find_spec(self,fullname,path,target=None):
        if fullname!='sglang.srt.models.qwen3':return None
        spec=importlib.machinery.PathFinder.find_spec(fullname,path)
        old=spec.loader.exec_module
        def load(module):
            old(module)
            observe(module.Qwen3ForCausalLM)
        spec.loader.exec_module=load
        return spec
sys.meta_path.insert(0,Observer())

def main():
    import sglang as sg,torch
    cfg=json.loads(dest('-config.json').read_text())
    print(torch.__version__,torch.version.cuda,torch.cuda.get_device_properties(0),sg.__version__,flush=True)
    engine=sg.Engine(**cfg['engine'])
    try:
        for m in cfg['ms']:
            b=m//cfg['width']
            for stage in ['warm','capture']:
                if stage=='capture':dest('.arm').write_text(str(m))
                start=time.monotonic()
                try:
                    result=engine.generate(input_ids=[cfg['ids']]*b,sampling_params=cfg['sampling'])
                finally:
                    dest('.arm').unlink(missing_ok=True)
                elapsed=time.monotonic()-start
                if isinstance(result,dict):result=[result]
                dest(f'-{m}-{stage}.json').write_text(json.dumps(dict(seconds=elapsed,responses=result),default=str))
                print('GENERATED',m,b,stage,elapsed,len(result),flush=True)
                assert len(result)==b and all(len(r['output_ids'])==32 for r in result)
                if stage=='capture':assert dest(f'-{m}-shapes.json').exists(),('no matching Verify',m)
    finally:engine.shutdown()
if __name__=='__main__':main()
