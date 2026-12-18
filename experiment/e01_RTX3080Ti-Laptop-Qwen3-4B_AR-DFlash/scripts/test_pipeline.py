"""Offline fixtures only. No calls to a running server."""
import csv
import io
import json
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
import benchmark as b

pool=b.inputs()
with tempfile.TemporaryDirectory() as tmp:
    b.HERE=Path(tmp)
    b.RAW=b.HERE/"inference_responses"
    b.inputs=lambda:pool
    for mode in b.MODES:
        def reply(req,timeout):
            if isinstance(req,str):
                return io.BytesIO(json.dumps(dict(model_path=str(b.ROOT/"data/models/Qwen3-4B"),
                    speculative_draft_model_path=str(b.ROOT/"data/models/Qwen3-4B-DFlash-b16"),
                    disable_radix_cache=True,max_running_requests=2,
                    speculative_algorithm="DFLASH" if mode=="dflash" else None)).encode())
            payload=json.loads(req.data)
            ids=payload["input_ids"]
            items=ids if isinstance(ids[0],list) else [ids]
            result=[]
            for item in items:
                m=dict(prompt_tokens=len(item),completion_tokens=128,cached_tokens=0,
                       e2e_latency=2,first_token_latency=.1)
                if mode=="dflash":
                    m.update(spec_verify_ct=50,spec_num_proposed_drafts=750,spec_num_correct_drafts=78)
                result.append(dict(meta_info=m,output_ids=[1]*128))
            return io.BytesIO(json.dumps(result if len(items)>1 else result[0]).encode())
        with patch.object(b.urllib.request,"urlopen",reply),redirect_stdout(io.StringIO()):
            b.collect(mode,sensor=lambda:None)
    with redirect_stdout(io.StringIO()):
        b.offline("test")
    rows=list(csv.DictReader((b.HERE/"tables/summary-test.csv").open()))
    assert len(rows)==8 and all(int(r["batches"])==20 for r in rows)
    assert len(list(csv.DictReader((b.HERE/"tables/paired-test.csv").open())))==120
print("Offline fixture test passed")
