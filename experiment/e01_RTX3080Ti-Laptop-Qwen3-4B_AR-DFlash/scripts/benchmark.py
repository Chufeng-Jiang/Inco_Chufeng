import csv
import hashlib
import json
import math
import os
import signal
import socket
import statistics as stat
import subprocess
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
BASE = "http://127.0.0.1:31846"
CASES = {"C1": (512,1), "C2": (512,2), "C3": (2048,1), "C4": (2048,2)}
MODES = ("ar","dflash")
RAW = HERE / "inference_responses"
mean = stat.mean


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def inputs():
    item = json.loads((HERE/"metadata/data-files.json").read_text())["benchmark_prompt"]
    data = (ROOT/item["path"]).read_bytes()
    require(hashlib.sha256(data).hexdigest() == item["sha256"], "Prompt hash mismatch")
    pool = json.loads(data)
    for n in (512,2048):
        for k in "AB":
            require(len(pool[f"{n}{k}"]) == n, "Invalid input length")
    return pool


def plan():
    for case,(n,b) in CASES.items():
        for phase,total in [("warmup",5),("measure",20)]:
            for i in range(total):
                keys = [f"{n}{k}" for k in ("AB" if b == 2 else "AB"[i%2])]
                yield dict(case=case,phase=phase,rep=i+1,keys=keys)


def validate(row, mode):
    n,b = CASES[row["case"]]
    require(len(row["responses"]) == b and row["wall"] > 0, "Batch mismatch")
    for r in row["responses"]:
        m = r["meta_info"]
        require(m["prompt_tokens"] == n and m["completion_tokens"] == len(r["output_ids"]) == 128, "Length mismatch")
        require(m["cached_tokens"] == 0 and m.get("num_retractions",0) == 0, "Cache hit or retraction")
        require(m["e2e_latency"] > m["first_token_latency"] > 0, "Invalid timing")
        count = m.get("spec_verify_ct",0)
        require((count > 0) == (mode == "dflash"), "Unexpected speculative mode")
        if count:
            require(m["spec_num_proposed_drafts"] == count*15, "Unexpected block size")


def telemetry():
    query = "temperature.gpu,clocks.mem,power.draw,clocks_event_reasons_counters.sw_thermal_slowdown,clocks_event_reasons.sw_thermal_slowdown"
    fields = subprocess.check_output(["nvidia-smi","-i",os.environ.get("CUDA_VISIBLE_DEVICES","0").split(",")[0],
        "--query-gpu="+query,"--format=csv,noheader,nounits"],text=True,timeout=10).strip().split(", ")
    temp,clock,power,counter,state = fields
    return dict(temp=int(temp),mem_mhz=int(clock),watts=float(power),thermal_us=int(counter),thermal=state)


def collect(mode, sensor=telemetry):
    pool = inputs()
    with urllib.request.urlopen(BASE+"/server_info",timeout=15) as f:
        cfg = json.load(f)
    algo = cfg.get("speculative_algorithm")
    require((algo == "DFLASH" if mode == "dflash" else algo in (None,"NONE")) and
            cfg["max_running_requests"] == 2 and cfg["disable_radix_cache"], "Wrong server configuration")
    require(Path(cfg["model_path"]).resolve() == (ROOT/"data/models/Qwen3-4B").resolve(), "Wrong target")
    if mode == "dflash":
        require(Path(cfg["speculative_draft_model_path"]).resolve() == (ROOT/"data/models/Qwen3-4B-DFlash-b16").resolve(), "Wrong draft")
    RAW.mkdir(exist_ok=True)
    with (RAW/f"{mode}.jsonl").open("x") as out:
        for spec in plan():
            ids = [pool[k] for k in spec["keys"]]
            payload = dict(input_ids=ids if len(ids)>1 else ids[0], stream=False,
                           sampling_params=dict(max_new_tokens=128, temperature=0, ignore_eos=True))
            req = urllib.request.Request(BASE+"/generate",json.dumps(payload).encode(),
                                         headers={"Content-Type":"application/json"})
            wait = time.perf_counter()
            before = sensor()
            while before and (before["thermal"]=="Active" or before["temp"]>70) and time.perf_counter()-wait < 15:
                time.sleep(1)
                before = sensor()
            start = time.perf_counter()
            with urllib.request.urlopen(req,timeout=300) as f:
                data = f.read()
            wall = time.perf_counter()-start
            after = sensor()
            body = json.loads(data)
            row = dict(**spec,mode=mode,wall=wall,wait_s=start-wait,before=before,after=after,responses=body if isinstance(body,list) else [body])
            print(json.dumps(row),file=out,flush=True)
            validate(row,mode)
            print(mode,spec["case"],spec["phase"],spec["rep"],round(wall,4), before, after, flush=True)


def offline(stamp):
    inputs()
    summary, details, pairs = [], [], []
    for mode in MODES:
        rows = [json.loads(line) for line in (RAW/f"{mode}.jsonl").read_text().splitlines()]
        for row, spec in zip(rows,plan(),strict=True):
            require(row["mode"]==mode and all(row[k]==v for k,v in spec.items()), "Invalid schedule")
            validate(row,mode)
        for case,(n,b) in CASES.items():
            selected = [r for r in rows if r["case"]==case and r["phase"]=="measure"]
            walls = [r["wall"] for r in selected]
            meta = [v["meta_info"] for r in selected for v in r["responses"]]
            rounds = sum(m.get("spec_verify_ct",127) for m in meta)
            dec = sum(m["e2e_latency"]-m["first_token_latency"] for m in meta)
            summary.append(dict(mode=mode,case=case,input_tokens=n,batch=b,batches=len(walls),
                client_batch_ms=1000*mean(walls),median_ms=1000*stat.median(walls),
                stdev_ms=1000*stat.stdev(walls),p95_ms=1000*sorted(walls)[math.ceil(.95*len(walls))-1],
                output_tok_s=128*b/mean(walls),server_request_ms=1000*mean(m["e2e_latency"] for m in meta),
                ttft_ms=1000*mean(m["first_token_latency"] for m in meta),
                decode_ms=1000*dec/len(meta),decode_ms_per_step=1000*dec/rounds,
                accept_length=128*len(meta)/rounds if mode=="dflash" else "",
                accept_rate=sum(m.get("spec_num_correct_drafts",0) for m in meta)/(15*rounds) if mode=="dflash" else ""))
            for r in selected:
                for key,resp in zip(r["keys"],r["responses"]):
                    m=resp["meta_info"]
                    details.append(dict(mode=mode,case=case,rep=r["rep"],key=key,wall=r["wall"],
                        output=resp["output_ids"],decode=m["e2e_latency"]-m["first_token_latency"],
                        rounds=m.get("spec_verify_ct",127)))
    for a,d in zip(summary[:4],summary[4:]):
        case=a["case"]
        for x,y in zip([v for v in details if v["mode"]=="ar" and v["case"]==case],
                       [v for v in details if v["mode"]=="dflash" and v["case"]==case],strict=True):
            first=next((i for i,(u,v) in enumerate(zip(x["output"],y["output"]),1) if u!=v),0)
            pairs.append(dict(case=case,key=x["key"],rep=x["rep"],first_difference_1based_or_zero=first,
                              accept_length=128/y["rounds"],ar_decode_ms=1000*x["decode"],
                              dflash_decode_ms=1000*y["decode"],decode_speedup=x["decode"]/y["decode"]))
        d["e2e_speedup"]=a["client_batch_ms"]/d["client_batch_ms"]
        d["decode_speedup"]=a["decode_ms"]/d["decode_ms"]
        d["extra_ms_per_round"]=d["decode_ms_per_step"]-a["decode_ms_per_step"]
        d["different_outputs"]=sum(v["first_difference_1based_or_zero"]>0 for v in pairs if v["case"]==case)
        print(case, "E2E", round(d["e2e_speedup"],3), "different outputs",d["different_outputs"])
    (HERE/"tables").mkdir(exist_ok=True)
    for name,records in [("summary",summary),("paired",pairs)]:
        with (HERE/f"tables/{name}-{stamp}.csv").open("x",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(records[-1]))
            writer.writeheader()
            writer.writerows(records)


def run(mode,stamp):
    if mode=="offline":
        return offline(stamp)
    if mode.startswith("bench-"):
        return collect(mode[6:])
    require(not any((RAW/f"{m}.jsonl").exists() for m in MODES),"Keep existing data; use a new numbered experiment")
    with socket.socket() as sock:
        require(sock.connect_ex(("127.0.0.1",31846))!=0,"Port already in use")
    subprocess.run(["bash","run.sh","check"],check=True)
    for variant in MODES:
        proc=subprocess.Popen(["bash","run.sh","serve-"+variant],start_new_session=True)
        try:
            for _ in range(600):
                require(proc.poll() is None,"Server exited")
                try:
                    with urllib.request.urlopen(BASE+"/model_info",timeout=2):
                        break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError("Server startup")
            collect(variant)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGINT)
                try:
                    proc.wait(timeout=90)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGTERM)
                    proc.wait(timeout=30)
        time.sleep(5)
    offline(stamp)
