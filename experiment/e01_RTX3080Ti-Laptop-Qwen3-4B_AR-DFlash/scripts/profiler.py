import gzip, hashlib, json, os, secrets, signal, socket, subprocess, sys, time
from pathlib import Path
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
MODEL = ROOT / "data/models/Qwen3-4B"
DRAFT = ROOT / "data/models/Qwen3-4B-DFlash-b16"
BASE = "http://127.0.0.1:31846"
KEY = Path("/dev/shm") / f"sglang-e01-{os.getuid()}-{hashlib.sha256(str(HERE).encode()).hexdigest()[:12]}"
OPTIONS = dict(activities=["CPU","GPU"], profile_by_stage=True, num_steps=2,
               record_shapes=True, with_stack=False, output_dir=str(HERE/"traces"))
def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def save(path, obj):
    with Path(path).open('x') as f:
        json.dump(obj, f, indent=2)


def payload():
    item=json.loads(Path("metadata/data-files.json").read_text())["benchmark_prompt"]
    raw=(ROOT/item["path"]).read_bytes()
    require(hashlib.sha256(raw).hexdigest()==item["sha256"],"Input checksum mismatch")
    ids=json.loads(raw)["512A"]
    require(len(ids)==512,"Expected 512 tokens")
    return dict(input_ids=ids,stream=False,sampling_params=dict(temperature=0,max_new_tokens=128,ignore_eos=True))


def request(endpoint, data=None, admin=False):
    headers={"Content-Type":"application/json"}
    if admin:
        headers["Authorization"]="Bearer "+KEY.read_text()
    req=Request(BASE+endpoint,None if data is None else json.dumps(data).encode(),headers)
    with urlopen(req, timeout=300) as resp:
        return resp.read()


def server(variant,automatic,stamp,args,batches=(1,),pause=0):
    with socket.socket() as sock:
        require(sock.connect_ex(("127.0.0.1",31846))!=0,"Port 31846 in use")
    token=secrets.token_hex(32)
    with KEY.open("x") as f:
        f.write(token)
    proc=None
    try:
        print(args,flush=True)
        proc=subprocess.Popen(args,env=dict(os.environ,SGLANG_ADMIN_API_KEY=token),start_new_session=True)
        if automatic:
            for _ in range(600):
                require(proc.poll() is None,"Server exited")
                try:
                    request("/health")
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError("Server readiness")
            for index,bs in enumerate(batches):
                if index and pause:
                    time.sleep(pause)
                tag = variant if bs==1 else f"{variant}-bs{bs}"
                generate(tag,"warmup",stamp)
                generate(tag,"capture",stamp)
                inspect(tag)
        else:
            require(proc.wait()==0,"Server exited with error")
    except KeyboardInterrupt:
        print("Stopping server")
        if automatic:
            raise
    finally:
        KEY.unlink(missing_ok=True)
        if proc and proc.poll() is None:
            os.killpg(proc.pid,signal.SIGINT)
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGTERM)
                proc.wait(timeout=30)


def generate(variant,mode,stamp):
    name,_,size=variant.partition("-bs")
    bs=int(size or 1)
    cfg=json.loads(request("/server_info"))
    require(Path(cfg["model_path"]).resolve()==MODEL.resolve() and cfg["max_running_requests"]==(4 if size else 1)
            and cfg["disable_radix_cache"],"Unexpected target, batch limit or prefix cache")
    algo=cfg.get("speculative_algorithm")
    if name=="dflash":
        require(algo=="DFLASH" and Path(cfg["speculative_draft_model_path"]).resolve()==DRAFT.resolve(),"Expected DFlash")
    else:
        require(algo in (None,"NONE"),"Expected AR")
    body=payload()
    if size:
        body["input_ids"]=[body["input_ids"]]*bs
    prefix=f"{variant}-{mode}-{stamp}"
    if mode=="capture":
        warmups=list(Path("inference_responses").glob(f"{variant}-warmup-*.json"))
        require(warmups and max(f.stat().st_mtime for f in warmups)>=KEY.stat().st_mtime,"Warm up this server first")
        require(not list(Path("traces").glob(f"{variant}-[0-9]*.trace.json.gz")),"Preserve existing traces")
        opts=dict(OPTIONS,profile_prefix=variant)
        save(f"metadata/profile-{variant}-{stamp}.json",opts)
        print(request("/start_profile",opts,True).decode(),flush=True)
    data=json.loads(request("/generate",body))
    save(f"inference_responses/{prefix}.json",data)
    replies=data if isinstance(data,list) else [data]
    require(len(replies)==bs,"Unexpected response count")
    for reply in replies:
        m=reply["meta_info"]
        print(variant,mode,{k:m[k] for k in ("prompt_tokens","completion_tokens","cached_tokens","spec_verify_ct","spec_accept_length") if k in m})
        require((m["prompt_tokens"],m["completion_tokens"],m["cached_tokens"])==(512,128,0),"Unexpected workload")
        require(((m.get("spec_verify_ct") or 0)>0)==(name=="dflash"),"Unexpected decode mode")
    if mode=="capture":
        for _ in range(120):
            files=sorted(Path("traces").glob(f"{variant}-[0-9]*.trace.json.gz"))
            if len(files)>=2:
                break
            time.sleep(1)
        print(*files,sep="\n")
        require(len(files)==2,"Check server log for trace export")


def inspect(variant):
    for stage in ["EXTEND","DECODE"]:
        files=list(Path("traces").glob(f"{variant}-[0-9]*-{stage}.trace.json.gz"))
        require(len(files)==1,f"Expected one {stage} trace")
        with gzip.open(files[0],"rt") as f:
            events=json.load(f)["traceEvents"]
        counts={cat:sum(x.get("cat")==cat for x in events) for cat in ("cpu_op","cuda_runtime","kernel")}
        print(variant,stage,counts)
        require(counts["kernel"]>0,"No GPU kernel events")


def run(command,stamp,server_args):
    if command in ("matrix","matrix-ar","matrix-dflash"):
        for name in ("dflash","ar"):
            if command not in ("matrix","matrix-"+name):
                continue
            manifest=Path('metadata/measurements.json')
            refs=json.loads(manifest.read_text()) if manifest.exists() else {}
            batches=[b for b in (2,3,4) if f"{name}-bs{b}" not in refs and not list(Path("traces").glob(f"{name}-bs{b}-*.trace.json.gz"))]
            if batches:
                args=server_args(name,4,1000)+["--cuda-graph-bs-decode","1","2","3","4"]
                save(f"metadata/profile-matrix-{name}-{stamp}.json",dict(args=args,batches=batches,prompt="512A repeated",sampling=payload()["sampling_params"]))
                server(name,True,stamp,args,batches)
        return
    if command in ("plan","all"):
        for name in ("dflash","ar"):
            args=server_args(name,1,1000)
            if command=="plan":
                print(name,"512A",len(payload()["input_ids"]),dict(OPTIONS,profile_prefix=name),args)
            else:
                server(name,True,stamp,args)
        return
    if command in ("dflash","ar"):
        generate(command,"warmup",stamp)
        generate(command,"capture",stamp)
        inspect(command)
        return
    action,_,variant=command.partition("-")
    require(variant in ("dflash","ar"),"Specify -dflash or -ar")
    if action=="serve":
        server(variant,False,stamp,server_args(variant,1,1000))
    elif action in ("warmup","capture"):
        generate(variant,action,stamp)
    elif action=="offline":
        inspect(variant)
    else:
        sys.exit("Unknown profile command")
