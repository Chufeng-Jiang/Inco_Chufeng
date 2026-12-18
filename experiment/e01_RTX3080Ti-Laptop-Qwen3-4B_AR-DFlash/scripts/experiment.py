import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
MODELS = ROOT / "data/models"
LOCK = HERE / "metadata/models.json"
PAIR = {"target": "Qwen3-4B", "draft": "Qwen3-4B-DFlash-b16"}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def models():
    saved = json.loads(LOCK.read_text()) if LOCK.exists() else None
    pins = {}
    if saved is None:
        for line in (ROOT / "env/weights.sha256").read_text().splitlines():
            sha, name = line.split(maxsplit=1)
            pins[name] = sha
    result = {}
    for role, name in PAIR.items():
        folder = MODELS / name
        if saved is None:
            info = json.loads((ROOT / f"env/{role}.json").read_text())
            repo, rev = info["id"], info["sha"]
            require(repo.split("/")[-1] == name and re.fullmatch("[0-9a-f]{40}", rev), role)
            expected = {Path(k).name: v for k, v in pins.items() if Path(k).parent == Path("models") / name}
        else:
            item = saved[role]
            require(item["directory"] == name, "Model selection changed")
            repo, rev, expected = item["repo_id"], item["revision"], item["weights_sha256"]
        print(role, repo, rev)
        cfg = folder / "config.json"
        json.loads(cfg.read_text())
        cfg_hash = digest(cfg)
        if saved is not None:
            require(cfg_hash == item["config_sha256"], f"Config changed: {cfg}")
        require(expected and set(expected) == {p.name for p in folder.glob("*.safetensors")}, f"Weight list mismatch: {name}")
        hashes = {}
        for filename, sha in sorted(expected.items()):
            hashes[filename] = digest(folder / filename)
            require(hashes[filename] == sha, f"Weight mismatch: {filename}")
            print(filename, "OK")
        result[role] = dict(repo_id=repo, revision=rev, directory=name, config_sha256=cfg_hash, weights_sha256=hashes)
    if saved is None:
        write(LOCK, result)
        print("Created metadata/models.json")
    else:
        require(result == saved, "Manifest mismatch")
        print("Verified metadata/models.json")
    return result


def check(report):
    import torch
    import sglang
    src = ROOT / "sglang"
    def git(*args):
        return subprocess.check_output(["git", "-C", src, *args], text=True).strip()
    require(sglang.__file__ and Path(sglang.__file__).resolve() == (src / "python/sglang/__init__.py").resolve(), "Wrong SGLang import")
    require(not git("status", "--porcelain"), "SGLang working tree changed")
    commit = git("rev-parse", "HEAD")
    ref = ROOT / "env/commit"
    if ref.exists() and ref.read_text().strip() != commit:
        print("WARNING: SGLang differs from env/commit")
    report.update(sglang_commit=commit, sglang_version=getattr(sglang, "__version__", None),
                  torch=torch.__version__, cuda_build=torch.version.cuda, python=platform.python_version())
    print(commit, torch.__version__, torch.version.cuda)
    require(torch.cuda.is_available(), "CUDA unavailable")
    p = torch.cuda.get_device_properties(0)
    gpu = report["gpu"] = dict(name=p.name, architecture=f"SM{p.major}{p.minor}", sm_count=p.multi_processor_count,
        vram_bytes=p.total_memory, visible=os.getenv("CUDA_VISIBLE_DEVICES"), driver=None, power_limit_w=None)
    print(p.name, gpu["architecture"], gpu["sm_count"], "SM")
    try:
        uuid = str(getattr(p, "uuid", "") or "")
        if uuid and not uuid.startswith("GPU-"):
            uuid = "GPU-" + uuid
        device = uuid or gpu["visible"].split(",")[0]
        detail = subprocess.check_output(["nvidia-smi", "-i", device, "-q"], text=True, timeout=10)
        for key, pattern in [("driver", r"Driver Version\s*:\s*([\d.]+)"), ("power_limit_w", r"Current Power Limit\s*:\s*([\d.]+) W")]:
            match = re.search(pattern, detail)
            if match:
                gpu[key] = float(match[1]) if key == "power_limit_w" else match[1]
        subprocess.run(["nvidia-smi"], timeout=10)
    except (OSError, subprocess.SubprocessError) as exc:
        print("Telemetry unavailable", exc)
    require(p.major >= 8 and torch.cuda.is_bf16_supported(), "Native BF16 required")
    x = torch.ones((8, 8), device="cuda", dtype=torch.bfloat16)
    require((x @ x).eq(8).all().item(), "BF16 failed")
    report["models"] = models()


def smoke_payload():
    item = json.loads((HERE / "metadata/data-files.json").read_text())["prompt"]
    raw = (ROOT / item["path"]).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == item["sha256"], "Shared prompt changed")
    return dict(text=raw.decode("utf-8"), sampling_params=dict(
        temperature=0, max_new_tokens=128, ignore_eos=True))


def server_args(mode, cap, interval):
    args = [sys.executable, "-m", "sglang.launch_server", "--model-path", str(MODELS / PAIR["target"])]
    args += f"""--host 127.0.0.1 --port 31846 --tp-size 1 --dtype bfloat16 --kv-cache-dtype bf16
    --attention-backend flashinfer --mem-fraction-static 0.75 --context-length 4096 --max-total-tokens 5120
    --max-running-requests {cap} --cuda-graph-max-bs-decode {cap} --cuda-graph-backend-decode full
    --cuda-graph-bs-prefill 4 8 32 64 128 512 1024 2048 --disable-radix-cache --random-seed 731
    --decode-log-interval {interval} --enable-metrics""".split()
    if mode == "dflash":
        args += ["--speculative-algorithm", "DFLASH",
                 "--speculative-draft-model-path", str(MODELS / PAIR["draft"]),
                 "--speculative-draft-attention-backend", "flashinfer",
                 "--speculative-draft-kv-cache-dtype", "bf16"]
    return args


def profile_ar34(stamp):
    import profiler
    require(not list(Path("traces").glob("ar-bs[34]-*.gz")), "Preserve existing AR traces")
    Path("raw").mkdir(exist_ok=True)
    models()
    report=dict(host=platform.node(),python=sys.version,stamp=stamp)
    check(report)
    write(HERE/f"metadata/host-{stamp}.json",report)
    args=server_args("ar",4,1000)+["--cuda-graph-bs-decode","1","2","3","4"]
    write(HERE/f"metadata/launch-{stamp}.json",dict(args=args,batches=[3,4],prompt="512A repeated",sampling=profiler.payload()["sampling_params"]))
    query="timestamp,temperature.gpu,clocks.sm,clocks.mem,power.draw,memory.used,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_thermal_slowdown"
    with open(f"raw/gpu-{stamp}.csv","x") as out:
        proc=subprocess.Popen(["nvidia-smi","--query-gpu="+query,"--format=csv,nounits","-lms","250"],stdout=out)
        try:
            profiler.server("ar",True,stamp,args,(3,4),pause=25)
        finally:
            proc.terminate()
            proc.wait()

def main(mode, stamp):
    if mode=='full-counters':
        return subprocess.run(['bash','scripts/full_counters.sh'],check=True)
    if mode=='full-offline':
        import full_analysis
        return full_analysis.run()
    if mode in ('e2e','e2e-offline'):
        if mode=='e2e':
            import e2e
            e2e.run(stamp,server_args)
        import e2e_analysis
        return e2e_analysis.run()
    if mode == "capacity-offline":
        import capacity
        return capacity.offline()
    if mode in ("capacity","capacity-ar","capacity-dflash"):
        import capacity
        return capacity.run(stamp,server_args,mode.partition("-")[2] or None)
    if mode == "counters":
        subprocess.run(["bash","scripts/counters.sh"],check=True)
        return
    if mode == "counters-offline":
        import counter_analysis
        return counter_analysis.run()
    if mode == "profile-ar34":
        return profile_ar34(stamp)
    if mode == "profile-matrix-pin":
        import profile_matrix
        return profile_matrix.pin()
    if mode == "profile-matrix-offline":
        import profile_matrix
        return profile_matrix.run()
    if mode == "profile-grid":
        import projection_grid
        return projection_grid.run()

    if mode.startswith("profile-"):
        import profiler
        if mode == "profile-all":
            main("check",stamp)
        return profiler.run(mode.removeprefix("profile-"),stamp,server_args)

    if mode == "check":
        report = dict(timestamp=datetime.now(timezone.utc).isoformat(), hostname=platform.node(), os=platform.platform(),
            cpu=next((s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines() if s.startswith("model name")), platform.machine()), status="failed")
        try:
            import benchmark
            benchmark.inputs()
            smoke_payload()
            check(report)
            report["status"] = "passed"
        except Exception as e:
            report["error"] = str(e)
            raise
        finally:
            write(HERE / f"metadata/host-{stamp}.json", report)
        print("Environment check passed")
    elif mode == "smoke":
        from urllib.request import Request, urlopen
        payload = smoke_payload()
        print(json.dumps(payload, ensure_ascii=False))
        req = Request("http://127.0.0.1:31846/generate", json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=240) as response:
            body = response.read()
        result = json.loads(body)
        variant = "dflash" if "spec_verify_ct" in result["meta_info"] else "ar"
        dest = HERE / f"inference_responses/{variant}_smoke-{stamp}.json"
        dest.parent.mkdir(exist_ok=True)
        with dest.open("xb") as f:
            f.write(body)
        print(dest)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        require(result.get("meta_info", {}).get("completion_tokens") == 128, "Unexpected completion length")
    elif mode in ("bench-ar", "bench-dflash", "offline", "all"):
        import benchmark
        benchmark.run(mode, stamp)
    elif mode in ("ar", "dflash", "serve-ar", "serve-dflash"):
        formal = mode.startswith("serve-")
        mode = mode.removeprefix("serve-")
        cap, interval = (2, 1000) if formal else (1, 1)
        require(LOCK.is_file(), "Run bash run.sh check first")
        models()
        args = server_args(mode, cap, interval)
        print(args, flush=True)
        os.execv(sys.executable, args)
    else:
        sys.exit("Usage: bash run.sh [check|ar|dflash|smoke|serve-ar|serve-dflash|bench-ar|bench-dflash|offline|all|profile-grid|profile-ar34|profile-matrix|profile-matrix-pin|profile-matrix-offline|profile-plan|profile-all|profile-{serve-,warmup-,capture-,offline-}{dflash,ar}|profile-{dflash,ar}]")


if __name__ == "__main__":
    main(*sys.argv[1:])
