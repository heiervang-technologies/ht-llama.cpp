"""Measure an isolated local P5200 router. Emit one JSON line per request."""
import argparse
import base64
import hashlib
import json
import subprocess
import time
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

from smoke import request


def gpu(fields):
    return subprocess.check_output(["nvidia-smi", "--query-gpu=" + fields,
                                    "--format=csv,noheader,nounits"], text=True).strip()


def measure(port, model, content):
    payload = dict(model=model, messages=[dict(role="user", content=content)],
                   temperature=0, seed=42, max_tokens=256, stream=True, cache_prompt=False,
                   chat_template_kwargs={"enable_thinking": False})
    req = Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                  json.dumps(payload).encode(), {"Content-Type": "application/json"})
    start = time.monotonic()
    first = None
    timings = {}
    output = ""
    with urlopen(req, timeout=3600) as stream:
        for line in stream:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            chunk = json.loads(data)
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            timings = chunk.get("timings", timings)
            for choice in chunk["choices"]:
                delta = choice["delta"]
                if delta.get("content") or delta.get("reasoning_content"):
                    first = first or time.monotonic()
                    output += delta.get("content") or ""
        else:
            raise RuntimeError("stream cut short")
    if not first or not output.strip() or timings["predicted_per_second"] <= 0:
        raise RuntimeError((output, timings))
    return dict(ttft_s=first-start, elapsed_s=time.monotonic()-start,
                timings=timings, answer=output, used_mib=int(gpu("memory.used")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("port", type=int)
    parser.add_argument("revision")
    parser.add_argument("preset", type=Path)
    parser.add_argument("profile", choices=["vision", "legacy", "256k"])
    parser.add_argument("--depth", type=int, default=0, help="approximate filler tokens for long-context runs")
    parser.add_argument("--png", type=Path)
    parser.add_argument("--expected")
    parser.add_argument("--soak", type=int, default=0, help="minimum seconds")
    args = parser.parse_args()
    device = gpu("name,compute_cap,uuid,driver_version")
    if "\n" in device or "P5200, 6.1," not in device:
        parser.error("requires a single Quadro P5200 sm_61")
    if args.port in (18080, 18998):
        parser.error("use a dedicated test router")
    print(json.dumps(dict(device=device, revision=args.revision, depth=args.depth,
                          image=hashlib.sha256(args.png.read_bytes()).hexdigest() if args.png else None,
                          preset=hashlib.sha256(args.preset.read_bytes()).hexdigest(),
                          profile=args.profile)), flush=True)
    prompt = "List the first 100 prime numbers in ascending order with an explanation of each."
    if args.depth:
        prompt = " blue" * args.depth + "\n" + prompt
    if args.profile == "vision":
        if not args.png or not args.expected:
            parser.error("supply --png and --expected for OCR")
        encoded = base64.b64encode(args.png.read_bytes()).decode()
        image = [dict(type="text", text="Transcribe the visible text verbatim."),
                 dict(type="image_url", image_url=dict(url="data:image/png;base64," + encoded))]
        cases = [("qwen4-35b-a3b", 65536, "q8_0", prompt),
                 ("qwen4-35b-a3b", 65536, "q8_0", image)]
    else:
        cases = [("qwen3.6-35b-a3b", 196608, "q8_0", prompt),
                 ("qwen3.6-35b-a3b-256k", 262144, "q4_0", prompt),
                 ("gemma-4-12b-qat", 262144, None, prompt)]
        if args.profile == "256k":
            cases = cases[1:2]
    start = time.monotonic()
    cycle = 0
    while cycle == 0 or time.monotonic()-start < args.soak:
        # One cold and five warm requests per model. Alternate text and image on Qwen4.
        schedule = (cases * 6 if args.profile == "vision" else [c for c in cases for _ in range(6)])
        for i, (model, ctx, quant, content) in enumerate(schedule):
            with tempfile.TemporaryFile(mode="w+") as samples:
                sampler = subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used",
                                            "--format=csv,noheader,nounits", "-lms", "250"], stdout=samples)
                try:
                    result = measure(args.port, model, content)
                finally:
                    sampler.terminate()
                    sampler.wait()
                samples.seek(0)
                result["peak_mib"] = max([result["used_mib"]] + [int(x) for x in samples])
            print(json.dumps(dict(cycle=cycle, index=i, model=model, image=content != prompt, **result)), flush=True)
            if content == prompt and result["timings"]["prompt_n"] < args.depth:
                raise RuntimeError("requested prompt depth not reached")
            if content != prompt and args.expected.casefold() not in result["answer"].casefold():
                raise RuntimeError("OCR mismatch")
            if model.startswith("gemma") and not result["timings"].get("draft_n", 0):
                raise RuntimeError("no MTP draft tokens")
            entries = request(args.port, "v1/models")["data"]
            entry, = [m for m in entries if m["id"] == model or model in m.get("aliases", [])]
            meta = entry["meta"]
            if meta["n_ctx"] != ctx:
                raise RuntimeError(meta)
            if quant and not args.revision.startswith("845648f8a"):
                if meta["cache_type_k"] != quant or meta["cache_type_v"] != quant:
                    raise RuntimeError(meta)
        cycle += 1
    print(json.dumps(dict(complete=cycle*len(schedule), duration=time.monotonic()-start)))


if __name__ == "__main__":
    main()
