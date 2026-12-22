"""Exercise an isolated CPU router with a local stories260K GGUF."""
import json
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def request(port, path, body=None, timeout=180):
    data = None if body is None else json.dumps(body).encode()
    req = Request(f"http://127.0.0.1:{port}/{path}", data, {"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        return json.load(response)


def smoke(binary, model):
    with tempfile.TemporaryDirectory() as tmp, socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        preset = Path(tmp) / "router.ini"
        template = Path(__file__).resolve().parents[2] / "models/templates/NousResearch-Hermes-2-Pro-Llama-3-8B-tool_use.jinja"
        preset.write_text(Path(__file__).with_name("qwen4.ini").read_text() + "".join(
            f"\n[{name}]\nmodel = {model}\nalias = {name}-alias\nctx-size = 512\n"
            f"jinja = on\nchat-template-file = {template}\n"
            "parallel = 1\nn-gpu-layers = 0\ncache-type-k = f16\ncache-type-v = f16\n"
            for name in ("first", "second")))
        sock.close()
        proc = subprocess.Popen([binary, "--host", "127.0.0.1", "--port", str(port),
                                 "--models-preset", str(preset), "--models-max", "1"])
        try:
            for _ in range(100):
                if proc.poll() is not None:
                    raise RuntimeError("router exited")
                try:
                    request(port, "health", timeout=1)
                    break
                except URLError:
                    time.sleep(.1)
            else:
                raise TimeoutError("router startup")

            def models():
                return {m["id"]: m for m in request(port, "v1/models")["data"]}

            assert "qwen4-35b-a3b-iq4xs" in models()["qwen4-35b-a3b"]["aliases"]
            for name in ("first", "second", "first"):
                result = request(port, "completion", dict(model=name + "-alias", prompt="Once", n_predict=2))
                assert result["tokens_predicted"] > 0
                entries = models()
                assert [m for m in entries if entries[m]["status"]["value"] == "loaded"] == [name]
                meta = entries[name]["meta"]
                assert meta["n_ctx"] == 512
                assert meta["cache_type_k"] == meta["cache_type_v"] == "f16"
                assert meta["n_swa"] == meta["n_swa_layers"] == 0 and meta["swa_type"] == "none"
                assert meta["n_layer"] > 0 and meta["n_head"] >= meta["n_head_kv"] > 0
                assert meta["n_embd_k_gqa"] == meta["n_embd_v_gqa"] > 0
            body = {"model": "first-alias"}
            fn = dict(name="test", parameters={"type": "object", "properties": {}})
            call = dict(type="function", id="call_1", function=dict(name="test", arguments='{"x":tr'))
            history = [dict(role="user", content="Call test"),
                       dict(role="assistant", content="", tool_calls=[call]),
                       dict(role="tool", tool_call_id="call_1", content="ok"),
                       dict(role="user", content="continue")]
            try:
                request(port, "v1/chat/completions", dict(**body, messages=history,
                        tools=[dict(type="function", function=fn)], max_tokens=8))
            except HTTPError as e:
                error = e.read()
                assert e.code == 400 and b"context-size limit" in error, error
            else:
                raise AssertionError("truncated tool history accepted")
            assert request(port, "models/unload?wait=1", body)["success"]
            assert request(port, "models/unload", body)["already_unloaded"]
            try:
                request(port, "models/unload", {"model": "missing"})
            except HTTPError as e:
                assert e.code == 400
            else:
                raise AssertionError("unknown model accepted")
        finally:
            proc.terminate()
            proc.wait(timeout=20)


if __name__ == "__main__":
    smoke(*sys.argv[1:])
