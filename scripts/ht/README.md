# HT standalone candidate

This branch targets the gems worker. Leave the live worker, default model, edge policy and
`ht` branch unchanged. A successful build or CPU run does not qualify a release.

## Source audit on 2026-12-22

The pin in `base` is ggml-org master cbe12fcef. Counts below use
`git rev-list --left-right --count cbe12fcef...REV`.

| REV | Upstream only | REV only | Disposition |
| --- | ---: | ---: | --- |
| Emerald 845648f8a | 606 | 0 | Ancestor. Retain qwen4exp, mtmd, IQ4_XS and CPU MoE expert cache through upstream. |
| Production 6f41f7352 | 4019 | 16 | Carry Responses audio, malformed tool history 400, idempotent unload and KV fields. |
| origin/ht dfbade580 | 3814 | 41 | Same audio patch ID as production. Also preserve SWA window, layer count and type from ce3764f12. |

Upstream resolves aliases in server_models::get_meta, unloads by canonical name,
checks the iterator before touching last_used, propagates child metadata and reports
incomplete Responses. It skips unsupported Responses tools and maps developer roles.
Use its gemma4-assistant shared KV draft-mtp implementation. Test with the deployed
assistant file before claiming compatibility. The model API supplies SWA layer counts.
The two GQA dimensions now reflect layer zero directly, replacing the old embedding
width estimate. They cannot predict total KV bytes for heterogeneous or recurrent layers.

Scope excludes HT-specific research kernels (TBQ, DFlash, D=512 optimizations),
other hardware, conversion, embedding, Gemini, steering, terminal, UI, release CI and
alternative fit/eviction policies. Keep that work on ht. The newer ht legacy fallback
on parser failure discards tool definitions and call history. Keep upstream's explicit
failure until that case has a lossless fallback. This is a worker candidate, not full
fork parity. Review any additional dependencies before replacing a wider HT deployment.

## Refresh and test

From a clean candidate checkout run `scripts/ht/sync.sh`. This fetches master,
checks ancestry and rebases the downstream commits in a new worktree under
`~/worktrees`. Resolve conflicts there, review dropped commits and update the base
pin after a successful replay. Compare the new range against the previous range with
`git range-diff OLD_BASE..OLD_HEAD NEW_BASE..HEAD`. Review the latest fetched ht
and deployed revision for new requirements separately. No automatic promotion.

Use a mounted build destination in B and an absolute path to stories260K-f32.gguf in TINY
(ggml-org-dev/test-model-stories260K, SHA256
`270cba1bd5109f42d03350f60406024560464db173c0e387d91f0426d3bd256d`).

```sh
cmake -S . -B "$B" -G Ninja -DGGML_NATIVE=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_UI=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$B" --target llama-server test-chat test-chat-template test-chat-peg-parser test-chat-auto-parser
ctest --test-dir "$B" -R '^test-chat($|-)' --output-on-failure
python3 scripts/ht/smoke.py "$B/bin/llama-server" "$TINY"
python3 -B scripts/ht/test_compare.py
```

Smoke parses qwen4.ini without loading its files. Missing-file diagnostics for those
paths are expected on CPU. It runs two local aliases A/B/A, tests metadata, malformed
tool history and repeated alias unload. CTest exercises flat and nested Responses
audio and missing data. Run real Gemma WAV and MP3, valid tool call and tool-result
round trips, streamed and non-streamed, before rollout.

## Pascal gate

Use a drained, isolated P5200. Build each revision with the same CUDA 12.4.1
toolkit, Release, GGML_CUDA=ON, CMAKE_CUDA_ARCHITECTURES=61, GGML_NATIVE=OFF,
GGML_CUDA_NCCL=OFF, GGML_CUDA_FORCE_MMQ=ON and GGML_SCHED_MAX_SPLIT_INPUTS=256.
Check the emitted sm_61 code and record compiler flags, GPU clocks, driver, GGUF
and projector hashes and binary hashes. Use identical payloads and settings within
each pair. The local build image lacks OpenSSL headers and embedded UI assets.
Use local files and loopback HTTP for this test.

Start one isolated router at a time with `--host 127.0.0.1 --port 19091
--models-preset "$INI" --models-max 1 --parallel 1`. For legacy use standalone
full.ini, for vision use qwen4.ini. Point files at verified local payloads. Pin a
single slot for both sides to test actual per-slot capacity. Also check the
unchanged worker invocation separately because automatic parallelism may divide
the usable window. Record the real revision in REV and keep each run's stdout.

```sh
# Legacy pair, 6f41f7352 then candidate
python3 -B scripts/ht/pascal.py 19091 "$REV" "$INI" legacy > "$REV-legacy.jsonl"
# Repeat the pair at depth, verify prompt_n and absence of truncation
python3 -B scripts/ht/pascal.py 19091 "$REV" "$INI" legacy --depth 190000 > "$REV-deep.jsonl"
python3 -B scripts/ht/pascal.py 19091 "$REV" "$INI" 256k --depth 250000 > "$REV-256k.jsonl"
# Vision pair, 845648f8a then candidate
python3 -B scripts/ht/pascal.py 19091 "$REV" "$INI" vision --png screen.png --expected "$OCR" --soak 3600 > "$REV-vision.jsonl"
python3 scripts/ht/compare.py "$BASE-vision.jsonl" "$CANDIDATE-vision.jsonl"
python3 scripts/ht/compare.py "$PROD-legacy.jsonl" "$CANDIDATE-legacy.jsonl"
python3 scripts/ht/compare.py "$PROD-deep.jsonl" "$CANDIDATE-deep.jsonl"
python3 scripts/ht/compare.py "$PROD-256k.jsonl" "$CANDIDATE-256k.jsonl"
```

The collector records stream latency, time to first token, server timings, answers,
MTP counters and GPU memory sampled every 250 ms. A sample can miss transient peaks.
Revision and preset are operator inputs. Verify against server logs. The comparator
rejects mismatched headers, incomplete runs and short vision soaks. Review measurements
and answers manually. Require zero errors, restarts and OOM, stable memory, correct OCR,
nonzero draft acceptance, and no unexplained regression in throughput, latency or
headroom. Check Qwen3.6 192k q8 and 256k q4 near their respective limits, including
a separate 250k prompt on the 256k alias. Verify switching across all four entries
using a combined preset. The rollout targets are 41–44 tokens/s for Qwen3.6 and
at least 22 for Qwen4 text. Historical measurements are reference points only.
Keep 131k vision experimental pending separate q8 and q4 fit and soak runs.
