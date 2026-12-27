<div align="center">

# RelayServe

**Disaggregated LLM Inference with Direct KV-Cache State Relay & Fault-Tolerant Failover**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.5.1+cu124](https://img.shields.io/badge/PyTorch-2.5.1%2Bcu124-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers 4.46.3](https://img.shields.io/badge/Transformers-4.46.3-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers/)
[![CUDA 12.4 | RTX 3070 Laptop](https://img.shields.io/badge/CUDA%2012.4-RTX%203070%20Laptop%20GPU-76B900?logo=nvidia&logoColor=white)](#benchmark-results)
[![Protocol TCP Binary + CRC32](https://img.shields.io/badge/Protocol-Binary%20TCP%20%2B%20CRC32-0A7EA4)](#binary-wire-protocol)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

---

## Overview

Large language model (LLM) generation happens in two distinct computational phases:

1. **Prefill** — Processes the entire input prompt in parallel to compute the first token (`t0`) and build the Key-Value (**KV**) cache.
2. **Decode** — Autoregressively generates one token at a time using the cached KV state.

Colocating both phases on a single worker causes heavy prefill bursts to stall active decode streams, while losing a decode node mid-generation forces the client to lose its stream or restart from scratch.

**RelayServe** is an intentional synthesis of four foundational systems ideas—implemented from scratch in pure Python and PyTorch over TCP alongside active backup KV replication and bit-identical deterministic replay:

- **Prefill/Decode Disaggregation ([DistServe](#references)) & Control/Data Plane Separation**: Following DistServe's separation of compute-bound prefill and memory-bound decode, a lightweight **Coordinator** orchestrates sessions, admission control, and token sequencing over JSON control frames, while heavy KV-cache tensors ("batons") stream directly from **Reader** (prefill) nodes to **Writer** (decode) nodes over a zero-copy binary data plane.
- **KV-Block Memory Accounting ([vLLM / PagedAttention](#references))**: Inspired by PagedAttention's fixed-size block management, the Coordinator accounts for each Writer's KV-cache capacity in 16-token blocks (`BLOCK = 16`) across active primary and backup sessions, queuing requests (`QUEUED`) rather than overloading workers.
- **Iteration-Level Scheduling ([Orca](#references))**: Writers execute `step_all()` to advance one token per active session per round, allowing newly arrived or short requests to stream immediately without waiting behind long generations.
- **Split-Brain Prevention via Fencing Tokens ([Kleppmann](#references))**: Every session carries a monotonically increasing `epoch` (`1, 2, ...`). Tokens arriving from a frozen primary that later wakes up carry an obsolete epoch and are rejected by the Coordinator.
- **Active Replication & Bit-Identical Deterministic Replay**: Prompt KV caches are replicated to both a **primary** and **backup** Writer (`--recovery replicate`). Greedy decoding (`argmax`) with `torch.float32`, eager attention, TF32 disabled, and `torch.use_deterministic_algorithms(True)` ensures both normal execution and failover recovery (`replay` mode on the backup, or `recompute` fallback) match single-process execution **token-for-token**.

---

## Architecture

RelayServe separates orchestration from tensor movement across four process roles:

```mermaid
flowchart LR
    C["Client\nrelayserve/client.py\nSUBMIT / TOKEN stream"] -->|"Control Plane\nTCP :7000"| CO["Coordinator\nrelayserve/coordinator.py\nRegistry, State Machine,\nBlock Scheduler, Fencing"]
    CO -->|"ASSIGN\n(primary & backup ports)"| R["Reader (Prefill)\nrelayserve/worker.py --role reader\nModel.prefill()"]
    R -->|"PREFILL_DONE (t0)\nControl Plane"| CO
    R ==>|"BATON (KV Cache Blob)\nDirect Data Plane\nTCP ephemeral port"| WP["Primary Writer\nrelayserve/worker.py --role writer\nModel.forward() decode"]
    R ==>|"BATON (Prompt KV Copy)\nDirect Data Plane\nTCP ephemeral port"| WB["Backup Writer\nrelayserve/worker.py --role writer\nself.store[sid]"]
    WP -->|"BATON_ACK / TOKEN / DONE\n+ HEARTBEAT (1s)"| CO
    WB -->|"BATON_ACK\n+ HEARTBEAT (1s)"| CO
```

### Component Responsibilities

| Component | Module | Plane | Responsibility |
| :--- | :--- | :--- | :--- |
| **Coordinator** | [`relayserve/coordinator.py`](relayserve/coordinator.py) | Control | Manages worker registry, session state machine (`QUEUED -> PREFILLING -> STREAMING -> COMPLETED \| FAILED`), 16-token KV-block admission control, placement, heartbeat monitoring, epoch fencing, and single-sequencer token delivery. Never loads the model or handles KV blobs. |
| **Reader** | [`relayserve/worker.py`](relayserve/worker.py) | Control & Data | Registered with `--role reader`. Tokenizes prompts, runs `Model.prefill()`, immediately emits `PREFILL_DONE` with `t0`, and transfers the stacked `float32` KV cache (`BATON`) directly to primary and backup Writers. |
| **Writer** | [`relayserve/worker.py`](relayserve/worker.py) | Control & Data | Registered with `--role writer`. Listens on a dedicated ephemeral TCP port (`serve_batons`) for incoming `BATON` frames. Primary Writers decode one token per active session per round (`step_all()`); backup Writers hold raw KV bytes in `self.store` until session completion or failover. |
| **Model Engine** | [`relayserve/model.py`](relayserve/model.py) | Compute | Wraps Hugging Face `transformers` (`gpt2`, `HuggingFaceTB/SmolLM2-135M-Instruct`, or custom HF IDs) with deterministic FP32 execution, legacy tuple / `DynamicCache` bridging, CPU pinning (`pin()`), and KV serialization (`cache_to_array()` / `bytes_to_cache()`). |
| **Client** | [`relayserve/client.py`](relayserve/client.py) | Control | Submits prompts (`SUBMIT`), reassembles streamed `TOKEN` frames by `index` (handling `DONE` overtaking the final token), measures TTFT / total latency / max inter-token gap, and optionally runs `--verify` against a local single-process baseline. |

---

## Core Mechanisms

### Binary Wire Protocol

All communication across every process uses [`relayserve/protocol.py`](relayserve/protocol.py) — a custom length-prefixed, CRC32-verified binary framing layer over TCP (`TCP_NODELAY = 1`):

```text
+--------+---------+------+------------+--------+--------+----------+--------------+------------+
| MAGIC  | VERSION | TYPE | SESSION_ID | LENGTH | CRC32  | META_LEN |     META     |    BLOB    |
| 2 B    | 1 B     | 1 B  | 4 B        | 4 B    | 4 B    | 4 B      | padded UTF-8 | optional   |
| 0x5253 | 1       | 1-10 | uint32     | uint32 | uint32 | uint32   | JSON (8B-al) | raw bytes  |
+--------+---------+------+------------+--------+--------+----------+--------------+------------+
|<-------------------- 16-byte Big-Endian Header (>HBBIII) ------------------->|<---- LENGTH bytes ----->|
```

- **Header (`>HBBIII`, 16 bytes)**: `MAGIC = 0x5253` (`'RS'`), `VERSION = 1`, `TYPE` (`1..10`), `SESSION_ID` (`0` for non-session frames such as heartbeats), `LENGTH` (capped at `MAX_PAYLOAD = 512 MiB`), and `CRC32` (`zlib.crc32`) computed across `header[:12] + payload`.
- **Zero-Copy Aligned Blobs**: `META` is UTF-8 JSON padded with spaces so `4 + len(meta)` is **8-byte aligned**, enabling `BLOB` payloads (raw `float32` KV caches) to be sent via `memoryview` without extra copies and parsed cleanly into NumPy/PyTorch buffers.
- **Thread-Safe Framing**: `Conn.send()` acquires a per-socket `threading.Lock()` so concurrent `heartbeat` and decode/control threads never interleave partial frames on the wire. Invalid headers, lengths, or CRC mismatches raise `ProtocolError`.

<details>
<summary><strong>Message Types (<code>class T</code>, IDs 1–10)</strong></summary>

| ID | Name | Direction | Purpose |
| :---: | :--- | :--- | :--- |
| `1` | `REGISTER` | Worker -> Coordinator | Announces `role` (`reader`/`writer`), data `port`, `kv_blocks`, and `pid` after model warm-up. |
| `2` | `HEARTBEAT` | Worker -> Coordinator | Progress-gated liveness signal sent every `HB_INTERVAL = 1` s. |
| `3` | `SUBMIT` | Client -> Coordinator | Submits `{prompt, max_new}` to create a new session. |
| `4` | `ASSIGN` | Coordinator -> Reader | Assigns prompt, `max_new`, `primary`/`backup` data ports, and initial `epoch = 1`. |
| `5` | `PREFILL_DONE` | Reader -> Coordinator | Delivers first token `t0`, decoded text piece, and `n_prompt` immediately after prefill. |
| `6` | `BATON` | Reader -> Writer | Direct data-plane frame carrying `META` (`t0`, `shape`, `max_new`, `epoch`, `role`) + raw KV-cache `BLOB`. |
| `7` | `BATON_ACK` | Writer -> Coordinator | Confirms KV-cache receipt; once primary and backup both ack, session commits `PREFILLING -> STREAMING`. |
| `8` | `TOKEN` | Writer -> Coordinator -> Client | Delivers `{epoch, index, token, text}` for a single generated token. |
| `9` | `DONE` | Bidirectional | Signals session completion (`eos`/`max`), validation error, or epoch-scoped fence termination. |
| `10` | `RESUME` | Coordinator -> Writer | Instructs a backup or healthy Writer to take over a session at `epoch + 1` (`replay` or `recompute`). |

</details>

### KV-Cache State Relay

1. **Prefill & Immediate First Token**: On `ASSIGN`, the Reader encodes the prompt (applying `chat_template` if present), runs `Model.prefill()`, and immediately sends `PREFILL_DONE` with `t0` to the Coordinator. The client sees the first token before KV serialization or network transfer completes.
2. **Serialization & Direct Transfer**: `Model.cache_to_array()` stacks per-layer `(key, value)` tensors into one contiguous `float32` array shaped `[layers, 2, kv_heads, seq_len, head_dim]`. The Reader connects directly to the primary and backup Writers' `serve_batons` ports (`BATON_TIMEOUT = 10` s, with optional `--net-gbps` link throttling) and sends `BATON`.
3. **Commit Point**: The backup stores raw `(blob, shape, t0)` in memory without GPU/tensor deserialization overhead. The primary reconstructs tensors via `Model.bytes_to_cache()`, begins decoding, and sends token `0` (deduplicated by the Coordinator's single sequencer). Once both Writers return `BATON_ACK`, the Coordinator advances the session from `PREFILLING` to `STREAMING`.

### Heartbeat Monitoring, Failover & Split-Brain Fencing

RelayServe handles both hard process crashes and silent main-loop hangs (freezes), as well as Reader failures:

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant CO as Coordinator
    participant WP as Primary Writer (epoch 1)
    participant WB as Backup Writer

    Note over CO,WB: Commit point reached (PREFILLING -> STREAMING, epoch = 1)
    WP->>CO: TOKEN (epoch=1, index=1..10)
    CO->>C: TOKEN (index=1..10)

    alt Hard Crash (os._exit)
        WP--xCO: TCP socket closed (EOF / OSError)
        CO->>CO: Instant worker_lost() -> epoch = 2
    else Silent Freeze (main loop stalls)
        Note over WP: busy and stalled >= STALL_SECS (2s) -> stops HEARTBEAT
        Note over CO: monitor() detects > HB_TIMEOUT (3.0s) silence (~4.5-5.5s total)
        CO->>CO: worker_lost(timeout=True) -> epoch = 2
    end

    CO->>WB: RESUME (epoch=2, mode="replay", tokens=[t0..t10])
    Note over WB: bytes_to_cache() + Model.replay(tokens[:-1])
    WB->>CO: TOKEN (epoch=2, index=11)
    CO->>C: TOKEN (index=11)

    opt Frozen Primary Wakes Up Later (Split-Brain Guard)
        WP->>CO: TOKEN (epoch=1, index=11)
        CO-->>WP: Reject stale token + DONE (epoch=1)
        Note over WP: Drops stale epoch=1 session only
    end

    WB->>CO: DONE (epoch=2, reason="max" or "eos")
    CO->>C: DONE (n_tokens, failovers=1)
```

- **Crash vs. Freeze Detection**: Process crashes close the TCP socket, triggering immediate detection inside `Coordinator.handle()`. To catch frozen workers whose TCP sockets remain open, `Worker.heartbeat()` checks `self.progress` (updated only by the main model loop) and stops sending heartbeats if busy without progress for `STALL_SECS = 2` s; `Coordinator.monitor()` polls every `MONITOR_PERIOD = 0.5` s and declares death after `HB_TIMEOUT = 3.0` s (~4.5–5.5 s total, reflecting `STALL_SECS = 2` s + `HB_TIMEOUT = 3.0` s + heartbeat/poll phasing and matching the measured `4.56–4.94` s CUDA recovery medians).
- **Recovery Modes**:
  - `replay` (default `--recovery replicate`): Backup Writer deserializes its stored prompt KV cache and feeds delivered `tokens[:-1]` one token at a time via `Model.replay()`, preserving exact kernel shapes for bit-identical continuation.
  - `recompute` (`--recovery recompute`, missing backup, or Reader death before primary `BATON_ACK`): Least-loaded live Writer runs one forward pass over `prompt + tokens[:-1]`.
- **Graceful Degradation & Admission Control**: If all Readers die, incoming requests are routed via `RESUME` (`mode='recompute'`) directly to the least-loaded Writer. If all Writers have died, queued/active sessions fail fast with `FAILED` rather than hanging.

---

## Benchmark Results

### Hardware & Single-GPU Methodology

All benchmarks were executed on a Windows 10 (64-bit) workstation equipped with an **NVIDIA GeForce RTX 3070 Laptop GPU** (`8192 MiB` / 8 GB VRAM, Driver `621.47`), **PyTorch `2.5.1+cu124`** (`CUDA 12.4`), an **AMD Ryzen 9 5900HS** (8 cores / 16 logical processors), and **15.41 GB RAM**, using `reps = 3` and `max_new = 32` (`errors = 0` across every run).

- **Single-GPU Multi-Process Time-Slicing**: During [`benchmarks/benchmark.py`](benchmarks/benchmark.py) CUDA runs, **4 simultaneous CUDA processes** share the single RTX 3070 Laptop GPU (`1 Reader + 2 Writers`, plus the parent reference `Model` process), peaking at **`3448 MiB`** (~3.37 GiB / 8 GiB) VRAM for `gpt2` (`99%` max GPU utilization) and **`3058 MiB`** for `smollm` (`nvidia-smi` sampled every `0.5 s`).
- **Why `E2_scalability` & `E3_baseline` Stay on Disjoint CPU Cores**: [`benchmarks/benchmark.py`](benchmarks/benchmark.py) intentionally pins `E2_scalability` and `E3_baseline` onto non-overlapping logical CPU cores (`0–3` for Reader, `4–9` and `10–15` for Writers) so adding a Writer adds isolated compute without hardware sharing. To measure single-GPU contention vs. disaggregation directly, we also evaluated a sequential single-process CUDA baseline and a 1-Writer CUDA cluster (`3` concurrent CUDA processes, peaking at `2913 MiB` VRAM) using the exact same `prompts()`, `Model`, `Cluster`, `run_load()`, and `summarize()` pipeline.
- **Raw Benchmark Artifacts ([`benchmarks/`](benchmarks/))**: Committed summary datasets for reproducibility — [`results_cuda.csv`](benchmarks/results_cuda.csv), [`cuda_extra.csv`](benchmarks/cuda_extra.csv), [`smollm_cuda_extra.csv`](benchmarks/smollm_cuda_extra.csv), [`results_cpu.csv`](benchmarks/results_cpu.csv) (an earlier Oct 2026 full-CPU run where 8-client `E2/E3` yielded `25.8` vs. `18.0 tok/s`, `3.6x` TTFT, `+43%`; Section 4 below uses the fresh Dec 2026 `E2_scalability`/`E3_baseline` rows inside `results_cuda.csv`: `35.6` vs. `20.8 tok/s`, `4.2x` TTFT, `1.71x`), and microbenchmark JSONs ([`model_gpt2_cuda.json`](benchmarks/model_gpt2_cuda.json), [`model_smollm_cuda.json`](benchmarks/model_smollm_cuda.json), [`model_gpt2_cpu.json`](benchmarks/model_gpt2_cpu.json), [`model_smollm_cpu.json`](benchmarks/model_smollm_cpu.json)).

### 1. Single-GPU CUDA Load, Baseline & 1-Writer vs. 2-Writer Comparison

```mermaid
xychart-beta
    title "GPT-2 CUDA 128-Token TTFT Median (s): Sequential Baseline vs. 2-Writer RelayServe"
    x-axis ["1 Client", "4 Clients", "8 Clients"]
    y-axis "TTFT Median (s)" 0 --> 2.3
    bar [0.022, 0.834, 2.113]
    bar [0.022, 0.096, 0.204]
```

*Chart 1 (bars left -> right: Sequential Baseline, 2-Writer RelayServe): Lower is better — at 8 concurrent clients (`gpt2`, 128 tokens), 2-Writer RelayServe cuts median TTFT **10.4x** (`2.113 s` -> `0.204 s`) by overlapping prefill and iteration-level decode instead of queuing requests sequentially.*

```mermaid
xychart-beta
    title "GPT-2 CUDA 128-Token Throughput (tok/s): Baseline vs. 1-Writer vs. 2-Writer"
    x-axis ["1 Client", "4 Clients", "8 Clients"]
    y-axis "Throughput (tok/s)" 0 --> 105
    bar [54.4, 59.2, 57.3]
    bar [53.2, 44.9, 50.6]
    bar [49.1, 90.6, 95.2]
```

*Chart 2 (bars left -> right: Baseline, 1-Writer, 2-Writer): Higher is better — 2-Writer RelayServe reaches **`95.2 tok/s`** at 8 clients (**1.66x** the sequential single-process CUDA baseline of `57.3 tok/s`), even while sharing a single laptop GPU.*

#### `gpt2` on RTX 3070 Laptop GPU (`cuda`, `reps = 3`, `max_new = 32`, `errors = 0`)

| Prompt | Clients | Mode | TTFT Med (s) | TTFT Max (s) | Latency Med (s) | Throughput (tok/s) | Token Gap Med (s) | Handoff Med (s) |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 128 tok | 1 | Sequential Baseline (1 GPU proc) | 0.022 | 0.026 | 0.593 | 54.4 | — | — |
| 128 tok | 1 | RelayServe (1 Writer) | 0.018 | 0.039 | 0.604 | 53.2 | 0.017 | 0.049 |
| 128 tok | 1 | RelayServe (2 Writers) | 0.022 | 0.038 | 0.618 | 49.1 | 0.017 | 0.047 |
| 128 tok | 4 | Sequential Baseline (1 GPU proc) | 0.834 | 1.668 | 1.359 | 59.2 | — | — |
| 128 tok | 4 | RelayServe (1 Writer) | 0.084 | 0.179 | 2.694 | 44.9 | 0.070 | 0.108 |
| 128 tok | 4 | RelayServe (2 Writers) | 0.096 | 0.202 | 1.324 | **90.6** | 0.035 | 0.086 |
| 128 tok | 8 | Sequential Baseline (1 GPU proc) | 2.113 | 4.201 | 2.623 | 57.3 | — | — |
| 128 tok | 8 | RelayServe (1 Writer) | 0.232 | 0.455 | 4.946 | 50.6 | 0.136 | 0.179 |
| 128 tok | 8 | RelayServe (2 Writers) | **0.204** | 0.422 | 2.538 | **95.2** | 0.071 | 0.142 |
| 512 tok | 1 | Sequential Baseline (1 GPU proc) | 0.051 | 0.057 | 0.573 | 52.9 | — | — |
| 512 tok | 1 | RelayServe (1 Writer) | 0.025 | 0.028 | 0.683 | 45.4 | 0.017 | 0.137 |
| 512 tok | 1 | RelayServe (2 Writers) | 0.028 | 0.029 | 0.787 | 40.6 | 0.017 | 0.221 |
| 512 tok | 4 | Sequential Baseline (1 GPU proc) | 1.069 | 2.194 | 1.642 | 53.1 | — | — |
| 512 tok | 4 | RelayServe (1 Writer) | 0.174 | 0.369 | 2.966 | 41.7 | 0.076 | 0.184 |
| 512 tok | 4 | RelayServe (2 Writers) | 0.228 | 0.471 | 2.055 | **60.5** | 0.035 | 0.643 |
| 512 tok | 8 | Sequential Baseline (1 GPU proc) | 2.018 | 3.984 | 2.557 | 57.1 | — | — |
| 512 tok | 8 | RelayServe (1 Writer) | 0.436 | 0.839 | 4.888 | 49.4 | 0.135 | 0.245 |
| 512 tok | 8 | RelayServe (2 Writers) | **0.543** | 1.091 | 2.777 | **80.7** | 0.057 | 0.217 |

*(Note on single-GPU WDDM variance: with `reps = 3` sharing one GPU, `E1_load` `512` tok / `4` clients shows `handoff_med = 0.643 s` vs. `0.163 s` under the identical `4`-client / `512`-tok `replicate` config in `E7_replication`.)*

#### `smollm` (`SmolLM2-135M-Instruct`) on RTX 3070 Laptop GPU (`cuda`, 2 Writers, `128` requested / `158` chat-template tokens)

| Clients | TTFT Med (s) | TTFT Max (s) | Latency Med (s) | Throughput (tok/s) | Token Gap Med (s) | Handoff Med (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.056 | 0.122 | 1.125 | 16.6 | 0.051 | 0.096 |
| 4 | 0.200 | 0.369 | 3.184 | 30.2 | 0.101 | 0.140 |
| 8 | 0.383 | 0.784 | 5.000 | 34.4 | 0.201 | 0.236 |

*(Note: `SmolLM2-135M-Instruct` naturally emits EOS before `max_new = 32`, yielding shorter outputs per request and lower `tok/s` than fixed-32-token `gpt2` runs, while still scaling `16.6 -> 34.4 tok/s` from 1 to 8 concurrent clients.)*

### 2. KV-Cache Baton Handoff & Replication Cost (`E4_handoff` & `E7_replication`, CUDA)

| Experiment | Config | KV Size (MB) | TTFT Med (s) | Latency Med (s) | Throughput (tok/s) | Token Gap Med (s) | Handoff Med (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `E4_handoff` (1 client) | `128` tok, localhost (`0 Gbit/s`) | 9.0 | 0.019 | 0.625 | 51.0 | 0.017 | 0.047 |
| `E4_handoff` (1 client) | `128` tok, simulated `1 Gbit/s` | 9.0 | 0.018 | 0.687 | 45.7 | 0.017 | 0.124 |
| `E4_handoff` (1 client) | `512` tok, localhost (`0 Gbit/s`) | 36.0 | 0.028 | 0.650 | 48.8 | 0.017 | 0.109 |
| `E4_handoff` (1 client) | `512` tok, simulated `1 Gbit/s` | 36.0 | 0.028 | 1.054 | 29.2 | 0.018 | 0.418 |
| `E7_replication` (4 clients, 512 tok) | `replicate`, localhost (`0 Gbit/s`) | 36.0 | 0.206 | 1.402 | 83.0 | 0.035 | 0.163 |
| `E7_replication` (4 clients, 512 tok) | `recompute`, localhost (`0 Gbit/s`) | 36.0 | 0.151 | 1.363 | 81.9 | 0.035 | 0.149 |
| `E7_replication` (4 clients, 512 tok) | `replicate`, simulated `1 Gbit/s` | 36.0 | 1.286 | 2.334 | 37.5 | 0.017 | 0.427 |
| `E7_replication` (4 clients, 512 tok) | `recompute`, simulated `1 Gbit/s` | 36.0 | 0.630 | 1.669 | 57.6 | 0.017 | 0.446 |

### 3. Fault Tolerance & Exactness (`E5_failover`, CUDA)

Every failover experiment across both `gpt2` (12 configs × 3 reps = 36 failovers) and `smollm` (3 configs × 3 reps = 9 failovers) completed with **`errors = 0`** and **`match = 1.0` (100% bit-identical token equivalence with single-process execution)**:

| Model | Prompt | Fault | Recovery Mode | TTFT Med (s) | Latency Med (s) | Recovery Gap Med (s) | Recovery Gap Max (s) | Exact Match |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `gpt2` | 128 tok | `crash@5` | `replicate` (`replay`) | 0.025 | 0.957 | 0.336 | 0.392 | **100%** (`1.0`) |
| `gpt2` | 128 tok | `crash@5` | `recompute` | 0.026 | 0.941 | 0.264 | 0.271 | **100%** (`1.0`) |
| `gpt2` | 128 tok | `freeze@5` | `replicate` (`replay`) | 0.019 | 5.540 | 4.940 | 5.190 | **100%** (`1.0`) |
| `gpt2` | 128 tok | `crash@20` | `replicate` (`replay`) | 0.024 | 1.245 | 0.582 | 0.699 | **100%** (`1.0`) |
| `gpt2` | 128 tok | `crash@20` | `recompute` | 0.019 | 0.832 | **0.253** | 0.255 | **100%** (`1.0`) |
| `gpt2` | 128 tok | `freeze@20` | `replicate` (`replay`) | 0.020 | 5.460 | 4.879 | 4.970 | **100%** (`1.0`) |
| `gpt2` | 512 tok | `crash@5` | `replicate` (`replay`) | 0.026 | 1.024 | 0.349 | 0.357 | **100%** (`1.0`) |
| `gpt2` | 512 tok | `crash@5` | `recompute` | 0.025 | 0.899 | 0.262 | 0.279 | **100%** (`1.0`) |
| `gpt2` | 512 tok | `freeze@5` | `replicate` (`replay`) | 0.025 | 5.369 | 4.728 | 4.835 | **100%** (`1.0`) |
| `gpt2` | 512 tok | `crash@20` | `replicate` (`replay`) | 0.026 | 1.288 | 0.627 | 0.636 | **100%** (`1.0`) |
| `gpt2` | 512 tok | `crash@20` | `recompute` | 0.026 | 1.030 | **0.267** | 0.285 | **100%** (`1.0`) |
| `gpt2` | 512 tok | `freeze@20` | `replicate` (`replay`) | 0.024 | 5.229 | 4.562 | 5.904 | **100%** (`1.0`) |
| `smollm` | 128 (`158` enc.) | `crash@5` | `replicate` (`replay`) | 0.066 | 1.540 | 0.555 | 0.785 | **100%** (`1.0`) |
| `smollm` | 128 (`158` enc.) | `freeze@5` | `replicate` (`replay`) | 0.083 | 5.508 | 4.591 | 5.022 | **100%** (`1.0`) |
| `smollm` | 128 (`158` enc.) | `crash@5` | `recompute` | 0.081 | 1.271 | 0.324 | 0.326 | **100%** (`1.0`) |

### 4. Disjoint-Resource Scaling (`E2_scalability` vs. `E3_baseline`, Pinned CPU Cores)

Measured on `gpt2` (`128` prompt tokens) with non-overlapping CPU core pinning (Reader on logical CPUs `0–3`, Writers on `4–9` and `10–15`, Baseline on `4–9`):

| Clients | Configuration | TTFT Med (s) | TTFT Max (s) | Latency Med (s) | Throughput (tok/s) | Token Gap Med (s) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 4 | `E3_baseline` (Single process, 6 logical CPUs) | 2.300 | 4.541 | 3.570 | 22.0 | — |
| 4 | `E2_scalability` (RelayServe, 1 Writer) | 0.637 | 1.044 | 4.849 | 25.4 | 0.144 |
| 4 | `E2_scalability` (RelayServe, 2 Writers) | 0.685 | 1.175 | 3.265 | **35.6** | 0.088 |
| 8 | `E3_baseline` (Single process, 6 logical CPUs) | 5.875 | 13.069 | 7.114 | 20.8 | — |
| 8 | `E2_scalability` (RelayServe, 1 Writer) | 1.182 | 2.168 | 9.535 | 25.8 | 0.266 |
| 8 | `E2_scalability` (RelayServe, 2 Writers) | **1.383** | 2.586 | 6.567 | **35.6** | 0.159 |

Under 8 concurrent CPU requests, disaggregation + iteration-level scheduling cuts median TTFT **4.2x** (`5.875 s` -> `1.383 s`, max TTFT `13.069 s` -> `2.586 s`) while adding a second isolated Writer lifts throughput from `25.8` to `35.6 tok/s` (**1.71x** the `20.8 tok/s` single-process baseline).

### 5. Per-Model Microbenchmarks (`tests/test_model.py`, CUDA vs. CPU)

Both `gpt2` (`max_ctx = 1024`) and `smollm` (`max_ctx = 8192`) passed all unit, cross-process TCP `BATON`, 20/20 `replay()`, and 20/20 `recompute` checks (`exit = 0`):

| Model | Device | Prompt | KV Size (MB) | Prefill Med (ms) | Decode/Tok Med (ms) | Serialize Med (ms) | Deserialize Med (ms) | Peak RSS / VRAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `gpt2` | `cuda` | L128 | 9.0 | 16.93 | 16.90 | 3.45 | 3.68 | `0.98 GB` RSS / `0.63 GB` alloc (`0.74 GB` res.) |
| `gpt2` | `cuda` | L512 | 36.0 | 33.72 | 16.62 | 12.29 | 15.11 | `0.98 GB` RSS / `0.63 GB` alloc (`0.74 GB` res.) |
| `gpt2` | `cpu` (3 threads) | L128 | 9.0 | 224.09 | 32.98 | 3.05 | 2.35 | `1.18 GB` RSS |
| `gpt2` | `cpu` (3 threads) | L512 | 36.0 | 846.11 | 36.55 | 11.07 | 7.31 | `1.18 GB` RSS |
| `smollm` | `cuda` | L128 | **5.6** | 54.50 | 51.69 | 3.01 | 3.31 | `1.01 GB` RSS / `0.61 GB` alloc (`0.66 GB` res.) |
| `smollm` | `cuda` | L512 | **22.5** | 54.14 | 50.64 | 8.19 | 9.88 | `1.01 GB` RSS / `0.61 GB` alloc (`0.66 GB` res.) |
| `smollm` | `cpu` (4 threads) | L128 | **5.6** | 216.18 | 54.34 | 4.86 | 1.85 | `0.91 GB` RSS |
| `smollm` | `cpu` (4 threads) | L512 | **22.5** | 896.92 | 58.59 | 7.65 | 5.96 | `0.91 GB` RSS |

- **GQA KV-Cache Reduction**: `SmolLM2-135M-Instruct` uses Grouped-Query Attention (`3` KV heads vs. `12` in GPT-2), shrinking KV-cache baton payloads by **37.8%** at L128 (`5.6` vs. `9.0 MB` rounded) and **37.5%** at L512 (`22.5` vs. `36.0 MB`), though its `30` layers (vs. `12` in GPT-2) result in higher per-token eager FP32 decode latency (`~51 ms` vs. `~17 ms` on CUDA).

### Key Engineering Takeaways

1. **Host-Device KV Copy Cost**: `cache_to_array()` and `bytes_to_cache()` stage KV tensors through host memory (`GPU -> NumPy -> TCP -> NumPy -> GPU`), adding `~27.4 ms` combined serialization/deserialization at `512` tokens (`36.0 MB`) on CUDA and making `handoff_med` (`0.109 s` on localhost, `0.418 s` at `1 Gbit/s`) noticeable compared to GPUDirect RDMA/NVLink in multi-GPU clusters.
2. **Deterministic FP32 Eager-Attention Overhead**: Disabling TF32 and fused attention kernels (`torch.float32`, `attn_implementation='eager'`, `use_deterministic_algorithms(True)`) guarantees **`100%` (`1.0`) bit-identical match** across normal disaggregation and mid-stream failovers, trading raw FP16/FlashAttention speed for verifiable exactness.
3. **Single-GPU Time-Slicing vs. Multi-GPU Clusters**: Even when `3` active worker processes (`4` CUDA processes total including the parent reference model) time-slice a single laptop GPU, disaggregation cuts `gpt2` 128-token 8-client `ttft_med` **10.4x** (`2.113 s -> 0.204 s`) and improves throughput **1.66x** (`57.3 -> 95.2 tok/s`) by pipelining prefill and decode; on dedicated multi-GPU nodes, decode Writers would scale without SM contention.
4. **When `recompute` Beats `replay`**: On GPU, parallel prefill is compute-cheap (`16.9–33.7 ms`), whereas `Model.replay()` issues `O(k)` sequential 1-token forward calls to keep kernel shapes bit-identical. At `crash@20` (`gpt2`, CUDA), `recompute` recovers **2.3x faster** (`0.253 s` vs. `0.582 s` at L128; `0.267 s` vs. `0.627 s` at L512) and avoids shipping backup batons over constrained links (`57.6` vs. `37.5 tok/s` at `1 Gbit/s` in `E7_replication`). On CPU—where prefill takes `846.11 ms` at L512 ([`benchmarks/results_cpu.csv`](benchmarks/results_cpu.csv))—`replay` remains faster early in generation (`crash@5`: `0.475 s` `replicate` vs. `1.062 s` `recompute`) before crossing over at higher output lengths (`crash@20`: `1.357 s` vs. `1.100 s`).

---

## Project Structure

```text
RelayServe/
├── relayserve/          # Core disaggregated inference package
├── benchmarks/          # Benchmark harness, plotter, and committed CSV/JSON results
├── tests/               # Model, protocol, and multi-process cluster integration tests
├── scripts/             # Windows PowerShell live demo launcher
├── pyproject.toml       # Package metadata and dependencies
└── requirements.txt     # Pinned runtime and plotting dependencies
```

| Path | Description |
| :--- | :--- |
| [`relayserve/__init__.py`](relayserve/__init__.py) | Package marker for `relayserve` (`python -m relayserve.<module>`). |
| [`relayserve/coordinator.py`](relayserve/coordinator.py) | Control-plane server: worker registry, session state machine, 16-token KV-block scheduler, heartbeat monitor, failover, and epoch fencing. |
| [`relayserve/worker.py`](relayserve/worker.py) | Worker process implementing `--role reader` (prefill + direct baton transfer) and `--role writer` (iteration-level decode, backup store, fault injection). |
| [`relayserve/client.py`](relayserve/client.py) | CLI and `ask()` API for submitting prompts, index-ordered streaming, latency metrics, and `--verify` single-process equivalence checks. |
| [`relayserve/model.py`](relayserve/model.py) | Deterministic PyTorch / Transformers wrapper (`gpt2`, `smollm`), CPU core pinning (`pin()`), KV-cache array serialization, and `replay()`. |
| [`relayserve/protocol.py`](relayserve/protocol.py) | Custom length-prefixed, CRC32-checked binary TCP wire protocol (`Conn`, `pack`, `T`, `ProtocolError`) with built-in self-test. |
| [`benchmarks/benchmark.py`](benchmarks/benchmark.py) | Multi-process cluster evaluation harness (`Cluster`) running experiments E1–E7 and writing `results/results.csv`. |
| [`benchmarks/plot.py`](benchmarks/plot.py) | Matplotlib visualization script generating E1, E2/E3, E4, and E5/E6 charts into `results/` from `results/results.csv`. |
| [`benchmarks/`](benchmarks/) | Committed raw CSV/JSON summary artifacts from the RTX 3070 Laptop GPU and CPU runs (`results_cuda.csv`, `cuda_extra.csv`, `smollm_cuda_extra.csv`, `results_cpu.csv`, `model_*_{cuda,cpu}.json`). |
| [`tests/test_model.py`](tests/test_model.py) | Unit and cross-process TCP verification for KV round-trips, split prefill/decode parity, and random-point `replay()` and recompute equivalence. |
| [`tests/test_cluster.py`](tests/test_cluster.py) | End-to-end multi-process integration suite (`d`, `e`, `load`, `all`) testing placement, admission control, crash/freeze failover, fencing, and reader loss. |
| [`scripts/run_demo.ps1`](scripts/run_demo.ps1) | Windows PowerShell live demo launcher opening 4 titled terminal windows (Coordinator, Reader, Writer A, Writer B) and streaming a verified client run. |
| [`pyproject.toml`](pyproject.toml) | Python package definition (`relayserve`, `requires-python >= 3.10`, dependencies matching `requirements.txt`). |
| [`requirements.txt`](requirements.txt) | Pinned runtime and plotting dependencies (`torch==2.5.1`, `transformers==4.46.3`, `numpy==2.5.4`, `psutil==7.2.2`, `matplotlib==3.11.2`). |
| [`README.md`](README.md) | Project documentation, architecture diagrams, protocol specification, benchmark analysis, and usage guide. |
| [`LICENSE`](LICENSE) | MIT License text. |
| [`.gitignore`](.gitignore) | Excludes generated `results/`, `.venv/`, `__pycache__/`, logs, and local scratch files. |
| [`.gitattributes`](.gitattributes) | Enforces consistent line endings across Python/Markdown (`LF`) and PowerShell (`CRLF`) files. |

---

## Setup & Installation

### Prerequisites

- **Python 3.12** (tested with Python `3.12.5`; [`pyproject.toml`](pyproject.toml) targets `>=3.10`)
- **PyTorch 2.5.1** (`2.5.1+cu124` for CUDA 12.4) and **Transformers 4.46.3** (pinned in [`requirements.txt`](requirements.txt) for legacy GPT-2 tuple KV-cache compatibility)
- **NVIDIA CUDA GPU** (tested on **NVIDIA GeForce RTX 3070 Laptop GPU**, 8 GB VRAM) or **CPU** (runs on both)

### Install Dependencies

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# Optional editable package install:
# pip install -e .
```

> **Note on Offline Model Loading**: [`scripts/run_demo.ps1`](scripts/run_demo.ps1), [`benchmarks/benchmark.py`](benchmarks/benchmark.py), and [`tests/test_model.py`](tests/test_model.py) set `HF_HUB_OFFLINE=1` so worker startup never stalls on network checks. Pre-cache the models you plan to run (`gpt2` and/or `HuggingFaceTB/SmolLM2-135M-Instruct`) once with internet access before running offline demos or benchmarks:
>
> ```powershell
> python -c "from relayserve.model import Model; Model('gpt2', 'cpu'); Model('smollm', 'cpu')"
> ```

---

## Quickstart & Demo

### Automated Live Demo (Windows PowerShell)

[`scripts/run_demo.ps1`](scripts/run_demo.ps1) launches 4 separate PowerShell windows (`Coordinator`, `Reader`, `Writer A`, `Writer B`), waits 20 seconds for model warm-up and registration, and runs `python -m relayserve.client` with `--max-new 64 --verify`:

```powershell
# Default: crash primary writer at token 10 using SmolLM2-135M-Instruct
.\scripts\run_demo.ps1

# Freeze primary writer for 8s (triggers ~5s heartbeat timeout + epoch fencing on wake-up)
.\scripts\run_demo.ps1 -Mode freeze -Model smollm

# Normal fault-free run on CPU using GPT-2
.\scripts\run_demo.ps1 -Mode none -Model gpt2 -Device cpu

# Custom prompt
.\scripts\run_demo.ps1 -Mode crash -Model smollm -Prompt "Explain KV caches in simple terms."
```

<details>
<summary><strong><code>scripts/run_demo.ps1</code> Parameters</strong></summary>

| Parameter | Values | Default | Description |
| :--- | :--- | :--- | :--- |
| `-Mode` | `crash`, `freeze`, `none` | `crash` | Fault-injection mode passed to both Writers at `--fail-at 10`. |
| `-Model` | `smollm`, `gpt2` | `smollm` | Model alias from `relayserve.model.MODELS`. |
| `-Device` | `cuda`, `cpu`, `""` | `""` (auto) | Target compute device; auto-selects CUDA if available. |
| `-Prompt` | string | `"Explain in simple words why distributed systems need heartbeats and failover."` | Prompt passed to `relayserve.client`. |

</details>

### Manual Multi-Terminal Cluster

Run each node in a separate terminal from the repository root (works on Windows, Linux, or macOS):

```powershell
# Terminal 1: Coordinator (control plane on 127.0.0.1:7000)
python -m relayserve.coordinator --port 7000 --recovery replicate

# Terminal 2: Reader (prefill node)
python -m relayserve.worker --role reader --coord 7000 --model smollm

# Terminal 3: Writer A (primary decode node with injected crash at token 10)
python -m relayserve.worker --role writer --coord 7000 --model smollm --fail-at 10 --fail-mode crash

# Terminal 4: Writer B (backup decode node)
python -m relayserve.worker --role writer --coord 7000 --model smollm

# Terminal 5: Client request with single-process equivalence check
python -m relayserve.client "Explain in simple words why distributed systems need heartbeats and failover." --max-new 64 --port 7000 --verify --model smollm
```

<details>
<summary><strong>Full CLI Reference (<code>relayserve.coordinator</code>, <code>relayserve.worker</code>, <code>relayserve.client</code>)</strong></summary>

**`python -m relayserve.coordinator`**

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--port` | `7000` | Control-plane TCP port (`127.0.0.1`). |
| `--recovery` | `replicate` | Failover strategy: `replicate` (ship backup baton for `replay`) or `recompute` (no backup, re-read on failure). |

**`python -m relayserve.worker`**

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--role` | *(required)* | `reader` (prefill) or `writer` (decode). |
| `--coord` | `7000` | Coordinator port to register with. |
| `--model` | `gpt2` | Model alias (`gpt2`, `smollm`) or Hugging Face model ID/path. |
| `--device` | auto (`cuda` / `cpu`) | Override PyTorch execution device. |
| `--cores` | `None` | Logical CPU IDs to pin via `psutil` and `torch.set_num_threads` (e.g. `--cores 4 5 6`). |
| `--kv-blocks` | `512` | Worker KV capacity in 16-token blocks (`coordinator.BLOCK = 16`). |
| `--net-gbps` | `0` | Simulated network link bandwidth (Gbit/s) for `BATON` transfers (`0` = disabled). |
| `--fail-at` | `None` | Token index at which to inject a fault on `epoch == 1` (`0` on Reader = crash before baton). |
| `--fail-mode` | `crash` | Fault type: `crash` (`os._exit(1)`) or `freeze` (`time.sleep`). |
| `--freeze-secs` | `8` | Duration in seconds to stall the main loop when `--fail-mode freeze` is used. |

**`python -m relayserve.client`**

| Flag | Default | Description |
| :--- | :--- | :--- |
| `prompt` | *(required)* | Positional prompt text. |
| `--max-new` | `64` | Maximum generated tokens (including `t0`). |
| `--port` | `7000` | Coordinator port. |
| `--verify` | `False` | Compare distributed tokens against a single-process `Model.generate()` run (`MATCH`/`MISMATCH`). |
| `--model` | `gpt2` | Model used locally when `--verify` is enabled. |
| `--device` | auto (`cuda` / `cpu`) | Device used locally when `--verify` is enabled. |

</details>

---

## Testing

RelayServe includes layered verification covering the wire protocol, deterministic model/KV-cache mechanics, and full multi-process cluster failover (run from the repository root):

### 1. Wire Protocol Self-Test

Verifies frame round-trip, 40 MB blob streaming, 2-thread concurrent socket writes (200 frames without interleaving), and 1-bit CRC32 corruption rejection:

```powershell
python -m relayserve.protocol
```

### 2. Model & Cross-Process KV-Cache Tests

Verifies lossless `cache_to_array()` / `bytes_to_cache()` round-trips, split prefill/decode equivalence, cross-process `BATON` decode & resume over TCP, 20-point `replay()` parity, and microbenchmarks (`--device` defaults to `cuda`; pass `--device cpu` if running without a GPU):

```powershell
# Run on GPU (CUDA) or pass --device cpu without a GPU
python tests/test_model.py --model gpt2 --device cuda
python tests/test_model.py --model smollm --device cuda
# CPU example: python tests/test_model.py --model gpt2 --device cpu --threads 3
```

### 3. End-to-End Multi-Process Cluster Tests

Spawns real OS-level Coordinator, Reader, and Writer processes over TCP (`benchmarks.benchmark.Cluster`, starting at port `7100`) using `gpt2` on `cpu`:

```powershell
# Run all phases (d, e, load)
python tests/test_cluster.py all

# Or run individual phases:
python tests/test_cluster.py d      # Normal path, multi-reader/writer placement, over-long prompt error, 1-block admission control
python tests/test_cluster.py e      # Crash/freeze failover, epoch fencing, 4 concurrent sessions, recompute mode, reader/all-writer loss
python tests/test_cluster.py load   # Regression: 8 concurrent ~400-token prompts on pinned CPU cores with zero false DEAD detections
```

> **Note**: `tests/test_cluster.py load` pins workers to logical CPUs `0–3`, `4–9`, and `10–15` (assuming 16+ logical CPUs).

---

## Benchmarking & Plotting

[`benchmarks/benchmark.py`](benchmarks/benchmark.py) automates multi-process evaluations (E1–E7) and writes per-experiment metrics to `results/results.csv` (plus process logs in `results/logs/`):

| Experiment | Configuration | What It Measures |
| :--- | :--- | :--- |
| **E1 (`E1_load`)** | 1 / 4 / 8 clients, 128 & 512 prompt tokens, 2 Writers | TTFT, total latency, and throughput under concurrency. |
| **E4 (`E4_handoff`)** | 1 client, 128 & 512 prompt tokens, `net_gbps` 0 vs. 1 Gbit/s | KV-cache payload size (`kv_mb`) and baton handoff delay. |
| **E7 (`E7_replication`)** | 4 clients, 512 prompt tokens, `replicate` vs. `recompute`, 0 vs. 1 Gbit/s | Steady-state throughput cost of replicating the backup baton. |
| **E5/E6 (`E5_failover`)** | Crash/freeze at token 5 & 20 (`replicate` vs. `recompute`) | Client-visible recovery gap (`recovery_med`/`max`) and token-exact `match` rate. |
| **E2 (`E2_scalability`)** | 1 vs. 2 Writers on CPU (3 physical cores / 6 logical CPUs each), 4 & 8 clients | Decode throughput scaling when adding Writer nodes. |
| **E3 (`E3_baseline`)** | Single-process `Model` pinned to 6 logical CPUs (`4–9`), 4 & 8 clients | Sequential single-process baseline for distribution comparison. |

Run the benchmark suite and generate charts from the repository root:

```powershell
# Run full benchmark suite on CUDA (defaults: --model gpt2 --reps 3 --max-new 32)
python benchmarks/benchmark.py --model gpt2 --device cuda --reps 3 --max-new 32

# Or run all experiments on CPU:
python benchmarks/benchmark.py --model gpt2 --device cpu --reps 3 --max-new 32

# Generate PNG charts into results/ (e1_load.png, e2_scalability.png, e4_handoff.png, e5_failover.png)
python benchmarks/plot.py
```

> **CPU Pinning Note**: On `--device cpu`, [`benchmarks/benchmark.py`](benchmarks/benchmark.py) pins the Reader to logical CPUs `0–3` and the two Writers to `4–9` and `10–15`. Adjust `RC` and `WC` in `benchmarks/benchmark.py` if your CPU exposes fewer than 16 logical threads.

---

## References

1. **DistServe** — Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, and Hao Zhang. *"DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving."* USENIX OSDI 2024. ([USENIX](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin))
2. **vLLM / PagedAttention** — Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. *"Efficient Memory Management for Large Language Model Serving with PagedAttention."* ACM SOSP 2023. ([ACM DOI](https://doi.org/10.1145/3600006.3613165))
3. **Orca** — Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim, Soojeong Kim, and Byung-Gon Chun. *"Orca: A Distributed Serving System for Transformer-Based Generative Models."* USENIX OSDI 2022. ([USENIX](https://www.usenix.org/conference/osdi22/presentation/yu))
4. **Fencing Tokens** — Martin Kleppmann. *"How to do distributed locking."* February 2016. ([Article](https://martin.kleppmann.com/2016/02/08/how-to-do-distributed-locking.html))

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
