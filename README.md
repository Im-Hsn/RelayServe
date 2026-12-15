<div align="center">

# RelayServe

**Disaggregated LLM Inference with Direct KV-Cache State Relay & Fault-Tolerant Failover**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.5.1](https://img.shields.io/badge/PyTorch-2.5.1-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers 4.46.3](https://img.shields.io/badge/Transformers-4.46.3-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers/)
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
    C["Client\nclient.py\nSUBMIT / TOKEN stream"] -->|"Control Plane\nTCP :7000"| CO["Coordinator\ncoordinator.py\nRegistry, State Machine,\nBlock Scheduler, Fencing"]
    CO -->|"ASSIGN\n(primary & backup ports)"| R["Reader (Prefill)\nworker.py --role reader\nModel.prefill()"]
    R -->|"PREFILL_DONE (t0)\nControl Plane"| CO
    R ==>|"BATON (KV Cache Blob)\nDirect Data Plane\nTCP ephemeral port"| WP["Primary Writer\nworker.py --role writer\nModel.forward() decode"]
    R ==>|"BATON (Prompt KV Copy)\nDirect Data Plane\nTCP ephemeral port"| WB["Backup Writer\nworker.py --role writer\nself.store[sid]"]
    WP -->|"BATON_ACK / TOKEN / DONE\n+ HEARTBEAT (1s)"| CO
    WB -->|"BATON_ACK\n+ HEARTBEAT (1s)"| CO
```

### Component Responsibilities

| Component | Module | Plane | Responsibility |
| :--- | :--- | :--- | :--- |
| **Coordinator** | [`coordinator.py`](coordinator.py) | Control | Manages worker registry, session state machine (`QUEUED -> PREFILLING -> STREAMING -> COMPLETED \| FAILED`), 16-token KV-block admission control, placement, heartbeat monitoring, epoch fencing, and single-sequencer token delivery. Never loads the model or handles KV blobs. |
| **Reader** | [`worker.py`](worker.py) | Control & Data | Registered with `--role reader`. Tokenizes prompts, runs `Model.prefill()`, immediately emits `PREFILL_DONE` with `t0`, and transfers the stacked `float32` KV cache (`BATON`) directly to primary and backup Writers. |
| **Writer** | [`worker.py`](worker.py) | Control & Data | Registered with `--role writer`. Listens on a dedicated ephemeral TCP port (`serve_batons`) for incoming `BATON` frames. Primary Writers decode one token per active session per round (`step_all()`); backup Writers hold raw KV bytes in `self.store` until session completion or failover. |
| **Model Engine** | [`model.py`](model.py) | Compute | Wraps Hugging Face `transformers` (`gpt2`, `HuggingFaceTB/SmolLM2-135M-Instruct`, or custom HF IDs) with deterministic FP32 execution, legacy tuple / `DynamicCache` bridging, CPU pinning (`pin()`), and KV serialization (`cache_to_array()` / `bytes_to_cache()`). |
| **Client** | [`client.py`](client.py) | Control | Submits prompts (`SUBMIT`), reassembles streamed `TOKEN` frames by `index` (handling `DONE` overtaking the final token), measures TTFT / total latency / max inter-token gap, and optionally runs `--verify` against a local single-process baseline. |

---

## Core Mechanisms

### Binary Wire Protocol

All communication across every process uses [`protocol.py`](protocol.py) — a custom length-prefixed, CRC32-verified binary framing layer over TCP (`TCP_NODELAY = 1`):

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
        Note over CO: monitor() detects > HB_TIMEOUT (3.0s) silence (~5s total)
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

- **Crash vs. Freeze Detection**: Process crashes close the TCP socket, triggering immediate detection inside `Coordinator.handle()`. To catch frozen workers whose TCP sockets remain open, `Worker.heartbeat()` checks `self.progress` (updated only by the main model loop) and stops sending heartbeats if busy without progress for `STALL_SECS = 2` s; `Coordinator.monitor()` polls every `MONITOR_PERIOD = 0.5` s and declares death after `HB_TIMEOUT = 3.0` s (~5 s total).
- **Recovery Modes**:
  - `replay` (default `--recovery replicate`): Backup Writer deserializes its stored prompt KV cache and feeds delivered `tokens[:-1]` one token at a time via `Model.replay()`, preserving exact kernel shapes for bit-identical continuation.
  - `recompute` (`--recovery recompute`, missing backup, or Reader death before primary `BATON_ACK`): Least-loaded live Writer runs one forward pass over `prompt + tokens[:-1]`.
- **Graceful Degradation & Admission Control**: If all Readers die, incoming requests are routed via `RESUME` (`mode='recompute'`) directly to the least-loaded Writer. If all Writers have died, queued/active sessions fail fast with `FAILED` rather than hanging.

---

## Project Structure

| File | Description |
| :--- | :--- |
| [`coordinator.py`](coordinator.py) | Control-plane server: worker registry, session state machine, 16-token KV-block scheduler, heartbeat monitor, failover, and epoch fencing. |
| [`worker.py`](worker.py) | Worker process implementing `--role reader` (prefill + direct baton transfer) and `--role writer` (iteration-level decode, backup store, fault injection). |
| [`client.py`](client.py) | CLI and `ask()` API for submitting prompts, index-ordered streaming, latency metrics, and `--verify` single-process equivalence checks. |
| [`model.py`](model.py) | Deterministic PyTorch / Transformers wrapper (`gpt2`, `smollm`), CPU core pinning (`pin()`), KV-cache array serialization, and `replay()`. |
| [`protocol.py`](protocol.py) | Custom length-prefixed, CRC32-checked binary TCP wire protocol (`Conn`, `pack`, `T`, `ProtocolError`) with built-in self-test. |
| [`benchmark.py`](benchmark.py) | Multi-process cluster evaluation harness (`Cluster`) running experiments E1–E7 and writing `results/results.csv`. |
| [`plot.py`](plot.py) | Matplotlib visualization script generating E1, E2/E3, E4, and E5/E6 charts from `results/results.csv`. |
| [`test_model.py`](test_model.py) | Unit and cross-process TCP verification for KV round-trips, split prefill/decode parity, and random-point `replay()` equivalence. |
| [`test_cluster.py`](test_cluster.py) | End-to-end multi-process integration suite (`d`, `e`, `load`, `all`) testing placement, admission control, crash/freeze failover, fencing, and reader loss. |
| [`run_demo.ps1`](run_demo.ps1) | Windows PowerShell live demo launcher opening 4 titled terminal windows (Coordinator, Reader, Writer A, Writer B) and streaming a verified client run. |
| [`requirements.txt`](requirements.txt) | Pinned runtime and plotting dependencies (`torch==2.5.1`, `transformers==4.46.3`, `numpy==2.5.4`, `psutil==7.2.2`, `matplotlib==3.11.2`). |
| [`README.md`](README.md) | Project documentation, architecture diagrams, protocol specification, and usage guide. |
| [`LICENSE`](LICENSE) | MIT License text. |
| [`.gitignore`](.gitignore) | Excludes generated `results/`, `.venv/`, `__pycache__/`, logs, and local scratch files. |
| [`.gitattributes`](.gitattributes) | Enforces consistent line endings across Python/Markdown (`LF`) and PowerShell (`CRLF`) files. |

---

## Setup & Installation

### Prerequisites

- **Python 3.12** (recommended; matches the tested environment)
- **PyTorch 2.5.1** and **Transformers 4.46.3** (pinned in [`requirements.txt`](requirements.txt) for legacy GPT-2 tuple KV-cache compatibility)
- Optional CUDA GPU (runs cleanly on CPU as well)

### Install Dependencies

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Note on Offline Model Loading**: [`run_demo.ps1`](run_demo.ps1), [`benchmark.py`](benchmark.py), and [`test_model.py`](test_model.py) set `HF_HUB_OFFLINE=1` so worker startup never stalls on network checks. Pre-cache the models you plan to run (`gpt2` and/or `HuggingFaceTB/SmolLM2-135M-Instruct`) once with internet access before running offline demos or benchmarks:
>
> ```powershell
> python -c "from model import Model; Model('gpt2', 'cpu'); Model('smollm', 'cpu')"
> ```

---

## Quickstart & Demo

### Automated Live Demo (Windows PowerShell)

[`run_demo.ps1`](run_demo.ps1) launches 4 separate PowerShell windows (`Coordinator`, `Reader`, `Writer A`, `Writer B`), waits 20 seconds for model warm-up and registration, and runs [`client.py`](client.py) with `--max-new 64 --verify`:

```powershell
# Default: crash primary writer at token 10 using SmolLM2-135M-Instruct
.\run_demo.ps1

# Freeze primary writer for 8s (triggers ~5s heartbeat timeout + epoch fencing on wake-up)
.\run_demo.ps1 -Mode freeze -Model smollm

# Normal fault-free run on CPU using GPT-2
.\run_demo.ps1 -Mode none -Model gpt2 -Device cpu

# Custom prompt
.\run_demo.ps1 -Mode crash -Model smollm -Prompt "Explain KV caches in simple terms."
```

<details>
<summary><strong><code>run_demo.ps1</code> Parameters</strong></summary>

| Parameter | Values | Default | Description |
| :--- | :--- | :--- | :--- |
| `-Mode` | `crash`, `freeze`, `none` | `crash` | Fault-injection mode passed to both Writers at `--fail-at 10`. |
| `-Model` | `smollm`, `gpt2` | `smollm` | Model alias from `model.MODELS`. |
| `-Device` | `cuda`, `cpu`, `""` | `""` (auto) | Target compute device; auto-selects CUDA if available. |
| `-Prompt` | string | `"Explain in simple words why distributed systems need heartbeats and failover."` | Prompt passed to `client.py`. |

</details>

### Manual Multi-Terminal Cluster

Run each node in a separate terminal (works on Windows, Linux, or macOS):

```powershell
# Terminal 1: Coordinator (control plane on 127.0.0.1:7000)
python coordinator.py --port 7000 --recovery replicate

# Terminal 2: Reader (prefill node)
python worker.py --role reader --coord 7000 --model smollm

# Terminal 3: Writer A (primary decode node with injected crash at token 10)
python worker.py --role writer --coord 7000 --model smollm --fail-at 10 --fail-mode crash

# Terminal 4: Writer B (backup decode node)
python worker.py --role writer --coord 7000 --model smollm

# Terminal 5: Client request with single-process equivalence check
python client.py "Explain in simple words why distributed systems need heartbeats and failover." --max-new 64 --port 7000 --verify --model smollm
```

<details>
<summary><strong>Full CLI Reference (<code>coordinator.py</code>, <code>worker.py</code>, <code>client.py</code>)</strong></summary>

**`coordinator.py`**

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--port` | `7000` | Control-plane TCP port (`127.0.0.1`). |
| `--recovery` | `replicate` | Failover strategy: `replicate` (ship backup baton for `replay`) or `recompute` (no backup, re-read on failure). |

**`worker.py`**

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

**`client.py`**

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

RelayServe includes layered verification covering the wire protocol, deterministic model/KV-cache mechanics, and full multi-process cluster failover:

### 1. Wire Protocol Self-Test

Verifies frame round-trip, 40 MB blob streaming, 2-thread concurrent socket writes (200 frames without interleaving), and 1-bit CRC32 corruption rejection:

```powershell
python protocol.py
```

### 2. Model & Cross-Process KV-Cache Tests

Verifies lossless `cache_to_array()` / `bytes_to_cache()` round-trips, split prefill/decode equivalence, cross-process `BATON` decode & resume over TCP, 20-point `replay()` parity, and microbenchmarks (`--device` defaults to `cuda`; pass `--device cpu` if running without a GPU):

```powershell
python test_model.py --model gpt2 --device cpu
# Optional flags: --model smollm --device cuda --threads 3
```

### 3. End-to-End Multi-Process Cluster Tests

Spawns real OS-level Coordinator, Reader, and Writer processes over TCP (`benchmark.Cluster`, starting at port `7100`) using `gpt2` on `cpu`:

```powershell
# Run all phases (d, e, load)
python test_cluster.py all

# Or run individual phases:
python test_cluster.py d      # Normal path, multi-reader/writer placement, over-long prompt error, 1-block admission control
python test_cluster.py e      # Crash/freeze failover, epoch fencing, 4 concurrent sessions, recompute mode, reader/all-writer loss
python test_cluster.py load   # Regression: 8 concurrent ~400-token prompts on pinned CPU cores with zero false DEAD detections
```

> **Note**: `test_cluster.py load` pins workers to logical CPUs `0–3`, `4–9`, and `10–15` (assuming 16+ logical CPUs).

---

## Benchmarking & Plotting

[`benchmark.py`](benchmark.py) automates multi-process evaluations (E1–E7) and writes per-experiment metrics to `results/results.csv` (plus process logs in `results/logs/`):

| Experiment | Configuration | What It Measures |
| :--- | :--- | :--- |
| **E1 (`E1_load`)** | 1 / 4 / 8 clients, 128 & 512 prompt tokens, 2 Writers | TTFT, total latency, and throughput under concurrency. |
| **E4 (`E4_handoff`)** | 1 client, 128 & 512 prompt tokens, `net_gbps` 0 vs. 1 Gbit/s | KV-cache payload size (`kv_mb`) and baton handoff delay. |
| **E7 (`E7_replication`)** | 4 clients, 512 prompt tokens, `replicate` vs. `recompute`, 0 vs. 1 Gbit/s | Steady-state throughput cost of replicating the backup baton. |
| **E5/E6 (`E5_failover`)** | Crash/freeze at token 5 & 20 (`replicate` vs. `recompute`) | Client-visible recovery gap (`recovery_med`/`max`) and token-exact `match` rate. |
| **E2 (`E2_scalability`)** | 1 vs. 2 Writers on CPU (3 physical cores / 6 logical CPUs each), 4 & 8 clients | Decode throughput scaling when adding Writer nodes. |
| **E3 (`E3_baseline`)** | Single-process `Model` pinned to 6 logical CPUs (`4–9`), 4 & 8 clients | Sequential single-process baseline for distribution comparison. |

Run the benchmark suite and generate charts:

```powershell
# Run full benchmark suite (defaults: --model gpt2 --reps 3 --max-new 32)
python benchmark.py --model gpt2 --device cpu --reps 3 --max-new 32

# Generate PNG charts into results/ (e1_load.png, e2_scalability.png, e4_handoff.png, e5_failover.png)
python plot.py
```

> **CPU Pinning Note**: On `--device cpu`, [`benchmark.py`](benchmark.py) pins the Reader to logical CPUs `0–3` and the two Writers to `4–9` and `10–15`. Adjust `RC` and `WC` in `benchmark.py` if your CPU exposes fewer than 16 logical threads.

---

## References

1. **DistServe** — Yinmin Zhong, Shengyu Liu, Junda Chen, Jianbo Hu, Yibo Zhu, Xuanzhe Liu, Xin Jin, and Hao Zhang. *"DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving."* USENIX OSDI 2024. ([USENIX](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin))
2. **vLLM / PagedAttention** — Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. *"Efficient Memory Management for Large Language Model Serving with PagedAttention."* ACM SOSP 2023. ([ACM DOI](https://doi.org/10.1145/3600006.3613165))
3. **Orca** — Gyeong-In Yu, Joo Seong Jeong, Geon-Woo Kim, Soojeong Kim, and Byung-Gon Chun. *"Orca: A Distributed Serving System for Transformer-Based Generative Models."* USENIX OSDI 2022. ([USENIX](https://www.usenix.org/conference/osdi22/presentation/yu))
4. **Fencing Tokens** — Martin Kleppmann. *"How to do distributed locking."* February 2016. ([Article](https://martin.kleppmann.com/2016/02/08/how-to-do-distributed-locking.html))

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
