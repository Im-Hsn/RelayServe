"""RelayServe client: submit a prompt and print the answer as it streams.
Usage: python -m relayserve.client "your prompt" [--max-new 64] [--verify --model gpt2 --device cpu]

==================================================================================================================
 START HERE - READING ROADMAP
==================================================================================================================
Every function has a docstring tagged [STEP n] that ends with "-> NEXT:", so you can follow one request through the
whole system, file to file. Read in this order:

 THE BIG PICTURE
   An LLM answers in two phases:
     * PREFILL - read the whole prompt in one big pass (heavy, parallel work). Produces the "KV cache": the model's
       memory of the prompt, so it never has to re-read it.
     * DECODE  - write the answer one token (word piece) at a time, each step re-using the KV cache (light, serial work).
   RelayServe puts the two phases on different processes (the "DistServe" idea, called disaggregation):
     * Coordinator (coordinator.py) - the boss. Knows every worker and every session; never runs the model.
     * Reader      (worker.py --role reader) - does PREFILL, then ships the KV cache (the "baton") to Writers.
     * Writers     (worker.py --role writer) - do DECODE. One is the "primary" (streams the answer), another is
                   the "backup" (holds a copy of the baton so it can take over if the primary dies).
     * Client      (this file) - sends a prompt, prints tokens as they arrive.
   Two "planes" (paths for messages):
     * control plane: small JSON messages, always through the Coordinator (who does what, tokens, heartbeats).
     * data plane:    the big KV cache goes DIRECTLY Reader -> Writer, so the Coordinator never carries megabytes.

 THE NORMAL PATH (one request, start to finish)
   [STEP 1]  client.py      ask()                           client sends SUBMIT
   [STEP 2]  protocol.py    pack / Conn.send / Conn.recv    how any message becomes bytes on TCP and back
   [STEP 3]  coordinator.py Coordinator.serve / handle      one thread per connection; SUBMIT or REGISTER?
   [STEP 4]  coordinator.py submit -> schedule              choose Reader, primary and backup (placement)
   [STEP 5]  worker.py      Worker.__init__ / run / handle  how a worker process is built and loops
   [STEP 6]  worker.py      Worker.prefill                  Reader runs the prompt, ships the baton
   [STEP 7]  model.py       forward / prefill / cache_to_array / bytes_to_cache   the actual model + KV cache bytes
   [STEP 8]  worker.py      serve_batons -> handle(BATON)   Writers receive the baton; Coordinator's commit point
   [STEP 9]  worker.py      step_all  ->  coordinator.py on_worker_msg(TOKEN)   tokens flow back, in order, once
   [STEP 10] coordinator.py on_worker_msg(DONE)             session completes, memory is freed

 THE FAILURE PATH (what happens when a Writer dies or hangs)
   [STEP 11] worker.py heartbeat + coordinator.py monitor / handle / worker_lost   detecting the failure
   [STEP 12] coordinator.py failover -> worker.py resume -> model.py replay        another Writer takes over
   [STEP 13] worker.py maybe_fail                                                  how the demo injects a failure

 SIDE ROADS (read after the main path)
   coordinator.py register / client_gone   a worker joining; a client leaving mid-answer
   benchmark.py, plot.py                   the evaluation (experiments E1-E7 and charts)
   test_model.py, test_cluster.py          tests; run_demo.ps1 opens the live demo windows
==================================================================================================================
"""
import argparse, time
from .protocol import T, connect

def ask(prompt, max_new=64, port=7000, echo=False, timeout=None):
    """[STEP 1] Send one prompt and collect the streamed answer, measuring timings at the client.

    What it does:
      1. Opens a TCP connection to the Coordinator and sends one SUBMIT message {prompt, max_new}.
      2. Keeps reading TOKEN messages (each carries an `index`: 0, 1, 2, ...) until a DONE message arrives.
      3. Returns the tokens in order plus the measurements the benchmark uses:
           ttft    = "time to first token": how long the user waits before anything appears.
           max_gap = the longest pause between two tokens (a failover shows up here as one long pause).

    Why index-based reassembly: tokens normally arrive in order, but during a handoff two different processes may
    send tokens, so this function stores them by index and prints them in index order. It also keeps reading after
    DONE until it holds `n_tokens` tokens, because DONE can overtake the last TOKEN on the way.

    -> NEXT: `c.send(...)` turns the message into bytes. See protocol.py, pack() and Conn.send() [STEP 2].
    """
    c = connect(port, timeout)
    start = time.perf_counter()
    c.send(T.SUBMIT, 0, {'prompt': prompt, 'max_new': max_new})
    toks, arrived, texts, nxt, done = {}, {}, {}, 0, None
    while not done or len(toks) < done.meta.get('n_tokens', 0):  # DONE may overtake the last token
        m = c.recv()
        if m.type == T.DONE:
            done = m
            continue
        i = m.meta['index']
        toks[i], arrived[i], texts[i] = m.meta['token'], time.perf_counter() - start, m.meta['text']
        while echo and nxt in texts:              # tokens may arrive slightly out of order: print by index
            print(texts.pop(nxt), end='', flush=True); nxt += 1
    c.close()
    times = sorted(arrived.values())
    return {'tokens': [toks[i] for i in sorted(toks)], 'times': [arrived[i] for i in sorted(arrived)], 'ttft': times[0] if times else None,
            'total': time.perf_counter() - start, 'max_gap': max((b - a for a, b in zip(times, times[1:])), default=0),
            'reason': done.meta.get('reason'), 'failovers': done.meta.get('failovers', 0), 'error': done.meta.get('error')}

if __name__ == '__main__':
    # Command-line entry point. --verify proves correctness: it runs the SAME model in ONE process (no network,
    # no handoff, no failover) and checks the distributed answer is token-for-token identical ("MATCH").
    # This works because decoding is deterministic (greedy + fixed settings, see the top of model.py).
    p = argparse.ArgumentParser()
    p.add_argument('prompt'); p.add_argument('--max-new', type=int, default=64); p.add_argument('--port', type=int, default=7000)
    p.add_argument('--verify', action='store_true', help='compare with a single-process run of the same model')
    p.add_argument('--model', default='gpt2'); p.add_argument('--device')
    a = p.parse_args()
    r = ask(a.prompt, a.max_new, a.port, echo=True)
    summary = (f"[{r['reason']}] {len(r['tokens'])} tokens | first token {r['ttft'] or 0:.2f}s | total {r['total']:.2f}s | "
               f"longest gap {r['max_gap']:.2f}s | failovers {r['failovers']}")
    print('\n\n' + summary + (f" | {r['error']}" if r['error'] else ''))
    if a.verify:
        from .model import Model                  # only verification needs torch
        m = Model(a.model, a.device)
        ref = m.generate(m.encode(a.prompt), a.max_new)
        if ref == r['tokens']:
            print('MATCH: distributed answer == single-process answer')
        else:
            first = next((i for i, (x, y) in enumerate(zip(ref, r['tokens'])) if x != y), min(len(ref), len(r['tokens'])))
            print(f'MISMATCH at token {first}')
