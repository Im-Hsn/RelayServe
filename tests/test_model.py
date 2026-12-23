"""Unit and cross-process checks for model.py + protocol.py.  Usage: python tests/test_model.py --model gpt2|smollm --device cuda|cpu"""
import argparse, json, os, random, statistics, subprocess, sys, time
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('PYTHONIOENCODING', 'utf-8')
HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from relayserve.protocol import T, Conn, connect, listen

PROMPT = 'Explain in simple words why distributed systems need heartbeats and failover.'
N = 64  # new tokens per answer

def child(port, name, device):
    """Second OS process: receive a BATON over real TCP, decode from it, and also do one mid-answer resume."""
    from relayserve.model import Model
    m = Model(name, device)
    conn = connect(port)
    msg = conn.recv()
    shape, blob = msg.meta['shape'], msg.blob  # memoryview, no copy
    full = m.decode(m.bytes_to_cache(blob, shape), [msg.meta['t0']], N, stop_at_eos=False)
    resumed = m.decode(m.bytes_to_cache(blob, shape), msg.meta['partial'], N, stop_at_eos=False)
    conn.send(T.DONE, msg.sid, {'full': full, 'resumed': resumed})

def check(name, ok):
    print(f"[{'ok' if ok else 'FAIL'}] {name}")
    if not ok:
        sys.exit(1)

def stats(xs):
    xs = sorted(xs)
    return {'median_ms': round(statistics.median(xs) * 1e3, 2), 'p95_ms': round(xs[int(0.95 * (len(xs) - 1))] * 1e3, 2)}

def main(a):
    import torch
    from relayserve.model import Model
    t = time.perf_counter(); m = Model(a.model, a.device)
    print(f'loaded {a.model} on {a.device} in {time.perf_counter() - t:.1f}s, max_ctx={m.max_ctx}')
    ids = m.encode(PROMPT)

    # 1. cache -> bytes -> cache is lossless
    t0, cache = m.prefill(ids)
    arr = m.cache_to_array(cache); shape = list(arr.shape); blob = arr.tobytes()
    back = m.bytes_to_cache(blob, shape)
    check(f'cache round trip, shape {shape}', all(torch.equal(k, k2) and torch.equal(v, v2)
                                                  for (k, v), (k2, v2) in zip(cache, back)))

    # 2. split (prefill -> bytes -> decode) == single-process baseline
    base = m.generate(ids, N, stop_at_eos=False)
    split = m.decode(m.bytes_to_cache(blob, shape), [t0], N, stop_at_eos=False)
    check('split prefill/decode == baseline (same process)', split == base)
    print('   answer:', repr(m.tok.decode(base, skip_special_tokens=True)[:120]))

    # 3. the same across two OS processes over the real protocol, including a resume at token 10
    srv, port = listen()
    srv.settimeout(300)
    cmd = [sys.executable, os.path.abspath(__file__), '--child', str(port), '--model', a.model, '--device', a.device, '--threads', str(a.threads)]
    proc = subprocess.Popen(cmd)
    try:
        conn = Conn(srv.accept()[0]); conn.sock.settimeout(300)
        conn.send(T.BATON, 1, {'t0': t0, 'shape': shape, 'partial': base[:11]}, arr)
        reply = conn.recv().meta
        check('cross-process decode over TCP == baseline', reply['full'] == base)
        check('cross-process resume at token 10 == baseline', reply['resumed'] == base)
        proc.wait(timeout=60)
    finally:
        proc.kill(); srv.close()

    # 4. failover resume (replay mode): replay base[:k+1] on a fresh cache, continue -> identical answer
    ks = sorted(random.Random(0).sample(range(N - 1), 20))
    check(f'replay resume at 20 random points {ks[:5]}... all MATCH',
          all(m.decode(m.bytes_to_cache(blob, shape), base[:k + 1], N, stop_at_eos=False) == base for k in ks))

    # 5. recompute mode: re-read prompt + answer in one pass (different kernel shapes, so it may differ slightly)
    rec = sum(m.decode(m.prefill(ids + base[:k])[1], base[:k + 1], N, stop_at_eos=False, replay=False) == base for k in ks)
    print(f'[info] recompute resume matched baseline at {rec}/20 points (not guaranteed bit-identical)')

    # 6. measurements for the plan
    sync = torch.cuda.synchronize if a.device == 'cuda' else (lambda: None)
    if a.device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    res = {'model': a.model, 'device': a.device, 'threads': a.threads if a.device == 'cpu' else None}
    for L in (128, 512):
        long_ids = (ids * (L // len(ids) + 1))[:L]
        pre, dec, ser, des = [], [], [], []
        for rep in range(6):  # first repetition is warm-up
            sync(); s = time.perf_counter(); t0, c = m.prefill(long_ids); sync(); p = time.perf_counter() - s
            s = time.perf_counter(); arr = m.cache_to_array(c); sr = time.perf_counter() - s
            s = time.perf_counter(); m.bytes_to_cache(arr, list(arr.shape)); sync(); ds = time.perf_counter() - s
            d = []
            for _ in range(16):
                s = time.perf_counter(); t0, c = m.forward([t0], c); sync(); d.append(time.perf_counter() - s)
            if rep:
                pre.append(p); ser.append(sr); des.append(ds); dec += d
        res[f'L{L}'] = {'kv_mb': round(arr.nbytes / 2**20, 1), 'prefill': stats(pre), 'decode_per_token': stats(dec),
                        'serialize': stats(ser), 'deserialize': stats(des)}
    import psutil
    res['rss_gb'] = round(psutil.Process().memory_info().rss / 2**30, 2)
    if a.device == 'cuda':
        res['vram_allocated_peak_gb'] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        res['vram_reserved_peak_gb'] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
    print(json.dumps(res, indent=1))
    os.makedirs(os.path.join(REPO_ROOT, 'results'), exist_ok=True)
    with open(os.path.join(REPO_ROOT, 'results', f'model_{a.model}_{a.device}.json'), 'w') as f:
        json.dump(res, f, indent=1)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='gpt2'); p.add_argument('--device', default='cuda')
    p.add_argument('--threads', type=int, default=3); p.add_argument('--child', type=int)
    a = p.parse_args()
    if a.device == 'cpu':
        import torch; torch.set_num_threads(a.threads)
    if a.child:
        child(a.child, a.model, a.device)
    else:
        main(a)
