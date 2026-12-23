"""RelayServe benchmark: starts real clusters (separate OS processes) and runs the evaluation experiments.
Usage: python benchmarks/benchmark.py [--model gpt2] [--device cuda|cpu] [--reps 3] [--max-new 32]   ->  results/results.csv

Side road of the roadmap (read after client.py's main path). This file is not part of the system; it MEASURES it.
How it works: Cluster starts a real Coordinator + Reader + Writers as separate processes (exactly as you would by
hand), many client threads call client.ask() at the same time, and summarize() turns the timings into one CSV row.
Reading order: Cluster -> run_load -> summarize -> main (the experiments, in the order of README section 4).
Then plot.py turns results.csv into the charts.
"""
import argparse, csv, itertools, os, statistics, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from relayserve.client import ask
ENV = dict(os.environ, HF_HUB_OFFLINE='1', PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
PORTS = itertools.count(7100)  # a fresh port per cluster: no clash with a previous cluster's sockets

class Cluster:
    """Coordinator + Reader + N Writers, each its own process. Waits until every worker has registered.
    It reads the Coordinator's log output to know when the cluster is ready ('listening', then one 'REGISTER' per
    worker). Used as `with Cluster(...) as c:` so every process is killed afterwards, even on an error.
    Extra command-line flags (fault injection, --cores pinning, --net-gbps, --recovery) are passed straight through."""
    def __init__(self, writers=2, model='gpt2', device='cpu', coord_args=(), reader_args=(), writer_args=None, readers=1):
        os.makedirs(os.path.join(REPO_ROOT, 'results', 'logs'), exist_ok=True)
        self.port, self.procs, self.lines = next(PORTS), {}, []
        self.coord = self._spawn('coord', 'coordinator', '--port', self.port, *coord_args, pipe=True)
        threading.Thread(target=self._read_coord, daemon=True).start()
        try:
            self._wait('listening')
            common = ['--coord', self.port, '--model', model] + (['--device', device] if device else [])
            for i in range(readers):
                self.procs[f'reader{i}'] = self._spawn(f'reader{i}', 'worker', '--role', 'reader', *common, *reader_args)
            for i in range(writers):
                extra = writer_args[i] if writer_args else []
                self.procs[f'writer{i}'] = self._spawn(f'writer{i}', 'worker', '--role', 'writer', *common, *extra)
            self._wait('REGISTER', count=writers + readers)
        except Exception:
            self.stop()                                # never leave orphan processes behind
            raise

    def _spawn(self, name, module, *args, pipe=False):
        cmd = [sys.executable, '-m', f'relayserve.{module}', *map(str, args)]
        out = subprocess.PIPE if pipe else open(os.path.join(REPO_ROOT, 'results', 'logs', f'{name}.log'), 'w', encoding='utf-8')
        return subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=ENV, cwd=REPO_ROOT, text=pipe, encoding='utf-8' if pipe else None)

    def _read_coord(self):
        with open(os.path.join(REPO_ROOT, 'results', 'logs', 'coord.log'), 'w', encoding='utf-8') as f:
            for line in self.coord.stdout:
                self.lines.append(line.rstrip()); f.write(line); f.flush()

    def _wait(self, text, count=1, timeout=180):
        end = time.time() + timeout
        while sum(text in l for l in self.lines) < count:
            if time.time() > end or self.coord.poll() is not None:
                raise RuntimeError(f'cluster did not start (waiting for {text!r}); see results/logs/')
            time.sleep(0.2)

    def stop(self):
        for p in [*self.procs.values(), self.coord]:
            p.kill()
        for p in [*self.procs.values(), self.coord]:
            p.wait()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()

TEXT = ('Distributed systems are collections of independent computers that appear to their users as a single coherent '
        'system. They communicate over a network, tolerate failures of individual machines, and share work. ') * 40

def prompts(tok, n_tokens, k):
    """k different prompts of about n_tokens tokens each."""
    ids = tok.encode(TEXT)
    return [tok.decode(ids[i * 13:i * 13 + n_tokens]) for i in range(k)]

def safe_ask(*args):
    try:
        return ask(*args, timeout=120)        # safety net: a stuck request cannot hang the benchmark
    except Exception as e:                             # one failed request must not kill the whole benchmark
        print('request failed:', e, flush=True)

def run_load(port, ps, max_new, reps):
    """One discarded warm-up request, then all prompts concurrently (one client thread each), reps times."""
    safe_ask(ps[0], 4, port)
    res, walls = [], []
    for _ in range(reps):
        out, t = [None] * len(ps), time.perf_counter()
        th = [threading.Thread(target=lambda i=i: out.__setitem__(i, safe_ask(ps[i], max_new, port))) for i in range(len(ps))]
        for x in th: x.start()
        for x in th: x.join()
        walls.append(time.perf_counter() - t); res += out
    return res, walls

def summarize(res, walls, refs=None, fail_at=None):
    """Medians and maxima over all requests (with 3 reps, a p95 would just be the max).
      ttft = time to first token; lat = total time per request; tok_per_s = all tokens / wall-clock time (throughput);
      gap_med = typical pause between tokens; handoff_med = pause between token 0 and token 1 (includes the baton);
      recovery = the pause right after the failed token (how long the user saw nothing during a failover);
      match = fraction of answers identical to the single-process reference (correctness after failover)."""
    ok = [r for r in res if r and len(r['times']) >= 2]
    med, r3 = statistics.median, lambda x: round(x, 3)
    gaps = [b - a for r in ok for a, b in zip(r['times'], r['times'][1:])]
    out = {'n': len(ok), 'errors': len(res) - len(ok),
           'ttft_med': r3(med(r['ttft'] for r in ok)), 'ttft_max': r3(max(r['ttft'] for r in ok)),
           'lat_med': r3(med(r['total'] for r in ok)), 'lat_max': r3(max(r['total'] for r in ok)),
           'tok_per_s': round(sum(len(r['tokens']) for r in ok) / sum(walls), 1),
           'gap_med': r3(med(gaps)), 'handoff_med': r3(med(r['times'][1] - r['times'][0] for r in ok))}
    if fail_at is not None:                            # recovery = gap right after the failed token, index-ordered
        rec = [r['times'][fail_at + 1] - r['times'][fail_at] for r in ok if len(r['times']) > fail_at + 1]
        out.update(recovery_med=r3(med(rec)), recovery_max=r3(max(rec)), failovers=sum(r['failovers'] for r in ok))
    if refs is not None:
        out['match'] = sum(r['tokens'] == refs[0] for r in ok) / len(ok)
    return out

def main(a):
    """All experiments, one fresh cluster per configuration:
      E1 load        - 1/4/8 concurrent clients, short and long prompts            (performance)
      E4 handoff     - delay of the baton on localhost vs a simulated 1 Gbit/s link (cost of distribution)
      E7 replication - throughput with vs without a backup copy                     (cost of fault tolerance)
      E5/E6 failover - crash/freeze at token 5 or 20, replay vs recompute           (fault tolerance)
      E2 scalability - 1 vs 2 Writers on separate CPU cores                         (scalability)
      E3 baseline    - the same requests in ONE process, no network                 (is distribution worth it?)
    CPU cores are pinned so each process gets its own cores and results are not distorted by competition."""
    from relayserve.model import Model, pin
    m = Model(a.model, a.device)                       # tokenizer + single-process reference answers on the same device
    dev, rows, N, R = m.device, [], a.max_new, a.reps
    path = os.path.join(REPO_ROOT, 'results', 'results.csv')
    cpu = dev == 'cpu'
    RC = ['--cores', 0, 1, 2, 3]                       # reader: CPUs 0-3 (2 physical cores); coordinator/clients share them
    WC = [['--cores', *range(4, 10)], ['--cores', *range(10, 16)]]  # writers: 3 physical cores each, no overlap
    rd = RC if cpu else []
    wr = lambda extra=(): [(WC[i] if cpu else []) + list(extra) for i in range(2)]

    def add(exp, res, walls, refs=None, fail_at=None, **cfg):
        rows.append({'exp': exp, 'model': a.model, 'device': dev, **cfg, **summarize(res, walls, refs, fail_at)})
        print(rows[-1], flush=True)
        with open(path, 'w', newline='') as f:         # rewrite after every row: a crash never loses earlier results
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader(); w.writerows(rows)

    for L in (128, 512):                               # E1: performance under load
        with Cluster(2, a.model, dev, reader_args=rd, writer_args=wr()) as c:
            for n in (1, 4, 8):
                add('E1_load', *run_load(c.port, prompts(m.tok, L, n), N, R), writers=2, clients=n, prompt_tokens=L)
    for g in (0, 1):                                   # E4: baton handoff (0 = localhost, 1 = simulated 1 Gbit/s link)
        with Cluster(2, a.model, dev, reader_args=rd + ['--net-gbps', g], writer_args=wr()) as c:
            for L in (128, 512):
                p = prompts(m.tok, L, 1)
                kv = m.cache_to_array(m.prefill(m.encode(p[0]))[1]).nbytes / 2**20
                add('E4_handoff', *run_load(c.port, p, N, R), net_gbps=g, clients=1, prompt_tokens=L, kv_mb=round(kv, 1))
    for g in (0, 1):                                   # E7: cost of replication (backup baton) in normal operation
        for rec in ('replicate', 'recompute'):
            with Cluster(2, a.model, dev, coord_args=['--recovery', rec], reader_args=rd + ['--net-gbps', g], writer_args=wr()) as c:
                add('E7_replication', *run_load(c.port, prompts(m.tok, 512, 4), N, R), recovery=rec, net_gbps=g, clients=4, prompt_tokens=512)
    for L in (128, 512):                               # E5/E6: failover (crash/freeze), replay vs recompute
        p = prompts(m.tok, L, 1)
        ref = [m.generate(m.encode(p[0]), N)]
        for fail_at in (5, 20):
            for mode, rec in (('crash', 'replicate'), ('freeze', 'replicate'), ('crash', 'recompute')):
                res, walls = [], []
                for _ in range(R):                     # a fresh cluster per repetition: the failed writer is gone
                    fa = ['--fail-at', fail_at, '--fail-mode', mode]
                    with Cluster(2, a.model, dev, coord_args=['--recovery', rec], reader_args=rd, writer_args=wr(fa)) as c:
                        x, w = run_load(c.port, p, N, 1)
                        res += x[-1:]; walls += w      # run_load's warm-up never reaches token fail_at (4 tokens)
                add('E5_failover', res, walls, ref, fail_at, fail=f'{mode}@{fail_at}', recovery=rec, clients=1, prompt_tokens=L)
    reader = ['--device', 'cpu'] + RC                  # E2: everything on CPU, writers on disjoint cores
    for w in (1, 2):
        with Cluster(w, a.model, 'cpu', reader_args=reader, writer_args=WC[:w]) as c:
            for n in (4, 8):
                add('E2_scalability', *run_load(c.port, prompts(m.tok, 128, n), N, R), device='cpu', writers=w, clients=n, prompt_tokens=128)
    pin(list(range(4, 10)))                            # E3: single-process baseline on the same 3 cores as one writer
    mb = Model(a.model, 'cpu')
    mb.generate(mb.encode('warm up'), 4)
    for n in (4, 8):
        res, walls = [], []
        for _ in range(R):                             # n requests arrive together; one process serves them one by one
            t = time.perf_counter()
            for p in prompts(m.tok, 128, n):
                t0, cache = mb.prefill(mb.encode(p), N)
                ttft = time.perf_counter() - t
                toks = mb.decode(cache, [t0], N)
                # no per-token arrival times in-process: two equal entries satisfy summarize() (gap = 0)
                res.append({'tokens': toks, 'times': [ttft, ttft], 'ttft': ttft, 'total': time.perf_counter() - t, 'failovers': 0})
            walls.append(time.perf_counter() - t)
        add('E3_baseline', res, walls, device='cpu', writers=0, clients=n, prompt_tokens=128)
    print('wrote', path)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='gpt2'); p.add_argument('--device')
    p.add_argument('--reps', type=int, default=3); p.add_argument('--max-new', type=int, default=32)
    main(p.parse_args())
