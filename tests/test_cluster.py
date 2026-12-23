"""End-to-end tests on a real cluster (separate processes, real TCP).  Usage: python tests/test_cluster.py [d|e|load|all]"""
import os, re, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from benchmarks.benchmark import Cluster
from relayserve.client import ask

PROMPTS = ['Explain why distributed systems need heartbeats.', 'What is a KV cache in a language model?',
           'Describe the relay race in three sentences.', 'Why do servers replicate data across machines?']
N = 32

def check(name, ok, detail=''):
    print(f"[{'ok' if ok else 'FAIL'}] {name}" + (f'  ({detail})' if detail else ''), flush=True)
    if not ok:
        sys.exit(1)

def parallel(port, prompts, n=N):
    res = [None] * len(prompts)
    ts = [threading.Thread(target=lambda i=i: res.__setitem__(i, ask(prompts[i], n, port))) for i in range(len(prompts))]
    for t in ts: t.start()
    for t in ts: t.join()
    return res

def phase_d(refs):
    with Cluster(writers=2) as c:
        r = ask(PROMPTS[0], N, c.port)
        check('single request == single-process answer', r['tokens'] == refs[PROMPTS[0]], f"ttft {r['ttft']:.2f}s, total {r['total']:.2f}s")
        r = ask('word ' * 1100, N, c.port)
        check('over-long prompt -> client gets an error, cluster keeps working', r['reason'] == 'error', r['error'])
        res = parallel(c.port, PROMPTS)
        check('4 concurrent requests all correct', all(x['tokens'] == refs[p] for x, p in zip(res, PROMPTS)))
        prim = {m.group(1) for l in c.lines if (m := re.search(r'ASSIGN .*primary=(w\d+)', l))}
        check('sessions spread over both writers (placement)', len(prim) == 2, f'primaries used: {sorted(prim)}')
        check('every session replicated to a backup', all('backup=none' not in l for l in c.lines if 'ASSIGN' in l))
    with Cluster(writers=2, readers=2) as c:
        res = parallel(c.port, PROMPTS)
        used = {m.group(1) for l in c.lines if (m := re.search(r'ASSIGN reader=(w\d+)', l))}
        check('2 readers: prefill work spread over both, all answers correct',
              len(used) == 2 and all(x['tokens'] == refs[p] for x, p in zip(res, PROMPTS)), f'readers used: {sorted(used)}')
    with Cluster(writers=2, writer_args=[['--kv-blocks', '1']] * 2) as c:
        res = parallel(c.port, PROMPTS)
        check('admission control: tiny KV capacity -> requests queue, all still complete correctly',
              all(x['tokens'] == refs[p] for x, p in zip(res, PROMPTS)))
        order = ['ASSIGN' if 'ASSIGN' in l else 'COMPLETED' for l in c.lines if 'ASSIGN' in l or 'COMPLETED' in l]
        check('queued sessions admitted only after capacity freed', order[:4] == ['ASSIGN', 'COMPLETED'] * 2, ' '.join(order))

def phase_load():
    """Regression: heavy load on pinned cores must never make a healthy (just busy) node look dead."""
    cores = [['--cores', *range(4, 10)], ['--cores', *range(10, 16)]]
    with Cluster(writers=2, reader_args=['--cores', 0, 1, 2, 3], writer_args=cores) as c:
        res = parallel(c.port, [p * 40 for p in PROMPTS] * 2)    # 8 concurrent ~400-token prompts
        check('8 concurrent long prompts on pinned cores: all complete, no healthy node declared dead',
              all(r['reason'] == 'max' for r in res) and not logged(c, 'DEAD'), f"{len(logged(c, 'DEAD'))} DEAD lines")

def logged(c, text):
    return [l for l in c.lines if text in l]

def phase_e(refs):
    p, ref = PROMPTS[0], refs[PROMPTS[0]]
    crash = ['--fail-at', '10', '--fail-mode', 'crash']
    with Cluster(writers=2, writer_args=[crash, crash]) as c:
        r = ask(p, N, c.port)
        check('CRASH primary at token 10 -> backup replays -> identical answer', r['tokens'] == ref and r['failovers'] == 1,
              f"recovery gap {r['max_gap']:.2f}s")
        check('crash detected instantly via broken TCP connection', bool(logged(c, 'connection lost')), logged(c, 'DEAD')[0][13:])
        check('failover used the replicated KV cache (replay)', bool(logged(c, 'replay)')))
    freeze = ['--fail-at', '10', '--fail-mode', 'freeze', '--freeze-secs', '8']
    with Cluster(writers=2, writer_args=[freeze, freeze]) as c:
        r = ask(p, N, c.port)
        check('FREEZE primary -> heartbeat timeout -> failover -> identical answer', r['tokens'] == ref and r['failovers'] == 1,
              f"recovery gap {r['max_gap']:.2f}s")
        check('frozen node detected by missing heartbeats', bool(logged(c, 'no heartbeat')), logged(c, 'DEAD')[0][13:])
        time.sleep(8)                                  # let the frozen writer wake up and send late tokens
        check('woken stale writer: its tokens are REJECTED by epoch fencing', bool(logged(c, 'REJECT stale')), logged(c, 'REJECT')[:1])
    with Cluster(writers=2, writer_args=[crash, []]) as c:
        res = parallel(c.port, PROMPTS)
        check('CRASH with 4 concurrent sessions: all 4 answers still correct', all(x['tokens'] == refs[q] for x, q in zip(res, PROMPTS)),
              f"{sum(x['failovers'] for x in res)} failovers, {len(logged(c, 'lost its backup'))} sessions lost their backup")
    with Cluster(writers=2, coord_args=['--recovery', 'recompute'], writer_args=[crash, crash]) as c:
        r = ask(p, N, c.port)
        check('recompute mode (no backup): crash -> re-read prompt+answer elsewhere -> answer', r['failovers'] == 1 and len(r['tokens']) == N,
              f"identical: {r['tokens'] == ref}, recovery gap {r['max_gap']:.2f}s")
    with Cluster(writers=2, reader_args=['--fail-at', '0']) as c:
        r = ask(p, N, c.port)
        check('READER crashes after prefill, before baton -> writer recomputes -> answer', len(r['tokens']) == N,
              f"identical: {r['tokens'] == ref}, {logged(c, 'FAILOVER')[0][13:]}")
        r = ask(PROMPTS[1], N, c.port)
        check('no reader left: new request -> a writer prefills itself -> correct answer', r['tokens'] == refs[PROMPTS[1]],
              logged(c, 'no reader alive')[0][13:])
        r = ask('word ' * 1100, N, c.port)            # over GPT-2's 1024-token context, with no reader alive
        check('no reader + over-long prompt -> rejected with an error, no writer crashes',
              r['reason'] == 'error' and not logged(c, '(writer): connection lost'), r['error'])
    with Cluster(writers=1, writer_args=[crash]) as c:
        r = ask(p, N, c.port)
        check('only writer crashes, no backup left -> client is told FAILED (no hang)', r['reason'] == 'failed', f"got {len(r['tokens'])} tokens first")

if __name__ == '__main__':
    phase = sys.argv[1] if len(sys.argv) > 1 else 'all'
    from relayserve.model import Model
    m = Model('gpt2', 'cpu')
    refs = {p: m.generate(m.encode(p), N) for p in PROMPTS}
    t = time.time()
    if phase in ('d', 'all'):
        phase_d(refs)
    if phase in ('e', 'all'):
        phase_e(refs)
    if phase in ('load', 'all'):
        phase_load()
    print(f'done in {time.time() - t:.0f}s')
