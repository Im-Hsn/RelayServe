"""RelayServe worker.  --role reader: prefill node.  --role writer: decode node (primary for some sessions, backup for others).
Usage: python -m relayserve.worker --role writer [--model smollm] [--device cpu] [--cores 4 5 6] [--fail-at 10 --fail-mode crash]

[STEP 5] - you arrive here from coordinator.py schedule(), which sent ASSIGN to a Reader. The same file is both
node types; --role picks the behaviour:
  * Reader: receives ASSIGN -> prefill() -> sends the baton to the primary and backup Writers.
  * Writer: receives BATON (as primary or backup) and RESUME (failover) -> step_all() produces tokens.

Threads inside one worker (why it is built this way):
  * main thread       - run(): the ONLY thread that touches the model. PyTorch models are not safe to use from
                        several threads at once, and one thread doing all model work keeps results deterministic.
  * listen_coord      - reads messages from the Coordinator and puts them in `inbox` (a thread-safe queue).
  * serve_batons      - (Writers only) accepts direct connections from Readers and puts each baton in `inbox`.
  * heartbeat         - sends "I'm alive" to the Coordinator every second, but only if the main thread is making
                        progress (so a frozen worker goes silent and gets detected, STEP 11).
  Pattern: other threads only RECEIVE and ENQUEUE; the main thread does all the WORK. No shared data races.
Reading order: __init__ -> run -> handle -> prefill -> (model.py) -> handle(BATON) -> step_all -> heartbeat ->
resume -> maybe_fail.
"""
import argparse, os, queue, threading, time
from .protocol import T, Conn, connect, listen, log
from .model import Model, pin

HB_INTERVAL = 1      # seconds between heartbeats
STALL_SECS = 2       # busy without progress this long = hung -> stop heartbeating (detected after STALL + HB_TIMEOUT ~ 5 s)
BATON_TIMEOUT = 10   # seconds allowed for one baton transfer

class Worker:
    def __init__(self, a):
        """[STEP 5a] Build a worker: load the model, open the data port (Writers), connect to the Coordinator,
        send REGISTER, and start the helper threads. The model is loaded and warmed up BEFORE registering: loading
        takes seconds, and a worker that registered but could not answer yet could be mistaken for a dead one.
        -> NEXT: run(), the main loop."""
        self.a, self.name = a, f'{a.role}:{os.getpid()}'
        if a.cores:
            pin(a.cores)
        self.m = Model(a.model, a.device)
        self.m.prefill(self.m.encode('warm up'))  # load + warm up BEFORE registering, so startup never looks like a dead node
        self.inbox = queue.Queue()                # every model call happens on the main thread; other threads only enqueue
        self.store = {}                           # backup copies of prompt KV caches: sid -> (blob, shape, t0)
        self.active = {}                          # sessions this writer is decoding: sid -> {cache, tokens, max_new, epoch}
        self.busy, self.progress, self.failed = False, time.time(), False
        port = 0
        if a.role == 'writer':
            self.srv, port = listen()             # data plane: Reader connects here directly to deliver batons
            threading.Thread(target=self.serve_batons, daemon=True).start()
        self.coord = connect(a.coord)
        self.coord.send(T.REGISTER, 0, {'role': a.role, 'port': port, 'kv_blocks': a.kv_blocks, 'pid': os.getpid()})
        threading.Thread(target=self.heartbeat, daemon=True).start()
        threading.Thread(target=self.listen_coord, daemon=True).start()
        log(self.name, f'ready: {a.model} on {self.m.device}, data port {port}, pid {os.getpid()}')

    def heartbeat(self):
        """[STEP 11a] Every second, tell the Coordinator "I'm alive" - but ONLY if the main loop is making progress.
        Why progress-based: a heartbeat thread keeps running even when the main thread is stuck, so a plain
        "send every second" would hide a frozen worker. Here, if the worker is busy and has made no progress for
        STALL_SECS, the heartbeats stop, and the Coordinator declares it dead ~3 s later (total about 5 s).
        -> NEXT: coordinator.py, Coordinator.monitor() [STEP 11b]."""
        while True:
            time.sleep(HB_INTERVAL)
            if not self.busy or time.time() - self.progress < STALL_SECS:  # a hung main loop goes silent
                self.coord.send(T.HEARTBEAT)

    def listen_coord(self):
        """Background thread: forward every Coordinator message to the inbox. If the Coordinator is gone, exit."""
        try:
            while True:
                self.inbox.put(self.coord.recv())
        except ConnectionError:
            log(self.name, 'coordinator gone, exiting')
            os._exit(0)

    def serve_batons(self):
        """[STEP 8a] (Writers) The DATA PLANE server. A Reader connects directly here, sends one BATON frame (the
        KV cache, megabytes), and disconnects. The baton goes into the inbox like any other message.
        -> NEXT: handle(), branch T.BATON."""
        while True:
            c = Conn(self.srv.accept()[0])
            c.sock.settimeout(BATON_TIMEOUT)      # a frozen sender must not block this server forever
            try:
                self.inbox.put(c.recv())
            except OSError as e:
                log(self.name, f'baton receive failed: {e}')
            c.close()

    def run(self):
        """[STEP 5b] The main loop (the only thread that uses the model). Each round:
          1. If there is nothing to decode, sleep until a message arrives (no busy-waiting).
          2. Handle every waiting message (ASSIGN, BATON, RESUME, DONE).
          3. step_all(): produce ONE token for every active session.
        After every message and every round it updates `self.progress` (a timestamp). heartbeat() reads it to tell
        "busy and working" apart from "busy and stuck".
        -> NEXT: handle()."""
        while True:
            if not self.active:
                self.busy = False
                msg = self.inbox.get()            # idle: block until there is work
                self.progress = time.time()       # (reset first, or an idle period would count as a stall)
                self.busy = True
                self.handle(msg)
                self.progress = time.time()       # liveness = the main loop keeps moving, not just the process
            while not self.inbox.empty():
                self.handle(self.inbox.get())
                self.progress = time.time()
            self.step_all()
            self.progress = time.time()

    def handle(self, msg):
        """[STEP 5c] Dispatcher: route one message to the right action.
          ASSIGN (Reader)  -> prefill()                                                    [STEP 6]
          BATON  (Writer)  [STEP 8b]
              backup copy  -> just store the bytes (no model work; used only if the primary dies)
              primary      -> turn the bytes into a KV cache, start decoding (start()), and also send token 0.
                              Token 0 is sent here too because the Reader's copy of it travels on a different
                              connection and might not reach the Coordinator first; the Coordinator keeps
                              whichever copy arrives first and ignores the duplicate (single sequencer).
              either way   -> BATON_ACK to the Coordinator (its commit point, see on_worker_msg).
          RESUME (Writer)  -> resume(): take over after a failure                         [STEP 12b]
          DONE   (Writer)  -> with 'epoch': a FENCE order - stop that stale run only (I was declared dead, someone
                              else owns the session now). Without 'epoch': session over, free all memory for it.
        -> NEXT: prefill() (the Reader's work)."""
        sid, p = msg.sid, msg.meta
        if msg.type == T.ASSIGN:
            self.prefill(sid, p)
        elif msg.type == T.BATON:
            if p['role'] == 'backup':
                self.store[sid] = (msg.blob, p['shape'], p['t0'])
            elif sid not in self.active or self.active[sid]['epoch'] < p['epoch']:
                self.start(sid, self.m.bytes_to_cache(msg.blob, p['shape']), [p['t0']], p)
                self.coord.send(T.TOKEN, sid, {'epoch': p['epoch'], 'index': 0, 'token': p['t0'], 'text': self.m.piece(p['t0'])})
            self.coord.send(T.BATON_ACK, sid, {'role': p['role']})
        elif msg.type == T.RESUME:
            self.resume(sid, p)
        elif msg.type == T.DONE:
            if 'epoch' in p:                      # fenced: drop the session only if we still run that stale epoch
                if sid in self.active and self.active[sid]['epoch'] <= p['epoch']:
                    del self.active[sid]
            else:                                 # session over: free everything we hold for it
                self.store.pop(sid, None); self.active.pop(sid, None)

    def prefill(self, sid, p):
        """[STEP 6] (Reader) The PREFILL phase and the BATON handoff.
          1. Tokenize the prompt and run it through the model in one pass -> first token t0 + KV cache.
             (A prompt too long for the model is rejected with DONE{error}.)
          2. Send PREFILL_DONE{t0} to the Coordinator, so the client sees the first word immediately.
          3. Convert the KV cache into one flat float32 array (cache_to_array) and send it as a BATON directly to
             the primary Writer and to the backup Writer (data plane; the Coordinator only told us their ports).
        --net-gbps optionally sleeps as long as a real network link of that speed would take (experiment E7).
        -> NEXT: model.py - Model.encode / prefill / forward / cache_to_array [STEP 7], then come back to
           handle(BATON) on the Writer side [STEP 8]."""
        ids = self.m.encode(p['prompt'])
        try:
            t0, cache = self.m.prefill(ids, p['max_new'])
        except ValueError as e:
            return self.coord.send(T.DONE, sid, {'error': str(e)})
        self.coord.send(T.PREFILL_DONE, sid, {'t0': t0, 'text': self.m.piece(t0), 'n_prompt': len(ids)})
        self.maybe_fail(0)                        # reader fault injection: die before delivering the baton
        arr = self.m.cache_to_array(cache)
        meta = {'t0': t0, 'shape': list(arr.shape), 'max_new': p['max_new'], 'epoch': p['epoch']}
        for role in ('primary', 'backup'):
            if p[role]:
                if self.a.net_gbps:               # simulate a real network link of the given bandwidth
                    time.sleep(arr.nbytes * 8 / (self.a.net_gbps * 1e9))
                try:
                    c = connect(p[role], timeout=BATON_TIMEOUT)
                    try:
                        c.send(T.BATON, sid, dict(meta, role=role), arr)
                    finally:
                        c.close()
                except OSError as e:
                    log(self.name, f's{sid} baton to {role} failed: {e}')

    def start(self, sid, cache, tokens, p):
        """Begin decoding a session on this Writer: from now on step_all() extends it one token per round."""
        self.active[sid] = {'cache': cache, 'tokens': tokens, 'max_new': p['max_new'], 'epoch': p['epoch']}

    def resume(self, sid, p):
        """Failover: take over a session. replay = use our backup copy; recompute = re-read prompt + answer so far.

        [STEP 12b] The Coordinator sent RESUME with the tokens it has already delivered to the client.
          * replay:    load our stored prompt KV cache and feed the delivered tokens through the model one at a time
                       (Model.replay), which rebuilds exactly the cache the dead primary had. Cost grows with the
                       number of tokens (~59 ms per token in the CPU benchmark, README §4.5).
          * recompute: no copy here; run prompt + delivered tokens in one forward pass (like a fresh prefill).
                       Also used when no Reader is alive (then the token list is empty and this IS the prefill).
        If the client has no token yet (failure happened before token 0 arrived), send token 0 now.
        Then start(): step_all() continues from the next index, and the Coordinator accepts it because this Writer
        is now the primary with the new epoch.
        -> NEXT: model.py, Model.replay() [STEP 12c]."""
        toks, t = list(p['tokens']), time.perf_counter()
        if p['mode'] == 'replay' and sid not in self.store:
            return log(self.name, f's{sid} resume skipped: copy already freed (session cancelled)')
        if p['mode'] == 'replay':
            blob, shape, t0 = self.store.pop(sid)
            toks = toks or [t0]
            cache = self.m.replay(self.m.bytes_to_cache(blob, shape), toks)
        else:
            ids = self.m.encode(p['prompt'])
            try:                                  # this path may also be the first prefill (no reader alive)
                self.m.check_ctx(len(ids), p['max_new'])
            except ValueError as e:
                return self.coord.send(T.DONE, sid, {'error': str(e)})
            nxt, cache = self.m.forward(ids + toks[:-1], None)
            toks = toks or [nxt]
        if not p['tokens']:                       # the first token never reached the coordinator: send it now
            self.coord.send(T.TOKEN, sid, {'epoch': p['epoch'], 'index': 0, 'token': toks[0], 'text': self.m.piece(toks[0])})
        self.start(sid, cache, toks, p)
        log(self.name, f's{sid} RESUMED ({p["mode"]}) at token {len(toks)}, epoch {p["epoch"]}, {(time.perf_counter() - t) * 1e3:.0f} ms')

    def step_all(self):
        """Iteration-level scheduling (the idea behind Orca/vLLM continuous batching, without merging sessions into one
        GPU call): one token for every active session per round, so new sessions start streaming immediately.

        [STEP 9] The DECODE phase. For each session this Writer owns:
          * finished (max_new tokens reached, or the model produced its end-of-sentence token)? -> send DONE with
            the token count and drop the session [-> STEP 10];
          * otherwise run the model on the LAST token only (the KV cache remembers everything before it), get the
            next token, and send it to the Coordinator as TOKEN{epoch, index, token, text}.
        Why one token per session per round (instead of finishing one session, then the next): a long answer
        cannot block a short one, and a newly arrived session starts streaming in the very next round.
        maybe_fail() is the demo's fault-injection hook [STEP 13].
        -> NEXT: coordinator.py, on_worker_msg(), branch TOKEN (sequencing + fencing), then DONE [STEP 10]."""
        for sid, s in list(self.active.items()):
            toks = s['tokens']
            if len(toks) >= s['max_new'] or toks[-1] == self.m.eos:
                self.coord.send(T.DONE, sid, {'epoch': s['epoch'], 'n_tokens': len(toks),
                                              'reason': 'eos' if toks[-1] == self.m.eos else 'max'})
                del self.active[sid]
                continue
            nxt, s['cache'] = self.m.forward([toks[-1]], s['cache'])
            toks.append(nxt)
            self.coord.send(T.TOKEN, sid, {'epoch': s['epoch'], 'index': len(toks) - 1, 'token': nxt, 'text': self.m.piece(nxt)})
            self.maybe_fail(len(toks) - 1, s['epoch'])

    def maybe_fail(self, index, epoch=1):
        """Fault injection for the demo: crash (process dies) or freeze (alive but stuck) at a given token.
        Only in a session's original run (epoch 1), so a backup that takes over never re-triggers it.

        [STEP 13] The two failure types test the two detection paths:
          * crash  - os._exit(1): the process dies, the OS closes its socket, the Coordinator sees EOF instantly.
          * freeze - sleep(freeze_secs): the process is alive, its socket open, but the main loop stops, so
                     heartbeats stop -> detected by the monitor after ~5 s. When it wakes up it sends tokens with
                     the OLD epoch; the Coordinator REJECTs them (fencing) and replies DONE{epoch}, which stops it.
        -> END OF ROADMAP. Try it live: run_demo.ps1 -Mode crash   or   -Mode freeze."""
        if self.a.fail_at is None or index != self.a.fail_at or self.failed or epoch != 1:
            return
        self.failed = True
        if self.a.fail_mode == 'crash':
            log(self.name, f'*** injected CRASH at token {index} ***')
            os._exit(1)
        log(self.name, f'*** injected FREEZE at token {index} for {self.a.freeze_secs}s ***')
        time.sleep(self.a.freeze_secs)       # main loop stalls -> heartbeats stop after 2 s
        log(self.name, 'woke up, continuing with a stale epoch')

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--role', choices=['reader', 'writer'], required=True)
    p.add_argument('--coord', type=int, default=7000, help='coordinator port')
    p.add_argument('--model', default='gpt2'); p.add_argument('--device')
    p.add_argument('--cores', type=int, nargs='*', help='pin to these logical CPUs')
    p.add_argument('--kv-blocks', type=int, default=512, help='KV capacity in 16-token blocks')
    p.add_argument('--net-gbps', type=float, default=0, help='simulated link bandwidth for batons (0 = off)')
    p.add_argument('--fail-at', type=int); p.add_argument('--fail-mode', choices=['crash', 'freeze'], default='crash')
    p.add_argument('--freeze-secs', type=float, default=8)
    Worker(p.parse_args()).run()
