"""RelayServe coordinator: worker registry, session table, placement, token sequencing, failure detection, failover.
Usage: python -m relayserve.coordinator [--port 7000] [--recovery replicate|recompute]

[STEP 3] - you arrive here from protocol.py. The Coordinator is the "control plane": it decides who does what but
never runs the model and never carries the big KV cache. It holds two tables:
  * workers  - every Reader/Writer that registered, whether it is alive, when it last sent a heartbeat.
  * sessions - every request and its STATE MACHINE (states only move forward, never back):
        QUEUED -> PREFILLING -> STREAMING -> COMPLETED
                                          \\-> FAILED
      QUEUED      waiting for a Writer with free memory (admission control)
      PREFILLING  the Reader is reading the prompt and shipping batons
      STREAMING   the primary Writer is producing tokens
Reading order: serve -> handle -> submit -> schedule (with its helpers) -> on_worker_msg -> worker_lost -> failover.

The one concurrency rule of this file (concurrency control):
  Many threads (one per connection + the monitor) touch the same tables, so every change happens while holding
  ONE lock (self.lock). Inside the lock we only DECIDE and collect messages in a list `out`; the actual network
  sends happen afterwards in flush(), OUTSIDE the lock. Why: sending can block if a peer is slow or dead, and a
  blocked send while holding the lock would freeze the whole Coordinator.
"""
import argparse, itertools, math, threading, time
from .protocol import T, Conn, listen, log

HB_TIMEOUT = 3.0               # no heartbeat for 3 s (3 missed beats) => worker is DEAD
MONITOR_PERIOD = 0.5           # how often the failure detector checks heartbeats
BLOCK = 16                     # KV memory is accounted in 16-token blocks, like vLLM's block manager
ACTIVE = ('PREFILLING', 'STREAMING')

class Coordinator:
    def __init__(self, a):
        self.a = a
        self.lock = threading.Lock()   # guards workers, sessions and queue: every read-modify-write holds it
        self.workers = {}              # wid -> {role, conn, port, pid, alive, last_hb, kv_blocks}
        self.sessions = {}             # sid -> {state, client, prompt, max_new, reader, primary, backup, epoch, tokens, acks, n_prompt}
        self.queue = []                # sids waiting for capacity (state QUEUED)
        self.wids, self.sids = itertools.count(1), itertools.count(1)

    def serve(self):
        """[STEP 3a] Start the failure detector thread (monitor, STEP 11) and accept connections forever.
        Each new connection gets its own thread running handle(), so a slow client never delays the others.
        -> NEXT: handle()."""
        srv, _ = listen(self.a.port)
        threading.Thread(target=self.monitor, daemon=True).start()
        log('coord', f'listening on 127.0.0.1:{self.a.port}, recovery={self.a.recovery}')
        while True:  # one thread per connection
            threading.Thread(target=self.handle, args=(Conn(srv.accept()[0]),), daemon=True).start()

    def handle(self, conn):
        """[STEP 3b] Serve one connection for its whole life. The FIRST message says who is calling:
          * SUBMIT   -> a client. Create the session (submit), then just wait until the client hangs up.
          * REGISTER -> a worker. Add it to the registry (register), then process its messages forever.
        When the connection breaks (EOF / reset / corrupt frame -> exception), clean up:
          * a worker's connection broke -> it crashed: worker_lost()  (instant failure detection, STEP 11)
          * a client's connection broke -> it left:    client_gone()
        -> NEXT: submit() [STEP 4]."""
        wid = sid = None
        try:
            msg = conn.recv()
            if msg.type == T.SUBMIT:
                sid = self.submit(conn, msg)
                conn.sock.settimeout(1)            # a stuck client must never block a writer's thread (and its heartbeats)
                while True:                        # wait until the client disconnects
                    try:
                        conn.recv()
                    except TimeoutError:
                        pass
            wid = self.register(conn, msg)
            while True:
                self.on_worker_msg(wid, conn.recv())
        except (OSError, KeyError, ValueError) as e:  # EOF, reset (crashed process), closed socket, corrupt/malformed frame
            if wid:
                self.worker_lost(wid, f'connection lost ({type(e).__name__})')
            if sid:
                self.client_gone(sid)
        conn.close()

    # ---------- helpers (call with the lock held) ----------
    # These four answer "how busy is this worker?" for schedule(). Nothing is stored: load is recomputed from the
    # session table each time, so it can never get out of sync with reality.
    def alive(self, role):
        """Ids of the live workers with this role ('reader' or 'writer')."""
        return [w for w, x in self.workers.items() if x['alive'] and x['role'] == role]

    def blocks(self, w):
        """KV blocks a writer holds: full sessions it decodes + prompt-only copies it backs up.

        Concept (from vLLM's block manager): GPU memory for KV caches is the real limit on how many sessions a node
        can serve. vLLM splits that memory into fixed-size BLOCKS (here 16 tokens each) and counts them. A primary
        holds prompt + answer so far; a backup holds only the prompt copy. Example: 40-token prompt, 10 tokens
        written -> primary uses ceil(50/16) = 4 blocks, backup uses ceil(40/16) = 3 blocks."""
        n = 0
        for s in self.sessions.values():
            if s['state'] in ACTIVE:
                if s['primary'] == w:
                    n += max(1, math.ceil((s['n_prompt'] + len(s['tokens'])) / BLOCK))
                elif s['backup'] == w:
                    n += max(1, math.ceil(s['n_prompt'] / BLOCK))
        return n

    def load(self, w):
        """(fraction of KV memory used, sessions decoding): lower = more free.
        Used as a sort key: the Writer with the lowest fraction wins; ties go to the one decoding fewer sessions.
        Using a FRACTION means a Writer with more memory (--kv-blocks) naturally gets more work."""
        return (self.blocks(w) / max(1, self.workers[w]['kv_blocks']),
                sum(s['primary'] == w and s['state'] in ACTIVE for s in self.sessions.values()))

    def prefilling(self, r):
        """How many prompts Reader r is reading right now (to pick the least busy Reader)."""
        return sum(s['reader'] == r and s['state'] == 'PREFILLING' for s in self.sessions.values())

    def port(self, w):
        return self.workers[w]['port'] if w else None

    def schedule(self):
        """Place queued sessions: reader = least busy; primary = writer with the most free KV memory; backup = the next.

        [STEP 4b] DATA PARTITIONING / PLACEMENT. Called whenever something changes (new session, worker joined,
        session finished, worker died), it drains the queue as far as capacity allows. For each queued session:
          1. All Writers dead (but some existed)? -> fail the session fast instead of letting it wait forever.
          2. ADMISSION CONTROL: even the least-loaded Writer is full -> stop; the session stays QUEUED until
             memory is freed. (Better to wait than to overload a node and crash it.)
          3. No Reader alive? GRACEFUL DEGRADATION: the best Writer reads the prompt itself (RESUME in 'recompute'
             mode with no tokens yet). Slower, but the system keeps working.
          4. Normal case: primary = least-loaded Writer, backup = second least-loaded (REPLICATION FACTOR 2: two
             copies of the KV cache on two different nodes), Reader = least busy. Send ASSIGN to the Reader.
        Returns a list of messages; the caller sends them with flush() after releasing the lock.
        -> NEXT: the Reader receives ASSIGN. Go to worker.py, Worker.__init__ / run / handle [STEP 5]."""
        out, readers = [], self.alive('reader')
        while self.queue:
            writers = sorted(self.alive('writer'), key=self.load)
            if not writers and any(x['role'] == 'writer' for x in self.workers.values()):
                sid = self.queue.pop(0)        # writers existed but all died: fail fast instead of queueing forever
                self.sessions[sid]['state'] = 'FAILED'
                log('coord', f's{sid} FAILED: no live writer')
                out.append((self.sessions[sid]['client'], T.DONE, sid, {'reason': 'failed', 'failovers': 0}))
                continue
            if not writers or self.blocks(writers[0]) >= self.workers[writers[0]]['kv_blocks']:
                break                  # admission control: every writer is full, keep the session QUEUED
            sid = self.queue.pop(0)
            s = self.sessions[sid]
            if not readers:            # graceful degradation: no prefill node left, a writer does both phases
                s.update(state='STREAMING', primary=writers[0], backup=None, epoch=1)
                log('coord', f's{sid} no reader alive: w{writers[0]} prefills and decodes')
                out.append((self.workers[writers[0]]['conn'], T.RESUME, sid, {'epoch': 1, 'mode': 'recompute', 'tokens': [],
                            'prompt': s['prompt'], 'max_new': s['max_new']}))
                continue
            backup = writers[1] if len(writers) > 1 and self.a.recovery == 'replicate' else None
            reader = min(readers, key=self.prefilling)
            s.update(state='PREFILLING', primary=writers[0], backup=backup, epoch=1, reader=reader)
            out.append((self.workers[reader]['conn'], T.ASSIGN, sid, {'prompt': s['prompt'], 'max_new': s['max_new'],
                        'primary': self.port(writers[0]), 'backup': self.port(backup), 'epoch': 1}))
            log('coord', f's{sid} ASSIGN reader=w{reader} primary=w{writers[0]} backup={"w%d" % backup if backup else "none"}')
        return out

    def failover(self, sid, s):
        """Move a session to a new owner. Bumping the epoch fences off the old owner's late tokens.

        [STEP 12a] Called by worker_lost() when a session's primary died. Two recovery strategies:
          * replay    - the backup already holds the prompt's KV cache (it sent BATON_ACK). It only has to re-feed
                        the tokens written so far (cheap), then continue. This is why we replicate.
          * recompute - no usable backup: pick the least-loaded live Writer and have it re-read prompt + answer so
                        far from scratch (no extra memory used beforehand, but slower recovery).
        EPOCH = a version number of "who owns this session". It goes 1 -> 2 on the first failover. Every TOKEN
        carries the sender's epoch, and on_worker_msg() rejects tokens with an old epoch. So if the "dead" primary
        was only frozen and wakes up later, its tokens are ignored: never two owners writing one answer (FENCING).
        -> NEXT: the new owner receives RESUME. See worker.py, Worker.resume() [STEP 12b]."""
        s['epoch'] += 1
        old, b = s['primary'], s['backup']
        if b is not None and b in s['acks']:
            new, mode = b, 'replay'    # backup already holds the prompt KV cache
        else:
            cands = sorted(self.alive('writer'), key=self.load)
            if not cands:
                s['state'] = 'FAILED'
                log('coord', f's{sid} FAILED: no live writer')
                return [(s['client'], T.DONE, sid, {'reason': 'failed', 'failovers': s['epoch'] - 2})]
            new, mode = cands[0], 'recompute'
        s.update(primary=new, backup=None, state='STREAMING')  # the new owner holds everything it needs
        log('coord', f's{sid} FAILOVER w{old} -> w{new} (epoch {s["epoch"]}, {mode}) at token {len(s["tokens"])}')
        return [(self.workers[new]['conn'], T.RESUME, sid, {'epoch': s['epoch'], 'mode': mode, 'tokens': s['tokens'],
                                                           'prompt': s['prompt'], 'max_new': s['max_new']})]

    def flush(self, out):
        """Send outside the lock: a slow or dead peer must never stall the coordinator.
        `out` is the list of (connection, type, sid, meta) collected while the lock was held."""
        for conn, mtype, sid, meta in out:
            try:
                conn.send(mtype, sid, meta)
            except OSError:
                conn.close()           # broken or stuck peer: its handler thread sees EOF and cleans up

    # ---------- events ----------
    # Each method below reacts to one kind of event. All follow the same pattern:
    #     with self.lock: update the tables, collect messages in `out`      then: self.flush(out)
    def submit(self, conn, msg):
        """[STEP 4a] A client sent SUBMIT: create the session record in state QUEUED, put it in the queue, and try
        to place it right away. The session dict is the single source of truth for this request.
        -> NEXT: schedule() above (scroll up) [STEP 4b]."""
        with self.lock:
            sid = next(self.sids)
            self.sessions[sid] = {'state': 'QUEUED', 'client': conn, 'prompt': msg.meta['prompt'],
                                  'max_new': msg.meta.get('max_new', 64), 'reader': None, 'primary': None, 'backup': None,
                                  'epoch': 0, 'tokens': [], 'acks': set(), 'n_prompt': 0}
            self.queue.append(sid)
            log('coord', f's{sid} SUBMIT ({len(msg.meta["prompt"])} chars, max_new={self.sessions[sid]["max_new"]})')
            out = self.schedule()
        self.flush(out)
        return sid

    def client_gone(self, sid):
        """Client disconnected: stop its session if still running and forget it (no leaked state).
        (Side road.) Tells the primary and backup to free their memory (DONE without epoch), then reschedules,
        because the freed memory may let a queued session start."""
        with self.lock:
            s = self.sessions.pop(sid)
            out = [(self.workers[w]['conn'], T.DONE, sid, {}) for w in (s['primary'], s['backup']) if w]
            if s['state'] in ACTIVE + ('QUEUED',):
                log('coord', f's{sid} client left: session cancelled')
                if sid in self.queue:
                    self.queue.remove(sid)
            out += self.schedule()
        self.flush(out)

    def register(self, conn, msg):
        """A worker announced itself (side road; happens at worker start-up, before any request).
        The message is validated BEFORE it touches the registry, so a malformed one cannot corrupt shared state.
        A new Writer adds capacity, so queued sessions may now be placed -> schedule()."""
        if msg.type != T.REGISTER or msg.meta.get('role') not in ('reader', 'writer'):
            raise ValueError('first message must be SUBMIT or a valid REGISTER')  # validate before touching the registry
        with self.lock:
            wid = next(self.wids)
            self.workers[wid] = dict(msg.meta, conn=conn, alive=True, last_hb=time.time())
            log('coord', f'REGISTER w{wid} {msg.meta["role"]} (pid {msg.meta["pid"]}); live writers: {len(self.alive("writer"))}')
            out = self.schedule()
        self.flush(out)
        return wid

    def on_worker_msg(self, wid, msg):
        """React to one message from a worker. This is the heart of the session state machine.

        Branches, in the order they happen in a session's life:
          HEARTBEAT     record "still alive" time (used by monitor(), STEP 11).
          PREFILL_DONE  [STEP 8] Reader finished the prompt: forward the first token t0 to the client right away
                        (so the user sees text before the baton even arrives) and remember the prompt length.
          BATON_ACK     [STEP 8] a Writer holds the KV cache. When the primary AND the backup have both acked, the
                        session moves PREFILLING -> STREAMING. This is the COMMIT POINT: from now on the session
                        survives the loss of any one Writer.
          TOKEN         [STEP 9] accepted only if (a) it comes from the current primary, (b) with the current epoch
                        (FENCING), and (c) its index is exactly the next one expected. The Coordinator is the
                        SINGLE SEQUENCER: because only it decides what goes into s['tokens'], the client gets every
                        token exactly once, in order, even across a failover where two Writers may send the same
                        index. Rejected tokens get a DONE{epoch} reply that stops only that stale run.
          DONE          [STEP 10] the primary finished (max tokens or end-of-sentence token). Checked against the
                        token count, then COMPLETED: tell the client, tell both Writers to free their copies, and
                        reschedule (capacity was freed). DONE with 'error' = the prompt was rejected (too long).
        Late messages for sessions that are already finished are ignored (or answered with a "free it" DONE).
        -> NEXT: on a TOKEN, the client prints it (back in client.py ask()). For the failure path: worker_lost()
           right below [STEP 11]."""
        out, m = [], msg.meta
        with self.lock:
            w = self.workers[wid]
            s = self.sessions.get(msg.sid)
            if msg.type == T.HEARTBEAT:
                if w['alive']:         # a worker declared dead stays dead
                    w['last_hb'] = time.time()
            elif msg.type == T.TOKEN:
                if s and s['state'] in ACTIVE and wid == s['primary'] and m['epoch'] == s['epoch']:
                    if m['index'] == len(s['tokens']):  # the coordinator is the single sequencer: exactly once, in order
                        s['tokens'].append(m['token'])
                        out.append((s['client'], T.TOKEN, msg.sid, {'index': m['index'], 'token': m['token'], 'text': m['text']}))
                else:                  # fencing: a stale owner (old epoch) or a finished session
                    now = f'current epoch {s["epoch"]}' if s else 'session already finished'
                    log('coord', f's{msg.sid} REJECT stale token #{m["index"]} from w{wid} (epoch {m["epoch"]}, {now})')
                    out.append((w['conn'], T.DONE, msg.sid, {'epoch': m['epoch']}))  # stop only that stale epoch
            elif msg.type == T.BATON_ACK and (s is None or s['state'] not in ACTIVE or wid not in (s['primary'], s['backup'])):
                out.append((w['conn'], T.DONE, msg.sid, {}))  # late baton for a finished/moved session: free it
            elif s is None or s['state'] not in ACTIVE:
                pass                   # late message for a finished session
            elif msg.type == T.PREFILL_DONE:
                s['n_prompt'] = m['n_prompt']
                if not s['tokens']:
                    s['tokens'].append(m['t0'])
                    out.append((s['client'], T.TOKEN, msg.sid, {'index': 0, 'token': m['t0'], 'text': m['text']}))
            elif msg.type == T.BATON_ACK:
                s['acks'].add(wid)
                if s['state'] == 'PREFILLING' and s['primary'] in s['acks'] and (s['backup'] is None or s['backup'] in s['acks']):
                    s['state'] = 'STREAMING'   # commit point: the session is now fully replicated
            elif msg.type == T.DONE:
                if 'error' in m:       # a worker rejected the prompt (e.g. too long)
                    s['state'] = 'FAILED'
                    log('coord', f's{msg.sid} FAILED: {m["error"]}')
                    out.append((s['client'], T.DONE, msg.sid, {'reason': 'error', 'error': m['error']}))
                    out += self.schedule()
                elif wid == s['primary'] and m['epoch'] == s['epoch'] and m['n_tokens'] == len(s['tokens']):
                    s['state'] = 'COMPLETED'
                    log('coord', f's{msg.sid} COMPLETED: {len(s["tokens"])} tokens ({m["reason"]}), failovers: {s["epoch"] - 1}')
                    out.append((s['client'], T.DONE, msg.sid, {'reason': m['reason'], 'n_tokens': len(s['tokens']),
                                                                'failovers': s['epoch'] - 1}))
                    out += [(self.workers[x]['conn'], T.DONE, msg.sid, {}) for x in (s['primary'], s['backup']) if x]  # free copies
                    out += self.schedule()     # capacity was freed
        self.flush(out)

    def worker_lost(self, wid, why, timeout=False):
        """[STEP 11c] A worker is declared DEAD, for one of two reasons:
          * its TCP connection broke (handle() caught the exception) -> a crash, noticed instantly;
          * monitor() saw no heartbeat for HB_TIMEOUT seconds (timeout=True) -> a hang/freeze.
        Then, for every active session that involved it:
          * it was the backup  -> just drop the backup (the session continues with one copy);
          * it was the primary -> failover();
          * it was the Reader and no Writer got the baton yet -> failover() too (the new owner re-reads the prompt).
        Finally schedule(), because sessions may have been waiting on capacity.
        The re-check of the heartbeat time avoids a race: a heartbeat may have arrived between monitor()'s check and
        this call, in which case the worker is not dead after all.
        -> NEXT: failover() (scroll up) [STEP 12a]."""
        with self.lock:
            w = self.workers[wid]
            if not w['alive'] or (timeout and time.time() - w['last_hb'] <= HB_TIMEOUT):
                return                 # already handled, or a heartbeat arrived just in time
            w['alive'] = False
            log('coord', f'DEAD w{wid} ({w["role"]}): {why}')
            out = []
            for sid, s in self.sessions.items():
                if s['state'] not in ACTIVE:
                    continue
                if s['backup'] == wid:
                    s['backup'] = None
                    log('coord', f's{sid} lost its backup: running without redundancy')
                    if s['state'] == 'PREFILLING' and s['primary'] in s['acks']:
                        s['state'] = 'STREAMING'
                if s['primary'] == wid or (s['reader'] == wid and s['state'] == 'PREFILLING' and s['primary'] not in s['acks']):
                    out += self.failover(sid, s)  # also covers a Reader that died before delivering the baton
            out += self.schedule()
        self.flush(out)

    def monitor(self):
        """Failure detector for nodes that hang without closing their connection.

        [STEP 11b] A crashed process closes its sockets, so handle() notices it at once. But a FROZEN process (stuck
        in a loop, paused) keeps its connection open and looks fine to TCP. So workers send a heartbeat every second
        (worker.py heartbeat) and this thread checks twice a second: no heartbeat for over 3 s -> worker_lost().
        It only takes a snapshot under the lock and calls worker_lost() after releasing it (no nested locking).
        -> NEXT: worker_lost() above [STEP 11c]."""
        while True:
            time.sleep(MONITOR_PERIOD)
            with self.lock:
                now = time.time()
                silent = [(wid, now - w['last_hb']) for wid, w in self.workers.items() if w['alive'] and now - w['last_hb'] > HB_TIMEOUT]
            for wid, quiet in silent:
                self.worker_lost(wid, f'no heartbeat for {quiet:.1f}s', timeout=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=int, default=7000)
    p.add_argument('--recovery', choices=['replicate', 'recompute'], default='replicate',
                   help='replicate: ship the KV cache to a backup writer too; recompute: no backup, re-read on failure')
    Coordinator(p.parse_args()).serve()
