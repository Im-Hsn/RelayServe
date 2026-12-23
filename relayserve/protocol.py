"""RelayServe wire protocol: length-prefixed, CRC-checked binary frames over TCP.

[STEP 2] - you arrive here from client.py ask(). Every process (client, Coordinator, Reader, Writers) talks using
ONLY this file, so once you understand it you understand every arrow in the architecture diagram.

The problem it solves: TCP gives you a stream of bytes, not messages. If you send "abc" then "def", the other side
may receive "ab", then "cdef". So we need FRAMING - a way to tell where each message starts and ends - and a
check that the bytes were not damaged.

Frame = 16-byte header + payload
  header  : MAGIC(2) VERSION(1) TYPE(1) SESSION_ID(4) LENGTH(4) CRC32(4)   big-endian
  payload : META_LEN(4) + META (UTF-8 JSON, space-padded to 8 bytes) + BLOB (raw bytes, e.g. a KV cache)
  CRC32 covers the first 12 header bytes and the whole payload (end-to-end integrity check).

  * MAGIC/VERSION - fixed values; if they are wrong, the bytes are not ours (or the stream is out of sync).
  * TYPE          - which of the 10 message types (class T below).
  * SESSION_ID    - which request this is about ("sid"; 0 = not about a session, e.g. a heartbeat).
  * LENGTH        - how many payload bytes follow. This is the framing: read 16 bytes, then exactly LENGTH more.
  * CRC32         - a checksum. The receiver recomputes it; any flipped bit gives a different number -> reject.
  * META          - small JSON dict (human-readable fields like {"epoch": 1, "index": 5, "token": 42}).
  * BLOB          - optional raw binary data. Only BATON uses it: the KV cache as raw float32 bytes (megabytes),
                    which would be slow and huge as JSON.

Reading order in this file: pack() -> Conn.send() -> Conn.recv() -> recv_exact().
-> NEXT after this file: coordinator.py, Coordinator.serve() and handle() [STEP 3].
"""
import json, socket, struct, threading, time, zlib
from collections import namedtuple

MAGIC, VERSION = 0x5253, 1                  # 'RS'
HEADER = struct.Struct('>HBBIII')           # '>' big-endian; H = 2 bytes, B = 1 byte, I = 4 bytes  -> 16 bytes total
META_LEN = struct.Struct('>I')
MAX_PAYLOAD = 512 * 1024 * 1024             # sanity cap against garbage lengths
assert HEADER.size == 16

class T:  # message types
    """The 10 message types, in the order they appear in a request's life:
      REGISTER     worker -> coord   "I exist: my role, my data port, my KV capacity"      (coordinator.register)
      HEARTBEAT    worker -> coord   "I am still alive and making progress" every second   (STEP 11)
      SUBMIT       client -> coord   "please answer this prompt"                           (STEP 1)
      ASSIGN       coord  -> reader  "prefill this prompt; send the baton to these writers" (STEP 4 -> 6)
      PREFILL_DONE reader -> coord   "prompt read; here is the first token t0"             (STEP 6)
      BATON        reader -> writer  the KV cache itself (data plane, direct)              (STEP 6 -> 8)
      BATON_ACK    writer -> coord   "I hold the baton"                                    (STEP 8)
      TOKEN        writer -> coord -> client   one answer token with its index             (STEP 9)
      DONE         end of a session (or a stop order to a worker)                          (STEP 10)
      RESUME       coord  -> writer  "take over this session from the dead primary"        (STEP 12)
    """
    REGISTER, HEARTBEAT, SUBMIT, ASSIGN, PREFILL_DONE, BATON, BATON_ACK, TOKEN, DONE, RESUME = range(1, 11)
NAMES = {v: k for k, v in vars(T).items() if not k.startswith('_')}  # 8 -> 'TOKEN', for logs and validation

Msg = namedtuple('Msg', 'type sid meta blob')   # what Conn.recv() returns: a decoded frame

class ProtocolError(ConnectionError):
    """Corrupt or malformed frame. Subclass of ConnectionError, so one `except ConnectionError`
    handles EOF, reset (crashed peer), abort (closed locally) and corruption alike."""

def recv_exact(sock, n):
    """TCP is a byte stream: one recv() may return part of a message. Loop until n bytes arrive.
    A return of 0 bytes means the other side closed the connection - this is how a CRASHED process is noticed
    instantly (the operating system closes its sockets when it dies). See STEP 11."""
    buf = bytearray(n)
    view, got = memoryview(buf), 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError('peer closed connection')
        got += k
    return buf

def pack(mtype, sid, meta, blob=b''):
    """Build header + meta part of a frame. The blob is sent separately (no copy).

    Steps: JSON-encode meta -> pad it so the blob will start at an 8-byte boundary (lets the receiver view the
    bytes as float32 numbers without copying) -> build the header with CRC=0 -> compute the CRC over header[:12]
    + meta + blob -> put the real CRC into the last 4 header bytes.
    -> NEXT: Conn.send() below, which calls this."""
    m = json.dumps(meta or {}).encode()
    m += b' ' * (-(4 + len(m)) % 8)          # pad so the blob starts 8-byte aligned (fast numpy/torch view)
    head = META_LEN.pack(len(m)) + m
    hdr = HEADER.pack(MAGIC, VERSION, mtype, sid, len(head) + len(blob), 0)[:12]
    crc = zlib.crc32(blob, zlib.crc32(head, zlib.crc32(hdr)))
    return hdr + struct.pack('>I', crc) + head

class Conn:
    """A socket plus a send lock, so two threads (e.g. heartbeat + decode) never interleave frames.

    Why the lock: a worker has a heartbeat thread AND a main thread that both send on the same socket. Without a
    lock, half of a TOKEN frame could be followed by a HEARTBEAT frame, and the receiver would read garbage.
    With the lock, each frame goes out whole. (Concurrency control at the smallest scale.)"""
    def __init__(self, sock):
        self.sock = sock
        self.lock = threading.Lock()
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # send small token frames immediately

    def send(self, mtype, sid=0, meta=None, blob=b''):
        """Send one frame. The big blob (KV cache) is sent straight from its memory with no extra copy.
        -> NEXT: the receiving side, Conn.recv()."""
        blob = memoryview(blob).cast('B')    # bytes or numpy array -> flat bytes view, correct length
        frame = pack(mtype, sid, meta, blob)
        with self.lock:
            self.sock.sendall(frame)
            if blob:
                self.sock.sendall(blob)

    def recv(self):
        """Receive exactly one frame: read the 16-byte header, check it, read LENGTH payload bytes, check the CRC,
        split into meta (JSON) and blob. Any problem raises ProtocolError, and the caller treats the connection as
        broken (a damaged message is never acted on).
        -> NEXT (end of STEP 2): coordinator.py, Coordinator.serve() [STEP 3]."""
        raw = recv_exact(self.sock, HEADER.size)
        magic, ver, mtype, sid, length, crc = HEADER.unpack(raw)
        if magic != MAGIC or ver != VERSION or mtype not in NAMES or length > MAX_PAYLOAD:
            raise ProtocolError(f'bad header magic={magic:#x} ver={ver} type={mtype} len={length}')
        if length < META_LEN.size:
            raise ProtocolError(f'payload too short ({length} bytes)')
        payload = recv_exact(self.sock, length)
        if zlib.crc32(payload, zlib.crc32(raw[:12])) != crc:
            raise ProtocolError(f'CRC mismatch on {NAMES[mtype]} sid={sid}')
        (mlen,) = META_LEN.unpack_from(payload)
        if 4 + mlen > length:
            raise ProtocolError('meta length exceeds payload')
        return Msg(mtype, sid, json.loads(payload[4:4 + mlen]), memoryview(payload)[4 + mlen:])

    def close(self):
        try:
            self.sock.shutdown(socket.SHUT_RDWR)  # wakes a recv() blocked in another thread
        except OSError:
            pass
        self.sock.close()

def log(who, text):
    """One timestamped log format for every process, so logs line up into one failover timeline."""
    t = time.time()
    print(f"{time.strftime('%H:%M:%S', time.localtime(t))}.{int(t * 1000) % 1000:03d} [{who}] {text}", flush=True)

def listen(port=0):
    """Bind to localhost only (no firewall prompt). Port 0 = let the OS pick a free port."""
    srv = socket.create_server(('127.0.0.1', port))
    return srv, srv.getsockname()[1]

def connect(port, timeout=None):
    """timeout: use one on data links so a frozen peer cannot block a sender forever."""
    return Conn(socket.create_connection(('127.0.0.1', port), timeout=timeout))

if __name__ == '__main__':  # self-test: python -m relayserve.protocol  (round trip, 40 MB blob, two threads, corruption rejected)
    srv, port = listen()
    tx = connect(port)
    rx = Conn(srv.accept()[0])

    tx.send(T.TOKEN, 7, {'epoch': 1, 'index': 0, 'token': 42})
    m = rx.recv()
    assert (m.type, m.sid, m.meta['token']) == (T.TOKEN, 7, 42)
    print('[ok] round trip:', NAMES[m.type], m.sid, m.meta)

    blob = bytes(range(256)) * (160 * 1024)          # 40 MB, like a 512-token GPT-2 KV cache
    t = threading.Thread(target=tx.send, args=(T.BATON, 9, {'shape': [1]}, blob))
    t0 = time.perf_counter(); t.start(); m = rx.recv(); t.join()
    assert m.blob == blob
    print(f'[ok] 40 MB blob in {(time.perf_counter() - t0) * 1000:.0f} ms')

    senders = [threading.Thread(target=lambda i=i: [tx.send(T.HEARTBEAT, i) for _ in range(100)]) for i in range(2)]
    for s in senders: s.start()
    got = [rx.recv().sid for _ in range(200)]
    for s in senders: s.join()
    assert sorted(set(got)) == [0, 1]
    print('[ok] 2 threads x 100 frames on one socket, no interleaving')

    bad = bytearray(pack(T.TOKEN, 1, {'token': 5}))
    bad[-3] ^= 0x01                                   # flip one bit inside the JSON
    tx.sock.sendall(bad)
    try:
        rx.recv(); raise SystemExit('[FAIL] corrupted frame accepted')
    except ProtocolError as e:
        print('[ok] corrupted frame rejected:', e)
