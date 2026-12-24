import CLiveNet
import Foundation

/// The connection to the server: a frame every 100 ms up, actions down and into the hands.
final class Session {
    enum Kind { static let frame: UInt32 = 1, audio: UInt32 = 130, say: UInt32 = 131, ctrl: UInt32 = 132, log: UInt32 = 133, tokens: UInt32 = 193 }
    private let link: OpaquePointer, eyes: Eyes, hands: Hands
    /// Every use of the connection goes through here: closing waits until nobody uses it, and afterwards nobody can.
    private final class Gate { private let l = UnsafeMutablePointer<pthread_rwlock_t>.allocate(capacity: 1); private var gone = false; init() { pthread_rwlock_init(l, nil) }; deinit { pthread_rwlock_destroy(l); l.deallocate() }
        func use<T>(_ none: T, _ f: () -> T) -> T { pthread_rwlock_rdlock(l); defer { pthread_rwlock_unlock(l) }; return gone ? none : f() }
        func shut(_ f: () -> Void) { pthread_rwlock_wrlock(l); if !gone { gone = true; f() }; pthread_rwlock_unlock(l) } }
    private let gate = Gate()
    private let captureQueue = DispatchQueue(label: "clock", qos: .userInteractive)
    private var afterInputMS: Double?  // negotiated on the receive thread
    // Stop and incoming action packets use different transport channels. Once
    // stopped, discard any late prefixes through the server's last action ID.
    private let delivery = NSLock()
    private var supportsStopAck = false
    private var awaitingStop = 0
    private var heldPacket: (Data, Double)?
    private var timer: DispatchSourceTimer?, n: UInt32 = 0, last: UInt32 = .max, acted: UInt32 = 0, closed = false
    private struct Act { var bad = false; var used = 0; var reader = RilReader(); var final = false; var rec: [String: Any] = [:]; var open = 0 }
    private var acts: [UInt32: Act] = [:], order: UInt32 = 1
    private let lock = NSLock()
    private var log: [[String: Any]] = []
    private var bestPing: (offset: Double, rtt: Double)?
    var onAction: ((UInt32, String, Bool) -> Void)?, onTurn: (([String: Any]) -> Void)?, onClosed: (() -> Void)?
    private var sentAt: [UInt32: Double] = [:], sentT = -1e9, sentActed: UInt32 = .max
    /// ms between looks at the screen. A look that finds nothing new sends nothing, unless the last picture is 100 ms old or an action was finished since.
    nonisolated(unsafe) static var every = 100.0

    init?(relay: String, eyes: Eyes, hands: Hands) { guard let l = ln_connect(relay) else { return nil }; link = l; self.eyes = eyes; self.hands = hands }
    private func rate() -> Double {
        let r = Double(gate.use(0) { ln_rate(link) }) * 8
        return r >= 0.99e9 ? 50e6 : r
    }
    var rtt: Double { gate.use(0) { Double(ln_rtt_us(link)) / 1e3 } }
    private func send(_ k: UInt32, _ d: Data) { gate.use(()) { _ = d.withUnsafeBytes { ln_send(link, k, $0.bindMemory(to: UInt8.self).baseAddress ?? UnsafePointer(bitPattern: 1)!, UInt64(d.count)) } } }
    func ctrl(_ o: [String: Any]) { if let d = try? JSONSerialization.data(withJSONObject: o) { send(Kind.ctrl, d) } }
    func say(_ text: String, at: Double = Clock.ms(), after: Double? = nil) { var t = at; send(Kind.say, Data(bytes: &t, count: 8) + Data(text.utf8)); note(["said": text, "at": at, "lastSound": after ?? at]) }
    private var pieces: UInt32 = 0
    func audio(_ pcm: Data, _ at: Double) { var n = pieces, t = at; pieces += 1; send(Kind.audio, Data(bytes: &n, count: 4) + Data(bytes: &t, count: 8) + pcm) }
    var loseNext = false                       // for a test: the next H.265 picture never leaves
    var onStuck: (() -> Void)?, onWords: ((String) -> Void)?, onHeard: ((String) -> Void)?
    private func note(_ r: [String: Any]) { lock.lock(); log.append(r); lock.unlock() }

    func start() {
        eyes.forget()
        Thread.detachNewThread { Thread.current.qualityOfService = .userInteractive; self.receive() }
        for k in 0..<10 { DispatchQueue.global().asyncAfter(deadline: .now() + .milliseconds(30 * k)) { self.ctrl(["ping": Clock.ms()]) } }
        let t = DispatchSource.makeTimerSource(flags: .strict, queue: captureQueue); t.schedule(deadline: .now() + .milliseconds(50), repeating: .microseconds(Int(Session.every * 1000)), leeway: .nanoseconds(0)); t.setEventHandler { self.tick() }; t.resume(); timer = t
    }
    // Poll on the same serial queue as the periodic timer. Otherwise a 100 ms
    // cutoff can just miss a tick and cost another full capture interval.
    private func pollAfterInput(_ id: UInt32, done: Double, delay: Double) {
        let due = done + delay
        captureQueue.asyncAfter(deadline: .now() + .microseconds(Int((delay * 1000).rounded(.up)))) { [weak self] in
            guard let self, !self.closed else { return }
            self.lock.lock()
            let current = self.acted
            self.lock.unlock()
            guard current == id, self.sentActed != id || self.sentT < due else { return }
            self.tick(force: true)
        }
    }
    private func tick(force: Bool = false) {
        if closed { return }; if gate.use(0, { ln_waiting(link) }) > 0 { note(["skipped": Clock.ms()]); return }                                // the last frame is still leaving; the next one carries its changes
        let t = Clock.ms(); guard let f = eyes.look(rate: rate) else { return }; lock.lock(); let acted = self.acted; lock.unlock()
        if !force && f.payload.isEmpty && acted == sentActed && t - sentT < 95 { return }; sentT = t; sentActed = acted
        var d = Data(capacity: 32 + f.payload.count); func put<T>(_ v: T) { var v = v; d.append(Data(bytes: &v, count: MemoryLayout<T>.size)) }
        put(n); put(t); put(f.whole ? UInt32.max : last); put(UInt16(Eyes.w)); put(UInt16(Eyes.h)); put(acted); let c = eyes.pointer(); put(c?.0 ?? UInt16.max); put(c?.1 ?? UInt16.max); d.append(f.payload); if loseNext, f.payload.starts(with: Data("H265".utf8)) { loseNext = false; note(["lost on purpose": n]) } else { send(Kind.frame, d) }
        lock.lock(); sentAt[n] = t; sentAt[n &- 600] = nil; lock.unlock(); note(["frame": n, "t": t, "shown": f.shown, "ready": Clock.ms(), "bytes": f.payload.count, "tiles": f.tiles, "film": f.payload.starts(with: Data("H265".utf8))]); last = n; n += 1
        if n % 20 == 0 { ctrl(["ping": t]) }
    }
    private func receive() {
        let cap = 1 << 20, buf = UnsafeMutablePointer<UInt8>.allocate(capacity: cap)
        defer { buf.deallocate() }
        var i = LnInfo()
        while !closed {
            let r = gate.use(-1) { ln_recv(link, buf, UInt64(cap), 20_000, &i) }; if r == -1 { let mine = closed; closed = true; timer?.cancel(); if !mine { onClosed?() }; return }; if r != 1 || closed { continue }
            let t = Clock.ms(), d = Data(bytes: buf, count: Int(i.len))
            if i.kind == Kind.tokens {
                delivery.lock()
                if awaitingStop == 0 { tokens(d, t) } else { heldPacket = (d, t) }
                delivery.unlock()
            } else if let o = (try? JSONSerialization.jsonObject(with: d)) as? [String: Any] {
                if let p = o["pong"] as? Double, let at = o["at"] as? Double {
                    let rtt = t - p, offset = at - (t + p) / 2
                    lock.lock()
                    let better = rtt >= 0 && rtt < (bestPing?.rtt ?? .infinity) && offset.isFinite
                    if better { bestPing = (offset, rtt) }
                    lock.unlock()
                    if better {
                        ctrl(["clock": Date().timeIntervalSince1970 * 1000 - Clock.ms(), "offset": offset, "rtt": rtt])
                    }
                }
                else if let w = o["words"] as? String { onWords?(w) } else if let x = o["heard"] as? String { note(["said": x, "at": o["end"] ?? t, "lastSound": o["last"] ?? t]); onHeard?(x) }
                else if let u = o["units"] as? [Double], u.count == 2 {
                    hands.units = (u[0], u[1])
                    delivery.lock()
                    supportsStopAck = o["stop_ack"] as? Bool == true
                    delivery.unlock()
                    if let delay = o["after_input_ms"] as? Double, (1...5000).contains(delay) {
                        afterInputMS = delay
                        note(["after_input_ms": delay])
                    }
                }
                else if let last = o["stopped_at"] as? UInt32 {
                    delivery.lock()
                    order = max(order, last &+ 1)
                    lock.lock()
                    acts = acts.filter { $0.key > last }
                    lock.unlock()
                    awaitingStop = max(0, awaitingStop - 1)
                    if awaitingStop == 0, let (packet, received) = heldPacket {
                        heldPacket = nil
                        tokens(packet, received)
                    }
                    delivery.unlock()
                }
                else if o["resync"] != nil { note(["resync": t]); eyes.forget() }
                else if o["stuck"] != nil { note(["stuck": t]); onStuck?() }
                else if let turn = o["turn"] as? [String: Any] { note(["turn": turn]); onTurn?(turn) } else { note(o) }
            }
        }
    }
    private func tokens(_ d: Data, _ t: Double) {
        func u32(_ i: Int) -> UInt32 { UInt32(d[i]) | UInt32(d[i + 1]) << 8 | UInt32(d[i + 2]) << 16 | UInt32(d[i + 3]) << 24 }
        var i = 1
        for _ in 0..<Int(d[0]) {
            let n = u32(i), frame = u32(i + 4), fin = d[i + 8] != 0, len = Int(d[i + 9]) | Int(d[i + 10]) << 8; let text = String(decoding: d[i + 11..<i + 11 + len], as: UTF8.self); i += 11 + len
            guard n >= order else { continue }
            lock.lock()
            let had = acts[n]
            var a = had ?? Act()
            if had == nil {
                a.rec = ["n": n, "frame": frame, "first": t, "t": sentAt[frame] ?? 0, "steps": [[String: Any]]()]
                // A fast step can finish on the hands queue before this packet
                // finishes parsing. Its completion needs a record to append to.
                acts[n] = a
            }
            lock.unlock()
            if len > a.used {
                // The wire offset is in UTF-8 bytes. A later combining mark
                // can change a Swift Character already seen in an earlier prefix.
                let suffix = String(decoding: text.utf8.dropFirst(a.used), as: UTF8.self)
                let steps = a.reader.feed(suffix[...]); a.used = len
                for s in steps {
                    if a.bad { break }
                    if let e = Hands.problem(s) {
                        a.bad = true
                        ctrl(["error": e, "act": Int(n)])
                        note(["error": e, "of": Int(n)])
                        break
                    }
                    hands.run(s) { done in
                        self.ctrl(["did": Int(n), "got": t, "done": done])
                        self.lock.lock()
                        if var r = self.acts[n]?.rec["steps"] as? [[String: Any]] {
                            r.append(["step": "\(s)", "got": t, "done": done])
                            self.acts[n]?.rec["steps"] = r
                        }
                        self.lock.unlock()
                    }
                }
                a.rec["text"] = text
            }
            if len > (had?.used ?? 0) || (fin && !a.final) { onAction?(n, text, fin) }
            if fin && !a.final { a.final = true; a.rec["last"] = t }
            lock.lock(); let kept = acts[n]?.rec["steps"]; if let kept { a.rec["steps"] = kept }; acts[n] = a; lock.unlock()
        }
        while true {
            lock.lock(); let next = acts[order]; lock.unlock()
            guard let a = next, a.final else { break }
            let k = order, delay = afterInputMS
            order += 1
            hands.run(.event("noop", [], [])) { done in
                self.lock.lock()
                self.acted = k
                var r = self.acts.removeValue(forKey: k)?.rec ?? a.rec
                r["done"] = done
                self.log.append(["act": r])
                self.lock.unlock()
                if a.bad { self.ctrl(["did": Int(k), "done": done]) }
                if let delay, let text = r["text"] as? String,
                   !text.hasPrefix("«done!"), !text.hasPrefix("«fail!"), text != "«noop!»" {
                    self.pollAfterInput(k, done: done, delay: delay)
                }
            }
        }
    }
    func stop() {
        delivery.lock()
        if supportsStopAck { awaitingStop += 1 }
        hands.drop()
        ctrl(["stop": true])
        delivery.unlock()
        note(["stopped": Clock.ms()])
    }
    // Detach synchronously before another session can start using the same hands.
    // A superseded connection that never started owns only the link.
    func close(inBackground: Bool = false) {
        if let timer {
            closed = true
            timer.cancel()
            self.timer = nil
            hands.drop()
        }
        if inBackground { DispatchQueue.global().async { self.finishClose() } }
        else { finishClose() }
    }
    private func finishClose() { usleep(100_000); gate.shut { ln_close(link) } }
    static func clockRecord(_ ping: (offset: Double, rtt: Double)?) -> [String: Any] {
        guard let ping else { return ["offset": NSNull(), "rtt": NSNull()] }
        return ["offset": ping.offset, "rtt": ping.rtt]
    }
    func snapshot() -> [[String: Any]] {
        lock.lock()
        defer { lock.unlock() }
        return [Self.clockRecord(bestPing)] + log
    }
}
