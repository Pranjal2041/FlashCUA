import AppKit
import IOKit
import SwiftUI

/// The app: a small panel that is never in the picture sent, the microphone, and Esc to stop.
/// Where the server is comes from ~/live/endpoint.json: {"relay": "host:port", "key": "..."}; serve.sh writes it.
@MainActor final class Model: ObservableObject {
    enum State: String { case connecting = "connecting", ready = "listening", working = "working", off = "paused", lost = "no server" }
    @Published var state = State.off                          // paused until you press play: nothing is sent, nothing is clicked
    var testWindow: pid_t?, testSound: String?
    @Published var words = ""
    @Published var action = ""
    @Published var ms = ""
    @Published var typed = ""
    @Published var mic = true
    @Published var problem = ""
    private var fresh = true, early: [(Data, Double)] = []     // sound from before the connection is up
    private let eyes = Eyes(), ears = Ears(); private var hands: Hands!, session: Session?, key: StopKey?
    private var endpoint: [String: String] { (try? JSONSerialization.jsonObject(with: Data(contentsOf: FileManager.default.homeDirectoryForCurrentUser.appending(path: "live/endpoint.json")))) as? [String: String] ?? [:] }

    func start() {
        hands = Hands(area: { [eyes] in eyes.area }, pid: testWindow); ears.limit = UserDefaults.standard.object(forKey: "silence") as? Double ?? 200
        if !CGPreflightScreenCaptureAccess() { CGRequestScreenCaptureAccess() }
        if !AXIsProcessTrustedWithOptions(["AXTrustedCheckOptionPrompt": true] as CFDictionary) { problem = "Allow Live under Privacy & Security: Accessibility, then start it again" }
        ears.onWords = { w in Task { @MainActor in if self.mic { self.words = w } } }
        ears.onSentence = { t, last, end in Task { @MainActor in if self.mic { self.say(t, at: end) } } }
        ears.local = UserDefaults.standard.string(forKey: "voice") == "mac"; ears.onPcm = { d, t in Task { @MainActor in guard self.mic else { return }; if let s = self.session { for (d, t) in self.early { s.audio(d, t) }; self.early = []; s.audio(d, t) } else { self.early.append((d, t)); if self.early.count > 500 { self.early.removeFirst() } } } }
        key = StopKey { [weak self] in self?.stop() }
        eyes.onBlind = { [weak self] in Task { @MainActor in self?.seeAgain() } }
        NotificationCenter.default.addObserver(forName: NSApplication.didChangeScreenParametersNotification, object: nil, queue: .main) { [weak self] _ in MainActor.assumeIsolated { self?.seeAgain(); if opt("shots") == nil, let p = LiveApp.panel { let v = NSScreen.screens[0].visibleFrame; if !NSScreen.screens.contains(where: { $0.visibleFrame.intersects(p.frame) }) { p.setFrameTopLeftPoint(.init(x: v.maxX - 440, y: v.maxY - 12)) } } } }
        ears.onDead = { [weak self] d in Task { @MainActor in guard let self, self.running else { return }; self.micSays(d ? (Model.lidClosed ? "The microphone is off: the Mac's lid is closed. Open it, or choose another microphone. Typing works." : "The microphone gives no sound at all. Typing works.") : nil) } }
        ears.onDevice = { [weak self] in Task { @MainActor in guard let self, self.running, self.testSound == nil else { return }; self.deaf(); self.hear() } }
    }
    private var running = false
    /// Screen and microphone are opened at the first play, not before.
    private func open() async {
        guard !running else { return }; running = true
        do { try await eyes.start(window: testWindow) } catch { running = false; problem = "Allow Live under Privacy & Security: Screen Recording, then start it again" }
        hear()
    }
    private var micTask: Task<Void, Never>?, micTurn = 0
    private static var lidClosed: Bool { let s = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("IOPMrootDomain")); defer { IOObjectRelease(s) }; return IORegistryEntryCreateCFProperty(s, "AppleClamshellState" as CFString, kCFAllocatorDefault, 0)?.takeRetainedValue() as? Bool ?? false }
    /// The microphone starts, and stops, on its own: a device that does not answer (seen: 10 s, then an error) holds up nothing else. Tried again until it works or the user pauses.
    private func hear() {
        micTurn += 1; let mine = micTurn, before = micTask, e = ears, f = testSound.map { URL(fileURLWithPath: $0) }
        micTask = Task.detached {
            await before?.value
            while await self.wantsMic(mine) {
                do { try await e.start(file: f); await self.micSays(nil); return } catch { await self.micSays("The microphone does not start, trying again. Typing works."); e.stop(); try? await Task.sleep(for: .seconds(1)) }
            }
        }
    }
    private func deaf() { micTurn += 1; let before = micTask, e = ears; micTask = Task.detached { await before?.value; e.stop() } }
    private func wantsMic(_ n: Int) -> Bool { running && n == micTurn }
    private func micSays(_ t: String?) { if let t { problem = t } else if problem.hasPrefix("The microphone") { problem = "" } }
    private var seeTurn = 0
    /// A display came or went (a lid, a monitor, another resolution), or the capture has ended: the picture and the place of a click no longer belong together. What is pending is dropped,
    /// and it looks afresh, until that works or the user pauses.
    private func seeAgain() {
        guard running else { return }; seeTurn += 1; let mine = seeTurn; hands.drop(); eyes.stop()
        Task { @MainActor in
            try? await Task.sleep(for: .milliseconds(400))                                       // (such changes come in several steps)
            while running, mine == seeTurn {
                do { try await eyes.start(window: testWindow); if !running || mine != seeTurn { eyes.stop() }; if problem.hasPrefix("The screen") { problem = "" }; return }
                catch { problem = "The screen cannot be seen just now, trying again."; try? await Task.sleep(for: .seconds(1)) }
            }
        }
    }
    var seen: String { "\(eyes.came) pictures of \(Int(eyes.area.width))x\(Int(eyes.area.height))" }
    func testLoss() { eyes.blind() }
    /// Paused: the screen is not captured and the microphone is let go.
    private func shut() { guard running else { return }; eyes.stop(); deaf(); running = false; early = []; micSays(nil) }
    private func connect() {
        guard state != .off else { return }; let e = endpoint; guard let relay = opt("relay") ?? e["relay"] else { state = .lost; retry(); return }; state = .connecting; setenv("LIVE_KEY", e["key"] ?? "", 1)
        let eyes = eyes, hands = hands!
        Task.detached { let s = Session(relay: relay, eyes: eyes, hands: hands); await MainActor.run {
            guard let s else { self.state = .lost; self.retry(); return }
            self.session = s; self.state = .ready; self.ms = String(format: "%.0f ms away", s.rtt)
            s.onClosed = { Task { @MainActor in if self.session === s { self.session = nil; self.state = .lost; self.retry() } } }
            s.onAction = { _, text, fin in Task { @MainActor in if text != "«noop!»" { self.action = text }; if fin { self.state = ["done!", "fail!", "answer!"].contains { text.contains($0) } ? .ready : .working } } }
            s.onWords = { w in Task { @MainActor in if self.fresh { self.words = ""; self.fresh = false }; self.words += w } }; s.onHeard = { t in Task { @MainActor in self.words = t; self.fresh = true; self.state = .working } }
            s.onStuck = { Task { @MainActor in self.state = .ready; self.action = "no effect, stopped: " + self.action } }
            s.onTurn = { t in let t = (t["first"] as? Double ?? 0) - max(t["got"] as? Double ?? 0, t["p"] as? Double ?? 0); Task { @MainActor in if t > 0 { self.ms = String(format: "%.0f ms away, answers in %.0f", s.rtt, t) } } }
            s.start(); s.ctrl(["after_action": true]) } }
    }
    private func retry() { DispatchQueue.main.asyncAfter(deadline: .now() + 2) { if self.session == nil { self.connect() } } }
    func say(_ t: String, at: Double = Clock.ms()) { guard !t.isEmpty else { return }; words = t; session?.say(t, at: at); if session != nil { state = .working } }
    func send() { say(typed); typed = "" }
    func stop() { session?.stop(); state = session == nil ? .lost : .ready; action = "stopped" }
    func toggle() { if state == .off { state = .connecting; Task { await open(); if state == .off { shut() } else { connect() } } } else { let s = session; session = nil; state = .off; s?.stop(); shut(); DispatchQueue.global().async { s?.close() } } }   // paused: nothing is sent at all

}

/// Esc pressed by the user (not by us) stops everything at once, whatever is in front.
final class StopKey {
    private var tap: CFMachPort?; fileprivate let hit: () -> Void
    init(_ hit: @escaping () -> Void) {
        self.hit = hit
        tap = CGEvent.tapCreate(tap: .cgSessionEventTap, place: .headInsertEventTap, options: .listenOnly, eventsOfInterest: 1 << CGEventType.keyDown.rawValue, callback: { _, _, e, me in
            if e.getIntegerValueField(.keyboardEventKeycode) == 53, e.getIntegerValueField(.eventSourceUserData) != Hands.mark { let m = Unmanaged<StopKey>.fromOpaque(me!).takeUnretainedValue(); DispatchQueue.main.async { m.hit() } }
            return Unmanaged.passUnretained(e) }, userInfo: Unmanaged.passUnretained(self).toOpaque())
        if let tap { CFRunLoopAddSource(CFRunLoopGetMain(), CFMachPortCreateRunLoopSource(nil, tap, 0), .commonModes); CGEvent.tapEnable(tap: tap, enable: true) }
    }
    var works: Bool { tap != nil }
}

struct Panel: View {
    @ObservedObject var m: Model
    var color: Color { switch m.state { case .ready: .green; case .working: .blue; case .connecting: .yellow; case .off: .gray; case .lost: .red } }
    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Circle().fill(color).frame(width: 9, height: 9); Text(m.state.rawValue).font(.system(size: 12, weight: .semibold)); Text(m.ms).font(.system(size: 11).monospacedDigit()).foregroundStyle(.secondary); Spacer()
                Button { m.mic.toggle() } label: { Image(systemName: m.mic ? "mic.fill" : "mic.slash") }.help("Microphone"); Button { m.toggle() } label: { Image(systemName: m.state == .off ? "play.fill" : "pause.fill") }.help("Paused: nothing leaves this Mac"); Button { m.stop() } label: { Image(systemName: "stop.fill") }.help("Stop (Esc)"); Button { NSApp.terminate(nil) } label: { Image(systemName: "xmark") }.help("Quit")
            }.buttonStyle(.plain)
            if !m.words.isEmpty { Text(m.words).font(.system(size: 14)).lineLimit(2) }
            if !m.action.isEmpty { Text(m.action).font(.system(size: 11, design: .monospaced)).foregroundStyle(.secondary).lineLimit(2) }
            if !m.problem.isEmpty { Text(m.problem).font(.system(size: 11)).foregroundStyle(.red) }
            TextField("Say it, or type it here", text: $m.typed).textFieldStyle(.roundedBorder).font(.system(size: 13)).onSubmit { m.send() }
        }.padding(12).frame(width: 420).background(.regularMaterial, in: RoundedRectangle(cornerRadius: 14))
    }
}

final class KeyPanel: NSPanel { override var canBecomeKey: Bool { true } }
@MainActor enum LiveApp {
    static let model = Model(); static var panel: KeyPanel?
    static func run() {
        let app = NSApplication.shared; app.setActivationPolicy(.accessory); model.testWindow = opt("window").flatMap { pid_t($0) }; model.testSound = opt("hear")
        let p = KeyPanel(contentRect: .init(x: 0, y: 0, width: 420, height: 120), styleMask: [.nonactivatingPanel, .borderless], backing: .buffered, defer: false); let v = NSHostingView(rootView: Panel(m: model)); v.sizingOptions = [.preferredContentSize]
        p.contentView = v; p.isOpaque = false; p.backgroundColor = .clear; p.level = .statusBar; p.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]; p.isMovableByWindowBackground = true; p.hidesOnDeactivate = false; p.becomesKeyOnlyIfNeeded = true
        let s = NSScreen.screens[0].visibleFrame; p.setFrameTopLeftPoint(.init(x: s.maxX - 440, y: s.maxY - 12)); if opt("shots") == nil && !args.contains("--fuzz") { p.orderFrontRegardless() }; panel = p; model.start()
        if args.contains("--fuzz"), let w = model.testWindow, let i = (CGWindowListCopyWindowInfo([.optionAll], kCGNullWindowID) as? [[String: Any]])?.first(where: { $0[kCGWindowOwnerPID as String] as? pid_t == w && (($0[kCGWindowBounds as String] as? [String: Double])?["Width"] ?? 0) > 200 }), let r = CGRect(dictionaryRepresentation: i[kCGWindowBounds as String] as! CFDictionary) {
            DispatchQueue.main.asyncAfter(deadline: .now() + 1) { Fuzz.run(pid: w, area: r, count: Int(num("count", 3000))) { exit(0) } }
        }
        if let d = opt("shots") {                              // a test: play at once, off the screen, the panel saved as a picture now and then
            p.setFrameOrigin(.init(x: -5000, y: -5000)); p.orderFrontRegardless(); model.toggle(); var k = 0
            Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { _ in MainActor.assumeIsolated { k += 1; if let r = v.bitmapImageRepForCachingDisplay(in: v.bounds) { v.cacheDisplay(in: v.bounds, to: r); try? r.representation(using: .png, properties: [:])?.write(to: URL(fileURLWithPath: "\(d)/panel\(k).png")) }
                if args.contains("--displays"), k == 6 || k == 7 { NotificationCenter.default.post(name: NSApplication.didChangeScreenParametersNotification, object: nil) }; if args.contains("--displays"), k == 14 { model.testLoss() }      // (a test: displays change, then the capture ends)
                if args.contains("--pausing"), k % 8 == 0 { model.toggle() }      // (a test of pause: off, on, off, ...)
                print("\(k) \(model.state.rawValue) | \(model.ms) | \(model.words) | \(model.action) | \(model.problem) | \(model.seen)"); if Double(k) * 0.5 > num("seconds", 12) { exit(0) } } }
        }
        app.run()
    }
}
