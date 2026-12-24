import AppKit
import XCTest
@testable import Live

final class PanelTests: XCTestCase {
    func testLogWithNoPingReplies() {
        let missing = Session.clockRecord(nil)
        XCTAssertTrue(JSONSerialization.isValidJSONObject([missing]))
        XCTAssertTrue(missing["offset"] is NSNull)
        XCTAssertTrue(missing["rtt"] is NSNull)
        let measured = Session.clockRecord((offset: -110, rtt: 23.5))
        XCTAssertEqual(measured["offset"] as? Double, -110)
        XCTAssertEqual(measured["rtt"] as? Double, 23.5)
    }

    func testEditorHasNoFocusLoopAndReturnSubmitsOnce() async {
        await MainActor.run {
            _ = NSApplication.shared
            let editor = CommandTextView(frame: NSRect(x: 0, y: 0, width: 200, height: 60))
            var count = 0
            editor.submit = { count += 1 }
            @MainActor func press(_ code: UInt16, _ modifiers: NSEvent.ModifierFlags = [], again: Bool = false) {
                let key = NSEvent.keyEvent(with: .keyDown, location: .zero, modifierFlags: modifiers,
                    timestamp: 0, windowNumber: 0, context: nil, characters: "\r",
                    charactersIgnoringModifiers: "\r", isARepeat: again, keyCode: code)!
                editor.keyDown(with: key)
            }
            XCTAssertNil(editor.previousValidKeyView)
            XCTAssertNil(editor.nextValidKeyView)
            editor.insertText("one", replacementRange: NSRange(location: 0, length: 0))
            press(36, .shift)
            XCTAssertEqual(editor.string, "one\n")
            XCTAssertEqual(count, 0)
            press(36)
            press(36, again: true)
            XCTAssertEqual(count, 1)
            press(76)
            XCTAssertEqual(count, 2)
            XCTAssertNil(Model.ending("«type!\"done!\"»"))
            XCTAssertEqual(Model.ending("«done!\"OK\"»")?.0, "OK")
        }
    }

    // Keep send and pause in a single actor turn. No screen, network or
    // microphone operation is allowed to start during these checks.
    func testRepeatedPauseNeverQuitsOrReconnects() async {
        await MainActor.run {
            let model = Model()
            model.typed = "Start"
            model.send()
            XCTAssertEqual(model.state, .connecting)
            model.pause()
            model.pause()
            model.stop()
            XCTAssertEqual(model.state, .off)
            XCTAssertNil(model.pending)
            XCTAssertFalse(model.listening)
            model.typed = "Resume"
            model.send()
            XCTAssertEqual(model.pending, "Resume")
            XCTAssertEqual(model.state, .connecting)
            model.pause()
        }
    }

    func testEscapeThenReturnWhilePaused() async {
        await MainActor.run {
            let model = Model()
            model.stop()
            XCTAssertEqual(model.state, .off)
            model.typed = "  Show me the file\n"
            model.send()
            XCTAssertEqual(model.pending, "Show me the file")
            XCTAssertEqual(model.typed, "")
            XCTAssertEqual(model.words, model.pending)
            XCTAssertEqual(model.state, .connecting)
            XCTAssertFalse(model.mic)
            XCTAssertFalse(model.listening)
            model.toggle()
            XCTAssertNil(model.pending)
            XCTAssertEqual(model.state, .off)
        }
    }

    func testEscapeCancelsPendingRequest() async {
        await MainActor.run {
            let model = Model()
            model.typed = "Open my file"
            model.send()
            model.stop()
            XCTAssertNil(model.pending)
            XCTAssertEqual(model.state, .connecting)
            model.typed = "Search instead"
            model.send()
            XCTAssertEqual(model.pending, "Search instead")
            model.toggle()
            model.stop()
            XCTAssertEqual(model.state, .off)
        }
    }

    func testEmptyInputStaysPaused() async {
        await MainActor.run {
            let model = Model()
            model.typed = " \t\n"
            model.send()
            XCTAssertNil(model.pending)
            XCTAssertEqual(model.state, .off)
            XCTAssertFalse(model.listening)
        }
    }

    func testVoiceRequiresServerOrLocalRecognition() async {
        await MainActor.run {
            XCTAssertFalse(Model.allowsVoice(local: false, endpoint: ["asr": "0"]))
            XCTAssertTrue(Model.allowsVoice(local: true, endpoint: ["asr": "0"]))
            XCTAssertTrue(Model.allowsVoice(local: false, endpoint: ["asr": "1"]))
            XCTAssertTrue(Model.allowsVoice(local: false, endpoint: [:])) // old servers
        }
    }
}
