import AppKit
import SwiftUI

/// The command is a standalone plain-text document. A shared field editor can
/// trigger AutoFill's previousValidKeyView walk through the changing result view.
@MainActor final class CommandTextView: NSTextView {
    var changed: (String) -> Void = { _ in }
    var focusChanged: (Bool) -> Void = { _ in }
    var submit: () -> Void = {}

    // This is the panel's only editor. AppKit's default traversal can loop
    // through a SwiftUI result view while it is being removed.
    override var previousValidKeyView: NSView? { nil }
    override var nextValidKeyView: NSView? { nil }
    override var needsPanelToBecomeKey: Bool { true }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        (window as? KeyPanel)?.command = self
    }

    override func becomeFirstResponder() -> Bool {
        guard super.becomeFirstResponder() else { return false }
        focusChanged(true)
        return true
    }

    override func resignFirstResponder() -> Bool {
        guard super.resignFirstResponder() else { return false }
        focusChanged(false)
        return true
    }

    override func didChangeText() {
        super.didChangeText()
        changed(string)
    }

    // A nonactivating accessory has no Edit menu of its own.
    override func performKeyEquivalent(with event: NSEvent) -> Bool {
        let flags = event.modifierFlags.intersection([.shift, .command, .option, .control])
        guard window?.firstResponder === self, flags == .command || flags == [.command, .shift]
        else { return super.performKeyEquivalent(with: event) }
        switch (event.charactersIgnoringModifiers?.lowercased(), flags.contains(.shift)) {
        case ("a", false): selectAll(nil)
        case ("c", false): copy(nil)
        case ("v", false): pasteAsPlainText(nil)
        case ("x", false): cut(nil)
        case ("z", false): undoManager?.undo()
        case ("z", true): undoManager?.redo()
        default: return super.performKeyEquivalent(with: event)
        }
        return true
    }

    override func keyDown(with event: NSEvent) {
        if (event.keyCode == 36 || event.keyCode == 76), !hasMarkedText() {
            if !event.modifierFlags.isDisjoint(with: [.shift, .option]) {
                insertText("\n", replacementRange: selectedRange())
            } else if !event.isARepeat {
                submit()
            }
            return
        }
        super.keyDown(with: event)
    }

    override func cancelOperation(_ sender: Any?) {
        if hasMarkedText() { super.cancelOperation(sender) }
        else { LiveApp.giveBackKeys() }
    }
}

struct CommandEditor: NSViewRepresentable {
    @Binding var text: String
    @Binding var focused: Bool
    let onSubmit: () -> Void
    private let font = NSFont.systemFont(ofSize: 14)

    func makeNSView(context: Context) -> NSScrollView {
        let scroll = NSScrollView()
        scroll.drawsBackground = false
        scroll.borderType = .noBorder
        scroll.hasVerticalScroller = true
        scroll.autohidesScrollers = true
        scroll.scrollerStyle = .overlay

        let view = CommandTextView(frame: NSRect(x: 0, y: 0, width: 100, height: 18))
        view.isFieldEditor = false
        view.isRichText = false
        view.importsGraphics = false
        view.allowsUndo = true
        view.isAutomaticTextCompletionEnabled = false
        view.isAutomaticQuoteSubstitutionEnabled = false
        view.isAutomaticDashSubstitutionEnabled = false
        view.isAutomaticTextReplacementEnabled = false
        view.isAutomaticSpellingCorrectionEnabled = false
        view.isContinuousSpellCheckingEnabled = false
        view.font = font
        view.textColor = .white.withAlphaComponent(0.92)
        view.insertionPointColor = .white
        view.drawsBackground = false
        view.textContainerInset = .zero
        view.textContainer?.lineFragmentPadding = 0
        view.minSize = .zero
        view.maxSize = NSSize(width: CGFloat.greatestFiniteMagnitude, height: CGFloat.greatestFiniteMagnitude)
        view.isVerticallyResizable = true
        view.isHorizontallyResizable = false
        view.autoresizingMask = [.width]
        view.textContainer?.containerSize = CGSize(width: 100, height: CGFloat.greatestFiniteMagnitude)
        view.textContainer?.widthTracksTextView = true
        view.setAccessibilityLabel("Control computer")
        scroll.documentView = view
        return scroll
    }

    func updateNSView(_ scroll: NSScrollView, context: Context) {
        guard let view = scroll.documentView as? CommandTextView else { return }
        view.changed = { text = $0 }
        view.focusChanged = { focused = $0 }
        view.submit = onSubmit
        if view.string != text && !view.hasMarkedText() {
            view.string = text
            if text.isEmpty {
                view.undoManager?.removeAllActions(withTarget: view)
                view.scrollToBeginningOfDocument(nil)
            }
        }
    }

    func sizeThatFits(_ proposal: ProposedViewSize, nsView: NSScrollView, context: Context) -> CGSize? {
        guard let width = proposal.width, width.isFinite, width > 0 else { return nil }
        let line = ceil(font.ascender - font.descender + font.leading)
        let bounds = ((text + "\u{200B}") as NSString).boundingRect(
            with: CGSize(width: width, height: .greatestFiniteMagnitude),
            options: [.usesLineFragmentOrigin, .usesFontLeading], attributes: [.font: font])
        return CGSize(width: width, height: min(8 * line, max(line, ceil(bounds.height))))
    }
}
