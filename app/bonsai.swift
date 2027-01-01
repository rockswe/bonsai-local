// bonsai, the app: a window of its own for the page that bonsai serves.
//
// What it does. It starts bonsai (python3 -m bonsai --no-open), waits for the line in which bonsai
// says where its page is, and shows that page in a window. Quitting the app ends the bonsai it
// started, the way Ctrl-C does in a terminal, so the model is unloaded. If bonsai was running
// already, the window shows that one and asks before stopping it.
//
// What the page gets here that a browser's tab cannot give it (gui/live.js asks by name, see `receive`):
//   - the keys a browser keeps for itself (⌘N, ⌘1 to ⌘3, ⌘,) reach the page, because no menu here takes them;
//   - a file or folder is chosen in a sheet on the window, and one dropped on the window comes with its path;
//   - the bar across the top of the page moves the window, and the window's three lights sit in it.
// Everything else is the page. Nothing of the app is drawn in this file.
//
// Only bonsai's own page is ever shown: a link that leads anywhere else opens in the browser, and
// only that page may ask this program for anything.
//
// Built by app/build.sh with swiftc alone: no Xcode project and no packages. app/check.sh tries it.

import Cocoa
import WebKit

// MARK: - what this program was told

struct Told {
    var root: String?       // bonsai's folder: the one that holds bonsai/ and gui/
    var python: String?     // the Python to run it with (3.11 or newer)
    var serve: String?      // --serve COMMAND: start this in bonsai's place (the stand-in of measure/standin.py)
    var check: String?      // --check PNG: draw the page unseen, say what was found, save a picture of it, and end

    init() {
        let info = Bundle.main.infoDictionary ?? [:]
        root = info["BonsaiRoot"] as? String
        python = info["BonsaiPython"] as? String
        var rest = Array(CommandLine.arguments.dropFirst())
        while !rest.isEmpty {
            let word = rest.removeFirst()
            let value: () -> String? = { rest.isEmpty ? nil : rest.removeFirst() }
            switch word {
            case "--root": root = value()
            case "--python": python = value()
            case "--serve": serve = value()
            case "--check": check = value()
            default: break          // what the system adds when it opens an app is not for this program
            }
        }
    }
}

struct Problem: Error { let text: String }

// MARK: - bonsai itself, as a process of its own

final class Bonsai {
    private let process = Process()
    private let pipe = Pipe()
    private var found = false
    private var asked = false               // it was asked to end already; it is not asked twice, which could cut its tidying up short
    private(set) var said = ""              // what it printed, to show if it does not start
    private(set) var attached = false       // bonsai was running before this program came: it is not this program's to stop
    var onAddress: ((URL) -> Void)?         // called once, with where the page is
    var onEnd: ((Int32) -> Void)?           // called when the process this program started has ended

    var running: Bool { process.isRunning }

    func start(_ told: Told) throws {
        var env = ProcessInfo.processInfo.environment
        // An app opened from the Finder is given a short PATH. llama-server, macmon and docker live in the
        // folders added here; what the PATH names already keeps its place before them.
        var path = (env["PATH"] ?? "").split(separator: ":").map(String.init)
        for part in ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin"] where !path.contains(part) { path.append(part) }
        env["PATH"] = path.joined(separator: ":")
        env["PYTHONUNBUFFERED"] = "1"
        if let serve = told.serve {
            process.executableURL = URL(fileURLWithPath: "/bin/sh")
            process.arguments = ["-c", "exec " + serve]
        } else {
            guard let root = told.root, FileManager.default.fileExists(atPath: root + "/bonsai/__main__.py") else {
                throw Problem(text: "bonsai's own folder is not at \(told.root ?? "(no folder was named)").\n\nThis app was built to run bonsai from there. If the folder was moved, build the app again: app/build.sh")
            }
            guard let python = told.python, FileManager.default.isExecutableFile(atPath: python) else {
                throw Problem(text: "The Python this app was built with is not at \(told.python ?? "(none was named)").\n\nbonsai needs Python 3.11 or newer. Build the app again: app/build.sh")
            }
            process.executableURL = URL(fileURLWithPath: python)
            process.arguments = ["-m", "bonsai", "--no-open"]
            env["PYTHONPATH"] = root + (env["PYTHONPATH"].map { ":" + $0 } ?? "")
        }
        if let root = told.root, FileManager.default.fileExists(atPath: root) { process.currentDirectoryURL = URL(fileURLWithPath: root) }
        process.environment = env
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = pipe
        process.standardError = pipe
        pipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty, let text = String(data: data, encoding: .utf8) else { return }
            DispatchQueue.main.async { self?.heard(text) }
        }
        process.terminationHandler = { [weak self] ended in
            DispatchQueue.main.async { self?.ended(ended.terminationStatus) }
        }
        try process.run()
    }

    private func heard(_ text: String) {
        said = String((said + text).suffix(6000))
        guard !found, let line = said.range(of: #"(already )?running at http://127\.0\.0\.1:\d+/"#, options: .regularExpression) else { return }
        let match = String(said[line])
        guard let at = match.range(of: "http://"), let url = URL(string: String(match[at.lowerBound...])) else { return }
        found = true
        attached = match.hasPrefix("already")
        onAddress?(url)
    }

    private func ended(_ status: Int32) {
        // what it printed last may not have been read yet
        pipe.fileHandleForReading.readabilityHandler = nil
        if let text = String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8), !text.isEmpty { heard(text) }
        if found && attached { return }     // it only said where the bonsai that runs already is, and left
        onEnd?(status)
    }

    /// End the bonsai this program started, as Ctrl-C does in a terminal: it stops a reply or a run that is
    /// going on, lets it be stored, stops its model server and leaves. `then` is called when it is gone.
    /// With `ask` false it is only waited for: it is ending by itself (Shut down in the page).
    func stop(ask: Bool = true, _ then: @escaping () -> Void) {
        guard process.isRunning else { then(); return }
        if ask && !asked {
            asked = true
            process.interrupt()
        }
        let patience = Date().addingTimeInterval(50)
        func wait() {
            if !self.process.isRunning { then(); return }
            if Date() > patience { self.process.terminate(); then(); return }
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.1, execute: wait)
        }
        wait()
    }
}

// MARK: - the page's view

/// The web view. What is dropped on it is noted with its path before the page hears of the drop:
/// the page is told a dropped file's name and its text, and never where it lives.
final class PageView: WKWebView {
    var dropped: [String] = []

    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        let urls = sender.draggingPasteboard.readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) as? [URL] ?? []
        dropped = urls.map { $0.path }
        return super.performDragOperation(sender)
    }
}

// MARK: - the app

final class App: NSObject, NSApplicationDelegate, NSWindowDelegate, WKNavigationDelegate, WKUIDelegate, WKScriptMessageHandlerWithReply {
    private let told = Told()
    private let bonsai = Bonsai()
    private var window: NSWindow!
    private var page: PageView!
    private var home: URL?                  // where bonsai's page is
    private var pressed: NSEvent?           // the last press of the mouse button in the window, to move the window by
    private var leaving = false
    private var endedByItself = false       // bonsai was shut down from the page, or ended on its own
    private var tries = 0
    private let version = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? "0"

    private var checking: Bool { told.check != nil }

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(checking ? .accessory : .regular)
        NSApp.mainMenu = menu()
        makeWindow()
        NSEvent.addLocalMonitorForEvents(matching: .leftMouseDown) { [weak self] event in
            if event.window === self?.window { self?.pressed = event }
            return event
        }
        bonsai.onAddress = { [weak self] url in
            self?.home = url
            self?.page.load(URLRequest(url: url))
        }
        bonsai.onEnd = { [weak self] status in self?.bonsaiEnded(status) }
        do {
            try bonsai.start(told)
        } catch {
            fail((error as? Problem)?.text ?? "bonsai could not be started: \(error.localizedDescription)")
            return
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 30) { [weak self] in
            guard let self, self.home == nil, !self.leaving else { return }
            self.fail("bonsai did not say where its page is within 30 seconds. This is what it said:\n\n\(self.bonsai.said)")
        }
        if checking {
            DispatchQueue.main.asyncAfter(deadline: .now() + 60) { [weak self] in self?.report(["error": "the check did not come to an end within 60 seconds"]) }
        }
    }

    private func makeWindow() {
        let frame = NSRect(x: 0, y: 0, width: 1240, height: 800)
        window = NSWindow(contentRect: frame, styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
                          backing: .buffered, defer: false)
        window.title = "bonsai"
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        // An empty toolbar makes the title bar as tall as the bar the page draws across its top (52 points),
        // with the window's three lights centred in it: the page leaves them their room (gui/styles.css).
        let bar = NSToolbar(identifier: "bonsai")
        bar.displayMode = .iconOnly                     // with room for labels under its (no) buttons it would be 14 points taller
        window.toolbar = bar
        window.toolbarStyle = .unified
        window.minSize = NSSize(width: 640, height: 480)
        window.isReleasedWhenClosed = false
        window.delegate = self
        window.center()
        window.setFrameAutosaveName("bonsai")

        let setup = WKWebViewConfiguration()
        setup.applicationNameForUserAgent = "bonsai-window/\(version)"
        setup.websiteDataStore = .nonPersistent()       // the web view keeps nothing: bonsai has its own store
        setup.userContentController.addScriptMessageHandler(self, contentWorld: .page, name: "bonsai")
        page = PageView(frame: frame, configuration: setup)
        page.navigationDelegate = self
        page.uiDelegate = self
        page.autoresizingMask = [.width, .height]
        page.isHidden = true                            // until the page is there, the window shows its own plain background
        let holder = NSView(frame: frame)
        holder.addSubview(page)
        window.contentView = holder

        if checking {
            // drawn, so that a picture can be taken, but not seen and not in anyone's way
            window.alphaValue = 0
            window.ignoresMouseEvents = true
            window.orderBack(nil)
        } else {
            window.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
        }
    }

    // MARK: what the page may ask for

    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage,
                               replyHandler reply: @escaping (Any?, String?) -> Void) {
        // only bonsai's own page, in the window itself, is answered
        guard message.frameInfo.isMainFrame, let from = message.frameInfo.request.url, isHome(from),
              let body = message.body as? [String: Any], let what = body["do"] as? String else {
            reply(nil, "not understood")
            return
        }
        receive(what, body, reply)
    }

    private func receive(_ what: String, _ body: [String: Any], _ reply: @escaping (Any?, String?) -> Void) {
        switch what {
        case "ping":                        // is this the app's own window, which, and how far in its three lights reach
            reply(["window": version, "lightsEnd": lightsEnd()], nil)
        case "drag":                        // the mouse went down on the bar across the top of the page: the window follows it
            if let pressed, NSEvent.pressedMouseButtons & 1 == 1 { window.performDrag(with: pressed) }
            reply(nil, nil)
        case "zoom":                        // a double click on that bar, as on any title bar
            window.performZoom(nil)
            reply(nil, nil)
        case "dropped":                     // the paths of what was just dropped on the window
            reply(page.dropped, nil)
            page.dropped = []
        case "choose":                      // a file or a folder, chosen in a sheet on the window
            let panel = NSOpenPanel()
            let folder = body["kind"] as? String == "folder"
            panel.canChooseDirectories = folder
            panel.canChooseFiles = !folder
            panel.allowsMultipleSelection = false
            panel.message = body["prompt"] as? String ?? ""
            panel.prompt = "Choose"
            panel.beginSheetModal(for: window) { answer in
                if answer == .OK, let chosen = panel.url?.path { reply(chosen, nil) } else { reply(NSNull(), nil) }
            }
        case "stopped":                     // bonsai was shut down from the page: the app has nothing left to show
            reply(nil, nil)
            endedByItself = true
            NSApp.terminate(nil)
        default:
            reply(nil, "bonsai's window does not know \"\(what)\"")
        }
    }

    /// Where the last of the window's three lights ends, from the window's left edge. The page keeps that room free.
    private func lightsEnd() -> Int {
        guard let last = window.standardWindowButton(.zoomButton), let holder = last.superview else { return 72 }
        return Int(holder.convert(last.frame, to: nil).maxX.rounded())
    }

    // MARK: the page, and only the page

    private func isHome(_ url: URL) -> Bool {
        guard let home else { return false }
        return url.scheme == home.scheme && url.host == home.host && url.port == home.port
    }

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction, decisionHandler decide: @escaping (WKNavigationActionPolicy) -> Void) {
        guard let url = action.request.url else { decide(.cancel); return }
        if isHome(url) { decide(.allow); return }
        if url.scheme == "https" || url.scheme == "http" { NSWorkspace.shared.open(url) }      // a link out of the app: the browser's
        decide(.cancel)
    }

    func webView(_ webView: WKWebView, createWebViewWith configuration: WKWebViewConfiguration, for action: WKNavigationAction,
                 windowFeatures: WKWindowFeatures) -> WKWebView? {
        if let url = action.request.url, !isHome(url), url.scheme == "https" || url.scheme == "http" { NSWorkspace.shared.open(url) }
        return nil
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        page.isHidden = false
        window.makeFirstResponder(page)         // what is typed goes to the page from the start
        if let png = told.check {
            DispatchQueue.main.asyncAfter(deadline: .now() + 2.5) { [weak self] in self?.check(png) }
        }
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        // bonsai has said where its page is a moment before it answers there: try again a few times
        tries += 1
        guard let home, tries <= 20, !leaving else {
            if !leaving { fail("bonsai's page could not be opened: \(error.localizedDescription)") }
            return
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.25) { [weak self] in self?.page.load(URLRequest(url: home)) }
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        if let home { page.load(URLRequest(url: home)) }       // the page's own process ended: bonsai still runs, so it is opened again
    }

    // MARK: leaving

    private func bonsaiEnded(_ status: Int32) {
        if leaving { return }
        if home == nil {
            fail("bonsai ended before it had started (exit code \(status)). This is what it said:\n\n\(bonsai.said)")
            return
        }
        if !endedByItself && status != 0 && !checking {
            // not Shut down in the page, and not an orderly end: say what bonsai said last before the window goes
            let alert = NSAlert()
            alert.alertStyle = .warning
            alert.messageText = "bonsai has ended unexpectedly"
            alert.informativeText = String(bonsai.said.suffix(1200))
            alert.runModal()
        }
        endedByItself = true                // Shut down in the page, or an end from elsewhere
        NSApp.terminate(nil)
    }

    private func fail(_ text: String) {
        if checking { report(["error": text]); return }
        leaving = true
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = "bonsai could not be opened"
        alert.informativeText = String(text.suffix(1800))
        alert.runModal()
        bonsai.stop { NSApp.terminate(nil) }
    }

    func windowShouldClose(_ sender: NSWindow) -> Bool {
        NSApp.terminate(nil)                // closing the window ends the app; the answer comes from applicationShouldTerminate
        return false
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        if leaving || endedByItself || checking || home == nil {
            leaving = true
            return bonsai.running ? waitForTheEnd() : .terminateNow
        }
        // Is a reply being written, or a run going on? The page knows. If it does not answer, it is taken as no.
        var asked = false
        let decide: (String) -> Void = { [weak self] busy in
            guard let self, !asked else { return }
            asked = true
            self.confirm(busy)
        }
        page.evaluateJavaScript("(() => { try { const l = Sim.live(); return l.generating ? 'reply' : (l.run && l.run.running) ? 'run' : ''; } catch (e) { return ''; } })()") { value, _ in
            decide(value as? String ?? "")
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 2) { decide("") }
        return .terminateLater
    }

    private func waitForTheEnd() -> NSApplication.TerminateReply {
        window.orderOut(nil)
        // a bonsai that was shut down from the page is ending by itself, and is not to be interrupted in that
        bonsai.stop(ask: !endedByItself) { NSApp.reply(toApplicationShouldTerminate: true) }
        return .terminateLater
    }

    private func confirm(_ busy: String) {
        if !busy.isEmpty {
            let alert = NSAlert()
            alert.messageText = busy == "run" ? "A run is going on. Quit bonsai anyway?" : "A reply is being written. Quit bonsai anyway?"
            alert.informativeText = busy == "run" ? "The run is stopped. What it had done up to here is kept."
                                                  : "The reply is stopped. What was written up to here is kept."
            alert.addButton(withTitle: "Quit")
            alert.addButton(withTitle: "Cancel")
            if alert.runModal() != .alertFirstButtonReturn { NSApp.reply(toApplicationShouldTerminate: false); return }
        }
        if bonsai.attached {
            // this program did not start the bonsai it shows: leaving it alone is the careful choice
            let alert = NSAlert()
            alert.messageText = "bonsai was running before this window opened."
            alert.informativeText = "It can go on running, with the model loaded, or be stopped as well."
            alert.addButton(withTitle: "Leave It Running")
            alert.addButton(withTitle: "Stop It")
            if alert.runModal() == .alertSecondButtonReturn {
                leaving = true
                window.orderOut(nil)
                page.evaluateJavaScript("Sim.quit(() => {})") { _, _ in
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.6) { NSApp.reply(toApplicationShouldTerminate: true) }
                }
                return
            }
        }
        leaving = true
        window.orderOut(nil)
        bonsai.stop { NSApp.reply(toApplicationShouldTerminate: true) }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    // MARK: the menu

    /// The few things every app's menu has. No key here is one the page uses, so those reach the page.
    private func menu() -> NSMenu {
        let bar = NSMenu()
        func add(_ title: String, _ items: [NSMenuItem]) {
            let item = NSMenuItem(title: title, action: nil, keyEquivalent: "")
            item.submenu = NSMenu(title: title)
            items.forEach { item.submenu?.addItem($0) }
            bar.addItem(item)
        }
        func entry(_ title: String, _ action: Selector?, _ key: String = "", _ with: NSEvent.ModifierFlags = .command) -> NSMenuItem {
            let item = NSMenuItem(title: title, action: action, keyEquivalent: key)
            item.keyEquivalentModifierMask = with
            return item
        }
        add("bonsai", [entry("About bonsai", #selector(NSApplication.orderFrontStandardAboutPanel(_:))), .separator(),
                       entry("Hide bonsai", #selector(NSApplication.hide(_:)), "h"),
                       entry("Hide Others", #selector(NSApplication.hideOtherApplications(_:)), "h", [.command, .option]),
                       entry("Show All", #selector(NSApplication.unhideAllApplications(_:))), .separator(),
                       entry("Quit bonsai", #selector(NSApplication.terminate(_:)), "q")])
        add("Edit", [entry("Undo", Selector(("undo:")), "z"), entry("Redo", Selector(("redo:")), "z", [.command, .shift]), .separator(),
                     entry("Cut", #selector(NSText.cut(_:)), "x"), entry("Copy", #selector(NSText.copy(_:)), "c"),
                     entry("Paste", #selector(NSText.paste(_:)), "v"), entry("Select All", #selector(NSText.selectAll(_:)), "a")])
        add("View", [entry("Reload", #selector(reload), "r"), .separator(),
                     entry("Enter Full Screen", #selector(NSWindow.toggleFullScreen(_:)), "f", [.command, .control])])
        add("Window", [entry("Minimize", #selector(NSWindow.performMiniaturize(_:)), "m"), entry("Zoom", #selector(NSWindow.performZoom(_:))),
                       .separator(), entry("Close", #selector(NSWindow.performClose(_:)), "w")])
        return bar
    }

    @objc private func reload() {
        if let home { page.load(URLRequest(url: home)) }
    }

    // MARK: the check (app/check.sh)

    /// Ask the page what it shows in this window, measure where the window's three lights end, take a picture, and report.
    private func check(_ png: String) {
        let question = """
        const ping = await window.webkit.messageHandlers.bonsai.postMessage({ do: 'ping' });
        const odd = await window.webkit.messageHandlers.bonsai.postMessage({ do: 'no such thing' }).then(() => 'answered', () => 'refused');
        const name = document.querySelector('#sidebar .wordmark') || document.querySelector('.boot .wordmark');
        const lights = document.querySelector('#sidebar .titlebar .lights');
        const key = document.querySelector('.side-new kbd');
        return {
          title: document.title, agent: navigator.userAgent, ping: ping, unknownRequest: odd,
          live: !!(window.Sim && Sim.LIVE), own: !!(window.Sim && Sim.OWN), ownMark: document.documentElement.dataset.own || null,
          boot: window.bonsai ? bonsai.state.boot : null,
          status: (document.querySelector('.status .what') || {}).textContent || null,
          nameBegins: name ? Math.round(name.getBoundingClientRect().left) : null,
          lightsKeepRoom: lights ? getComputedStyle(lights).display + ' ' + getComputedStyle(lights).visibility : null,
          newKey: key ? key.textContent : null,
          lightsRoom: lights ? Math.round(lights.getBoundingClientRect().width) : null,
          width: window.innerWidth, height: window.innerHeight, hidden: document.hidden,
        };
        """
        page.callAsyncJavaScript(question, arguments: [:], in: nil, in: .page) { [weak self] result in
            guard let self else { return }
            var found: [String: Any] = [:]
            switch result {
            case .success(let value): found = value as? [String: Any] ?? ["error": "the page gave no answer"]
            case .failure(let error): found = ["error": "\(error)"]
            }
            found["lightsEnd"] = self.lightsEnd()
            found["barHeight"] = Int((self.window.frame.height - self.window.contentLayoutRect.height).rounded())
            if let first = self.window.standardWindowButton(.closeButton), let holder = first.superview {
                let at = holder.convert(first.frame, to: nil)
                found["lightsBegin"] = Int(at.minX.rounded())
                found["lightsCentre"] = Int((self.window.frame.height - at.midY).rounded())      // from the top of the window
            }
            // Which view a press of the mouse would reach at three places in the bar: it has to be the page,
            // or the page's own buttons up there could not be pressed.
            if let frame = self.window.contentView?.superview {
                let top = self.window.frame.height
                func reached(_ x: CGFloat, _ fromTop: CGFloat) -> String {
                    guard let view = frame.hitTest(NSPoint(x: x, y: top - fromTop)) else { return "nothing" }
                    return view === self.page || view.isDescendant(of: self.page) ? "the page" : String(describing: type(of: view))
                }
                found["pressReaches"] = ["in the bar at 300": reached(300, 26), "in the bar at 1200": reached(1200, 26),
                                         "on a light": reached(26, 26), "under the bar": reached(300, 120)]
            }
            self.page.takeSnapshot(with: nil) { image, _ in
                if let tiff = image?.tiffRepresentation, let bitmap = NSBitmapImageRep(data: tiff),
                   let data = bitmap.representation(using: .png, properties: [:]) {
                    found["picture"] = (try? data.write(to: URL(fileURLWithPath: png))) != nil ? png : "could not be written"
                    // how many colours the picture has, looked at in a grid: a page that was not drawn has one
                    var colours = Set<String>()
                    for x in stride(from: 4, to: bitmap.pixelsWide, by: max(1, bitmap.pixelsWide / 60)) {
                        for y in stride(from: 4, to: bitmap.pixelsHigh, by: max(1, bitmap.pixelsHigh / 40)) {
                            if let c = bitmap.colorAt(x: x, y: y) { colours.insert("\(Int(c.redComponent * 255)),\(Int(c.greenComponent * 255)),\(Int(c.blueComponent * 255))") }
                        }
                    }
                    found["pictureColours"] = colours.count
                }
                self.report(found)
            }
        }
    }

    private var reported = false
    private func report(_ found: [String: Any]) {
        if reported { return }
        reported = true
        let data = (try? JSONSerialization.data(withJSONObject: found, options: [.sortedKeys])) ?? Data("{}".utf8)
        print(String(data: data, encoding: .utf8) ?? "{}")
        fflush(stdout)
        leaving = true
        bonsai.stop { exit(found["error"] == nil ? 0 : 1) }
    }
}

@main
enum Main {
    @MainActor static func main() {
        let app = NSApplication.shared
        let delegate = App()
        app.delegate = delegate
        app.run()
    }
}
