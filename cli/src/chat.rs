//! The prompt: a task is typed, the run is shown as it goes, the change is shown, and a key says
//! whether it is written. One loop waits for the keyboard and the engine at once.

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use crate::editor::{Edit, Editor};
use crate::engine::Engine;
use crate::json::{obj, Json};
use crate::keys::{Decoder, Key};
use crate::once;
use crate::term::{self, Style};
use crate::view::{self, RunView};
use crate::{expanded, runs_table, said_here, Opts, Settings, MODELS, MODES, VERSION};

const DIFF_LINES: usize = 60;
const HISTORY_KEPT: usize = 300;
const COMMANDS: [&str; 19] = ["help", "ask", "code", "diff", "apply", "undo", "run", "runs", "mode", "model", "verbose", "fast", "cool", "test", "status",
                              "system", "box", "clear", "quit"];
const TRIED_LINES: usize = 60;

const HELP_BEFORE: &str = "Say what you want changed and press Enter. The model works on a copy of the folder inside the box \
and can run the tests there. You are shown the diff, and nothing is written without your yes. A question about the code is \
answered without changing anything, and talk is answered as talk: the model sorts what you type, and /ask and /code say it outright.";
const HELP_COMMANDS: [(&str, &str); 18] = [
    ("/ask question", "ask about the code: it is answered, and nothing is changed"),
    ("/code task", "a change to make, said outright: nothing is sorted first"),
    ("/diff [n]", "the last change again, all of it (n: a run of /runs)"),
    ("/apply [n]", "write the last change to the folder (n: a run of /runs)"),
    ("/undo", "take back the change that was written last"),
    ("/run command", "run a command in the box, on a copy of the folder as it is now: the program, the tests"),
    ("/runs", "the earlier runs in this folder"),
    ("/mode [name]", "what happens when a run has made a change: box (the default), ask, diff, no, yes. Shift-Tab goes through them"),
    ("/model [name]", "plain, adapter or abliterated"),
    ("/verbose", "show every turn in full: the code the model writes and all it prints (again: back to short)"),
    ("/fast, /cool", "the pace: flat out and hot, or in bursts with rests (the default)"),
    ("/test [command]", "how the tests are run in the box (/test default: as the config says)"),
    ("/status", "the folder, the model, the box"),
    ("/system", "the machine right now: memory, disk, battery, processor, graphics, power and heat"),
    ("/box [setup|check]", "the box: its state, building its image once, testing it"),
    ("/clear", "forget the session's earlier tasks and clear the screen"),
    ("/quit", "leave (Ctrl-D does too)"),
    ("!command", "run a command in your shell, in the project's folder"),
];
const HELP_TRY: &str = "When a change is shown, r runs a command in the box on a copy with that change laid over it, so it can be \
tried before it is written. What a command does in the box stays there.";
const HELP_AFTER: &str = "Enter sends. A backslash before Enter, or Alt-Enter, starts another line. Esc stops a run. \
Up and Down bring back what you typed before. A task is told of the session's last three tasks and what came of them, \
so \"now add a test for it\" is understood.";

/// A line of the history file as it was typed: "\n" there is a line break, "\\" a backslash. Read in one
/// pass, so that a backslash typed before an n ("split('\n')", kept as "split('\\n')") stays one.
fn history_line(kept: &str) -> String {
    let mut out = String::with_capacity(kept.len());
    let mut chars = kept.chars();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            out.push(ch);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('\\') => out.push('\\'),
            Some(other) => {
                out.push('\\');                 // never written so: kept as it stands
                out.push(other);
            }
            None => out.push('\\'),
        }
    }
    out
}

/// A sentence in which the commands it names are not broken across two lines.
fn whole_commands(text: &str) -> String {
    ["/box setup", "/box check", "!bonsai stop", "docker desktop start", "brew install llama.cpp"].iter()
        .fold(text.to_string(), |text, command| text.replace(command, &view::unbroken(command)))
}

#[derive(PartialEq)]
enum State {
    Prompt,
    Running,
    /// A change is on the screen and a key says whether it is written.
    Asking,
    /// A request is with the engine and its answer is the next thing to show.
    Waiting,
    /// A change is on the screen and the command to try it with is being typed.
    RunLine,
    /// A command is running in the box.
    Trying,
}

#[derive(PartialEq)]
enum Then {
    Nothing,
    ShowDiff,
    AskToWrite,
}

struct Chat {
    engine: Engine,
    style: Style,
    set: Settings,
    hello: Json,
    editor: Editor,
    decoder: Decoder,
    view: RunView,
    state: State,
    out: String,
    redraw: bool,
    done: bool,
    code: i32,
    source: Option<Json>,
    source_problem: String,
    boxed: Option<Json>,
    box_asked: bool,
    /// The newest run of the session that was saved: what /diff and /apply mean without a number.
    last: Option<Json>,
    /// The run whose change is being asked about.
    asked: Option<Json>,
    /// Runs written in this session, the newest last: what /undo takes back.
    written: Vec<String>,
    listed: Vec<Json>,
    then: Then,
    stopping: bool,
    cancelled: Option<Instant>,
    history_file: Option<PathBuf>,
    model_loaded: bool,
    first_task: Option<String>,
    /// The command that was run in the box last: offered again the next time.
    last_command: String,
    /// Every turn in full, or in short.
    verbose: bool,
    /// How the machine was when it was last asked.
    system: Option<Json>,
    /// /system asked for it: the answer is shown in lines of its own.
    system_asked: bool,
    /// How many lines the head takes, while nothing else has been written under it: it can be drawn again in its place.
    head_lines: Option<usize>,
    /// What happens when a run has made a change: one of MODES.
    mode: String,
    /// What the mode "box" runs, if not the tests' command.
    box_command: Option<String>,
    /// The question was just answered with y or n: the rest of "yes" or "no", and the Enter after it,
    /// are typed out of habit and are not the beginning of a task. Until when they are taken for that.
    answer_rest: Option<(&'static str, Instant)>,
}

pub fn run(opts: Opts) -> Result<i32, String> {
    let style = Style::detect(1, opts.color);
    let (mut engine, hello) = crate::start()?;
    engine.send(&obj(vec![("cmd", "source".into()), ("path", opts.set.dir.as_str().into())]));
    engine.send(&obj(vec![("cmd", "box".into())]));
    engine.send(&obj(vec![("cmd", "system".into())]));
    let columns = term::size().0;
    let mut chat = Chat {
        engine, style, set: opts.set.clone(), hello, editor: Editor::default(), decoder: Decoder::default(),
        view: RunView::new(style, columns, true, true), state: State::Prompt, out: String::new(), redraw: true, done: false,
        code: 0, source: None, source_problem: String::new(), boxed: None, box_asked: false, last: None, asked: None,
        written: Vec::new(), listed: Vec::new(), then: Then::Nothing, stopping: false, cancelled: None, history_file: None,
        model_loaded: false, first_task: opts.task.clone(), last_command: String::new(),
        mode: opts.mode_name.clone(), box_command: None, verbose: opts.verbose, system: None, system_asked: false, head_lines: None,
        answer_rest: None,
    };
    chat.load_history();
    // The head is drawn at once, with what is known. What the folder holds, how the machine is and
    // whether the box can be used come a moment later, and are written into it where it stands.
    let head = chat.head();
    chat.head_lines = Some(head.matches('\n').count());
    chat.out.push_str(&head);
    chat.under();
    term::raw_on();
    let code = chat.go();
    term::raw_off();
    Ok(code)
}

impl Chat {
    fn columns(&self) -> usize {
        term::size().0
    }

    // ------------------------------------------------------------------ what is said at the start

    fn source_line(&self) -> String {
        match &self.source {
            Some(source) => {
                let left = source.get("leftOut").int();
                let files = source.get("files").int();
                let holds = format!("· {} file{}, {} characters{}", term::counted(files), if files == 1 { "" } else { "s" },
                                    term::counted(source.get("chars").int()),
                                    if left > 0 { format!(", {} left out", term::counted(left)) } else { String::new() });
                let room = self.columns().saturating_sub(term::width(&holds) + 4).max(12);
                format!("  {} {}\n", self.style.bold(&view::short_path(&term::clean(source.get("path").str()), room)), self.style.dim(&holds))
            }
            None if !self.source_problem.is_empty() => self.warning(&self.source_problem),
            None => {
                let room = self.columns().saturating_sub(26).max(12);
                format!("  {} {}\n", self.style.bold(&view::short_path(&crate::tilde(&self.set.dir), room)), self.style.dim("· reading the folder…"))
            }
        }
    }

    fn model_line(&self) -> String {
        let style = self.style;
        view::painted(&format!("{} · {} pace · tests: {} · mode: {}", self.model_name(), if self.set.fast { "fast" } else { "cool" },
                               term::clean(&self.tests()), self.mode),
                      "  ", self.columns(), |t| style.dim(t))
    }

    /// The mode in a sentence.
    fn mode_said(&self) -> String {
        let what = MODES.iter().find(|(name, _)| *name == self.mode).map(|(_, what)| *what).unwrap_or("");
        match (&self.box_command, self.mode.as_str()) {
            (Some(command), "box") => format!("mode {}: {what}. What is run: {}", self.mode, term::clean(command)),
            (None, "box") => format!("mode {}: {what}. What is run: the tests' command ({})", self.mode, term::clean(&self.tests())),
            _ => format!("mode {}: {what}", self.mode),
        }
    }

    fn tests(&self) -> String {
        self.set.test.clone().unwrap_or_else(|| self.hello.get("test_command").str().to_string())
    }

    /// A run has made a change, and it is on the screen. What happens next is the mode's to say.
    fn decide(&mut self, event: Json) {
        let id = event.get("run").get("id").str().to_string();
        self.asked = Some(event.clone());
        match self.mode.as_str() {
            "box" => {
                let command = self.box_command.clone().unwrap_or_else(|| self.tests());
                let text = self.dim(&format!("In the box first, on a copy with this change: {} (/mode changes this)", term::clean(&command)));
                self.out.push_str(&format!("\n{text}"));
                let offered = std::mem::take(&mut self.last_command);
                self.try_it(&command, Some(id));
                self.last_command = offered;       // what r offers stays what was typed, not what the mode ran
            }
            "diff" => {
                let (text, _) = view::diff_lines(event.get("result").get("diff").str(), &self.style, self.columns(), 0);
                if text.lines().count() > DIFF_LINES {
                    self.out.push_str(&format!("\n{}{text}", self.dim("The whole diff:")));
                }
                self.ask();
            }
            "yes" => {
                let text = self.dim("mode yes: written without asking. /undo takes it back.");
                self.out.push_str(&format!("\n{text}"));
                self.engine.send(&obj(vec![("cmd", "apply".into()), ("id", id.into())]));
                self.state = State::Waiting;
            }
            "no" => {
                let text = self.dim("mode no: not written. /apply writes it, /diff shows it again.");
                self.out.push_str(&format!("\n{text}\n"));
                self.asked = None;
                self.back_to_prompt();
            }
            _ => self.ask(),
        }
    }

    fn set_mode(&mut self, rest: &str) {
        let (name, command) = match rest.split_once(char::is_whitespace) {
            Some((name, command)) => (name, command.trim()),
            None => (rest, ""),
        };
        if name.is_empty() {
            let mut text = self.prose(&format!("Now: {}.", self.mode_said()));
            for (mode, what) in MODES {
                let said = view::wrapped(what, &" ".repeat(10), self.columns());
                text.push_str(&format!("  {}{}", self.style.bold(&format!("{mode:<8}")), &said[10.min(said.len())..]));
            }
            text.push_str(&self.dim("/mode NAME changes it, and so does Shift-Tab. /mode box COMMAND says what is run in the box."));
            self.say(&format!("{text}\n"));
            return;
        }
        if !MODES.iter().any(|(mode, _)| *mode == name) {
            let text = self.prose(&format!("The mode is one of: {}.", MODES.map(|(mode, _)| mode).join(", ")));
            self.say(&format!("{text}\n"));
            return;
        }
        self.mode = name.to_string();
        if name == "box" && !command.is_empty() {
            self.box_command = if command == "default" { None } else { Some(command.to_string()) };
        }
        let text = self.prose(&format!("{}.", self.mode_said()));
        self.say(&format!("{text}\n"));
    }

    /// Prose, broken at words to the terminal's width.
    fn prose(&self, text: &str) -> String {
        view::wrapped(text, "  ", self.columns())
    }

    /// A message in lines of its own, broken at words, and an empty line after it.
    fn tell(&mut self, text: &str) {
        let text = self.prose(text);
        self.say(&format!("{text}\n"));
    }

    fn dim(&self, text: &str) -> String {
        let style = self.style;
        view::painted(text, "  ", self.columns(), |t| style.dim(t))
    }

    fn warning(&self, text: &str) -> String {
        let style = self.style;
        view::painted(&format!("! {}", whole_commands(text)), "  ", self.columns(), |t| style.yellow(t))
    }

    /// What stands in the way of a run before one is tried: a missing program or file.
    fn missing(&self) -> Vec<String> {
        let mut out = Vec::new();
        if !self.hello.get("llama_server").yes() {
            out.push("llama-server is not installed. Get it with: brew install llama.cpp".to_string());
        }
        if !self.hello.get("model").get("present").yes() {
            out.push(format!("The model file is not there: {}. Put it there, or name another in {} under [model] path.",
                             term::clean(self.hello.get("model").get("path").str()), term::clean(self.hello.get("config").str())));
        }
        out
    }

    fn box_problem(&self) -> Option<String> {
        let state = self.boxed.as_ref()?;
        if state.get("ready").yes() {
            return None;
        }
        Some(said_here(&term::clean(state.get("why").str()), true))
    }

    /// What a session begins with: bonsai's tree, and beside it the folder, the model and the mode.
    fn head(&self) -> String {
        let (columns, rows) = term::size();
        let style = self.style;
        let width = columns.max(24) - 1;                     // one column short of the terminal's, as the line that is typed
        let mut out = String::from("\n");
        if columns < 78 || rows < 24 {
            // no room for the tree: the same in lines
            out.push_str(&format!(" {} {}\n\n", style.bold(&style.leaf("bonsai")), style.dim(&format!("cli v{VERSION}"))));
            out.push_str(&format!("{}{}", self.source_line(), self.model_line()));
            out.push_str(&self.dim("Nothing is written without your yes."));
        } else {
            let room = width - view::TREE_WIDTH - 4;         // beside the tree: two spaces, the tree, two spaces
            let (folder, holds) = match &self.source {
                Some(source) => {
                    let (files, left) = (source.get("files").int(), source.get("leftOut").int());
                    (term::clean(source.get("path").str()),
                     format!("· {} file{}, {} characters{}", term::counted(files), if files == 1 { "" } else { "s" },
                             term::counted(source.get("chars").int()), if left > 0 { format!(", {} left out", term::counted(left)) } else { String::new() }))
                }
                None if !self.source_problem.is_empty() => (crate::tilde(&self.set.dir), "· it cannot be read: see below".to_string()),
                None => (crate::tilde(&self.set.dir), "· reading the folder…".to_string()),
            };
            let line = |text: &str, paint: u8| {
                let text = term::cut(text, room);
                match paint { 1 => style.bold(&text), 2 => style.dim(&text), _ => text }
            };
            // the tree is the name; beside it "cli" in the tree's squares, and after its last line the version
            let mut beside = view::cli(&style);
            beside[1].push_str(&format!("  {}", style.dim(&format!("v{VERSION}"))));
            // the folder and what it holds, on one line: the folder is shortened first
            let folder = view::short_path(&folder, room.saturating_sub(term::width(&holds) + 1).max(12));
            let holds = term::cut(&holds, room.saturating_sub(term::width(&folder) + 1));
            beside.extend([
                String::new(),
                format!("{} {}", style.bold(&folder), style.dim(&holds)),
                line(&format!("{} · mode {}", self.model_name(), self.mode), 2),
                String::new(),
            ]);
            // the machine, as it was when the session began (/system asks again)
            match &self.system {
                Some(system) => {
                    for (label, text, level) in view::system_rows(system, false).into_iter().take(6) {
                        let text = term::cut(&text, room.saturating_sub(9));
                        let text = match level { 2 => style.red(&text), 1 => style.yellow(&text), _ => text };
                        beside.push(format!("{}{text}", style.leaf(&format!("{label:<9}"))));
                    }
                }
                None => beside.push(line("looking at the machine…", 2)),
            }
            beside.resize(12, String::new());                    // as many lines as the tree is high
            for (tree, text) in view::tree(&style).iter().zip(beside) {
                out.push_str(&format!("  {tree}  {text}\n"));
            }
        }
        let problems: Vec<String> = self.missing().into_iter().chain(self.box_problem())
            .chain(Some(self.source_problem.clone()).filter(|p| !p.is_empty() && columns >= 78 && rows >= 24)).collect();
        if !problems.is_empty() {
            out.push('\n');
        }
        for problem in problems {
            out.push_str(&self.warning(&problem));
        }
        out.push('\n');
        out
    }

    /// The mode in a few words, for where there is one line for it.
    fn mode_short(&self) -> &'static str {
        match self.mode.as_str() {
            "box" => "a change is run in the box first, then you are asked",
            "ask" => "a change is shown and you are asked",
            "diff" => "the whole diff is shown and you are asked",
            "no" => "changes are kept, not written",
            _ => "changes are written without asking",
        }
    }

    fn model_name(&self) -> String {
        let name = match self.set.model.as_str() {
            "adapter" => format!("{} with the trained adapter", self.hello.get("model").get("name").str()),
            "abliterated" => format!("{} (abliterated)", self.hello.get("abliterated").get("name").str()),
            _ => self.hello.get("model").get("name").str().to_string(),
        };
        term::clean(&name.trim_end_matches(".gguf").replace(".gguf ", " "))
    }

    /// What stands under the line that is typed: the mode, and how it is changed.
    fn under(&mut self) {
        let style = self.style;
        let room = self.columns().max(24) - 1;
        if self.state == State::RunLine {
            self.editor.placeholder = String::new();
            self.editor.under = style.dim(&term::cut("  enter runs it in the box · esc goes back", room));
            return;
        }
        self.editor.placeholder = "say what you want changed, or /help for command list".to_string();
        let short = self.mode_short();
        let mark = format!("⏵⏵ mode {}", self.mode);        // at the left edge, under the mark of the line that is typed
        let rest = term::cut(&format!(": {short}"), room.saturating_sub(term::width(&mark)));
        let tail = "  ·  shift+tab changes it";
        let tail = if term::width(&mark) + term::width(&rest) + term::width(tail) <= room { tail } else { "" };
        let painted = if self.mode == "yes" { style.yellow(&mark) } else { style.leaf(&mark) };
        self.editor.under = format!("{painted}{}{}", style.dim(&rest), style.dim(tail));
    }

    // ------------------------------------------------------------------ history

    fn load_history(&mut self) {
        let path = expanded(self.hello.get("home").str()).join("code-history");
        if let Ok(text) = std::fs::read_to_string(&path) {
            let lines: Vec<&str> = text.lines().filter(|l| !l.is_empty()).collect();
            let from = lines.len().saturating_sub(HISTORY_KEPT);
            self.editor.history = lines[from..].iter().map(|l| history_line(l)).collect();
        }
        self.history_file = Some(path);
    }

    fn keep(&mut self, text: &str) {
        self.editor.remember(text);
        if let Some(path) = &self.history_file {
            if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                let _ = writeln!(file, "{}", text.replace('\\', "\\\\").replace('\n', "\\n"));
            }
        }
    }

    // ------------------------------------------------------------------ the screen

    /// Lines of their own. At the prompt they go above the line being typed, which is drawn again after them.
    fn say(&mut self, text: &str) {
        self.head_lines = None;
        if self.typing() {
            self.editor.hide(&mut self.out);
            self.redraw = true;
        }
        self.out.push_str(text);
    }

    /// A line is being typed, and is drawn again after whatever is said above it.
    fn typing(&self) -> bool {
        matches!(self.state, State::Prompt | State::RunLine)
    }

    /// Draw the head again where it stands, with what has come since. False if something else has been
    /// written under it meanwhile, or it no longer fits on the screen: then it is left as it is.
    fn head_again(&mut self) -> bool {
        let Some(lines) = self.head_lines else { return false };
        // the head's first row must still be on the screen, above the line that is typed, to be gone back to
        if self.state != State::Prompt || lines + self.editor.height().max(2) + 1 > term::size().1 {
            return false;
        }
        self.editor.hide(&mut self.out);
        self.out.push_str(&format!("\x1b[{lines}A\r\x1b[J"));
        let head = self.head();
        self.head_lines = Some(head.matches('\n').count());
        self.out.push_str(&head);
        self.redraw = true;
        true
    }

    /// The machine, in lines of its own.
    fn system_said(&self, system: &Json) -> String {
        let style = self.style;
        let room = self.columns().max(24).saturating_sub(12);
        let mut text = String::new();
        for (label, said, level) in view::system_rows(system, true) {
            let said = term::cut(&said, room);
            let said = match level { 2 => style.red(&said), 1 => style.yellow(&said), _ => said };
            text.push_str(&format!("  {}{said}\n", style.leaf(&format!("{label:<9}"))));
        }
        text.push_str(&self.dim(if system.get("measured").yes() {
            "Measured just now, with macmon."
        } else {
            "macmon is not installed, so this is only what the system says of itself. With it (brew install macmon): what is in use, the battery, heat and power."
        }));
        text
    }

    fn back_to_prompt(&mut self) {
        self.state = State::Prompt;
        self.redraw = true;
    }

    fn flush(&mut self) {
        if self.typing() && self.redraw && !self.done {
            self.under();
            let (columns, lines) = term::size();
            self.editor.draw(&mut self.out, columns, lines, &self.style);
            self.redraw = false;
        }
        if !self.out.is_empty() {
            term::put(&self.out);
            self.out.clear();
        }
    }

    // ------------------------------------------------------------------ the loop

    fn go(&mut self) -> i32 {
        if let Some(task) = self.first_task.take() {
            // The head is filled in before the task goes, which a moment later would leave it as it is: what the
            // folder holds and how the machine is come within a second, as a rule.
            let until = Instant::now() + Duration::from_millis(2500);
            while ((self.source.is_none() && self.source_problem.is_empty()) || self.system.is_none())
                && self.engine.alive && Instant::now() < until
            {
                self.flush();
                self.engine.wait(false, Duration::from_millis(50));
                for event in self.engine.events() {
                    self.event(event);
                }
            }
            self.submit(task);
        }
        let mut last_tick = Instant::now();
        let mut silent_reads = 0;
        // since when the keyboard has sent the beginning of a key and not the rest (an Escape, so far)
        let mut pending_since: Option<Instant> = None;
        while !self.done {
            self.flush();
            let patience = if self.decoder.pending() {
                Duration::from_millis(30)
            } else if matches!(self.state, State::Running | State::Trying | State::Waiting) {
                Duration::from_millis(100)
            } else {
                Duration::from_secs(30)
            };
            let keyboard = self.engine.wait(true, patience);
            if term::ENDED.load(Ordering::SeqCst) {
                break;
            }
            if term::RESIZED.swap(false, Ordering::SeqCst) {
                self.view.columns = self.columns();
                self.redraw = true;
            }
            for event in self.engine.events() {
                self.event(event);
            }
            if !self.engine.alive {
                self.editor.hide(&mut self.out);
                let mut out = String::new();
                self.view.end(&mut out);
                self.out.push_str(&out);
                let said = term::clean(&self.engine.complaint());
                self.out.push_str(&format!("{}\n{}\n", self.style.red("bonsai's engine stopped."), said));
                self.code = 1;
                break;
            }
            let mut keys = Vec::new();
            if keyboard {
                let mut bytes = [0u8; 4096];
                let n = unsafe { libc::read(0, bytes.as_mut_ptr() as *mut libc::c_void, bytes.len()) };
                if n > 0 {
                    silent_reads = 0;
                    self.decoder.feed(&bytes[..n as usize], &mut keys);
                } else {
                    silent_reads += 1;
                    if silent_reads > 3 {
                        break; // the terminal is gone
                    }
                }
            }
            // An Escape on its own is the Escape key once nothing has followed it for a moment. The wait above
            // also ends when the engine says something, which during a run is all the time: that is no moment.
            if !self.decoder.pending() {
                pending_since = None;
            } else if pending_since.get_or_insert_with(Instant::now).elapsed() >= Duration::from_millis(25) {
                self.decoder.flush(&mut keys);
                pending_since = None;
            }
            for key in keys {
                self.key(key);
            }
            if matches!(self.state, State::Running | State::Trying | State::Waiting) && last_tick.elapsed() >= Duration::from_millis(100) {
                last_tick = Instant::now();
                self.view.tick(&mut self.out);
            }
        }
        // leaving
        self.editor.hide(&mut self.out);
        let mut out = String::new();
        self.view.end(&mut out);
        self.out.push_str(&out);
        if self.model_loaded && self.engine.alive {
            let text = self.dim("The model is unloaded as bonsai leaves.");
            self.out.push_str(&text);
        }
        self.flush();
        term::raw_off();
        self.engine.quit(Duration::from_millis(1500));
        self.code
    }

    // ------------------------------------------------------------------ keys

    /// Whether a key is the rest of the word the question was just answered with ("no", "yes"), or the
    /// Enter after it. Such keys are dropped: sent at the prompt, "o" would be taken for a task.
    fn rest_of_answer(&mut self, key: &Key) -> bool {
        let Some((rest, until)) = self.answer_rest else { return false };
        if Instant::now() > until {
            self.answer_rest = None;
            return false;
        }
        match key {
            Key::Char(ch) if rest.starts_with(ch.to_ascii_lowercase()) => {
                self.answer_rest = Some((&rest[1..], Instant::now() + Duration::from_millis(800)));
                true
            }
            Key::Enter => {
                self.answer_rest = None;
                true
            }
            _ => {
                self.answer_rest = None;
                false
            }
        }
    }

    fn key(&mut self, key: Key) {
        if self.rest_of_answer(&key) {
            return;
        }
        match self.state {
            State::Prompt => self.prompt_key(key),
            State::RunLine => {
                self.redraw = true;
                match self.editor.key(key) {
                    Edit::Submit(typed) => {
                        let columns = self.columns();
                        self.editor.leave(&mut self.out, &typed, columns, &self.style);
                        self.editor.no_history = false;
                        let id = self.asked.as_ref().map(|e| e.get("run").get("id").str().to_string());
                        if typed.trim().is_empty() {
                            self.ask();
                        } else {
                            self.try_it(typed.trim(), id);
                        }
                    }
                    Edit::Esc | Edit::Cancel | Edit::End => {
                        self.editor.hide(&mut self.out);
                        self.editor.start_over("");
                        self.editor.no_history = false;
                        self.ask();
                    }
                    _ => {}
                }
            }
            State::Running | State::Trying => {
                if matches!(key, Key::Esc | Key::CtrlC) && !self.stopping {
                    self.stopping = true;
                    self.engine.send(&obj(vec![("cmd", "stop".into())]));
                    self.view.stopping(&mut self.out);
                }
            }
            State::Asking => match key {
                Key::Char('y') | Key::Char('Y') => {
                    self.answer_rest = Some(("es", Instant::now() + Duration::from_millis(1000)));
                    self.out.push_str("yes\n");
                    if let Some(id) = self.asked.as_ref().map(|e| e.get("run").get("id").str().to_string()) {
                        self.engine.send(&obj(vec![("cmd", "apply".into()), ("id", id.into())]));
                        self.state = State::Waiting;
                    } else {
                        self.back_to_prompt();
                    }
                }
                Key::Char('r') | Key::Char('R') => {
                    self.out.push_str("run\n");
                    let text = self.dim("What to run, on a copy with this change laid over it? Enter runs it, Esc goes back.");
                    self.out.push_str(&text);
                    let offered = if self.last_command.is_empty() {
                        self.set.test.clone().unwrap_or_else(|| self.hello.get("test_command").str().to_string())
                    } else {
                        self.last_command.clone()
                    };
                    self.editor.hint.clear();
                    self.editor.start_over(&offered);
                    self.editor.no_history = true;              // what was typed at the prompt are tasks, not commands
                    self.state = State::RunLine;
                    self.redraw = true;
                }
                Key::Char('d') | Key::Char('D') => {
                    self.out.push_str("diff\n");
                    if let Some(event) = self.asked.clone() {
                        self.whole_diff(&event);
                    }
                    self.ask();
                }
                Key::Char('n') | Key::Char('N') | Key::Enter | Key::Esc | Key::CtrlC | Key::CtrlD => {
                    if matches!(key, Key::Char(_)) {
                        self.answer_rest = Some(("o", Instant::now() + Duration::from_millis(1000)));
                    }
                    self.out.push_str("no\n");
                    let text = self.dim("Not written. /apply writes it later, /diff shows it again.");
                    self.out.push_str(&format!("{text}\n"));
                    self.asked = None;
                    self.back_to_prompt();
                }
                _ => {}
            },
            State::Waiting => {
                if matches!(key, Key::Esc | Key::CtrlC) {
                    self.then = Then::Nothing;
                    self.view.end(&mut self.out);
                    self.back_to_prompt(); // the answer is shown above the prompt when it comes
                }
            }
        }
    }

    fn prompt_key(&mut self, key: Key) {
        let outcome = self.editor.key(key);
        self.redraw = true;
        match outcome {
            Edit::Changed => {
                self.cancelled = None;
                self.hint();
            }
            Edit::Submit(text) => self.submit(text),
            Edit::Cancel => {
                if self.cancelled.map(|at| at.elapsed() < Duration::from_secs(2)).unwrap_or(false) {
                    self.done = true;
                } else {
                    self.cancelled = Some(Instant::now());
                    self.editor.hint = "Ctrl-C again to leave".to_string();
                }
            }
            Edit::End => self.done = true,
            Edit::Tab => self.complete(),
            Edit::BackTab => {
                let at = MODES.iter().position(|(name, _)| *name == self.mode).unwrap_or(0);
                self.mode = MODES[(at + 1) % MODES.len()].0.to_string();
                self.editor.hint.clear();                   // the line under what is typed says the mode
            }
            Edit::Clear => {
                self.head_lines = None;
                self.out.push_str("\x1b[2J\x1b[H");
                self.editor.forget();
            }
            Edit::Esc => self.editor.hint.clear(),
        }
    }

    /// The commands that what is typed can still become.
    fn candidates(&self) -> Vec<&'static str> {
        let text = self.editor.text();
        match text.strip_prefix('/') {
            Some(typed) if !typed.contains(char::is_whitespace) => COMMANDS.iter().copied().filter(|c| c.starts_with(typed)).collect(),
            _ => Vec::new(),
        }
    }

    fn hint(&mut self) {
        let typed = self.editor.text();
        let found = self.candidates();
        self.editor.hint = if found.is_empty() || found.iter().any(|c| typed[1..] == **c) {
            String::new()
        } else {
            found.iter().map(|c| format!("/{c}")).collect::<Vec<_>>().join("  ")
        };
    }

    fn complete(&mut self) {
        let found = self.candidates();
        if found.is_empty() {
            return;
        }
        let mut common = found[0].to_string();
        for other in &found[1..] {
            while !other.starts_with(&common) {
                common.pop();
            }
        }
        let text = if found.len() == 1 { format!("/{common} ") } else { format!("/{common}") };
        self.editor.set(&text);
        self.hint();
    }

    // ------------------------------------------------------------------ what is typed

    fn submit(&mut self, typed: String) {
        self.head_lines = None;
        let columns = self.columns();
        self.editor.leave(&mut self.out, &typed, columns, &self.style);
        self.cancelled = None;
        let text = typed.trim().to_string();
        if text.is_empty() {
            return;
        }
        self.keep(&text);
        if let Some(command) = text.strip_prefix('/') {
            self.command(command);
        } else if let Some(line) = text.strip_prefix('!') {
            self.shell(line.trim());
        } else {
            self.start(&text, None);
        }
    }

    /// Send a message: a change, a question, or (with no kind) whatever the model takes it for.
    fn start(&mut self, task: &str, kind: Option<&str>) {
        self.engine.send(&self.set.run_request(task, kind));
        self.state = State::Running;
        self.stopping = false;
        self.view = RunView::new(self.style, self.columns(), true, true);
        self.view.verbose = self.verbose;
        self.view.set_status("Starting", &mut self.out);
    }

    /// Run a command in the box: on a copy of the folder, with the change of a run laid over it if one is named.
    fn try_it(&mut self, command: &str, id: Option<String>) {
        self.last_command = command.to_string();
        self.engine.send(&obj(vec![("cmd", "try".into()), ("path", self.set.dir.as_str().into()), ("command", command.into()),
                                   ("id", id.map(Json::from).unwrap_or(Json::Null))]));
        self.state = State::Trying;
        self.stopping = false;
        self.view = RunView::new(self.style, self.columns(), true, true);
        self.view.set_status("Starting", &mut self.out);
    }

    /// After a command in the box: back to the question it was asked from, or to the prompt.
    fn after_trying(&mut self) {
        if self.asked.is_some() {
            self.ask();
        } else {
            self.out.push('\n');
            self.back_to_prompt();
        }
    }

    fn shell(&mut self, line: &str) {
        if line.is_empty() {
            return;
        }
        self.flush_now();
        term::raw_off();
        let status = Command::new("sh").arg("-c").arg(line).current_dir(&self.set.dir).status();
        term::raw_on();
        term::INTERRUPTED.store(false, Ordering::SeqCst);
        match status {
            Ok(status) if status.success() => self.out.push('\n'),
            Ok(status) => self.out.push_str(&self.style.dim(&format!("  (ended with {})\n\n", status.code().map(|c| c.to_string()).unwrap_or_else(|| "a signal".to_string())))),
            Err(e) => self.out.push_str(&format!("  could not run it: {e}\n\n")),
        }
        // the folder may hold something else now
        self.engine.send(&obj(vec![("cmd", "source".into()), ("path", self.set.dir.as_str().into())]));
    }

    /// Put on the screen what is waiting, without drawing the prompt: another program is about to use the terminal.
    fn flush_now(&mut self) {
        self.editor.hide(&mut self.out);
        term::put(&self.out);
        self.out.clear();
    }

    fn command(&mut self, line: &str) {
        let (name, rest) = match line.split_once(char::is_whitespace) {
            Some((name, rest)) => (name, rest.trim()),
            None => (line, ""),
        };
        let style = self.style;
        match name {
            "help" | "?" => {
                let columns = self.columns();
                let mut text = format!("{}\n", self.prose(HELP_BEFORE));
                for (name, what) in HELP_COMMANDS {
                    // the name, then what it does, broken to the width with the name's column left free
                    let said = view::wrapped(what, &" ".repeat(22), columns);
                    text.push_str(&format!("  {}{}", style.bold(&format!("{name:<20}")), &said[22.min(said.len())..]));
                }
                text.push_str(&format!("\n{}\n{}", self.prose(HELP_TRY), self.prose(HELP_AFTER)));
                self.say(&format!("{text}\n"));
            }
            "quit" | "exit" | "q" => self.done = true,
            "clear" => {
                self.engine.send(&obj(vec![("cmd", "clear".into())]));
                let head = self.head();
                self.out.push_str("\x1b[2J\x1b[H");
                self.editor.forget();
                self.out.push_str(&head);
                self.head_lines = Some(head.matches('\n').count());
                self.redraw = true;
            }
            "fast" => {
                self.set.fast = true;
                let text = self.prose("The model runs flat out from now on: about three times quicker, and the machine gets hot. /cool goes back.");
                self.say(&format!("{text}\n"));
            }
            "cool" => {
                self.set.fast = false;
                let text = self.prose("The model works in bursts and rests in between, so the machine stays cool.");
                self.say(&format!("{text}\n"));
            }
            "mode" => self.set_mode(rest),
            "model" => self.model(rest),
            "test" => {
                match rest {
                    "" => {}
                    "default" => self.set.test = None,
                    command => self.set.test = Some(command.to_string()),
                }
                let now = self.set.test.clone().unwrap_or_else(|| format!("{} (from the config)", self.hello.get("test_command").str()));
                let text = self.prose(&format!("The tests are run in the box with: {}", term::clean(&now)));
                self.say(&format!("{text}\n"));
            }
            "run" => {
                if rest.is_empty() {
                    let text = self.prose("/run needs a command: /run pytest, or /run python3 main.py. It is run in the box, on a copy of \
the folder as it is now. To try a change before it is written, press r when the change is shown.");
                    self.say(&format!("{text}\n"));
                } else {
                    self.asked = None;
                    self.try_it(rest, None);
                }
            }
            "ask" | "code" => {
                if rest.is_empty() {
                    let text = self.prose(if name == "ask" { "/ask needs a question: /ask where is the config read?" }
                                          else { "/code needs a task: /code make page_count round up" });
                    self.say(&format!("{text}\n"));
                } else {
                    self.start(rest, Some(if name == "ask" { "question" } else { "change" }));
                }
            }
            "verbose" => {
                self.verbose = !self.verbose;
                let text = self.prose(if self.verbose {
                    "Every turn is shown in full from now on: the code the model writes and all it prints. /verbose again goes back."
                } else {
                    "A turn is shown in short from now on: what the model says, a line for what its code does, and the outcome."
                });
                self.say(&format!("{text}\n"));
            }
            "status" => self.status(),
            "system" => {
                self.system_asked = true;
                self.engine.send(&obj(vec![("cmd", "system".into())]));
                self.state = State::Waiting;
                self.view = RunView::new(self.style, self.columns(), true, false);
                self.view.set_status("Looking at the machine", &mut self.out);
            }
            "box" => match rest {
                "" => {
                    self.box_asked = true;
                    self.engine.send(&obj(vec![("cmd", "box".into())]));
                    self.state = State::Waiting;
                }
                "setup" | "check" => {
                    self.flush_now();
                    term::raw_off();
                    once::box_passed_through(rest);
                    term::raw_on();
                    term::INTERRUPTED.store(false, Ordering::SeqCst);
                    self.out.push('\n');
                    self.engine.send(&obj(vec![("cmd", "box".into())]));
                }
                _ => self.tell("/box takes setup or check, or nothing."),
            },
            "runs" => {
                self.engine.send(&obj(vec![("cmd", "runs".into()), ("path", self.set.dir.as_str().into())]));
                self.state = State::Waiting;
            }
            // the last change of the session: the newest run that made one, whatever was asked or said since
            "diff" => match self.picked(rest) {
                Ok(Some(id)) => self.show(id, Then::ShowDiff),
                Ok(None) => match self.last.clone() {
                    Some(event) => {
                        self.whole_diff(&event);
                        self.out.push('\n');
                    }
                    None => self.tell("There is no change yet in this session. /runs lists the earlier ones."),
                },
                Err(why) => self.tell(&why),
            },
            "apply" => match self.picked(rest) {
                Ok(Some(id)) => self.show(id, Then::AskToWrite),
                Ok(None) => match self.last.clone() {
                    Some(event) => {
                        let id = event.get("run").get("id").str().to_string();
                        if self.written.contains(&id) {
                            self.tell("That change is in the folder already. /undo takes it back.");
                        } else {
                            self.asked = Some(event);
                            self.engine.send(&obj(vec![("cmd", "apply".into()), ("id", id.into())]));
                            self.state = State::Waiting;
                        }
                    }
                    None => self.tell("There is no change yet in this session. /runs lists the earlier ones, /apply n writes one."),
                },
                Err(why) => self.tell(&why),
            },
            "undo" => match self.written.last().cloned() {
                Some(id) => {
                    self.engine.send(&obj(vec![("cmd", "undo".into()), ("id", id.into())]));
                    self.state = State::Waiting;
                }
                None => self.tell("Nothing was written in this session."),
            },
            other => self.tell(&format!("There is no /{}. /help lists the commands.", term::clean(other))),
        }
    }

    /// The run a number names, from the list /runs showed last. None if no number was given.
    fn picked(&self, rest: &str) -> Result<Option<String>, String> {
        if rest.is_empty() {
            return Ok(None);
        }
        let n: usize = rest.parse().map_err(|_| format!("{:?} is not a number of /runs.", term::clean(rest)))?;
        if self.listed.is_empty() {
            return Err("Use /runs first: the number is a line of its list.".to_string());
        }
        match self.listed.get(n.wrapping_sub(1)) {
            Some(run) => Ok(Some(run.get("id").str().to_string())),
            None => Err(format!("/runs listed {} run{}.", self.listed.len(), if self.listed.len() == 1 { "" } else { "s" })),
        }
    }

    fn show(&mut self, id: String, then: Then) {
        self.then = then;
        self.engine.send(&obj(vec![("cmd", "show".into()), ("id", id.into())]));
        self.state = State::Waiting;
    }

    fn model(&mut self, wanted: &str) {
        let there = |chat: &Chat, name: &str| name == "plain" || chat.hello.get(name).get("available").yes();
        if wanted.is_empty() {
            let others: Vec<String> = MODELS.iter().filter(|m| **m != self.set.model && there(self, m)).map(|m| m.to_string()).collect();
            let more = if others.is_empty() { "No other model file is there.".to_string() } else { format!("Also there: {}.", others.join(", ")) };
            let text = self.prose(&format!("The model is {}. {more}", self.set.model));
            self.say(&format!("{text}\n"));
        } else if !MODELS.contains(&wanted) {
            self.tell(&format!("The model is one of: {}.", MODELS.join(", ")));
        } else if !there(self, wanted) {
            let text = self.prose(&format!("There is no file for that. It is named in {} under [model] {wanted}.", term::clean(self.hello.get("config").str())));
            self.say(&format!("{text}\n"));
        } else {
            self.set.model = wanted.to_string();
            let note = match wanted {
                "adapter" => " It was trained for questions about long texts, not for changes to code.",
                "abliterated" => " Nothing about it is measured. The box and the diff stand between its code and this machine, as for the other.",
                _ => "",
            };
            let text = self.prose(&format!("The next task runs with the {wanted} model.{note}"));
            self.say(&format!("{text}\n"));
        }
    }

    fn status(&mut self) {
        let limits = self.hello.get("limits");
        let turns = self.set.turns.unwrap_or(limits.get("turns").int());
        let minutes = self.set.minutes.unwrap_or(limits.get("minutes").num());
        let mut text = format!("{}{}", self.source_line(), self.model_line());
        text.push_str(&self.dim(&format!("a run gets {turns} turns and {minutes} minutes at most")));
        let kept = format!("{}/changes", term::clean(self.hello.get("home").str()));
        text.push_str(&self.dim(&format!("runs are kept in {}", view::short_path(&kept, self.columns().saturating_sub(22).max(12)))));
        for problem in self.missing() {
            text.push_str(&self.warning(&problem));
        }
        self.say(&text);
        self.box_asked = true;
        self.engine.send(&obj(vec![("cmd", "box".into())]));
        self.state = State::Waiting;
    }

    // ------------------------------------------------------------------ a change

    fn ask(&mut self) {
        let folder = self.asked.as_ref().map(|e| term::clean(e.get("run").get("folder").str())).unwrap_or_default();
        let name = folder.trim_end_matches('/').rsplit('/').next().unwrap_or("").to_string();
        let style = self.style;
        let wide = self.columns() >= 92;
        let keys = if wide { "y yes · n no · d the whole diff · r run it in the box ›" } else { "y/n/d/r ›" };
        let room = self.columns().saturating_sub(term::width(keys) + 30).max(8);   // and room for the answer after it
        self.out.push_str(&format!("\n  {} {} ", style.bold(&format!("Write this to {}/?", term::cut(&name, room))), style.dim(keys)));
        self.state = State::Asking;
    }

    /// The whole diff: on the screen if it fits there, otherwise in the pager.
    fn whole_diff(&mut self, event: &Json) {
        let (columns, rows) = term::size();
        let (text, _) = view::diff_lines(event.get("result").get("diff").str(), &self.style, columns, 0);
        if text.lines().count() + 4 <= rows {
            self.say(&text);
            return;
        }
        self.flush_now();
        term::raw_off();
        let pager = std::env::var("PAGER").ok().filter(|p| !p.trim().is_empty()).unwrap_or_else(|| "less -R".to_string());
        let paged = Command::new("sh").arg("-c").arg(&pager).stdin(Stdio::piped()).spawn().and_then(|mut child| {
            if let Some(mut pipe) = child.stdin.take() {
                let _ = pipe.write_all(text.as_bytes());
            }
            child.wait()
        });
        term::raw_on();
        term::INTERRUPTED.store(false, Ordering::SeqCst);
        if paged.is_err() {
            self.out.push_str(&text);
        }
    }

    // ------------------------------------------------------------------ what the engine says

    fn event(&mut self, event: Json) {
        let style = self.style;
        match event.get("type").str() {
            "source" => {
                let late = self.source.is_none();
                self.source = Some(event.clone());
                self.source_problem.clear();
                if !self.head_again() && late && self.state == State::Prompt {
                    let line = self.source_line();
                    self.say(&format!("{line}\n"));
                }
            }
            "system" => {
                self.system = Some(event.clone());
                if self.system_asked {
                    self.system_asked = false;
                    self.view.end(&mut self.out);
                    let text = self.system_said(&event);
                    self.say(&format!("{text}\n"));
                    if self.state == State::Waiting {
                        self.back_to_prompt();
                    }
                } else {
                    self.head_again();
                }
            }
            "box" => {
                self.boxed = Some(event.clone());
                if self.box_asked {
                    self.box_asked = false;
                    let lines = once::box_shown(&event, &style, true);
                    let picture = view::picture(&self.set.dir, &style, self.columns());
                    self.say(&format!("{lines}\n{picture}\n"));
                    if self.state == State::Waiting {
                        self.back_to_prompt();
                    }
                } else if let Some(problem) = self.box_problem() {
                    if !self.head_again() {
                        let text = self.warning(&problem);
                        if matches!(self.state, State::Running | State::Trying) {
                            // in a line of its own above the line that says what is going on, not after it
                            self.view.line(text.trim_end_matches('\n'), &mut self.out);
                        } else {
                            self.say(&format!("{text}\n"));
                        }
                    }
                }
            }
            "model" => {
                self.model_loaded = false;
                if self.state == State::Prompt {
                    let text = self.dim("The model was unloaded after a while without a task. The next task loads it again.");
                    self.say(&format!("{text}\n"));
                }
            }
            "started" => {}
            "taken" => {
                self.model_loaded = true;
                if event.get("as").str() == "question" && self.state == State::Running {
                    let style = self.style;
                    let text = view::painted("Taken as a question: it is answered, and nothing is changed. (/code says it is a task.)",
                                             "  ", self.columns(), |t| style.dim(t));
                    self.view.line(text.trim_end_matches('\n'), &mut self.out);
                } else if event.get("as").str() == "chat" && self.state == State::Running {
                    // talk: nothing runs the code in the reply, so it is shown; and the reply stands apart from
                    // the line it answers, as a run's first turn does
                    self.view.talk = true;
                    self.view.line("", &mut self.out);
                }
            }
            "said" => {
                // talk, answered as talk: nothing was run and nothing can be written
                self.view.end(&mut self.out);
                if event.get("stopped").yes() {
                    let text = self.dim("Stopped.");
                    self.out.push_str(&text);
                }
                self.out.push('\n');
                if self.state == State::Running {
                    self.back_to_prompt();
                }
            }
            "phase" | "clock" if self.state == State::Trying => self.view.event(&event, &mut self.out),
            "tried" => {
                self.view.end(&mut self.out);
                let text = view::tried(&event, &style, self.columns(), TRIED_LINES);
                self.out.push_str(&text);
                if self.state == State::Trying {
                    self.after_trying();
                }
            }
            "phase" | "notice" | "turn" | "text" | "reply" | "sub" | "output" | "limit" | "clock" => {
                if self.state == State::Running {
                    if event.get("type").str() == "turn" {
                        self.model_loaded = true;
                    }
                    self.view.event(&event, &mut self.out);
                }
            }
            "result" => {
                self.view.end(&mut self.out);
                let shown = view::result(&event, &style, self.columns(), DIFF_LINES);
                // a last turn that showed nothing has written the empty line the result begins with
                let text = if self.view.bare() { shown.text.strip_prefix('\n').unwrap_or(&shown.text) } else { &shown.text };
                self.out.push_str(text);
                if shown.has_change {
                    self.last = Some(event.clone());         // what /diff and /apply mean: a question or talk since does not change it
                }
                if shown.has_change && event.get("result").get("stop").str() == "interrupted" {
                    // a change that was cut short is shown and kept, and is written only if it is asked for
                    let text = self.dim("Not written, because the run was stopped before it was done. /apply writes what there is.");
                    self.out.push_str(&format!("{text}\n"));
                    self.back_to_prompt();
                } else if shown.has_change {
                    self.decide(event);
                } else {
                    self.out.push('\n');
                    self.back_to_prompt();
                }
            }
            "run" => {
                let then = std::mem::replace(&mut self.then, Then::Nothing);
                if then == Then::Nothing {
                    return;
                }
                let has_diff = !event.get("result").get("diff").str().is_empty();
                if then == Then::ShowDiff {
                    if has_diff {
                        self.whole_diff(&event);
                        self.out.push('\n');
                    } else {
                        self.tell("That run changed nothing.");
                    }
                    self.back_to_prompt();
                    return;
                }
                // broken at words first, and painted after: a color is not counted as columns
                let task = self.prose(&format!("Task: {}", term::clean(event.get("run").get("question").str())));
                self.out.push_str(&format!("\n{}", task.replacen("Task:", &style.dim("Task:"), 1)));
                let shown = view::result(&event, &style, self.columns(), DIFF_LINES);
                self.out.push_str(&shown.text);
                if !shown.has_change {
                    self.out.push('\n');
                    self.back_to_prompt();
                } else if !event.get("result").get("applied").is_null() {
                    let text = self.prose("That change is written to the folder already.");
                    self.out.push_str(&format!("{text}\n"));
                    self.back_to_prompt();
                } else {
                    self.asked = Some(event);
                    self.ask();
                }
            }
            "applied" => {
                let id = event.get("id").str().to_string();
                let done: Vec<String> = event.get("done").arr().iter().map(|d| term::clean(d.str())).collect();
                self.written.retain(|w| *w != id);
                self.written.push(id);
                self.asked = None;
                let text = view::painted(&format!("✓ Written: {}", done.join(", ")), "  ", self.columns(), |t| style.green(t));
                self.say(&format!("{text}{}\n", self.dim("/undo takes it back.")));
                self.engine.send(&obj(vec![("cmd", "source".into()), ("path", self.set.dir.as_str().into())]));
                self.back_to_prompt();
            }
            "undone" => {
                let id = event.get("id").str().to_string();
                let done: Vec<String> = event.get("done").arr().iter().map(|d| term::clean(d.str())).collect();
                self.written.retain(|w| *w != id);
                let text = view::painted(&format!("✓ Taken back: {}", done.join(", ")), "  ", self.columns(), |t| style.green(t));
                self.say(&format!("{text}\n"));
                self.engine.send(&obj(vec![("cmd", "source".into()), ("path", self.set.dir.as_str().into())]));
                self.back_to_prompt();
            }
            "runs" => {
                self.listed = event.get("runs").arr().to_vec();
                let mut text = runs_table(&self.listed, &style, self.columns(), false);
                if !self.listed.is_empty() {
                    text.push_str(&self.dim("/diff n shows one of them, /apply n writes it to the folder."));
                }
                self.say(&format!("{text}\n"));
                self.back_to_prompt();
            }
            "refused" => {
                let what = event.get("cmd").str().to_string();
                let message = said_here(&term::clean(event.get("message").str()), true);
                if what == "source" {
                    self.source = None;
                    self.source_problem = message.clone();
                    if !self.head_again() {
                        let text = self.warning(&message);
                        self.say(&format!("{text}\n"));
                    }
                    return;
                }
                if what == "run" || what == "try" {
                    self.view.end(&mut self.out);
                }
                if what == "try" && self.state == State::Trying {
                    let mut text = view::painted(&whole_commands(&message), "  ", self.columns(), |t| style.red(t));
                    for problem in event.get("problems").arr() {
                        text.push_str(&view::wrapped(&term::clean(problem.str()), "    ", self.columns()));
                    }
                    self.out.push_str(&text);
                    self.after_trying();
                    return;
                }
                let mut text = view::painted(&whole_commands(&message), "  ", self.columns(), |t| style.red(t));
                for problem in event.get("problems").arr() {
                    text.push_str(&view::wrapped(&term::clean(problem.str()), "    ", self.columns()));
                }
                text.push('\n');
                if self.state == State::Prompt {
                    self.say(&text);
                } else {
                    self.out.push_str(&text);
                    self.asked = None;
                    self.then = Then::Nothing;
                    self.back_to_prompt();
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_was_typed_comes_back_from_the_history_file_as_it_was_typed() {
        for typed in ["split('\\n') misses the last line", "one\ntwo", "a \\\\ b", "ends with \\", "\\n\n\\"] {
            let kept = typed.replace('\\', "\\\\").replace('\n', "\\n");       // as keep() writes it
            assert!(!kept.contains('\n'));
            assert_eq!(history_line(&kept), typed, "{kept:?}");
        }
    }
}
