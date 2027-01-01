//! `bonsai`: bonsai's coding agent at a prompt in the terminal.
//!
//! This program is the terminal and nothing else. The loop, the box that model-written code runs in
//! and the checks before a file is written are bonsai's own, in Python (bonsai/engine.py), started
//! from here and spoken to over a pipe.

mod chat;
mod editor;
mod engine;
mod json;
mod keys;
mod once;
mod term;
mod view;

use std::path::PathBuf;
use std::time::Duration;

use engine::Engine;
use json::{obj, Json};
use term::Style;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub const MODELS: [&str; 3] = ["plain", "adapter", "abliterated"];
/// What happens when a run has made a change: (the name, what it means).
pub const MODES: [(&str, &str); 5] = [
    ("box", "the change is run in the box first, on a copy, and then you are asked"),
    ("ask", "the change is shown and you are asked"),
    ("diff", "the whole diff is shown, however long, and you are asked"),
    ("no", "the change is shown and kept, and not written: /apply writes it"),
    ("yes", "the change is written without asking"),
];

const USAGE: &str = "\
bonsai: a coding agent that runs on this machine

  bonsai                  a prompt in the folder you are in. What you type may be a change to make, a question
                          about the code, or just talk: the model sorts it, and only a change changes anything
  bonsai \"task\"           ...that starts with this
  bonsai -p \"task\"        one task and no prompt: the change is shown, and written only with --yes
  bonsai runs             the earlier runs in this folder
  bonsai apply [ID]       write the change of an earlier run (without ID: the newest not yet written)
  bonsai doctor           what bonsai needs, and whether it is there
  bonsai box [setup|check]   the box that model-written code runs in: its state, building it, testing it
  bonsai box run COMMAND  run a command in the box, on a copy of the folder: the program, the tests.
                          Options go before `box`. With --change ID, that run's unwritten change is laid over the copy
  bonsai stop             stop a model server that a crashed session left behind

  -C, --dir PATH          the project's folder (default: the one you are in)
  -m, --model NAME        plain (the default), adapter or abliterated
      --fast              let the model run flat out: about three times quicker, and the machine gets hot
      --test COMMAND      how the tests are run in the box (default: from the config; pytest if nothing is set)
      --turns N           the most turns the model gets (default: from the config)
      --minutes N         stop after this long (default: from the config; for box run: 2)
      --change ID         with box run: try the change of this run, which is not written yet
      --mode NAME         what happens when a run has made a change: box (the default: it is run in the box
                          first, on a copy, and then you are asked), ask, diff, no (never written), yes (written
                          without asking). At the prompt, /mode and Shift-Tab change it
  -p, --print             no prompt: run the task, show the change
  -y, --yes               with -p or apply: write the change without asking
      --json              with -p: the run's events, one JSON object on a line
  -v, --verbose           show every turn in full: the code the model writes and all it prints (at the prompt: /verbose)
      --no-color          no colors
  -h, --help              this text
  -V, --version           the version

The model works on a copy of the folder inside a locked-down box and can run the tests there. You
are shown the diff, and nothing is written to the folder until you say yes.
";

/// The usage as the terminal can show it: as it is written where it fits, or where it is not shown on a
/// terminal; otherwise broken at words, with what each command and option does kept in its column.
fn usage(columns: usize) -> String {
    if USAGE.lines().all(|line| term::width(line) < columns) {
        return USAGE.to_string();
    }
    // the text in pieces: a command or an option, with its words and the column they begin at; or a paragraph
    let mut pieces: Vec<(Option<(String, usize)>, String)> = Vec::new();
    for line in USAGE.lines() {
        let words = line.trim();
        let indent = line.len() - line.trim_start().len();
        match pieces.last_mut() {
            // the words of the command above go on under them; a paragraph goes on in its next line
            Some((Some((_, at)), said)) if !words.is_empty() && indent >= *at => {
                said.push(' ');
                said.push_str(words);
                continue;
            }
            Some((None, said)) if !words.is_empty() && !said.is_empty() && indent == 0 => {
                said.push(' ');
                said.push_str(words);
                continue;
            }
            _ => {}
        }
        match line.trim_start().find("  ") {
            Some(gap) if indent > 0 => {
                let gap = indent + gap;
                let at = line.len() - line[gap..].trim_start().len();
                pieces.push((Some((line[..gap].to_string(), at)), line[at..].to_string()));
            }
            _ => pieces.push((None, words.to_string())),
        }
    }
    let mut out = String::new();
    for (name, words) in pieces {
        match name {
            Some((name, at)) => {
                let said = view::wrapped(&words, &" ".repeat(at), columns);
                out.push_str(&format!("{name:<at$}{}", &said[at.min(said.len())..]));
            }
            None if words.is_empty() => out.push('\n'),
            None => out.push_str(&view::wrapped(&words, "", columns)),
        }
    }
    out
}

/// What a run is started with. The prompt's commands change these as a session goes.
#[derive(Clone)]
pub struct Settings {
    pub dir: String,
    pub model: String,
    pub fast: bool,
    pub test: Option<String>,
    pub turns: Option<i64>,
    pub minutes: Option<f64>,
}

impl Settings {
    /// What is sent for a message. `kind` says what it is ("change", "question"); without it the model sorts it.
    pub fn run_request(&self, task: &str, kind: Option<&str>) -> Json {
        obj(vec![
            ("cmd", "run".into()),
            ("kind", kind.map(Json::from).unwrap_or(Json::Null)),
            ("path", self.dir.as_str().into()),
            ("task", task.into()),
            ("model", self.model.as_str().into()),
            ("pace", if self.fast { "fast" } else { "cool" }.into()),
            ("test", self.test.clone().map(Json::from).unwrap_or(Json::Null)),
            ("turns", self.turns.map(Json::from).unwrap_or(Json::Null)),
            ("minutes", self.minutes.map(Json::from).unwrap_or(Json::Null)),
        ])
    }
}

pub enum Mode {
    Chat,
    Print,
    Runs,
    Apply(Option<String>),
    Doctor,
    Box(String),
    BoxRun(String),
    Stop,
}

pub struct Opts {
    pub mode: Mode,
    pub set: Settings,
    pub change: Option<String>,
    pub mode_name: String,
    pub task: Option<String>,
    pub yes: bool,
    pub json: bool,
    pub color: bool,
    pub verbose: bool,
}

enum Parsed {
    Go(Opts),
    Say(String),
    Wrong(String),
}

fn parse(args: Vec<String>) -> Parsed {
    let mut opts = Opts {
        mode: Mode::Chat,
        set: Settings { dir: ".".to_string(), model: "plain".to_string(), fast: false, test: None, turns: None, minutes: None },
        change: None,
        mode_name: "box".to_string(),
        task: None,
        yes: false,
        json: false,
        color: true,
        verbose: false,
    };
    let mut words: Vec<String> = Vec::new();
    let mut print = false;
    let mut args = args.into_iter();
    let mut only_words = false;
    while let Some(arg) = args.next() {
        if only_words || !arg.starts_with('-') || arg == "-" {
            words.push(arg);
            if words.len() == 2 && words[0] == "box" && words[1] == "run" {
                only_words = true; // what follows is the command, with its own options
            }
            continue;
        }
        if arg == "--" {
            only_words = true;
            continue;
        }
        let (name, mut given) = match arg.split_once('=') {
            Some((name, value)) if name.starts_with("--") => (name.to_string(), Some(value.to_string())),
            _ => (arg.clone(), None),
        };
        let mut value = |what: &str| -> Result<String, String> {
            given.take().or_else(|| args.next()).ok_or(format!("{name} needs {what}"))
        };
        let outcome: Result<(), String> = (|| {
            match name.as_str() {
                "-p" | "--print" => print = true,
                "-y" | "--yes" => opts.yes = true,
                "--json" => opts.json = true,
                "-v" | "--verbose" => opts.verbose = true,
                "--fast" => opts.set.fast = true,
                "--no-color" => opts.color = false,
                "-h" | "--help" => return Err(String::new()),
                "-V" | "--version" => return Err("version".to_string()),
                "-C" | "--dir" => opts.set.dir = value("a folder")?,
                "-m" | "--model" => {
                    let model = value("a name")?;
                    if !MODELS.contains(&model.as_str()) {
                        return Err(format!("--model is one of: {}", MODELS.join(", ")));
                    }
                    opts.set.model = model;
                }
                "--test" => opts.set.test = Some(value("a command")?),
                "--change" => opts.change = Some(value("the ID of a run")?),
                "--mode" => {
                    let mode = value("a name")?;
                    if !MODES.iter().any(|(name, _)| *name == mode) {
                        return Err(format!("--mode is one of: {}", MODES.map(|(name, _)| name).join(", ")));
                    }
                    opts.mode_name = mode;
                }
                "--turns" => {
                    let n = value("a number")?;
                    opts.set.turns = Some(n.parse::<i64>().ok().filter(|n| *n > 0).ok_or(format!("--turns takes a whole number, not {n:?}"))?);
                }
                "--minutes" => {
                    let n = value("a number")?;
                    opts.set.minutes = Some(n.parse::<f64>().ok().filter(|n| *n > 0.0).ok_or(format!("--minutes takes a number, not {n:?}"))?);
                }
                other => return Err(format!("there is no option {other}")),
            }
            Ok(())
        })();
        match outcome {
            Ok(()) => {}
            Err(why) if why.is_empty() => return Parsed::Say(USAGE.to_string()),
            Err(why) if why == "version" => return Parsed::Say(format!("bonsai {VERSION}\n")),
            Err(why) => return Parsed::Wrong(why),
        }
    }
    match words.first().map(String::as_str) {
        Some("help") if words.len() == 1 => return Parsed::Say(USAGE.to_string()),
        Some("version") if words.len() == 1 => return Parsed::Say(format!("bonsai {VERSION}\n")),
        Some("runs") if words.len() == 1 => opts.mode = Mode::Runs,
        Some("doctor") if words.len() == 1 => opts.mode = Mode::Doctor,
        Some("stop") if words.len() == 1 => opts.mode = Mode::Stop,
        Some("apply") if words.len() <= 2 => opts.mode = Mode::Apply(words.get(1).cloned()),
        Some("box") if words.get(1).map(String::as_str) == Some("run") => {
            if words.len() == 2 {
                return Parsed::Wrong("bonsai box run needs a command: bonsai box run pytest".to_string());
            }
            // one word is a command line as it stands; several are a program and its arguments
            let command = if words.len() == 3 { words[2].clone() } else { words[2..].iter().map(|w| shell_word(w)).collect::<Vec<_>>().join(" ") };
            opts.mode = Mode::BoxRun(command);
        }
        Some("box") if words.len() <= 2 => {
            let what = words.get(1).cloned().unwrap_or_default();
            if !["", "setup", "check"].contains(&what.as_str()) {
                return Parsed::Wrong("bonsai box takes setup or check, or nothing".to_string());
            }
            opts.mode = Mode::Box(what);
        }
        Some(_) => opts.task = Some(words.join(" ")),
        None => {}
    }
    if print {
        if !matches!(opts.mode, Mode::Chat) {
            return Parsed::Wrong("-p goes with a task, not with a command".to_string());
        }
        opts.mode = Mode::Print;
    }
    Parsed::Go(opts)
}

/// A word as a shell takes it for one word.
fn shell_word(word: &str) -> String {
    let plain = !word.is_empty() && word.chars().all(|c| c.is_ascii_alphanumeric() || "-_./=:,@%+".contains(c));
    if plain { word.to_string() } else { format!("'{}'", word.replace('\'', "'\\''")) }
}

/// "~/x" with the home folder written out.
pub fn expanded(path: &str) -> PathBuf {
    match (path.strip_prefix("~/"), std::env::var_os("HOME")) {
        (Some(rest), Some(home)) => PathBuf::from(home).join(rest),
        _ if path == "~" => std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(path)),
        _ => PathBuf::from(path),
    }
}

/// A path with the home folder as "~".
pub fn tilde(path: &str) -> String {
    match std::env::var("HOME") {
        Ok(home) if !home.is_empty() && path == home => "~".to_string(),
        Ok(home) if !home.is_empty() && path.starts_with(&format!("{home}/")) => format!("~{}", &path[home.len()..]),
        _ => path.to_string(),
    }
}

/// What bonsai's own messages call its commands, as they are called here.
pub fn said_here(text: &str, at_prompt: bool) -> String {
    let (setup, stop) = if at_prompt { ("/box setup", "!bonsai stop") } else { ("bonsai box setup", "bonsai stop") };
    text.replace("bin/bonsai --box-setup", setup).replace("bin/bonsai --stop-server", stop)
}

/// Start the engine and wait until it says hello.
pub fn start() -> Result<(Engine, Json), String> {
    let mut engine = Engine::start()?;
    match engine.until(&["hello", "fatal"], Duration::from_secs(20), |_| {}) {
        Some(event) if event.get("type").str() == "hello" => Ok((engine, event)),
        Some(event) => Err(format!("bonsai could not start: {}", term::clean(event.get("message").str()))),
        None => {
            let said = engine.complaint();
            let mut why = format!("bonsai's engine did not start (`{}`).", engine.started_as);
            if !said.is_empty() {
                why.push_str(&format!("\n{}", term::clean(&said)));
            }
            if said.contains("No module named") || engine::root().is_none() {
                why.push_str("\nSet BONSAI_ROOT to the folder that holds bonsai's Python package (the one with bonsai/engine.py in it).");
            }
            Err(why)
        }
    }
}

/// The earlier runs as a list. With `ids` each is named by what `bonsai apply` takes; without, by its number in the list.
pub fn runs_table(runs: &[Json], style: &Style, columns: usize, ids: bool) -> String {
    if runs.is_empty() {
        return "  No runs yet in this folder.\n".to_string();
    }
    let mut out = String::new();
    for (i, run) in runs.iter().enumerate() {
        let name = if ids { run.get("id").str().to_string() } else { format!("{:>2}", i + 1) };
        let when = run.get("created_at").str().get(5..16).unwrap_or("").replace('T', " ");
        let files = run.get("files").int();
        let tail = if files > 0 {
            format!("{} file{} +{} −{}{}", files, if files == 1 { "" } else { "s" }, run.get("added").int(), run.get("removed").int(),
                    if run.get("applied").yes() { ", written" } else { "" })
        } else {
            match run.get("stop").str() {
                "answered" => "nothing changed".to_string(),
                "" => "did not finish".to_string(),
                other => other.to_string(),
            }
        };
        let used = 2 + term::width(&name) + 2 + when.len() + 2 + 2 + term::width(&tail);
        let room = columns.max(40).saturating_sub(used + 1).max(12);
        let task = term::cut(&term::clean(run.get("question").str()).replace('\n', " "), room);
        let pad = " ".repeat(room.saturating_sub(term::width(&task)));
        out.push_str(&format!("  {}  {}  {task}{pad}  {}\n", style.bold(&name), style.dim(&when), style.dim(&tail)));
    }
    out
}

fn main() {
    let opts = match parse(std::env::args().skip(1).collect()) {
        Parsed::Go(opts) => opts,
        Parsed::Say(text) => {
            let columns = if term::is_tty(1) { term::size().0 } else { usize::MAX };
            term::put(&if text == USAGE { usage(columns) } else { text });
            return;
        }
        Parsed::Wrong(why) => {
            term::put_err(&format!("bonsai: {why}\nbonsai --help lists what there is.\n"));
            std::process::exit(2);
        }
    };
    term::watch_signals();
    let code = match run(opts) {
        Ok(code) => code,
        Err(why) => {
            term::raw_off();
            term::put_err(&format!("{why}\n"));
            1
        }
    };
    term::raw_off();
    std::process::exit(code);
}

fn run(mut opts: Opts) -> Result<i32, String> {
    if !matches!(opts.mode, Mode::Doctor | Mode::Box(_) | Mode::Stop) {
        let dir = std::fs::canonicalize(expanded(&opts.set.dir)).map_err(|e| format!("{}: {e}", opts.set.dir))?;
        if !dir.is_dir() {
            return Err(format!("not a folder: {}", dir.display()));
        }
        opts.set.dir = dir.to_string_lossy().into_owned();
    }
    match opts.mode {
        Mode::Chat if term::is_tty(0) && term::is_tty(1) => chat::run(opts),
        Mode::Chat | Mode::Print => once::print(opts),
        Mode::Runs => once::runs(opts),
        Mode::Apply(_) => once::apply(opts),
        Mode::Doctor => once::doctor(opts),
        Mode::Box(_) => once::the_box(opts),
        Mode::BoxRun(_) => once::box_run(opts),
        Mode::Stop => Ok(once::passed_through("--stop-server")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parsed(args: &[&str]) -> Opts {
        match parse(args.iter().map(|a| a.to_string()).collect()) {
            Parsed::Go(opts) => opts,
            Parsed::Say(text) => panic!("said: {text}"),
            Parsed::Wrong(why) => panic!("wrong: {why}"),
        }
    }

    #[test]
    fn a_task_and_its_options() {
        let o = parsed(&["-p", "--model", "abliterated", "--fast", "--turns=8", "--minutes", "2.5", "-C", "/tmp", "fix", "the bug"]);
        assert!(matches!(o.mode, Mode::Print));
        assert_eq!(o.task.as_deref(), Some("fix the bug"));
        assert_eq!((o.set.model.as_str(), o.set.fast, o.set.turns, o.set.minutes, o.set.dir.as_str()), ("abliterated", true, Some(8), Some(2.5), "/tmp"));
        assert_eq!((o.mode_name.as_str(), parsed(&["--mode", "ask"]).mode_name.as_str()), ("box", "ask"));
        let o = parsed(&["--", "-p", "is a flag"]);
        assert!(matches!(o.mode, Mode::Chat));
        assert_eq!(o.task.as_deref(), Some("-p is a flag"));
    }

    #[test]
    fn commands_and_tasks_that_begin_like_one() {
        assert!(matches!(parsed(&["runs"]).mode, Mode::Runs));
        assert!(matches!(parsed(&["doctor"]).mode, Mode::Doctor));
        assert!(matches!(parsed(&["stop"]).mode, Mode::Stop));
        assert!(matches!(parsed(&["apply", "code-20261130-175009"]).mode, Mode::Apply(Some(id)) if id == "code-20261130-175009"));
        assert!(matches!(parsed(&["apply"]).mode, Mode::Apply(None)));
        assert!(matches!(parsed(&["box", "setup"]).mode, Mode::Box(what) if what == "setup"));
        assert!(matches!(parsed(&["box", "run", "pytest -q && echo ok"]).mode, Mode::BoxRun(c) if c == "pytest -q && echo ok"));
        assert!(matches!(parsed(&["box", "run", "python3", "-c", "print('a b')"]).mode, Mode::BoxRun(c) if c == r#"python3 -c 'print('\''a b'\'')'"#));
        let o = parsed(&["--change", "code-1", "-C", "/tmp", "box", "run", "pytest", "--help"]);
        assert!(matches!(&o.mode, Mode::BoxRun(c) if c == "pytest --help"));
        assert_eq!((o.change.as_deref(), o.set.dir.as_str()), (Some("code-1"), "/tmp"));
        let o = parsed(&["runs", "faster", "please"]);
        assert!(matches!(o.mode, Mode::Chat));
        assert_eq!(o.task.as_deref(), Some("runs faster please"));
    }

    #[test]
    fn what_is_wrong_is_said() {
        for bad in [vec!["--mode", "auto"], vec!["--model", "big"], vec!["--turns", "many"], vec!["--nope"], vec!["--dir"], vec!["-p", "runs"], vec!["box", "open"], vec!["box", "run"]] {
            assert!(matches!(parse(bad.iter().map(|a| a.to_string()).collect()), Parsed::Wrong(_)), "{bad:?}");
        }
        assert!(matches!(parse(vec!["--help".to_string()]), Parsed::Say(text) if text.contains("bonsai doctor")));
        assert!(matches!(parse(vec!["-V".to_string()]), Parsed::Say(text) if text.starts_with("bonsai ")));
    }

    #[test]
    fn the_usage_fits_the_terminal_it_is_shown_on() {
        assert_eq!(usage(usize::MAX), USAGE);                                  // where it fits, as it is written
        let words = |text: &str| text.split_whitespace().map(str::to_string).collect::<Vec<_>>();
        for columns in [60, 80, 100] {
            let text = usage(columns);
            assert!(text.lines().all(|line| term::width(line) < columns), "{columns}:\n{text}");
            assert_eq!(words(&text), words(USAGE), "{columns}: the same words, in the same order");
            assert!(text.contains("\n  bonsai box [setup|check]   the box ") && text.contains("\n      --fast              let the model"), "{text}");
        }
        let lines: Vec<String> = usage(80).lines().map(str::to_string).collect();
        let at = lines.iter().position(|l| l.starts_with("      --mode NAME")).unwrap();
        assert!(lines[at + 1].starts_with(&" ".repeat(26)) && !lines[at + 1].starts_with(&" ".repeat(27)), "{lines:?}");   // under its words
    }

    #[test]
    fn a_request_to_run_carries_the_settings() {
        let set = Settings { dir: "/p".to_string(), model: "plain".to_string(), fast: false, test: Some("pytest -q".to_string()), turns: None, minutes: Some(5.0) };
        assert!(set.run_request("hey", None).line().starts_with(r#"{"cmd":"run","kind":null,"#));
        assert_eq!(set.run_request("do it", Some("change")).line(),
                   r#"{"cmd":"run","kind":"change","path":"/p","task":"do it","model":"plain","pace":"cool","test":"pytest -q","turns":null,"minutes":5}"#);
    }

    #[test]
    fn the_list_of_runs() {
        let runs = Json::parse(r#"[{"id":"code-20261130-175010","created_at":"2026-11-30T17:50:10","question":"now add a test","stop":"answered","files":0,"added":0,"removed":0,"applied":false},
                                  {"id":"code-20261130-175009","created_at":"2026-11-30T17:50:09","question":"Add a notes file.","stop":"answered","files":1,"added":1,"removed":0,"applied":true}]"#).unwrap();
        let table = runs_table(runs.arr(), &Style::PLAIN, 80, false);
        let lines: Vec<&str> = table.lines().collect();
        assert!(lines[0].starts_with("   1  11-30 17:50  now add a test") && lines[0].ends_with("nothing changed"), "{table}");
        assert!(lines[1].starts_with("   2  11-30 17:50  Add a notes file.") && lines[1].ends_with("1 file +1 −0, written"), "{table}");
        assert!(runs_table(runs.arr(), &Style::PLAIN, 80, true).contains("  code-20261130-175009  "));
        assert_eq!(runs_table(&[], &Style::PLAIN, 80, false), "  No runs yet in this folder.\n");
    }

    #[test]
    fn paths_and_names_as_they_are_shown() {
        std::env::set_var("HOME", "/Users/someone");
        assert_eq!(tilde("/Users/someone/proj"), "~/proj");
        assert_eq!(tilde("/Users/someone-else/proj"), "/Users/someone-else/proj");
        assert_eq!(expanded("~/proj"), PathBuf::from("/Users/someone/proj"));
        assert_eq!(said_here("Build it once with: bin/bonsai --box-setup", true), "Build it once with: /box setup");
        assert_eq!(said_here("Build it once with: bin/bonsai --box-setup", false), "Build it once with: bonsai box setup");
    }
}
