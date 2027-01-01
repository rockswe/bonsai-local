//! What is done without the prompt: one task (`-p`), the list of runs, writing an earlier run, the doctor, the box.

use std::io::{BufRead, Read};
use std::process::Command;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use crate::engine::{self, Engine};
use crate::json::{obj, Json};
use crate::term::{self, Style};
use crate::view::{self, RunView};
use crate::{runs_table, said_here, start as start_engine, tilde, Mode, Opts, VERSION};

const DIFF_LINES: usize = 120;
const FAREWELL: Duration = Duration::from_millis(1500);

fn refusal(event: &Json, style: &Style) -> String {
    let mut out = format!("{}\n", style.red(&said_here(&term::clean(event.get("message").str()), false)));
    for problem in event.get("problems").arr() {
        out.push_str(&format!("  {}\n", term::clean(problem.str())));
    }
    out
}

/// Ask at the keyboard, in the terminal's ordinary mode. Without a keyboard the answer is no.
fn yes(question: &str) -> bool {
    if !term::is_tty(0) {
        return false;
    }
    term::put_err(&format!("{question} [y/N] "));
    let mut line = String::new();
    if std::io::stdin().lock().read_line(&mut line).is_err() {
        return false;
    }
    matches!(line.trim().to_lowercase().as_str(), "y" | "yes")
}

/// Write a saved run's change to its folder and say what was done. The exit code.
fn write(engine: &mut Engine, id: &str, style: &Style, json: bool) -> i32 {
    engine.send(&obj(vec![("cmd", "apply".into()), ("id", id.into())]));
    match engine.until(&["applied", "refused"], Duration::from_secs(60), |_| {}) {
        Some(event) if json => {
            term::put(&format!("{}\n", event.line()));
            i32::from(event.get("type").str() != "applied")
        }
        Some(event) if event.get("type").str() == "applied" => {
            let done: Vec<String> = event.get("done").arr().iter().map(|d| term::clean(d.str())).collect();
            term::put_err(&format!("{} {}\n", style.green("✓ Written:"), done.join(", ")));
            0
        }
        Some(event) => {
            term::put_err(&format!("Not written. {}", refusal(&event, style)));
            1
        }
        None => {
            term::put_err("Not written: bonsai's engine did not answer.\n");
            1
        }
    }
}

// ---------------------------------------------------------------------- one task

pub fn print(opts: Opts) -> Result<i32, String> {
    let task = match &opts.task {
        Some(task) => task.clone(),
        None if !term::is_tty(0) => {
            let mut text = String::new();
            std::io::stdin().lock().read_to_string(&mut text).map_err(|e| format!("could not read the task: {e}"))?;
            text
        }
        None => String::new(),
    };
    if task.trim().is_empty() {
        return Err("bonsai -p needs a task: bonsai -p \"what to change\"".to_string());
    }
    let (mut engine, hello) = start_engine()?;
    let notes = Style::detect(2, opts.color);
    let shown = Style::detect(1, opts.color);
    let columns = term::size().0;
    engine.send(&opts.set.run_request(task.trim(), Some("change")));        // -p is a task: nothing is sorted
    let mut view = RunView::new(notes, columns, term::is_tty(2) && !opts.json, false);
    view.verbose = opts.verbose;
    let mut stopping: Option<Instant> = None;
    let mut last_tick = Instant::now();
    let result = 'run: loop {
        engine.wait(false, Duration::from_millis(100));
        if term::INTERRUPTED.swap(false, Ordering::SeqCst) || term::ENDED.load(Ordering::SeqCst) {
            match stopping {
                // a second Ctrl-C: leave at once, and the engine clears up behind
                Some(since) if since.elapsed() > Duration::from_millis(500) => {
                    let mut out = String::new();
                    view.end(&mut out);
                    term::put_err(&out);
                    engine.quit(Duration::from_millis(200));
                    return Ok(130);
                }
                Some(_) => {}
                None => {
                    engine.send(&obj(vec![("cmd", "stop".into())]));
                    stopping = Some(Instant::now());
                    let mut out = String::new();
                    view.stopping(&mut out);
                    term::put_err(&out);
                }
            }
        }
        let mut out = String::new();
        for event in engine.events() {
            if opts.json {
                term::put(&format!("{}\n", event.line()));
            }
            match event.get("type").str() {
                "result" => break 'run event,
                "refused" => {
                    view.end(&mut out);
                    term::put_err(&out);
                    if !opts.json {
                        term::put_err(&refusal(&event, &notes));
                    }
                    engine.quit(FAREWELL);
                    return Ok(1);
                }
                _ if opts.json => {}
                _ => view.event(&event, &mut out),
            }
        }
        if last_tick.elapsed() >= Duration::from_millis(100) {
            last_tick = Instant::now();
            view.tick(&mut out);
        }
        term::put_err(&out);
        if !engine.alive {
            let mut out = String::new();
            view.end(&mut out);
            term::put_err(&out);
            return Err(format!("bonsai's engine stopped.\n{}", term::clean(&engine.complaint())));
        }
    };
    let mut out = String::new();
    view.end(&mut out);
    term::put_err(&out);

    let stop = result.get("result").get("stop").str().to_string();
    let run = result.get("run");
    let id = run.get("id").str().to_string();
    let mut has_change = !result.get("result").get("diff").str().is_empty() && result.get("changes_read").yes() && !run.is_null();
    if !opts.json {
        let limit = if term::is_tty(1) { DIFF_LINES } else { 0 };
        let drawn = view::result(&result, &shown, columns, limit);
        has_change = drawn.has_change;
        // on one screen, a last turn that showed nothing has written the empty line the result begins with
        let one_screen = view.bare() && term::is_tty(1) && term::is_tty(2);
        term::put(if one_screen { drawn.text.strip_prefix('\n').unwrap_or(&drawn.text) } else { &drawn.text });
        if !run.is_null() {
            let mut kept = format!("saved: {}", term::clean(run.get("saved").str()));
            if !run.get("patch").is_null() {
                kept.push_str(&format!("\npatch: {}", term::clean(run.get("patch").str())));
            }
            term::put_err(&format!("{}\n", notes.dim(&kept)));
        }
    }
    let mode = if opts.yes { "yes" } else { opts.mode_name.as_str() };
    if has_change && stop != "interrupted" && opts.mode_name == "box" && !opts.json {
        box_first(&mut engine, &opts, &hello, &id, &notes)?;
    }
    let code = if stop == "interrupted" {
        130
    } else if !has_change {
        if run.is_null() { 1 } else { 2 }
    } else if mode == "no" {
        term::put_err(&format!("Not written (--mode no). To write it: bonsai apply {id}\n"));
        0
    } else if mode == "yes" || (!opts.json && term::is_tty(1) && yes(&format!("Write this to {}?", term::clean(run.get("folder").str())))) {
        write(&mut engine, &id, &notes, opts.json)
    } else {
        if !opts.json {
            term::put_err(&format!("Not written. To write it: bonsai apply {id}\n"));
        }
        0
    };
    engine.quit(FAREWELL);
    Ok(code)
}

// ---------------------------------------------------------------------- earlier runs

pub fn runs(opts: Opts) -> Result<i32, String> {
    let (mut engine, _) = start_engine()?;
    let style = Style::detect(1, opts.color);
    engine.send(&obj(vec![("cmd", "runs".into()), ("path", opts.set.dir.as_str().into())]));
    let listed = engine.until(&["runs", "refused"], Duration::from_secs(60), |_| {});
    engine.quit(FAREWELL);
    match listed {
        Some(event) if event.get("type").str() == "runs" => {
            let runs = event.get("runs").arr();
            term::put(&runs_table(runs, &style, term::size().0, true));
            if runs.iter().any(|r| r.get("files").int() > 0 && !r.get("applied").yes()) {
                term::put(&style.dim("  bonsai apply ID writes one of them to the folder.\n"));
            }
            Ok(0)
        }
        Some(event) => Err(refusal(&event, &style).trim_end().to_string()),
        None => Err("bonsai's engine did not answer.".to_string()),
    }
}

pub fn apply(opts: Opts) -> Result<i32, String> {
    let (mut engine, hello) = start_engine()?;
    let style = Style::detect(1, opts.color);
    let notes = Style::detect(2, opts.color);
    let named = match &opts.mode {
        Mode::Apply(id) => id.clone(),
        _ => None,
    };
    let id = match named {
        Some(id) => id,
        None => {
            engine.send(&obj(vec![("cmd", "runs".into()), ("path", opts.set.dir.as_str().into())]));
            let listed = engine.until(&["runs", "refused"], Duration::from_secs(60), |_| {});
            let newest = listed.as_ref().and_then(|event| {
                event.get("runs").arr().iter().find(|r| r.get("files").int() > 0 && !r.get("applied").yes()).map(|r| r.get("id").str().to_string())
            });
            match newest {
                Some(id) => id,
                None => {
                    engine.quit(FAREWELL);
                    term::put_err("There is no run in this folder whose change is not written yet. bonsai runs lists them.\n");
                    return Ok(2);
                }
            }
        }
    };
    engine.send(&obj(vec![("cmd", "show".into()), ("id", id.as_str().into())]));
    let code = match engine.until(&["run", "refused"], Duration::from_secs(60), |_| {}) {
        Some(event) if event.get("type").str() == "run" => {
            let limit = if term::is_tty(1) { DIFF_LINES } else { 0 };
            term::put(&format!("\n  {} {}\n", style.dim("Task:"), term::clean(event.get("run").get("question").str())));
            let drawn = view::result(&event, &style, term::size().0, limit);
            term::put(&drawn.text);
            if !drawn.has_change {
                2
            } else if !event.get("result").get("applied").is_null() {
                term::put_err("That change is written to the folder already.\n");
                0
            } else if {
                if opts.mode_name == "box" {
                    box_first(&mut engine, &opts, &hello, &id, &notes)?;
                }
                opts.yes || opts.mode_name == "yes" || yes(&format!("Write this to {}?", term::clean(event.get("run").get("folder").str())))
            } {
                write(&mut engine, &id, &notes, false)
            } else {
                term::put_err(if term::is_tty(0) { "Not written.\n" } else { "Not written: there is no keyboard to say yes at. Add --yes.\n" });
                3
            }
        }
        Some(event) => {
            term::put_err(&refusal(&event, &notes));
            1
        }
        None => {
            term::put_err("bonsai's engine did not answer.\n");
            1
        }
    };
    engine.quit(FAREWELL);
    Ok(code)
}

// ---------------------------------------------------------------------- the doctor and the box

fn box_lines(state: &Json, style: &Style, at_prompt: bool) -> (String, bool) {
    let mark = |ok: bool| if ok { style.green("✓") } else { style.red("✗") };
    let why = said_here(&term::clean(state.get("why").str()), at_prompt);
    let mut out = String::new();
    let (installed, running, ready) = (state.get("installed").yes(), state.get("running").yes(), state.get("ready").yes());
    let docker = if !installed {
        if why.is_empty() { "not installed".to_string() } else { why.clone() }
    } else if !running {
        if why.is_empty() { "not running".to_string() } else { why.clone() }
    } else {
        let version = term::clean(state.get("docker").str());
        if version.is_empty() { "running".to_string() } else { version }
    };
    out.push_str(&format!("  {} {:<20} {}\n", mark(installed && running), "Docker", docker));
    if installed && running {
        let detail = if ready {
            let mut text = format!("ready ({})", term::clean(state.get("image").str()));
            let (checks, failed) = (state.get("checks").int(), state.get("failed").int());
            if checks > 0 {
                text.push_str(&format!("; its last thorough test: {} of {checks} held", checks - failed));
            }
            text
        } else {
            why
        };
        out.push_str(&format!("  {} {:<20} {}\n", mark(ready), "the box", detail));
    }
    (out, ready)
}

/// What the box is, in a line or two. Used by `bonsai box`, the doctor, and the prompt's /status.
pub fn box_shown(state: &Json, style: &Style, at_prompt: bool) -> String {
    box_lines(state, style, at_prompt).0
}

pub fn doctor(opts: Opts) -> Result<i32, String> {
    let style = Style::detect(1, opts.color);
    let mark = |ok: bool| if ok { style.green("✓") } else { style.red("✗") };
    let extra = style.dim("·");
    term::put(&format!("\n  {} {:<20} bonsai {VERSION}\n", mark(true), "this program"));
    let (mut engine, hello) = match start_engine() {
        Ok(started) => started,
        Err(why) => {
            term::put(&format!("  {} {:<20} {}\n\n", mark(false), "bonsai itself", why.replace('\n', "\n                         ")));
            return Ok(1);
        }
    };
    let root = engine::root().map(|r| tilde(&r.to_string_lossy())).unwrap_or_else(|| "as Python finds it".to_string());
    term::put(&format!("  {} {:<20} bonsai {} ({root}), started as `{}`\n", mark(true), "bonsai itself",
                       term::clean(hello.get("version").str()), engine.started_as));
    let mut good = true;
    let server = hello.get("llama_server").yes();
    good &= server;
    term::put(&format!("  {} {:<20} {}\n", mark(server), "llama-server",
                       if server { "found" } else { "not installed. Get it with: brew install llama.cpp" }));
    let model = hello.get("model");
    let present = model.get("present").yes();
    good &= present;
    let config = term::clean(hello.get("config").str());
    term::put(&format!("  {} {:<20} {}\n", mark(present), "the model", if present {
        term::clean(model.get("path").str())
    } else {
        format!("not at {}. Put the file there, or name another in {config} under [model] path.", term::clean(model.get("path").str()))
    }));
    engine.send(&obj(vec![("cmd", "box".into())]));
    match engine.until(&["box"], Duration::from_secs(40), |_| {}) {
        Some(state) => {
            let (lines, ready) = box_lines(&state, &style, false);
            good &= ready;
            term::put(&lines);
        }
        None => {
            good = false;
            term::put(&format!("  {} {:<20} Docker did not answer.\n", mark(false), "Docker"));
        }
    }
    for (name, key) in [("the trained adapter", "adapter"), ("the second model", "abliterated")] {
        let there = hello.get(key);
        term::put(&format!("  {extra} {:<20} {}\n", name, if there.get("available").yes() {
            format!("{} (optional; --model {key})", term::clean(there.get("name").str()))
        } else {
            "not there (optional)".to_string()
        }));
    }
    term::put(&format!("  {extra} {:<20} {}\n\n", "kept in", term::clean(hello.get("home").str())));
    engine.quit(FAREWELL);
    term::put(if good { "  Everything bonsai needs is there.\n\n" } else { "  Something is missing: see the lines marked ✗.\n\n" });
    Ok(i32::from(!good))
}

/// `bonsai --box-setup` and `--box-check` are bonsai's own and say what they do themselves: they are run as they are.
pub fn box_passed_through(what: &str) -> i32 {
    passed_through(if what == "setup" { "--box-setup" } else { "--box-check" })
}

/// One of the options of `python3 -m bonsai`, run as it is, at this terminal.
pub fn passed_through(option: &str) -> i32 {
    let mut command = Command::new(engine::python());
    command.args(["-m", "bonsai", option]);
    engine::with_package(&mut command);
    match command.status() {
        Ok(status) => status.code().unwrap_or(1),
        Err(e) => {
            term::put_err(&format!("could not start {}: {e}\n", engine::python()));
            1
        }
    }
}

/// Have a command run in the box and wait for it, with the line that says what is going on. The event
/// that came: `tried`, or `refused`.
fn in_box(engine: &mut Engine, request: &Json, notes: &Style) -> Result<Json, String> {
    engine.send(request);
    let mut view = RunView::new(*notes, term::size().0, term::is_tty(2), false);
    let mut stopping = false;
    let mut last_tick = Instant::now();
    let event = 'wait: loop {
        engine.wait(false, Duration::from_millis(100));
        if (term::INTERRUPTED.swap(false, Ordering::SeqCst) || term::ENDED.load(Ordering::SeqCst)) && !stopping {
            stopping = true;
            engine.send(&obj(vec![("cmd", "stop".into())]));
        }
        let mut out = String::new();
        for event in engine.events() {
            match event.get("type").str() {
                "tried" | "refused" => break 'wait event,
                "phase" | "clock" => view.event(&event, &mut out),
                _ => {}
            }
        }
        if last_tick.elapsed() >= Duration::from_millis(100) {
            last_tick = Instant::now();
            view.tick(&mut out);
        }
        term::put_err(&out);
        if !engine.alive {
            return Err(format!("bonsai's engine stopped.\n{}", term::clean(&engine.complaint())));
        }
    };
    let mut out = String::new();
    view.end(&mut out);
    term::put_err(&out);
    Ok(event)
}

/// The mode "box", without the prompt: the change of a run is run in the box, on a copy, before the
/// question whether it is written. What is run is the tests' command. It is shown; it decides nothing.
fn box_first(engine: &mut Engine, opts: &Opts, hello: &Json, id: &str, notes: &Style) -> Result<(), String> {
    let command = opts.set.test.clone().unwrap_or_else(|| hello.get("test_command").str().to_string());
    term::put_err(&view::painted(&format!("In the box first, on a copy with this change: {command}"), "  ", term::size().0, |t| notes.dim(t)));
    let request = obj(vec![("cmd", "try".into()), ("path", opts.set.dir.as_str().into()), ("command", command.as_str().into()),
                           ("id", id.into())]);
    let event = in_box(engine, &request, notes)?;
    if event.get("type").str() == "refused" {
        term::put_err(&refusal(&event, notes));
    } else {
        term::put_err(&format!("{}\n", view::tried(&event, notes, term::size().0, 40)));
    }
    Ok(())
}

/// A command run in the box, on a copy of the folder. What it printed goes to the output, the rest to where notes go.
pub fn box_run(opts: Opts) -> Result<i32, String> {
    let command = match &opts.mode {
        Mode::BoxRun(command) => command.clone(),
        _ => String::new(),
    };
    let (mut engine, _) = start_engine()?;
    let notes = Style::detect(2, opts.color);
    let request = obj(vec![("cmd", "try".into()), ("path", opts.set.dir.as_str().into()), ("command", command.as_str().into()),
                           ("id", opts.change.clone().map(Json::from).unwrap_or(Json::Null)),
                           ("seconds", opts.set.minutes.map(|m| Json::from(m * 60.0)).unwrap_or(Json::Null))]);
    let event = in_box(&mut engine, &request, &notes)?;
    engine.quit(FAREWELL);
    if event.get("type").str() == "refused" {
        term::put_err(&refusal(&event, &notes));
        return Ok(1);
    }
    let printed = term::clean(event.get("output").str());
    term::put(&printed);
    if !printed.is_empty() && !printed.ends_with('\n') {
        term::put("\n");
    }
    let mut quiet = obj(vec![]);
    if let Json::Obj(pairs) = &event {
        quiet = Json::Obj(pairs.iter().filter(|(k, _)| k != "output").cloned().collect());   // it is on the screen already
    }
    term::put_err(&view::tried(&quiet, &notes, term::size().0, 0));
    Ok(if !event.get("error").str().is_empty() {
        1
    } else if event.get("stopped").yes() {
        130
    } else if event.get("timed_out").yes() {
        124
    } else {
        event.get("exit").int() as i32
    })
}

pub fn the_box(opts: Opts) -> Result<i32, String> {
    let what = match &opts.mode {
        Mode::Box(what) => what.clone(),
        _ => String::new(),
    };
    if !what.is_empty() {
        return Ok(box_passed_through(&what));
    }
    let style = Style::detect(1, opts.color);
    let (mut engine, _) = start_engine()?;
    engine.send(&obj(vec![("cmd", "box".into())]));
    let state = engine.until(&["box"], Duration::from_secs(40), |_| {});
    engine.quit(FAREWELL);
    match state {
        Some(state) => {
            let (lines, ready) = box_lines(&state, &style, false);
            term::put(&format!("\n{lines}\n{}\n", view::picture(&std::env::current_dir().map(|d| d.to_string_lossy().into_owned()).unwrap_or_default(),
                                                               &style, term::size().0)));
            if ready {
                term::put(&style.dim("  bonsai box check tries to break out of it and says what held (about 10 seconds).\n\n"));
            }
            Ok(i32::from(!ready))
        }
        None => Err("Docker did not answer.".to_string()),
    }
}
