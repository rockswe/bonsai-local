//! What a run looks like as it goes, and how it ended.
//!
//! The model's reply comes in pieces. What it says is shown as it comes, broken at words; the code
//! it wants run is set apart behind a line at the left; what the code printed in the box follows.
//! While nothing is being written, one line that is drawn over and over says what is going on.

use crate::json::Json;
use crate::term::{self, Style};

/// The mark of work going on: one square of the tree, going round its cell, in the tree's greens.
const SPINNER: [&str; 4] = ["▖", "▘", "▝", "▗"];
const SPINNER_TINTS: [term::Tint; 6] = [term::LEAF_3, term::LEAF_2, term::LEAF_1, term::LEAF_1, term::LEAF_2, term::LEAF_3];

/// The tree of bonsai's icon (gui/icon.svg, which bits.js writes): one letter for each of its squares.
/// a, b, c are the three greens of its leaves, w and x the two browns of its wood.
const TREE: [&str; 23] = [
    "..........aaa.............",
    ".........aaaaaaaaa........",
    ".........aaaaabaaab.......",
    ".......ababbbbbbbbbbbc....",
    "....aaaabbbbbbccccbccc....",
    "....babbbcbccbbcccccc.....",
    "....bbbcccccccccccccaa....",
    "....bccccccc.w..aaaaaaabb.",
    "..........wwxw..aaabbbbbcb",
    ".....aa......wx.bcbbcccbcc",
    "...aaaaaa.....wxccccccccc.",
    ".aaababbbb...wwww.........",
    "bbbbbbbbbc...wx...........",
    "cccbccccccc.ww...aaab.....",
    "......wwww.www..abbbbc....",
    "..........wwx..wccccccc...",
    "..........www.............",
    "..........www.............",
    "...........wwx............",
    "...........wwx............",
    "...........www............",
    "...........wwwxx..........",
    "........wwwxwwwwwx........",
];
pub const TREE_WIDTH: usize = 26;

/// "cli" in squares like the tree's: four rows of them, so two lines of the terminal. The tree
/// beside it is the name. A square takes its color from where it stands: the word goes through
/// term::RAINBOW from its upper left to its lower right, so that the I, one square wide, has more than one color.
const CLI: [&str; 4] = [
    "rrr.r...r",
    "r...r...r",
    "r...r...r",
    "rrr.rrr.r",
];

/// The tree as lines for the terminal, each TREE_WIDTH columns wide.
pub fn tree(style: &Style) -> Vec<String> {
    squares(&TREE, style, |letter, _, _| match letter {
        b'a' => Some(term::LEAF_1),
        b'b' => Some(term::LEAF_2),
        b'c' => Some(term::LEAF_3),
        b'w' => Some(term::WOOD_1),
        b'x' => Some(term::WOOD_2),
        _ => None,
    })
}

/// "cli" as lines for the terminal: two of them.
pub fn cli(style: &Style) -> Vec<String> {
    let last = (CLI[0].len() - 1 + CLI.len() - 1) as f32;       // the lower right: as many squares across as down
    squares(&CLI, style, |letter, at, row| (letter == b'r').then(|| term::rainbow((at + row) as f32 / last)))
}

/// Rows of squares as lines for the terminal. A character cell is twice as high as it is wide, so
/// one line holds two rows of squares: the upper half of a cell and the lower. `tint` says the
/// color of a square from its letter, its column and its row, or that there is none.
fn squares(grid: &[&str], style: &Style, tint: impl Fn(u8, usize, usize) -> Option<term::Tint>) -> Vec<String> {
    let width = grid[0].len();
    let empty = ".".repeat(width);
    let mut lines = Vec::new();
    for (line_at, pair) in grid.chunks(2).enumerate() {
        let (upper, lower) = (pair[0].as_bytes(), pair.get(1).copied().unwrap_or(&empty).as_bytes());
        let mut line = String::new();
        for at in 0..width {
            match (tint(upper[at], at, 2 * line_at), tint(lower[at], at, 2 * line_at + 1)) {
                (None, None) => line.push(' '),
                (Some(_), Some(_)) if !style.on => line.push('█'),
                (Some(_), None) if !style.on => line.push('▀'),
                (None, Some(_)) if !style.on => line.push('▄'),
                (Some(up), None) => line.push_str(&format!("\x1b[{}m▀\x1b[0m", style.code(up, false))),
                (None, Some(low)) => line.push_str(&format!("\x1b[{}m▄\x1b[0m", style.code(low, false))),
                (Some(up), Some(low)) if up == low => line.push_str(&format!("\x1b[{}m█\x1b[0m", style.code(up, false))),
                (Some(up), Some(low)) => line.push_str(&format!("\x1b[{};{}m▀\x1b[0m", style.code(up, false), style.code(low, true))),
            }
        }
        lines.push(line);
    }
    lines
}
const TEXT_INDENT: &str = "  ";
const CODE_GUTTER: &str = "  │ ";
pub const SKIPPED_SHOWN: usize = 20;

pub struct RunView {
    pub style: Style,
    pub columns: usize,
    /// Draw the line that says what is going on. Off where the output is not a terminal.
    pub live: bool,
    /// Say how a run is stopped from the keyboard.
    pub can_stop: bool,
    status: String,
    status_shown: bool,
    spin: usize,
    seconds: f64,
    rested: f64,
    // the reply as it comes
    fresh: bool,       // at the start of a line of the reply, with nothing of it shown yet
    hold: String,      // the beginning of that line, while it may still be a code fence
    in_code: bool,
    blank: bool,       // an empty line came; it is shown only if text follows
    col: usize,        // columns used on the terminal's current line (0: nothing on it)
    word: String,
    space: bool,
    wrote: bool,       // something of this turn's reply was shown
    /// Everything as it comes: each turn's number, the code the model writes, all of what it printed.
    /// Without it a turn is what the model says, one line for what its code does, and the outcome.
    pub verbose: bool,
    /// The reply is to talk: nothing runs its code, so the code is what it says, and is shown.
    pub talk: bool,
    code: String,      // the turn's code, kept and not shown, to say in a line what it does
    did: Did,          // what that code does, for how its output is shown
    turn: (i64, i64),  // which turn of how many
    heat: Option<i64>, // how hot the processor was when the last reply ended, in Celsius
    bare: bool,        // a turn began and its empty line is written, and nothing else of it yet
    stopping: bool,    // a stop was asked for: the line that says what is going on says so until the end
}

/// What a turn's code does, as far as its output is concerned.
#[derive(Clone, Copy, Default, PartialEq)]
struct Did {
    /// It only looked: read files, listed them, looked at the text. What that printed is the files' own text.
    only_looked: bool,
}

/// What a block of the model's code does, in a few words: "Read a.py, b.py · Ran the tests".
/// It is read off the names of the functions the code calls; the code itself is what /verbose shows.
pub fn code_in_words(code: &str) -> (String, bool) {
    const CALLS: [(&str, &str, bool); 9] = [
        ("read_file(", "Read", true), ("write_file(", "Wrote", true), ("replace_in_file(", "Edited", true),
        ("list_files(", "Listed the files", false), ("run_tests(", "Ran the tests", false),
        ("llm_query_batched(", "Asked the model about pieces of the text", false),
        ("llm_query(", "Asked the model about a piece of the text", false), ("search(", "Searched the text", false),
        ("answer[", "Gave its answer", false),
    ];
    let mut found: Vec<(usize, &str, Option<String>)> = Vec::new();
    for (call, verb, takes_path) in CALLS {
        let mut from = 0;
        while let Some(at) = code[from..].find(call) {
            let at = from + at;
            from = at + call.len();
            // a name that only ends like this one is another function
            if code[..at].chars().next_back().map(|c| c.is_alphanumeric() || c == '_' || c == '.').unwrap_or(false) {
                continue;
            }
            let path = if takes_path {
                let rest = code[from..].trim_start();
                match rest.chars().next() {
                    Some(quote @ ('\'' | '"')) => rest[1..].find(quote).map(|end| rest[1..1 + end].to_string()),
                    _ => None,
                }
            } else {
                None
            };
            found.push((at, verb, path));
        }
    }
    found.sort_by_key(|f| f.0);
    let mut parts: Vec<(&str, Vec<String>)> = Vec::new();
    for (_, verb, path) in found {
        match parts.iter_mut().find(|(v, _)| *v == verb) {
            Some((_, paths)) => {
                if let Some(path) = path.filter(|p| !paths.contains(p)) {
                    paths.push(path);
                }
            }
            None => parts.push((verb, path.into_iter().collect())),
        }
    }
    let lines = code.lines().filter(|l| !l.trim().is_empty()).count();
    if parts.is_empty() {
        let said = if code.contains("context") { "Looked at the files' text".to_string() }
                   else { format!("Ran {lines} line{} of code", if lines == 1 { "" } else { "s" }) };
        return (said, code.contains("context"));
    }
    let only_looked = parts.iter().all(|(verb, _)| matches!(*verb, "Read" | "Listed the files"));
    let said = parts.iter().map(|(verb, paths)| match (*verb, paths.len()) {
        (verb @ ("Read" | "Wrote" | "Edited"), 0) => format!("{verb} a file"),
        (verb, 0) => verb.to_string(),
        (verb, n) if n > 3 => format!("{verb} {} and {} more", paths[..2].iter().map(|p| short_path(&term::clean(p), 40)).collect::<Vec<_>>().join(", "), n - 2),
        (verb, _) => format!("{verb} {}", paths.iter().map(|p| short_path(&term::clean(p), 40)).collect::<Vec<_>>().join(", ")),
    }).collect::<Vec<_>>().join(" · ");
    (said, only_looked)
}

impl RunView {
    pub fn new(style: Style, columns: usize, live: bool, can_stop: bool) -> RunView {
        RunView { style, columns, live, can_stop, status: String::new(), status_shown: false, spin: 0, seconds: 0.0,
                  rested: 0.0, fresh: true, hold: String::new(), in_code: false, blank: false, col: 0, word: String::new(),
                  space: false, wrote: false, verbose: false, talk: false, code: String::new(), did: Did::default(), turn: (0, 0),
                  heat: None, bare: false, stopping: false }
    }

    fn room(&self) -> usize {
        self.columns.max(24) - 1
    }

    /// The model's code is kept to be said in a line, not shown: in short, and where something runs it.
    fn keeps_code(&self) -> bool {
        !self.verbose && !self.talk
    }

    /// The last turn showed nothing but the empty line before it: the turn that only gives the answer.
    /// What follows has an empty line of its own, and leaves that one out.
    pub fn bare(&self) -> bool {
        self.bare
    }

    // ------------------------------------------------------------------ the line that says what is going on

    pub fn set_status(&mut self, text: &str, out: &mut String) {
        if !self.stopping {
            self.status = text.to_string();
        }
        self.draw_status(out);
    }

    /// A stop was asked for. Until the run ends, the line says so, whatever else it is told meanwhile,
    /// and no longer says how to stop it.
    pub fn stopping(&mut self, out: &mut String) {
        self.stopping = true;
        self.can_stop = false;
        self.status = "Stopping".to_string();
        self.draw_status(out);
    }

    pub fn clear_status(&mut self, out: &mut String) {
        if self.status_shown {
            out.push_str("\r\x1b[2K");
            self.status_shown = false;
        }
    }

    fn draw_status(&mut self, out: &mut String) {
        if !self.live || self.col > 0 || self.status.is_empty() {
            return;
        }
        let mark = SPINNER[self.spin % SPINNER.len()];
        let doing = format!("{mark} {}…", self.status);
        // the notes, each with how much it is wanted: where they do not all fit, the least wanted are left out first,
        // and how to stop goes last
        let mut notes: Vec<(u8, String)> = Vec::new();
        if !self.verbose && self.turn.0 > 0 {
            notes.push((3, format!("turn {} of {}", self.turn.0, self.turn.1)));
        }
        if self.seconds >= 1.0 {
            notes.push((4, term::lasted(self.seconds)));
        }
        if self.rested >= 1.0 {
            notes.push((1, format!("{} of it resting, to stay cool", term::lasted(self.rested))));
        }
        if let Some(heat) = self.heat {
            notes.push((2, format!("{heat} °C")));
        }
        if self.can_stop {
            notes.push((5, "esc to stop".to_string()));
        }
        let said = |notes: &[(u8, String)]| {
            if notes.is_empty() { String::new() } else { format!(" ({})", notes.iter().map(|(_, n)| n.as_str()).collect::<Vec<_>>().join(" · ")) }
        };
        while notes.len() > 1 && term::width(&doing) + term::width(&said(&notes)) + TEXT_INDENT.len() > self.room() {
            let least = notes.iter().enumerate().min_by_key(|(_, (want, _))| *want).map(|(i, _)| i).unwrap_or(0);
            notes.remove(least);
        }
        let notes = said(&notes);
        out.push_str("\r\x1b[2K");
        if term::width(&doing) + term::width(&notes) + TEXT_INDENT.len() <= self.room() {
            // the square goes round every tick, and through the greens more slowly
            let tint = SPINNER_TINTS[(self.spin / 2) % SPINNER_TINTS.len()];
            out.push_str(&format!("{TEXT_INDENT}{} {}{}", self.style.tint(tint, mark), self.style.leaf(&format!("{}…", self.status)),
                                  self.style.dim(&notes)));
        } else {
            out.push_str(&self.style.dim(&term::cut(&format!("{TEXT_INDENT}{doing}{notes}"), self.room())));
        }
        self.status_shown = true;
    }

    /// A tenth of a second went by.
    pub fn tick(&mut self, out: &mut String) {
        if self.status_shown {
            self.spin += 1;
            self.draw_status(out);
        }
    }

    /// A whole line of its own, above the line that says what is going on.
    pub fn line(&mut self, text: &str, out: &mut String) {
        self.end_line(out);
        self.clear_status(out);
        self.bare = false;
        out.push_str(text);
        out.push('\n');
        self.draw_status(out);
    }

    // ------------------------------------------------------------------ the reply as it comes

    fn begin_line(&mut self, out: &mut String) {
        if self.col > 0 {
            return;
        }
        self.clear_status(out);
        self.bare = false;
        if self.blank {
            if self.wrote {
                out.push('\n');
            }
            self.blank = false;
        }
        if self.in_code {
            out.push_str(&self.style.dim(CODE_GUTTER));
            self.col = term::width(CODE_GUTTER);
        } else if !self.verbose && !self.wrote {
            out.push_str(&format!("{} ", self.style.leaf("●")));     // what a turn begins with
            self.col = TEXT_INDENT.len();
        } else {
            out.push_str(TEXT_INDENT);
            self.col = TEXT_INDENT.len();
        }
        self.wrote = true;
    }

    fn end_line(&mut self, out: &mut String) {
        self.flush_word(out);
        if self.col > 0 {
            out.push('\n');
            self.col = 0;
        }
        self.space = false;
    }

    fn flush_word(&mut self, out: &mut String) {
        if self.word.is_empty() {
            return;
        }
        let word = std::mem::take(&mut self.word);
        let w = term::width(&word);
        let room = self.room();
        if self.col > 0 && self.col + usize::from(self.space) + w > room {
            out.push('\n');
            self.col = 0;
            self.space = false;
        }
        let first = self.col == 0;
        self.begin_line(out);
        if self.space && !first {
            out.push(' ');
            self.col += 1;
        }
        self.space = false;
        for ch in word.chars() {
            let cw = term::char_width(ch);
            if self.col + cw > room {
                out.push('\n');
                self.col = 0;
                self.begin_line(out);
            }
            out.push(ch);
            self.col += cw;
        }
    }

    fn put_char(&mut self, ch: char, out: &mut String) {
        if self.in_code && self.keeps_code() {
            self.code.push(ch);                    // kept, and said in a line when the reply is over
        } else if self.in_code {
            let w = term::char_width(ch);
            if self.col > 0 && self.col + w > self.room() {
                out.push('\n');
                self.col = 0;
            }
            self.begin_line(out);
            out.push(ch);
            self.col += w;
        } else if ch == ' ' {
            self.flush_word(out);
            self.space = true;
        } else {
            self.word.push(ch);
        }
    }

    fn newline(&mut self, out: &mut String) {
        if self.fresh {
            let held = std::mem::take(&mut self.hold);
            if held.trim_start().starts_with("```") {
                self.end_line(out);
                self.in_code = !self.in_code;
                self.blank = false;
                return;
            }
            if self.in_code && self.keeps_code() {
                self.code.push_str(&held);
                self.code.push('\n');
                return;
            }
            if held.trim().is_empty() {
                if self.in_code {
                    self.begin_line(out); // an empty line of code is still a line of it
                    self.end_line(out);
                } else {
                    self.blank = true; // shown if text follows, and not before or after a block of code
                }
                return;
            }
            for ch in held.chars() {
                self.put_char(ch, out);
            }
        }
        if self.in_code && self.keeps_code() {
            self.code.push('\n');
        } else {
            self.end_line(out);
        }
        self.fresh = true;
    }

    /// A piece of the model's reply.
    pub fn text(&mut self, piece: &str, out: &mut String) {
        for ch in term::clean(piece).chars() {
            if ch == '\n' {
                self.newline(out);
                continue;
            }
            if self.fresh {
                self.hold.push(ch);
                let seen = self.hold.trim_start();
                if seen.is_empty() || "```".starts_with(seen) || seen.starts_with("```") {
                    continue; // still nothing, or a fence in the making, or a fence whose end is awaited
                }
                self.fresh = false;
                let held = std::mem::take(&mut self.hold);
                for held_ch in held.chars() {
                    self.put_char(held_ch, out);
                }
            } else {
                self.put_char(ch, out);
            }
        }
        if !self.in_code && !self.word.is_empty() && self.col + self.word.len() < self.room() / 2 {
            // a word in the making is shown at once while there is plainly room for it
            let word = std::mem::take(&mut self.word);
            let first = self.col == 0;
            self.begin_line(out);
            if self.space && !first {
                out.push(' ');
                self.col += 1;
            }
            self.space = false;
            out.push_str(&word);
            self.col += term::width(&word);
        }
    }

    /// The reply is over: what was held is shown, and a block left open is closed.
    fn end_reply(&mut self, out: &mut String) {
        if !self.hold.is_empty() || !self.fresh {
            self.newline(out);
        }
        self.end_line(out);
        self.fresh = true;
        self.in_code = false;
        self.blank = false;
        self.hold.clear();
    }

    // ------------------------------------------------------------------ the events of a run

    pub fn event(&mut self, event: &Json, out: &mut String) {
        let style = self.style;
        match event.get("type").str() {
            "phase" => {
                let text = term::clean(event.get("text").str());
                self.set_status(&text, out);
                if !self.live {
                    out.push_str(&format!("{TEXT_INDENT}{text}…\n"));
                }
            }
            "notice" => {
                let text = painted(&format!("· {}", term::clean(event.get("message").str())), TEXT_INDENT, self.columns, |t| style.dim(t));
                self.line(text.trim_end_matches('\n'), out);
            }
            "turn" => {
                self.end_reply(out);
                self.clear_status(out);
                out.push('\n');
                self.bare = !self.verbose;                // ... until the turn shows something
                self.turn = (event.get("turn").int(), event.get("of").int());
                if self.verbose {
                    out.push_str(&format!("{} {}{}\n", style.leaf("●"), style.bold(&format!("Turn {}", self.turn.0)),
                                          style.dim(&format!(" of {}", self.turn.1))));
                }
                self.wrote = false;
                self.code.clear();
                self.set_status("The model is thinking", out);
            }
            "text" => self.text(event.get("piece").str(), out),
            "reply" => {
                self.end_reply(out);
                if !event.get("cpu").is_null() {
                    self.heat = Some(event.get("cpu").int());
                }
                let code = std::mem::take(&mut self.code);
                if !self.verbose && !code.trim().is_empty() {
                    // the code is not shown: one line says what it does
                    let (said, only_looked) = code_in_words(&code);
                    self.did = Did { only_looked };
                    if said == "Gave its answer" {
                        // the answer itself follows at once: a line that says it was given says nothing
                        self.set_status("Finishing", out);
                        return;
                    }
                    self.clear_status(out);
                    self.bare = false;
                    let lead = if self.wrote { format!("{TEXT_INDENT}{} ", style.dim("→")) } else { format!("{} ", style.leaf("●")) };
                    out.push_str(&format!("{lead}{}\n", style.bold(&term::cut(&said, self.room().saturating_sub(4)))));
                    self.wrote = true;
                }
                self.set_status("Running its code in the box", out);
            }
            "sub" if !self.verbose => {}                  // in short, the line for the code says it already
            "sub" => {
                let text = format!("↳ the code asked the model about a piece of text: {} tokens in, {} out, {}",
                                   term::counted(event.get("prompt_tokens").int()), term::counted(event.get("reply_tokens").int()),
                                   term::lasted(event.get("wall_ms").num() / 1000.0));
                let text = painted(&text, TEXT_INDENT, self.columns, |t| style.dim(t));
                self.line(text.trim_end_matches('\n'), out);
            }
            "output" => {
                self.end_reply(out);
                self.clear_status(out);
                let from = out.len();
                if event.get("blocks").int() == 0 {
                    let told = if event.get("told").yes() { "; the model was told" } else { "" };
                    out.push_str(&style.dim(&format!("{TEXT_INDENT}(no code this turn{told})")));
                    out.push('\n');
                } else if !self.verbose {
                    // in short: how the tests went; or how much was read; or the first lines of what was printed
                    let text = term::clean(event.get("text").str());
                    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
                    let all = lines.len() as i64 + event.get("more").int();
                    let room = self.room().saturating_sub(4);
                    let tests = event.get("tests").str();
                    if tests == "failed" {
                        // of a failure, the line that names it
                        if let Some(why) = lines.iter().find(|l| l.starts_with("E  ") || l.starts_with("FAILED ") || l.contains("Error")) {
                            out.push_str(&style.dim(&format!("  ⎿ {}", term::cut(why.trim(), room))));
                            out.push('\n');
                        }
                    } else if !tests.is_empty() {
                    } else if self.did.only_looked {
                        if all > 0 {
                            out.push_str(&style.dim(&format!("  ⎿ {} line{}", term::counted(all), if all == 1 { "" } else { "s" })));
                            out.push('\n');
                        }
                    } else {
                        for (i, line) in lines.iter().take(2).enumerate() {
                            let lead = if i == 0 { "  ⎿ " } else { "    " };
                            out.push_str(&style.dim(&format!("{lead}{}", term::cut(line, room))));
                            out.push('\n');
                        }
                        if all > 2 {
                            out.push_str(&style.dim(&format!("    … {} more line{}", term::counted(all - 2), if all - 2 == 1 { "" } else { "s" })));
                            out.push('\n');
                        }
                    }
                    self.did = Did::default();
                } else {
                    let text = term::clean(event.get("text").str());
                    let room = self.room().saturating_sub(4);
                    for (i, line) in text.lines().enumerate() {
                        let lead = if i == 0 { "  ⎿ " } else { "    " };
                        out.push_str(&style.dim(&format!("{lead}{}", term::cut(line, room))));
                        out.push('\n');
                    }
                    let more = event.get("more").int();
                    if more > 0 {
                        out.push_str(&style.dim(&format!("    … {} more line{}", term::counted(more), if more == 1 { "" } else { "s" })));
                        out.push('\n');
                    }
                }
                match event.get("tests").str() {
                    "passed" => out.push_str(&format!("{TEXT_INDENT}{}\n", style.green("✓ the tests pass"))),
                    "failed" => out.push_str(&format!("{TEXT_INDENT}{}\n", style.red("✗ the tests fail"))),
                    _ => {}
                }
                if out.len() > from {
                    self.bare = false;
                }
                self.set_status("The model is thinking", out);
            }
            "limit" => {
                self.end_reply(out);
                let why = match event.get("stop").str() {
                    "turn limit" => "Out of turns",
                    "time limit" => "Out of time",
                    _ => "Stopped",
                };
                self.clear_status(out);
                if !self.bare {
                    out.push('\n');                       // one empty line before it: a turn that showed nothing has written it
                }
                self.bare = false;
                out.push_str(&format!("{} {}\n", style.yellow("●"),
                                      style.bold(&format!("{why}: one more request, for the best answer so far"))));
                self.wrote = false;
                self.set_status("The model is thinking", out);
            }
            "clock" => {
                self.seconds = event.get("seconds").num();
                self.rested = event.get("rested").num();
            }
            _ => {}
        }
    }

    /// The run is over: nothing of it is left half drawn.
    pub fn end(&mut self, out: &mut String) {
        self.end_reply(out);
        self.clear_status(out);
        self.status.clear();
    }
}

// ---------------------------------------------------------------------- how a run ended

/// "1 changed, 1 added (+3 −1)" from the files of a change, as [kind, path, added, removed].
pub fn change_counts(files: &[Json]) -> String {
    let mut parts = Vec::new();
    for kind in ["changed", "added", "deleted"] {
        let n = files.iter().filter(|f| f.arr().first().map(Json::str) == Some(kind)).count();
        if n > 0 {
            parts.push(format!("{n} {kind}"));
        }
    }
    let added: i64 = files.iter().map(|f| f.arr().get(2).map(Json::int).unwrap_or(0)).sum();
    let removed: i64 = files.iter().map(|f| f.arr().get(3).map(Json::int).unwrap_or(0)).sum();
    format!("{} (+{} −{})", parts.join(", "), term::counted(added), term::counted(removed))
}

/// A diff with its colors, each line cut to the terminal and indented. `limit` lines at most (0: all).
pub fn diff_lines(diff: &str, style: &Style, columns: usize, limit: usize) -> (String, usize) {
    let room = columns.max(24).saturating_sub(3);
    let mut out = String::new();
    let lines: Vec<&str> = diff.lines().collect();
    let shown = if limit == 0 { lines.len() } else { lines.len().min(limit) };
    for line in &lines[..shown] {
        let text = term::cut(&term::clean(line), room);
        let painted = if line.starts_with("diff --git") || line.starts_with("+++") || line.starts_with("---")
            || line.starts_with("new file") || line.starts_with("deleted file") || line.starts_with("index ")
        {
            style.bold(&text)
        } else if line.starts_with("@@") {
            style.cyan(&text)
        } else if line.starts_with('+') {
            style.green(&text)
        } else if line.starts_with('-') {
            style.red(&text)
        } else if line.starts_with('\\') {
            style.dim(&text)
        } else {
            text
        };
        out.push_str(TEXT_INDENT);
        out.push_str(&painted);
        out.push('\n');
    }
    (out, lines.len() - shown)
}

/// A command inside a sentence, written so that the sentence is not broken in the middle of it.
pub fn unbroken(command: &str) -> String {
    command.replace(' ', "\u{a0}")
}

/// A text of one or more sentences, broken at words, every line indented. A no-break space holds
/// two words on one line, and is an ordinary space on the screen.
///
/// What the model writes can hold code: a block of it between fences, and a row of a table, are
/// shown as they are written, spaces and all, and broken only where the line ends. A line of prose
/// keeps its own indentation (a list inside a list), and so do the lines it is broken into.
pub fn wrapped(text: &str, indent: &str, columns: usize) -> String {
    let room = columns.max(24) - 1;
    let mut out = String::new();
    let mut in_code = false;
    for paragraph in term::clean(text).lines() {
        let fence = paragraph.trim_start().starts_with("```");
        if in_code || fence || paragraph.trim_start().starts_with('|') {
            in_code ^= fence;
            let mut col = term::width(indent);
            out.push_str(indent);
            for ch in paragraph.trim_end().chars() {
                let cw = term::char_width(ch);
                if col + cw > room {
                    out.push('\n');
                    out.push_str(indent);
                    col = term::width(indent);
                }
                out.push(ch);
                col += cw;
            }
            out.push('\n');
            continue;
        }
        let own = paragraph.len() - paragraph.trim_start_matches(' ').len();
        let lead = format!("{indent}{}", " ".repeat(own.min(room / 3)));
        let mut col = 0;
        for word in paragraph.split(' ').filter(|w| !w.is_empty()) {
            let word = &word.replace('\u{a0}', " ");
            let w = term::width(word);
            if col > 0 && col + 1 + w > room {
                out.push('\n');
                col = 0;
            }
            if col == 0 {
                out.push_str(&lead);
                col = term::width(&lead);
            } else {
                out.push(' ');
                col += 1;
            }
            if col + w <= room {
                out.push_str(word);
                col += w;
                continue;
            }
            for ch in word.chars() {
                // a word longer than a line (a path, say) is broken where the line ends
                let cw = term::char_width(ch);
                if col + cw > room {
                    out.push('\n');
                    out.push_str(&lead);
                    col = term::width(&lead);
                }
                out.push(ch);
                col += cw;
            }
        }
        out.push('\n');
    }
    out
}

/// The same, with every line painted after it is broken (a color must not be counted as columns).
pub fn painted(text: &str, indent: &str, columns: usize, paint: impl Fn(&str) -> String) -> String {
    wrapped(text, indent, columns).lines().map(|line| format!("{indent}{}\n", paint(line.strip_prefix(indent).unwrap_or(line)))).collect()
}

/// A path cut to a number of columns from the left, where it says least.
pub fn short_path(path: &str, columns: usize) -> String {
    if term::width(path) <= columns {
        return path.to_string();
    }
    let chars: Vec<char> = path.chars().collect();
    let mut from = chars.len();
    let mut used = 1;
    while from > 0 && used + term::char_width(chars[from - 1]) <= columns {
        from -= 1;
        used += term::char_width(chars[from]);
    }
    // from a folder's name on, if one begins near
    let tail: String = chars[from..].iter().collect();
    match tail.find('/') {
        Some(at) if at < tail.len() / 2 => format!("…{}", &tail[at..]),
        _ => format!("…{tail}"),
    }
}

/// How a command ended that the owner had run in the box: the end of what it printed, then one line.
pub fn tried(event: &Json, style: &Style, columns: usize, lines_shown: usize) -> String {
    let mut out = String::new();
    let output = term::clean(event.get("output").str());
    let lines: Vec<&str> = output.trim_end_matches('\n').lines().collect();
    let from = if lines_shown == 0 { 0 } else { lines.len().saturating_sub(lines_shown) };
    let cut = event.get("cut").int();
    if cut > 0 || from > 0 {
        let what = if cut > 0 { "its beginning is not kept".to_string() } else { format!("{} earlier lines", term::counted(from as i64)) };
        out.push_str(&painted(&format!("… {what}"), TEXT_INDENT, columns, |t| style.dim(t)));
    }
    let room = columns.max(24).saturating_sub(3);
    for line in &lines[from..] {
        out.push_str(&format!("{TEXT_INDENT}{}\n", term::cut(line, room)));
    }
    let lasted = term::lasted(event.get("seconds").num());
    let error = event.get("error").str();
    let code = event.get("exit");
    let end = if !error.is_empty() {
        painted(&format!("● It was not run: {}", term::clean(error)), TEXT_INDENT, columns, |t| style.red(t))
    } else if event.get("stopped").yes() {
        painted("● Stopped. Its box is gone.", TEXT_INDENT, columns, |t| style.yellow(t))
    } else if event.get("timed_out").yes() {
        let limit = if event.get("limit").is_null() { lasted.clone() } else { term::lasted(event.get("limit").num()) };
        painted(&format!("● It did not end within {limit} and was stopped."), TEXT_INDENT, columns, |t| style.yellow(t))
    } else if code.is_null() {
        painted("● The box did not say how it ended.", TEXT_INDENT, columns, |t| style.yellow(t))
    } else if code.int() == 5 && (event.get("command").str().contains("pytest") || event.get("command").str().contains("unittest")) {
        painted(&format!("● ended with exit code 5, after {lasted}: no tests were found"), TEXT_INDENT, columns, |t| style.yellow(t))
    } else if code.int() == 0 {
        painted(&format!("✓ ended with exit code 0, after {lasted}"), TEXT_INDENT, columns, |t| style.green(t))
    } else {
        painted(&format!("✗ ended with exit code {}, after {lasted}", code.int()), TEXT_INDENT, columns, |t| style.red(t))
    };
    out.push_str(&end);
    if error.is_empty() {
        let files = event.get("files").int();
        let mut said = format!("It ran in the box, on a copy of {} text file{}", term::counted(files), if files == 1 { "" } else { "s" });
        if !event.get("with_change").is_null() {
            said.push_str(" with this change laid over them");
        }
        let left = event.get("left_out").int();
        if left > 0 {
            said.push_str(&format!(" ({} left out: hidden, binary, linked or large)", term::counted(left)));
        }
        said.push_str(". Nothing it did reached this machine, and what it wrote is gone with the box.");
        if matches!(code.int(), 126 | 127) && !code.is_null() {
            said.push_str(" The box holds Python 3.12 with numpy and pytest, a shell, and no network: a program that needs more cannot run there.");
        }
        out.push_str(&painted(&said, TEXT_INDENT, columns, |t| style.dim(t)));
    }
    out
}

/// The machine in lines: (what the line is about, what is said, how pressing it is: 0 fine, 1 getting full, 2 nearly full).
/// With `all`, also what is swapped out and the power drawn.
pub fn system_rows(system: &Json, all: bool) -> Vec<(&'static str, String, u8)> {
    let gib = |bytes: f64| format!("{:.2} GiB", bytes / 1_073_741_824.0);
    let percent = |part: f64, whole: f64| if whole > 0.0 { (part / whole * 100.0).round() as i64 } else { 0 };
    let level = |pct: i64, full: i64, fuller: i64| if pct >= fuller { 2 } else if pct >= full { 1 } else { 0 };
    let mut rows = Vec::new();
    let memory = system.get("memory");
    if !memory.is_null() {
        let (used, total) = (memory.get("used"), memory.get("total").num());
        if used.is_null() {
            rows.push(("Memory", gib(total), 0));
        } else {
            let pct = percent(used.num(), total);
            let mut text = format!("{} / {} ({pct}%)", gib(used.num()), gib(total));
            if all && memory.get("swap_used").num() > 0.0 {
                text.push_str(&format!(" · {} swapped out", gib(memory.get("swap_used").num())));
            }
            rows.push(("Memory", text, level(pct, 85, 93)));
        }
    }
    let disk = system.get("disk");
    if !disk.is_null() {
        let pct = percent(disk.get("used").num(), disk.get("total").num());
        let mut text = format!("{} / {} ({pct}%)", gib(disk.get("used").num()), gib(disk.get("total").num()));
        if !disk.get("kind").str().is_empty() {
            text.push_str(&format!(" · {}", term::clean(disk.get("kind").str())));
        }
        rows.push(("Disk", text, level(pct, 90, 97)));
    }
    let battery = system.get("battery");
    if !battery.is_null() {
        let pct = battery.get("percent").int();
        let how = if battery.get("charging").yes() { "charging" } else if battery.get("plugged").yes() { "on power" } else { "on battery" };
        let low = if battery.get("plugged").yes() { 0 } else if pct <= 10 { 2 } else if pct <= 20 { 1 } else { 0 };
        rows.push(("Battery", format!("{pct}%, {how}"), low));
    }
    for (label, key) in [("CPU", "cpu"), ("GPU", "gpu")] {
        let chip = system.get(key);
        if chip.is_null() || (chip.get("name").str().is_empty() && chip.get("cores").is_null()) {
            continue;
        }
        let mut text = term::clean(chip.get("name").str());
        if !chip.get("cores").is_null() {
            text.push_str(&format!(" ({})", chip.get("cores").int()));
        }
        if !chip.get("ghz").is_null() {
            text.push_str(&format!(" @ {:.2} GHz", chip.get("ghz").num()));
        }
        if !chip.get("usage").is_null() {
            text.push_str(&format!(" · {}% in use", (chip.get("usage").num() * 100.0).round() as i64));
        }
        rows.push((label, text.trim().to_string(), 0));
    }
    // how hot it is, and whether the fans turn: what a model on this machine is held back by
    let mut heat = Vec::new();
    let mut hottest = 0.0f64;
    for (label, key) in [("CPU", "cpu"), ("GPU", "gpu")] {
        let temp = system.get(key).get("temp");
        if !temp.is_null() && temp.num() > 0.0 {            // a part that is asleep has no reading, or one of nothing
            heat.push(format!("{label} {} °C", temp.num().round() as i64));
            hottest = hottest.max(temp.num());
        }
    }
    let fans = system.get("fans").arr();
    if let Some(fastest) = fans.iter().map(Json::int).max() {
        heat.push(if fastest > 0 { format!("fans on, {} rpm", term::counted(fastest)) } else { "fans off".to_string() });
    }
    if !heat.is_empty() {
        // from 75 °C bonsai holds the model still (the config's [cooling] max_temp, unless it was changed)
        rows.push(("Heat", heat.join(" · "), if hottest >= 90.0 { 2 } else if hottest >= 75.0 { 1 } else { 0 }));
    }
    if all && !system.get("watts").is_null() {
        rows.push(("Power", format!("{:.1} W", system.get("watts").num()), 0));
    }
    rows
}

/// Where things are: the folder on this machine, the copy in the box, and what goes between them.
pub fn picture(folder: &str, style: &Style, columns: usize) -> String {
    let name = term::cut(folder.trim_end_matches('/').rsplit('/').next().unwrap_or("folder"), 12);
    let left = [
        "this machine".to_string(),
        format!("{name}/ ──text files, copied──▶"),
        "  ▲".to_string(),
        "  │".to_string(),
        "  └──the diff, on your yes──".to_string(),
    ];
    let right = [
        "the box (a Docker container)",
        "/work/project, in memory",
        "the model's code, the tests and",
        "/run all happen here: no network,",
        "no other folder, gone afterwards",
    ];
    let wide = left.iter().map(|l| term::width(l)).max().unwrap_or(0) + 2;
    if columns < wide + 36 {
        // too narrow for two columns: the same in sentences
        return painted(&format!("The box gets a copy of {name}/ (its text files), in memory. The model's code, the tests and /run happen there: \
no network, no other folder. Only the diff comes back, and only on your yes."), TEXT_INDENT, columns, |t| style.dim(t));
    }
    let mut out = String::new();
    for (i, (l, r)) in left.iter().zip(right).enumerate() {
        let pad = " ".repeat(wide - term::width(l));
        let (l, r) = if i == 0 { (style.bold(l), style.bold(r)) } else { (l.clone(), style.dim(r)) };
        out.push_str(&format!("{TEXT_INDENT}{l}{pad}{r}\n"));
    }
    out
}

pub struct Shown {
    pub text: String,
    /// There is a change that can be written to the folder.
    pub has_change: bool,
}

/// The end of a run, or a saved run looked at again: what the model said, the numbers, the files, the diff.
pub fn result(event: &Json, style: &Style, columns: usize, diff_limit: usize) -> Shown {
    let result = event.get("result");
    let run = event.get("run");
    let mut out = String::from("\n");
    let answer = result.get("answer");
    let stop = result.get("stop").str();
    if !answer.is_null() {
        let head = if event.get("kind").str() == "question" { "Answer" } else { "Done" };
        out.push_str(&format!("{} {}\n", style.leaf("●"), style.bold(head)));
        out.push_str(&wrapped(answer.str(), TEXT_INDENT, columns));
        if result.get("at_limit").yes() {
            let why = if stop == "time limit" { "out of time" } else { "out of turns" };
            out.push_str(&painted(&format!("(said at the limit, {why}: a best answer, not a finished one)"), TEXT_INDENT, columns, |t| style.dim(t)));
        }
    } else if stop == "interrupted" {
        out.push_str(&format!("{} {}\n", style.yellow("●"), style.bold("Stopped before the model had finished.")));
    } else {
        let error = term::clean(result.get("error").str());
        let head = match stop {
            "not started" => "The run did not start".to_string(),
            "model error" => "The model stopped answering".to_string(),
            "box stopped" => "The box stopped".to_string(),
            "turn limit" => "The model did not finish: out of turns".to_string(),
            "time limit" => "The model did not finish: out of time".to_string(),
            "repeating" => "The model did not finish: it wrote the same block again and again".to_string(),
            other => format!("The model did not finish ({other})"),
        };
        out.push_str(&format!("{} {}\n", style.red("●"), style.bold(&head)));
        if !error.is_empty() {
            out.push_str(&wrapped(&error, TEXT_INDENT, columns));
        }
    }
    let turns = result.get("turns").int();
    if turns > 0 {
        let mut numbers = format!("{turns} turn{}, {}, {} tokens written", if turns == 1 { "" } else { "s" },
                                  term::lasted(result.get("seconds").num()), term::counted(result.get("tokens").get("written").int()));
        if result.get("rested").num() >= 1.0 {
            numbers.push_str(&format!(", {} of the time resting", term::lasted(result.get("rested").num())));
        }
        if !result.get("hottest").is_null() {
            numbers.push_str(&format!(", {} °C at the hottest", result.get("hottest").int()));
        }
        out.push_str(&painted(&numbers, TEXT_INDENT, columns, |t| style.dim(t)));
    }
    let note = event.get("note").str();
    if !note.is_empty() {
        out.push_str(&painted(&format!("({})", term::clean(note)), TEXT_INDENT, columns, |t| style.dim(t)));
    }
    if run.is_null() {
        return Shown { text: out, has_change: false };
    }
    let diff = result.get("diff").str();
    if !event.get("changes_read").yes() {
        out.push_str(&wrapped("The box stopped before it could be asked what changed, so there is nothing to show.", TEXT_INDENT, columns));
        return Shown { text: out, has_change: false };
    }
    if diff.is_empty() {
        if event.get("kind").str() != "question" {
            out.push_str(&format!("{TEXT_INDENT}Nothing was changed in the copy.\n"));
        }
        return Shown { text: out, has_change: false };
    }
    let files = event.get("files").arr();
    out.push('\n');
    out.push_str(&format!("{TEXT_INDENT}{}\n", style.bold(&change_counts(files))));
    let name_room = columns.max(40).saturating_sub(24).min(60);
    let widest = files.iter().map(|f| term::width(f.arr().get(1).map(Json::str).unwrap_or(""))).max().unwrap_or(0).min(name_room);
    for file in files.iter().take(60) {
        let parts = file.arr();
        let (kind, path) = (parts.first().map(Json::str).unwrap_or(""), parts.get(1).map(Json::str).unwrap_or(""));
        let (added, removed) = (parts.get(2).map(Json::int).unwrap_or(0), parts.get(3).map(Json::int).unwrap_or(0));
        let mark = match kind {
            "added" => style.green("A"),
            "deleted" => style.red("D"),
            _ => style.yellow("M"),
        };
        let name = short_path(&term::clean(path), name_room);
        let pad = " ".repeat(widest.saturating_sub(term::width(&name)));
        out.push_str(&format!("{TEXT_INDENT} {mark} {name}{pad}  {} {}\n", style.green(&format!("+{added}")),
                              style.red(&format!("−{removed}"))));
    }
    if files.len() > 60 {
        out.push_str(&style.dim(&format!("{TEXT_INDENT} … and {} more files", files.len() - 60)));
        out.push('\n');
    }
    out.push('\n');
    let (lines, more) = diff_lines(diff, style, columns, diff_limit);
    out.push_str(&lines);
    if more > 0 {
        out.push_str(&style.dim(&format!("{TEXT_INDENT}… {} more line{} of the diff", term::counted(more as i64), if more == 1 { "" } else { "s" })));
        out.push('\n');
    }
    out.push('\n');
    let tests = result.get("tests").str();
    if !tests.is_empty() {
        let verdict = term::clean(tests);
        let passed = verdict.contains("every test passed") && !verdict.contains("NOT every test passed");
        out.push_str(&painted("The tests, run once more on the copy as it is now:", TEXT_INDENT, columns, |t| style.dim(t)));
        out.push_str(&painted(&format!("{} {verdict}", if passed { "✓" } else { "✗" }), TEXT_INDENT, columns,
                              |t| if passed { style.green(t) } else { style.red(t) }));
    }
    let touched: Vec<String> = event.get("tests_touched").arr().iter().map(|p| term::clean(p.str())).collect();
    if !touched.is_empty() {
        out.push_str(&painted(&format!("! The change touches test files ({}). Read those parts with care.", touched.join(", ")),
                              TEXT_INDENT, columns, |t| style.yellow(t)));
    }
    for pair in result.get("skipped").arr().iter().take(SKIPPED_SHOWN) {
        let parts = pair.arr();
        out.push_str(&painted(&format!("not taken over: {} ({})", term::clean(parts.first().map(Json::str).unwrap_or("")),
                                       term::clean(parts.get(1).map(Json::str).unwrap_or(""))), TEXT_INDENT, columns, |t| style.dim(t)));
    }
    for path in result.get("leftOut").arr().iter().take(SKIPPED_SHOWN) {
        out.push_str(&painted(&format!("left out, not a change this run could have made: {}", term::clean(path.str())),
                              TEXT_INDENT, columns, |t| style.dim(t)));
    }
    Shown { text: out, has_change: true }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(columns: usize) -> RunView {
        let mut view = RunView::new(Style::PLAIN, columns, false, false);
        view.verbose = true;
        view
    }

    fn short(columns: usize) -> RunView {
        RunView::new(Style::PLAIN, columns, false, false)
    }

    fn event(view: &mut RunView, out: &mut String, json: &str) {
        view.event(&Json::parse(json).unwrap(), out);
    }

    #[test]
    fn what_a_block_of_code_does_in_words() {
        let said = |code: &str| code_in_words(code);
        assert_eq!(said("print(read_file('README.md')[:3000])"), ("Read README.md".to_string(), true));
        assert_eq!(said("print(list_files())"), ("Listed the files".to_string(), true));
        assert_eq!(said("a = read_file(\"a.py\")\nb = read_file('pkg/b.py')\nprint(a, b)"), ("Read a.py, pkg/b.py".to_string(), true));
        assert_eq!(said("write_file('x/greeting.py', '''def greet(name):\n    return name\n''')\nprint(run_tests())"),
                   ("Wrote x/greeting.py · Ran the tests".to_string(), false));
        assert_eq!(said("print(replace_in_file(path, 'a', 'b'))"), ("Edited a file".to_string(), false));
        assert_eq!(said("print(context[:5000])"), ("Looked at the files' text".to_string(), true));
        assert_eq!(said("answer[\"content\"] = \"Done.\"\nanswer[\"ready\"] = True"), ("Gave its answer".to_string(), false));
        assert_eq!(said("x = 1\n\nprint(x + 1)"), ("Ran 2 lines of code".to_string(), false));
        assert_eq!(said("print(llm_query('what is this? ' + piece))"), ("Asked the model about a piece of the text".to_string(), false));
        assert_eq!(said("print(my_read_file('a'))  # not the function"), ("Ran 1 line of code".to_string(), false));
        assert_eq!(said("for p in ['a','b','c','d','e']: pass\nread_file('a')\nread_file('b')\nread_file('c')\nread_file('d')").0, "Read a, b and 2 more");
        assert_eq!(said("write_file('bad\u{1b}[2Jname', 'x')").0, "Wrote bad[2Jname");
    }

    #[test]
    fn a_turn_in_short() {
        let mut view = short(80);
        let mut out = String::new();
        event(&mut view, &mut out, r#"{"type":"turn","turn":3,"of":20}"#);
        view.text("The task is vague. Let me look at the README first.\n\n```repl\nprint(read_file('README.md')[:3000])\n```", &mut out);
        event(&mut view, &mut out, r#"{"type":"reply"}"#);
        event(&mut view, &mut out, r#"{"type":"output","blocks":1,"text":"line one\nline two\nline three","more":11,"tests":null}"#);
        // what it said, one line for what its code does, and how much it read: not the code, not the file
        assert_eq!(out, "\n● The task is vague. Let me look at the README first.\n  → Read README.md\n  ⎿ 14 lines\n");
        let mut out = String::new();
        event(&mut view, &mut out, r#"{"type":"turn","turn":4,"of":20}"#);
        view.text("```repl\nprint(run_tests())\n```", &mut out);                // a turn that says nothing: the line for the code begins it
        event(&mut view, &mut out, r#"{"type":"reply"}"#);
        event(&mut view, &mut out, r#"{"type":"output","blocks":1,"text":"exit code 1: NOT every test passed\nF\n=== FAILURES ===\nE       TypeError: greet() got an unexpected keyword argument","more":9,"tests":"failed"}"#);
        assert_eq!(out, "\n● Ran the tests\n  ⎿ E       TypeError: greet() got an unexpected keyword argument\n  ✗ the tests fail\n");
        let mut out = String::new();
        event(&mut view, &mut out, r#"{"type":"turn","turn":5,"of":20}"#);
        view.text("Now the file.\n```repl\nprint(write_file('NOTES.md', 'x'))\nprint(1)\nprint(2)\nprint(3)\n```", &mut out);
        event(&mut view, &mut out, r#"{"type":"reply"}"#);
        event(&mut view, &mut out, r#"{"type":"output","blocks":1,"text":"created NOTES.md (1 characters)\n1\n2\n3","more":0,"tests":null}"#);
        assert_eq!(out, "\n● Now the file.\n  → Wrote NOTES.md\n  ⎿ created NOTES.md (1 characters)\n    1\n    … 2 more lines\n");
        let mut out = String::new();
        event(&mut view, &mut out, r#"{"type":"turn","turn":6,"of":20}"#);
        view.text("Only words this time.", &mut out);
        event(&mut view, &mut out, r#"{"type":"reply"}"#);
        event(&mut view, &mut out, r#"{"type":"output","blocks":0,"told":true}"#);
        assert_eq!(out, "\n● Only words this time.\n  (no code this turn; the model was told)\n");
    }

    #[test]
    fn the_turn_that_only_gives_the_answer_leaves_one_empty_line_not_two() {
        let mut view = short(80);
        let mut out = String::new();
        event(&mut view, &mut out, r#"{"type":"turn","turn":2,"of":20}"#);
        view.text("Now the file.\n```repl\nprint(write_file('NOTES.md', 'x'))\n```", &mut out);
        event(&mut view, &mut out, r#"{"type":"reply"}"#);
        assert!(!view.bare());
        event(&mut view, &mut out, r#"{"type":"turn","turn":3,"of":20}"#);
        view.text("```repl\nanswer[\"content\"] = \"Done.\"\nanswer[\"ready\"] = True\n```", &mut out);
        event(&mut view, &mut out, r#"{"type":"reply"}"#);
        event(&mut view, &mut out, r#"{"type":"output","blocks":1,"text":"","more":0,"tests":null}"#);
        view.end(&mut out);
        assert!(view.bare() && out.ends_with("  → Wrote NOTES.md\n\n"), "{out:?}");   // the answer's own empty line is the only one more
        // a turn that runs out of turns has one empty line before the limit's line, not two
        let mut out = String::new();
        event(&mut view, &mut out, r#"{"type":"turn","turn":20,"of":20}"#);
        event(&mut view, &mut out, r#"{"type":"limit","stop":"turn limit"}"#);
        assert_eq!(out, "\n● Out of turns: one more request, for the best answer so far\n");
    }

    #[test]
    fn code_in_a_reply_to_talk_is_shown() {
        let mut view = short(80);
        view.talk = true;
        let got = said(&mut view, &["Put this in `test_fib.py`:\n\n```python\nimport unittest\n\nclass FibTest(unittest.TestCase):\n    def test_one(self):\n        pass\n```\n\nRun it."]);
        assert_eq!(got, "● Put this in `test_fib.py`:\n  │ import unittest\n  │ \n  │ class FibTest(unittest.TestCase):\n  │     def test_one(self):\n  │         pass\n\n  Run it.\n");
    }

    #[test]
    fn an_answer_keeps_the_indentation_of_its_code_and_its_lists() {
        let answer = "It is read in `load()`:\n\n```python\ndef load(path):\n    with open(path) as f:\n        return toml.load(f)   # all of it\n```\n\n- one\n  - nested, and long enough to be broken at the edge of the screen in two\n| a | b |";
        let got = wrapped(answer, "  ", 60);
        assert_eq!(got, concat!("  It is read in `load()`:\n\n  ```python\n  def load(path):\n      with open(path) as f:\n",
                                "          return toml.load(f)   # all of it\n  ```\n\n  - one\n",
                                "    - nested, and long enough to be broken at the edge of\n    the screen in two\n  | a | b |\n"));
        for line in wrapped(&format!("```\n{}\n```", "x = 1  ".repeat(30)), "  ", 40).lines() {
            assert!(term::width(line) < 40 && line.starts_with("  "), "{line:?}");     // a long line of code is broken at the edge, not past it
        }
    }

    #[test]
    fn the_line_that_says_what_is_going_on_keeps_how_to_stop_where_room_is_short() {
        let mut view = RunView::new(Style::PLAIN, 100, true, true);
        let mut out = String::new();
        event(&mut view, &mut out, r#"{"type":"turn","turn":3,"of":20}"#);
        event(&mut view, &mut out, r#"{"type":"clock","seconds":100,"rested":80}"#);
        event(&mut view, &mut out, r#"{"type":"reply","cpu":71}"#);
        let line = |view: &mut RunView| {
            let mut out = String::new();
            view.tick(&mut out);
            out.rsplit("\x1b[2K").next().unwrap().to_string()
        };
        // all of it is 118 columns: what is least wanted goes first
        assert_eq!(line(&mut view), "  ▘ Running its code in the box… (turn 3 of 20 · 1 min 40 s · 71 °C · esc to stop)");
        let mut wide = RunView::new(Style::PLAIN, 140, true, true);
        let mut out = String::new();
        event(&mut wide, &mut out, r#"{"type":"turn","turn":3,"of":20}"#);
        event(&mut wide, &mut out, r#"{"type":"clock","seconds":100,"rested":80}"#);
        assert!(line(&mut wide).contains("(turn 3 of 20 · 1 min 40 s · 80 s of it resting, to stay cool · esc to stop)"));
        // once a stop is asked for, the line says so and nothing else changes it, and it no longer says how to stop
        let mut out = String::new();
        view.stopping(&mut out);
        event(&mut view, &mut out, r#"{"type":"phase","text":"Running its code in the box"}"#);
        assert_eq!(line(&mut view), "  ▝ Stopping… (turn 3 of 20 · 1 min 40 s · 80 s of it resting, to stay cool · 71 °C)");
    }

    fn said(view: &mut RunView, pieces: &[&str]) -> String {
        let mut out = String::new();
        for piece in pieces {
            view.text(piece, &mut out);
        }
        view.end(&mut out);
        out
    }

    #[test]
    fn code_is_set_apart_from_what_the_model_says() {
        let got = said(&mut plain(80), &["I'll list the files first.\n\n```repl\nprint(list_files())\nfor f in x:\n    print(f)\n```"]);
        assert_eq!(got, "  I'll list the files first.\n  │ print(list_files())\n  │ for f in x:\n  │     print(f)\n");
    }

    #[test]
    fn a_fence_that_comes_in_pieces_is_still_a_fence() {
        let got = said(&mut plain(80), &["Look", ".\n", "`", "``re", "pl\na = 1\n\nb = 2\n``", "`\nDone", " now."]);
        assert_eq!(got, "  Look.\n  │ a = 1\n  │ \n  │ b = 2\n  Done now.\n");
    }

    #[test]
    fn backticks_inside_a_line_are_only_text() {
        let got = said(&mut plain(80), &["Use `x` here.\n``two`` ticks\n"]);
        assert_eq!(got, "  Use `x` here.\n  ``two`` ticks\n");
    }

    #[test]
    fn what_the_model_says_is_broken_at_words() {
        let got = said(&mut plain(25), &["one two three four five six seven eight nine ten"]);
        for line in got.lines() {
            assert!(term::width(line) <= 24, "{line:?}");
            assert!(line.starts_with("  ") && !line.ends_with(' '));
        }
        assert_eq!(got.split_whitespace().collect::<Vec<_>>().join(" "), "one two three four five six seven eight nine ten");
    }

    #[test]
    fn a_reply_cut_off_inside_its_code_does_not_leave_the_next_turn_as_code() {
        let mut view = plain(80);
        let mut out = String::new();
        view.text("```repl\nx = [1,", &mut out);
        view.event(&Json::parse(r#"{"type":"reply"}"#).unwrap(), &mut out);
        view.text("Again.", &mut out);
        view.end(&mut out);
        assert_eq!(out, "  │ x = [1,\n  Again.\n");
    }

    #[test]
    fn nothing_in_a_reply_steers_the_terminal() {
        let got = said(&mut plain(80), &["a\x1b[2Jb\r\n"]);
        assert_eq!(got, "  a[2Jb\n");
    }

    #[test]
    fn the_output_of_a_block_and_the_tests() {
        let mut view = plain(80);
        let mut out = String::new();
        view.event(&Json::parse(r#"{"type":"output","blocks":1,"text":"created NOTES.md\nexit code 0","more":3,"tests":"passed"}"#).unwrap(), &mut out);
        assert_eq!(out, "  ⎿ created NOTES.md\n    exit code 0\n    … 3 more lines\n  ✓ the tests pass\n");
        let mut out = String::new();
        view.event(&Json::parse(r#"{"type":"output","blocks":0,"told":true}"#).unwrap(), &mut out);
        assert_eq!(out, "  (no code this turn; the model was told)\n");
    }

    #[test]
    fn how_a_change_is_summed_up() {
        let ev = Json::parse(concat!(
            r#"{"type":"result","changes_read":true,"run":{"id":"code-1"},"files":[["changed","pkg/core.py",1,1],["added","NOTES.md",1,0]],"#,
            r#""tests_touched":[],"result":{"answer":"Two files.","stop":"answered","turns":2,"seconds":12.2,"rested":0,"#,
            r#""tokens":{"written":1234},"tests":"exit code 0: every test passed","#,
            r#""diff":"diff --git a/pkg/core.py b/pkg/core.py\n--- a/pkg/core.py\n+++ b/pkg/core.py\n@@ -1,2 +1,2 @@\n def one():\n-    return 1\n+    return 2\n"}}"#)).unwrap();
        let shown = result(&ev, &Style::PLAIN, 80, 4);
        assert!(shown.has_change);
        for part in ["● Done\n  Two files.\n", "2 turns, 12 s, 1,234 tokens written", "1 changed, 1 added (+2 −1)", " M pkg/core.py  +1 −1",
                     " A NOTES.md     +1 −0", "  @@ -1,2 +1,2 @@\n  … 3 more lines of the diff",
                     "as it is now:\n  ✓ exit code 0: every test passed\n"] {
            assert!(shown.text.contains(part), "{part:?} is not in:\n{}", shown.text);
        }
    }

    #[test]
    fn the_machine_in_lines() {
        let system = Json::parse(concat!(
            r#"{"memory":{"used":13368137482,"total":19327352832,"swap_used":1254293504},"disk":{"path":"/","used":474832228352,"total":494384795648,"kind":"apfs"},"#,
            r#""battery":{"percent":100,"plugged":true,"charging":false},"cpu":{"name":"Apple M3 Pro","cores":11,"ghz":4.06,"usage":0.098,"temp":43.7},"#,
            r#""gpu":{"name":"Apple M3 Pro","cores":14,"ghz":1.38,"usage":0.004,"temp":36.9},"watts":12.41,"fans":[0,1200],"measured":true}"#)).unwrap();
        let said = |all: bool| system_rows(&system, all).into_iter().map(|(label, text, level)| format!("{label}: {text} [{level}]")).collect::<Vec<_>>();
        assert_eq!(said(false), ["Memory: 12.45 GiB / 18.00 GiB (69%) [0]", "Disk: 442.22 GiB / 460.43 GiB (96%) · apfs [1]",
                                 "Battery: 100%, on power [0]", "CPU: Apple M3 Pro (11) @ 4.06 GHz · 10% in use [0]",
                                 "GPU: Apple M3 Pro (14) @ 1.38 GHz · 0% in use [0]", "Heat: CPU 44 °C · GPU 37 °C · fans on, 1,200 rpm [0]"]);
        assert_eq!(said(true), ["Memory: 12.45 GiB / 18.00 GiB (69%) · 1.17 GiB swapped out [0]", "Disk: 442.22 GiB / 460.43 GiB (96%) · apfs [1]",
                                "Battery: 100%, on power [0]", "CPU: Apple M3 Pro (11) @ 4.06 GHz · 10% in use [0]",
                                "GPU: Apple M3 Pro (14) @ 1.38 GHz · 0% in use [0]", "Heat: CPU 44 °C · GPU 37 °C · fans on, 1,200 rpm [0]",
                                "Power: 12.4 W [0]"]);
        let hot = Json::parse(r#"{"cpu":{"name":"M","cores":8,"temp":91.2},"gpu":{"name":"M","cores":8,"temp":77.0},"fans":[0,0]}"#).unwrap();
        assert_eq!(system_rows(&hot, false).last().unwrap(), &("Heat", "CPU 91 °C · GPU 77 °C · fans off".to_string(), 2));
        let warm = Json::parse(r#"{"cpu":{"name":"M","cores":8,"temp":76.0},"fans":[]}"#).unwrap();     // a machine without fans
        assert_eq!(system_rows(&warm, false).last().unwrap(), &("Heat", "CPU 76 °C".to_string(), 1));
        // a machine nobody measured: what the system itself says, and nothing made up
        let bare = Json::parse(r#"{"memory":{"used":null,"total":17179869184},"disk":null,"battery":null,"cpu":{"name":null,"cores":8,"ghz":null,"usage":null},"gpu":null,"watts":null,"fans":[]}"#).unwrap();
        assert_eq!(system_rows(&bare, true), vec![("Memory", "16.00 GiB".to_string(), 0), ("CPU", "(8)".to_string(), 0)]);
        let low = Json::parse(r#"{"memory":{"used":18000000000,"total":19327352832},"battery":{"percent":9,"plugged":false,"charging":false}}"#).unwrap();
        assert_eq!(system_rows(&low, false).iter().map(|r| r.2).collect::<Vec<_>>(), [2, 2]);
        assert_eq!(system_rows(&low, false)[1].1, "9%, on battery");
    }

    #[test]
    fn the_tree_of_the_icon() {
        let plain = tree(&Style::PLAIN);
        assert_eq!(plain.len(), 12);
        assert!(plain.iter().all(|line| term::width(line) == TREE_WIDTH), "{plain:?}");
        assert_eq!(plain[0], "         ▄███▄▄▄▄▄        ");
        assert_eq!(plain[11].trim_end(), "        ▀▀▀▀▀▀▀▀▀▀");
        let deep = tree(&Style { on: true, deep: true });
        assert!(deep[0].contains("\x1b[38;2;163;224;124m█\x1b[0m"));                       // a leaf, in the icon's own green
        assert!(deep[5].contains("\x1b[38;2;156;107;63;48;2;209;154;102m▀\x1b[0m"), "{:?}", deep[5]);   // two browns in one cell
        let few = tree(&Style { on: true, deep: false });
        assert!(few[0].contains("\x1b[38;5;150m█") && !few.concat().contains(";2;"));
        assert!(TREE.iter().all(|row| row.len() == TREE_WIDTH));
    }

    #[test]
    fn cli_in_the_trees_squares() {
        assert!(CLI.iter().all(|row| row.len() == CLI[0].len()));
        assert_eq!(cli(&Style::PLAIN), ["█▀▀ █   █", "█▄▄ █▄▄ █"]);
        let deep = cli(&Style { on: true, deep: true });
        assert!(deep[0].starts_with("\x1b[38;2;255;95;109;48;2;") && deep[1].ends_with(";48;2;255;106;213m▀\x1b[0m"), "{deep:?}");   // from the rainbow's first color, upper left, to its last, lower right
        let colors = |line: &str| line.rsplit("\x1b[").nth(1).unwrap().to_string();
        assert_ne!(colors(&deep[0]), colors(&deep[1]), "{deep:?}");                             // the I is not of one color
        let few = cli(&Style { on: true, deep: false });
        assert!(!few.concat().contains(";2;") && few[1].ends_with("48;5;206m▀\x1b[0m"), "{few:?}");
    }

    #[test]
    fn a_command_that_was_run_in_the_box() {
        let ev = Json::parse(r#"{"command":"pytest","exit":1,"timed_out":false,"stopped":false,"output":"one\ntwo\nthree\u001b[2J\n","cut":0,"seconds":2.2,"files":14,"left_out":3,"with_change":"code-1","error":null}"#).unwrap();
        let text = tried(&ev, &Style::PLAIN, 100, 2);
        assert!(text.starts_with("  … 1 earlier lines\n  two\n  three[2J\n  ✗ ended with exit code 1, after 2 s\n"), "{text}");
        assert!(text.contains("on a copy of 14 text files with this change laid over them (3 left out"), "{text}");
        assert!(text.contains("Nothing it did reached this machine"), "{text}");
        let missing = Json::parse(r#"{"exit":127,"output":"sh: 1: node: not found\n","seconds":0.1,"files":2,"left_out":0,"with_change":null,"error":null}"#).unwrap();
        let text = tried(&missing, &Style::PLAIN, 100, 0);
        assert!(text.contains("  sh: 1: node: not found\n  ✗ ended with exit code 127") && text.contains("Python 3.12 with numpy and pytest"), "{text}");
        let ok = Json::parse(r#"{"exit":0,"output":"","seconds":0.4,"files":1,"left_out":0,"with_change":null,"error":null}"#).unwrap();
        assert!(tried(&ok, &Style::PLAIN, 100, 0).starts_with("  ✓ ended with exit code 0, after 0 s\n  It ran in the box, on a copy of 1 text file. "));
        let late = Json::parse(r#"{"exit":null,"timed_out":true,"output":"","seconds":124,"limit":120,"files":1,"error":null}"#).unwrap();
        assert!(tried(&late, &Style::PLAIN, 100, 0).contains("● It did not end within 2 min 0 s and was stopped."));
        let none = Json::parse(r#"{"command":"pytest","exit":5,"output":"no tests ran","seconds":1,"files":1,"error":null}"#).unwrap();
        assert!(tried(&none, &Style::PLAIN, 100, 0).contains("● ended with exit code 5, after 1 s: no tests were found"));
        let failed = Json::parse(r#"{"exit":null,"output":"","seconds":1,"files":1,"error":"Docker is not running."}"#).unwrap();
        assert_eq!(tried(&failed, &Style::PLAIN, 100, 0), "  ● It was not run: Docker is not running.\n");
        for columns in [40, 60, 80, 120] {
            for line in tried(&ev, &Style::PLAIN, columns, 0).lines().chain(picture("/Users/x/my-project", &Style::PLAIN, columns).lines()) {
                assert!(term::width(line) < columns, "{columns}: {line:?}");
            }
        }
        assert!(picture("/Users/x/proj", &Style::PLAIN, 100).contains("  proj/ ──text files, copied──▶  /work/project, in memory\n"));
    }

    #[test]
    fn a_run_that_changed_nothing_or_did_not_finish() {
        let nothing = Json::parse(r#"{"changes_read":true,"run":{"id":"x"},"files":[],"result":{"answer":"Looked.","stop":"answered","turns":1,"diff":""}}"#).unwrap();
        let shown = result(&nothing, &Style::PLAIN, 80, 0);
        assert!(!shown.has_change && shown.text.contains("Nothing was changed in the copy."));
        let failed = Json::parse(r#"{"run":null,"result":{"answer":null,"stop":"box stopped","error":"Docker went away","turns":0}}"#).unwrap();
        let shown = result(&failed, &Style::PLAIN, 80, 0);
        assert!(!shown.has_change && shown.text.contains("● The box stopped\n  Docker went away\n"));
        let failing = Json::parse(r#"{"changes_read":true,"run":{"id":"x"},"files":[["changed","a.py",1,0]],"tests_touched":["test_a.py"],"result":{"answer":null,"stop":"turn limit","turns":20,"diff":"+x\n","tests":"exit code 1: NOT every test passed"}}"#).unwrap();
        let shown = result(&failing, &Style::PLAIN, 80, 0);
        assert!(shown.has_change);
        assert!(shown.text.contains("The model did not finish: out of turns") && shown.text.contains("✗ exit code 1: NOT every test passed"));
        assert!(shown.text.contains("touches test files (test_a.py)"));
    }

    #[test]
    fn nothing_that_is_said_runs_past_the_right_edge() {
        let long = "word ".repeat(60);
        let ev = Json::parse(&format!(concat!(
            r#"{{"changes_read":true,"run":{{"id":"x"}},"files":[["changed","a/very/long/path/that/goes/on/and/on/and/on/and/on/until/it/ends/somewhere.py",1,0]],"#,
            r#""tests_touched":["tests/{0}.py"],"result":{{"answer":"{0}","stop":"turn limit","at_limit":true,"turns":20,"seconds":4000,"rested":3000,"hottest":80,"#,
            r#""tokens":{{"written":123456}},"diff":"+{0}
","tests":"exit code 1: NOT every test passed {0}","skipped":[["p","{0}"]],"leftOut":["{0}"]}}}}"#), long.trim())).unwrap();
        for columns in [40, 60, 80, 120] {
            let shown = result(&ev, &Style::PLAIN, columns, 0);
            for line in shown.text.lines() {
                assert!(term::width(line) < columns, "{columns}: {line:?}");
            }
        }
        assert_eq!(wrapped(&format!("{} with: {}", "word ".repeat(15).trim(), unbroken("bonsai box setup")), "  ", 90),
                   format!("  {} with:\n  bonsai box setup\n", "word ".repeat(15).trim()));
        for line in wrapped(&format!("kept in /{}", "x".repeat(200)), "  ", 40).lines() {
            assert!(term::width(line) < 40 && line.starts_with("  "), "{line:?}");
        }
        assert_eq!(short_path("/a/b/c.py", 20), "/a/b/c.py");
        assert_eq!(short_path("/Users/someone/projects/thing/src/deep/module.py", 24), "…/src/deep/module.py");
        assert!(term::width(&short_path(&"x".repeat(80), 24)) <= 24);
    }
}
