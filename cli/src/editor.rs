//! The line the task is typed on: one or more lines of text, a cursor, and the tasks typed before.

use crate::keys::Key;
use crate::term::{self, Style};

const PROMPT: &str = "> ";
const INDENT: usize = 2;

pub enum Edit {
    /// Nothing more than a change to draw.
    Changed,
    /// Enter: the text is sent.
    Submit(String),
    /// Ctrl-C on an empty line.
    Cancel,
    /// Ctrl-D on an empty line.
    End,
    /// Keys the line does not take itself.
    Tab,
    BackTab,
    Clear,
    Esc,
}

#[derive(Default)]
pub struct Editor {
    pub buf: Vec<char>,
    pub cur: usize,
    /// One dim line under the text: what a "/" can become, or what the next Ctrl-C does.
    pub hint: String,
    /// What stands under the text when there is no hint: the mode, as it is to be shown (with its colors).
    pub under: String,
    /// What the empty line says, dimly.
    pub placeholder: String,
    pub history: Vec<String>,
    /// Up and Down only move between the lines of the text: what is typed is not a task (the command to try a change with).
    pub no_history: bool,
    at: Option<usize>,
    /// What was being typed when the history was opened.
    stash: Vec<char>,
    shown: bool,
    /// Rows between the first row of what is drawn and the row the cursor is on.
    rows_above: usize,
    /// How many rows are drawn: the rows of text that are shown, and the line under them.
    drawn: usize,
    /// The first row of the text that is shown, when the text is taller than the screen.
    top: usize,
}

impl Editor {
    pub fn text(&self) -> String {
        self.buf.iter().collect()
    }

    pub fn set(&mut self, text: &str) {
        self.buf = text.chars().collect();
        self.cur = self.buf.len();
    }

    /// A new text, with nothing left of looking through what was typed before.
    pub fn start_over(&mut self, text: &str) {
        self.set(text);
        self.at = None;
        self.stash.clear();
    }

    /// How many rows of the screen the line takes as it is drawn (0 when it is not on the screen).
    pub fn height(&self) -> usize {
        if self.shown { self.drawn } else { 0 }
    }

    pub fn remember(&mut self, text: &str) {
        if !text.trim().is_empty() && self.history.last().map(String::as_str) != Some(text) {
            self.history.push(text.to_string());
        }
        self.at = None;
        self.stash.clear();
    }

    fn insert(&mut self, text: &str) {
        for ch in text.chars() {
            self.buf.insert(self.cur, ch);
            self.cur += 1;
        }
    }

    fn line_start(&self, at: usize) -> usize {
        self.buf[..at].iter().rposition(|&c| c == '\n').map(|i| i + 1).unwrap_or(0)
    }

    fn line_end(&self, at: usize) -> usize {
        self.buf[at..].iter().position(|&c| c == '\n').map(|i| at + i).unwrap_or(self.buf.len())
    }

    fn word_left(&self) -> usize {
        let mut at = self.cur;
        while at > 0 && self.buf[at - 1].is_whitespace() {
            at -= 1;
        }
        while at > 0 && !self.buf[at - 1].is_whitespace() {
            at -= 1;
        }
        at
    }

    fn word_right(&self) -> usize {
        let mut at = self.cur;
        while at < self.buf.len() && self.buf[at].is_whitespace() {
            at += 1;
        }
        while at < self.buf.len() && !self.buf[at].is_whitespace() {
            at += 1;
        }
        at
    }

    /// Up or down one line inside a text of several lines. False if there is no such line.
    fn move_line(&mut self, up: bool) -> bool {
        let start = self.line_start(self.cur);
        let column = self.cur - start;
        if up {
            if start == 0 {
                return false;
            }
            let before = self.line_start(start - 1);
            self.cur = (before + column).min(start - 1);
        } else {
            let end = self.line_end(self.cur);
            if end == self.buf.len() {
                return false;
            }
            self.cur = (end + 1 + column).min(self.line_end(end + 1));
        }
        true
    }

    fn older(&mut self) {
        if self.no_history {
            return;
        }
        let next = match self.at {
            None if self.history.is_empty() => return,
            None => self.history.len() - 1,
            Some(0) => return,
            Some(i) => i - 1,
        };
        if self.at.is_none() {
            self.stash = self.buf.clone();
        }
        self.at = Some(next);
        let text = self.history[next].clone();
        self.set(&text);
    }

    fn newer(&mut self) {
        if self.no_history {
            return;
        }
        match self.at {
            None => {}
            Some(i) if i + 1 < self.history.len() => {
                self.at = Some(i + 1);
                let text = self.history[i + 1].clone();
                self.set(&text);
            }
            Some(_) => {
                self.at = None;
                self.buf = std::mem::take(&mut self.stash);
                self.cur = self.buf.len();
            }
        }
    }

    pub fn key(&mut self, key: Key) -> Edit {
        match key {
            Key::Char(ch) => self.insert(&ch.to_string()),
            Key::Paste(text) => {
                let text = term::clean(&text.replace("\r\n", "\n").replace('\r', "\n"));
                self.insert(text.trim_end_matches('\n'));
            }
            Key::Newline => self.insert("\n"),
            Key::Enter => {
                // a backslash at the end of the line asks for another line
                if self.cur == self.buf.len() && self.buf.last() == Some(&'\\') {
                    self.buf.pop();
                    self.cur -= 1;
                    self.insert("\n");
                } else {
                    let text = self.text();
                    self.buf.clear();
                    self.cur = 0;
                    return Edit::Submit(text);
                }
            }
            Key::Backspace => {
                if self.cur > 0 {
                    self.cur -= 1;
                    self.buf.remove(self.cur);
                }
            }
            Key::Delete => {
                if self.cur < self.buf.len() {
                    self.buf.remove(self.cur);
                }
            }
            Key::Left => self.cur = self.cur.saturating_sub(1),
            Key::Right => self.cur = (self.cur + 1).min(self.buf.len()),
            Key::Home => self.cur = self.line_start(self.cur),
            Key::End => self.cur = self.line_end(self.cur),
            Key::WordLeft => self.cur = self.word_left(),
            Key::WordRight => self.cur = self.word_right(),
            Key::DeleteWord => {
                let from = self.word_left();
                self.buf.drain(from..self.cur);
                self.cur = from;
            }
            Key::KillToEnd => {
                let to = self.line_end(self.cur);
                self.buf.drain(self.cur..to);
            }
            Key::KillToStart => {
                let from = self.line_start(self.cur);
                self.buf.drain(from..self.cur);
                self.cur = from;
            }
            Key::Up => {
                if !self.move_line(true) {
                    self.older();
                }
            }
            Key::Down => {
                if !self.move_line(false) {
                    self.newer();
                }
            }
            Key::CtrlC => {
                if self.buf.is_empty() {
                    return Edit::Cancel;
                }
                self.buf.clear();
                self.cur = 0;
                self.at = None;
            }
            Key::CtrlD => {
                if self.buf.is_empty() {
                    return Edit::End;
                }
                if self.cur < self.buf.len() {
                    self.buf.remove(self.cur);
                }
            }
            Key::Tab => return Edit::Tab,
            Key::BackTab => return Edit::BackTab,
            Key::CtrlL => return Edit::Clear,
            Key::Esc => return Edit::Esc,
        }
        Edit::Changed
    }

    /// The screen was cleared: nothing of this is on it any more.
    pub fn forget(&mut self) {
        self.shown = false;
        self.rows_above = 0;
    }

    /// Take what is drawn off the screen. The cursor is left where its first row began.
    pub fn hide(&mut self, out: &mut String) {
        if !self.shown {
            return;
        }
        if self.rows_above > 0 {
            out.push_str(&format!("\x1b[{}A", self.rows_above));
        }
        out.push_str("\r\x1b[J");
        self.shown = false;
        self.rows_above = 0;
    }

    /// The text as rows that fit a width, and where the cursor is in them. Every row is broken here,
    /// so the terminal never breaks one by itself. A row after the first begins under the text, not under the mark.
    fn rows(&self, room: usize) -> (Vec<String>, (usize, usize)) {
        let mut rows = vec![String::new()];
        let mut col = PROMPT.len();
        let mut cursor = None;
        for (i, &ch) in self.buf.iter().enumerate() {
            let w = term::char_width(ch);
            if ch != '\n' && col + w > room {
                // the row is full: this character begins the next one, and so does the cursor if it is on it
                rows.push(String::new());
                col = INDENT;
            }
            if i == self.cur {
                cursor = Some((rows.len() - 1, col));
            }
            if ch == '\n' {
                rows.push(String::new());
                col = INDENT;
                continue;
            }
            rows.last_mut().unwrap().push(ch);
            col += w;
        }
        let cursor = cursor.unwrap_or((rows.len() - 1, col));
        (rows, cursor)
    }

    /// Draw the text behind its mark, one line under it, and put the cursor where it is in the text.
    ///
    ///   > the text
    ///     the hint, or what stands under the text
    ///
    /// A text taller than the screen (`lines` rows) is drawn in part, the rows around the cursor, with
    /// an arrow where rows are left out above or below. What is drawn is always on the screen as a
    /// whole, so it can be taken off again: rows that had scrolled out of reach would be drawn twice.
    pub fn draw(&mut self, out: &mut String, columns: usize, lines: usize, style: &Style) {
        self.hide(out);
        let width = columns.max(24) - 1;                 // one column short of the terminal's: its edge is never written to
        let (rows, (cursor_row, cursor_col)) = self.rows(width);
        let most = lines.saturating_sub(2).max(1);      // the line under the text and one row of what is above it stay
        self.top = if rows.len() <= most {
            0
        } else {
            self.top.min(cursor_row).max((cursor_row + 1).saturating_sub(most)).min(rows.len() - most)
        };
        let shown = &rows[self.top..rows.len().min(self.top + most)];
        let more_below = self.top + shown.len() < rows.len();
        for (i, row) in shown.iter().enumerate() {
            let at = self.top + i;
            let lead = if at == 0 {
                style.bold(&style.leaf(PROMPT))
            } else if i == 0 {
                style.dim("↑ ")
            } else if i + 1 == shown.len() && more_below {
                style.dim("↓ ")
            } else {
                " ".repeat(INDENT)
            };
            let text = if at == 0 && self.buf.is_empty() { style.dim(&term::cut(&self.placeholder, width - PROMPT.len())) } else { row.clone() };
            out.push_str(&format!("{lead}{text}\n"));
        }
        if self.hint.is_empty() {
            out.push_str(&self.under);
        } else {
            out.push_str(&style.dim(&term::cut(&format!("  {}", self.hint), width)));
        }
        // from the line under the text up to the cursor's row: the rows after the cursor's
        let cursor_row = cursor_row - self.top;
        out.push_str(&format!("\x1b[{}A\r\x1b[{}C", shown.len() - cursor_row, cursor_col));
        self.shown = true;
        self.rows_above = cursor_row;
        self.drawn = shown.len() + 1;
    }

    /// Leave a text on the screen as it was sent, and go to the line under it.
    pub fn leave(&mut self, out: &mut String, text: &str, columns: usize, style: &Style) {
        self.hide(out);
        self.set(text);
        let (rows, _) = self.rows(columns.max(24) - 1);
        for (i, row) in rows.iter().enumerate() {
            let lead = if i == 0 { style.bold(&style.leaf(PROMPT)) } else { " ".repeat(INDENT) };
            out.push_str(&format!("{lead}{row}\n"));
        }
        self.hint.clear();
        self.start_over("");
        self.top = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn typed(editor: &mut Editor, text: &str) {
        for ch in text.chars() {
            editor.key(Key::Char(ch));
        }
    }

    #[test]
    fn typing_and_sending() {
        let mut e = Editor::default();
        typed(&mut e, "fix teh bug");
        for _ in 0..4 {
            e.key(Key::Left);
        }
        e.key(Key::Backspace);
        e.key(Key::Backspace);
        typed(&mut e, "he");
        assert_eq!(e.text(), "fix the bug");
        assert!(matches!(e.key(Key::Enter), Edit::Submit(t) if t == "fix the bug"));
        assert_eq!(e.text(), "");
    }

    #[test]
    fn a_backslash_before_enter_starts_another_line() {
        let mut e = Editor::default();
        typed(&mut e, "one\\");
        assert!(matches!(e.key(Key::Enter), Edit::Changed));
        typed(&mut e, "two");
        e.key(Key::Newline);
        typed(&mut e, "three");
        assert_eq!(e.text(), "one\ntwo\nthree");
        e.key(Key::Up);
        e.key(Key::Home);
        typed(&mut e, "> ");
        assert_eq!(e.text(), "one\n> two\nthree");
        e.key(Key::KillToEnd);
        assert_eq!(e.text(), "one\n> \nthree");
    }

    #[test]
    fn earlier_tasks_come_back_and_what_was_typed_is_kept() {
        let mut e = Editor::default();
        e.remember("first");
        e.remember("second");
        e.remember("second");
        assert_eq!(e.history.len(), 2);
        typed(&mut e, "half");
        e.key(Key::Up);
        assert_eq!(e.text(), "second");
        e.key(Key::Up);
        e.key(Key::Up);
        assert_eq!(e.text(), "first");
        e.key(Key::Down);
        e.key(Key::Down);
        assert_eq!(e.text(), "half");
    }

    #[test]
    fn pasted_text_keeps_its_lines_and_loses_what_steers_a_terminal() {
        let mut e = Editor::default();
        e.key(Key::Paste("a\r\nb\x1b[2Jc\n".to_string()));
        assert_eq!(e.text(), "a\nb[2Jc");
    }

    #[test]
    fn words_and_the_empty_line() {
        let mut e = Editor::default();
        assert!(matches!(e.key(Key::CtrlC), Edit::Cancel));
        assert!(matches!(e.key(Key::CtrlD), Edit::End));
        typed(&mut e, "rename foo to bar");
        e.key(Key::DeleteWord);
        assert_eq!(e.text(), "rename foo to ");
        e.key(Key::WordLeft);
        e.key(Key::WordLeft);
        typed(&mut e, "the ");
        assert_eq!(e.text(), "rename the foo to ");
        assert!(matches!(e.key(Key::CtrlC), Edit::Changed));
        assert_eq!(e.text(), "");
    }

    #[test]
    fn the_text_is_drawn_behind_its_mark_and_the_cursor_is_found_again() {
        let mut e = Editor::default();
        e.placeholder = "say what you want changed".to_string();
        e.under = "  mode box".to_string();
        let mut out = String::new();
        e.draw(&mut out, 41, 24, &Style::PLAIN);
        assert_eq!(out, "> say what you want changed\n  mode box\x1b[1A\r\x1b[2C");
        typed(&mut e, &"x".repeat(50));
        e.key(Key::Newline);
        typed(&mut e, "yz");
        e.key(Key::Left);
        let mut out = String::new();
        e.draw(&mut out, 41, 24, &Style::PLAIN);
        // 40 columns: 2 for the mark, or the space under it, and 38 for the text
        let lines: Vec<&str> = out.split('\n').collect();
        assert_eq!(lines[0], format!("\r\x1b[J> {}", "x".repeat(38)));          // what was drawn before is taken away first
        assert_eq!(lines[1], format!("  {}", "x".repeat(12)));
        assert_eq!(lines[2], "  yz");
        assert_eq!(lines[3], "  mode box\x1b[1A\r\x1b[3C");                  // on the third row of text, before the z
        assert!(lines.iter().all(|line| term::width(line.split('\x1b').next().unwrap()) <= 40));
        let mut again = String::new();
        e.hide(&mut again);
        assert_eq!(again, "\x1b[2A\r\x1b[J");
        let mut left = String::new();
        e.leave(&mut left, "one\ntwo", 41, &Style::PLAIN);
        assert_eq!(left, "> one\n  two\n");
        assert_eq!(e.text(), "");
    }

    #[test]
    fn the_cursor_on_a_character_that_begins_a_row_is_shown_there() {
        let mut e = Editor::default();
        typed(&mut e, &format!("{}b", "a".repeat(38)));          // 40 columns: the mark and 38 of them fill the first row
        e.key(Key::Left);                                          // on the b, which begins the second row
        let mut out = String::new();
        e.draw(&mut out, 41, 24, &Style::PLAIN);
        assert!(out.ends_with("\x1b[1A\r\x1b[2C"), "{out:?}");     // the second row, under the text: not the end of the first
        let mut again = String::new();
        e.hide(&mut again);
        assert_eq!(again, "\x1b[1A\r\x1b[J");
    }

    #[test]
    fn a_text_taller_than_the_screen_is_drawn_in_part_around_the_cursor() {
        let mut e = Editor::default();
        e.under = "  mode box".to_string();
        e.key(Key::Paste((0..40).map(|i| format!("line {i}")).collect::<Vec<_>>().join("\n")));
        let mut out = String::new();
        e.draw(&mut out, 80, 10, &Style::PLAIN);
        let rows: Vec<&str> = out.split('\n').collect();
        // 10 lines of screen: 8 rows of text and the line under them; the cursor is at the end, so the last rows are shown
        assert_eq!(rows.len(), 9, "{out:?}");
        assert_eq!((rows[0], rows[7]), ("↑ line 32", "  line 39"));
        assert!(rows[8].starts_with("  mode box\x1b[1A\r\x1b[9C"), "{out:?}");
        assert_eq!(e.height(), 9);
        // taken off again, it goes back up no further than it was drawn: nothing above is drawn twice
        let mut again = String::new();
        e.hide(&mut again);
        assert_eq!(again, "\x1b[7A\r\x1b[J");
        // the cursor at the start: the first rows, with the mark, and an arrow where the rest is left out
        e.key(Key::Home);
        for _ in 0..40 {
            e.key(Key::Up);
        }
        let mut out = String::new();
        e.draw(&mut out, 80, 10, &Style::PLAIN);
        let rows: Vec<&str> = out.split('\n').collect();
        assert_eq!((rows[0], rows[7]), ("> line 0", "↓ line 7"));
        assert!(rows[8].ends_with("\x1b[8A\r\x1b[2C"), "{out:?}");
        // one row down is still in sight: what is shown does not move
        e.key(Key::Down);
        let mut out = String::new();
        e.draw(&mut out, 80, 10, &Style::PLAIN);
        assert!(out.starts_with("\r\x1b[J> line 0\n"), "{out:?}");
    }

    #[test]
    fn the_command_to_try_a_change_with_brings_back_no_tasks() {
        let mut e = Editor::default();
        e.remember("Add a notes file.");
        e.start_over("pytest");
        e.no_history = true;
        e.key(Key::Up);
        assert_eq!(e.text(), "pytest");
        // back at the prompt, the history is looked through from its newest again
        e.no_history = false;
        let mut out = String::new();
        e.leave(&mut out, "pytest", 80, &Style::PLAIN);
        e.key(Key::Up);
        assert_eq!(e.text(), "Add a notes file.");
        e.key(Key::Down);
        assert_eq!(e.text(), "");
    }
}
