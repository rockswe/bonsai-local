//! The terminal: its size, the mode in which keys come one by one, colors, signals, and what may be printed.

use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

pub static RESIZED: AtomicBool = AtomicBool::new(false);
pub static INTERRUPTED: AtomicBool = AtomicBool::new(false);
pub static ENDED: AtomicBool = AtomicBool::new(false);

/// The terminal's settings as they were before keys were read one by one, to put back.
static COOKED: Mutex<Option<libc::termios>> = Mutex::new(None);

pub fn is_tty(fd: i32) -> bool {
    unsafe { libc::isatty(fd) == 1 }
}

/// (columns, rows) of the terminal; 80 by 24 if nobody says.
pub fn size() -> (usize, usize) {
    let mut ws: libc::winsize = unsafe { std::mem::zeroed() };
    for fd in [1, 2, 0] {
        if unsafe { libc::ioctl(fd, libc::TIOCGWINSZ, &mut ws) } == 0 && ws.ws_col > 0 {
            return (ws.ws_col as usize, if ws.ws_row > 0 { ws.ws_row as usize } else { 24 });
        }
    }
    (80, 24)
}

/// Keys come one by one and are not echoed; Ctrl-C is a key like any other. Output is left as it is,
/// so a line feed still starts a new line at the left edge. Pasted text is marked as pasted.
pub fn raw_on() {
    let mut kept = COOKED.lock().unwrap_or_else(|e| e.into_inner());
    if kept.is_some() {
        return;
    }
    let mut now: libc::termios = unsafe { std::mem::zeroed() };
    if unsafe { libc::tcgetattr(0, &mut now) } != 0 {
        return;
    }
    *kept = Some(now);
    now.c_lflag &= !(libc::ECHO | libc::ICANON | libc::ISIG | libc::IEXTEN);
    now.c_iflag &= !(libc::IXON | libc::ICRNL | libc::INLCR | libc::BRKINT | libc::INPCK | libc::ISTRIP);
    now.c_cc[libc::VMIN] = 0;
    now.c_cc[libc::VTIME] = 0;
    unsafe { libc::tcsetattr(0, libc::TCSADRAIN, &now) };
    put("\x1b[?2004h");
}

pub fn raw_off() {
    let mut kept = COOKED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(before) = kept.take() {
        put("\x1b[?2004l");
        unsafe { libc::tcsetattr(0, libc::TCSADRAIN, &before) };
    }
}

extern "C" fn on_signal(sig: libc::c_int) {
    match sig {
        libc::SIGWINCH => RESIZED.store(true, Ordering::SeqCst),
        libc::SIGINT => INTERRUPTED.store(true, Ordering::SeqCst),
        _ => ENDED.store(true, Ordering::SeqCst),
    }
}

/// Signals only set a mark, which the loop reads. A wait that a signal cuts short is not started again.
pub fn watch_signals() {
    for sig in [libc::SIGWINCH, libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
        unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = on_signal as extern "C" fn(libc::c_int) as usize;
            libc::sigemptyset(&mut action.sa_mask);
            libc::sigaction(sig, &action, std::ptr::null_mut());
        }
    }
    unsafe { libc::signal(libc::SIGPIPE, libc::SIG_IGN) };
    // whatever goes wrong in this program, the terminal is given back as it was
    let before = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        raw_off();
        before(info);
    }));
}

pub fn put(text: &str) {
    let mut out = std::io::stdout().lock();
    let _ = out.write_all(text.as_bytes());
    let _ = out.flush();
}

pub fn put_err(text: &str) {
    let mut out = std::io::stderr().lock();
    let _ = out.write_all(text.as_bytes());
    let _ = out.flush();
}

/// Text that may be printed: nothing in it can steer the terminal. The engine cleans what it sends
/// (ask.clean); this is the same rule once more, at the last place before the screen. A tab becomes spaces.
pub fn clean(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '\n' => out.push('\n'),
            '\t' => out.push_str("    "),
            c if (c as u32) < 0x20 || (0x7f..=0x9f).contains(&(c as u32)) => {}
            // characters that change the order in which a line is shown
            c if ('\u{202a}'..='\u{202e}').contains(&c) || ('\u{2066}'..='\u{2069}').contains(&c) => {
                out.push_str(&format!("<U+{:04X}>", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

/// How many columns a character takes: 0 for one that joins the character before it, 2 for a wide one.
pub fn char_width(ch: char) -> usize {
    let c = ch as u32;
    if c < 0x20 || (0x7f..0xa0).contains(&c) {
        return 0;
    }
    if (0x0300..=0x036f).contains(&c) || (0x200b..=0x200f).contains(&c) || (0xfe00..=0xfe0f).contains(&c)
        || (0x20d0..=0x20ff).contains(&c) || c == 0xfeff || (0xe0100..=0xe01ef).contains(&c)
    {
        return 0;
    }
    if (0x1100..=0x115f).contains(&c) || (0x2e80..=0xa4cf).contains(&c) || (0xac00..=0xd7a3).contains(&c)
        || (0xf900..=0xfaff).contains(&c) || (0xfe30..=0xfe6f).contains(&c) || (0xff00..=0xff60).contains(&c)
        || (0xffe0..=0xffe6).contains(&c) || (0x1f300..=0x1faff).contains(&c) || (0x20000..=0x3fffd).contains(&c)
    {
        return 2;
    }
    1
}

pub fn width(text: &str) -> usize {
    text.chars().map(char_width).sum()
}

/// A text cut to a number of columns, with a mark where it was cut.
pub fn cut(text: &str, columns: usize) -> String {
    if width(text) <= columns {
        return text.to_string();
    }
    let mut out = String::new();
    let mut used = 0;
    for ch in text.chars() {
        let w = char_width(ch);
        if used + w + 1 > columns {
            break;
        }
        out.push(ch);
        used += w;
    }
    out.push('…');
    out
}

/// 23410 -> "23,410"
pub fn counted(n: i64) -> String {
    let digits = n.abs().to_string();
    let mut out = String::new();
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    if n < 0 {
        out.insert(0, '-');
    }
    out
}

/// 75 -> "75 s", 190 -> "3 min 10 s"
pub fn lasted(seconds: f64) -> String {
    let s = seconds.round() as i64;
    if s < 100 {
        format!("{s} s")
    } else {
        format!("{} min {} s", s / 60, s % 60)
    }
}

/// A color as the terminal takes it: red, green and blue where it knows 16 million colors, and the nearest of 256 elsewhere.
#[derive(Clone, Copy, PartialEq)]
pub struct Tint(pub u8, pub u8, pub u8, pub u8);

/// The colors of the tree in bonsai's icon (gui/icon.svg): three greens of its leaves, two browns of its wood.
pub const LEAF_1: Tint = Tint(0xa3, 0xe0, 0x7c, 150);
pub const LEAF_2: Tint = Tint(0x8f, 0xce, 0x6a, 113);
pub const LEAF_3: Tint = Tint(0x4f, 0x9e, 0x52, 71);
pub const WOOD_1: Tint = Tint(0xd1, 0x9a, 0x66, 173);
pub const WOOD_2: Tint = Tint(0x9c, 0x6b, 0x3f, 131);

/// The colors "cli" goes through beside the tree, from left to right: a whole rainbow, and a bright one.
/// Red, orange, yellow, green, cyan, blue, violet, pink.
pub const RAINBOW: [(u8, u8, u8); 8] = [(0xff, 0x5f, 0x6d), (0xff, 0x9f, 0x43), (0xff, 0xe0, 0x4d), (0x5c, 0xe6, 0x7a),
                                        (0x38, 0xd9, 0xf5), (0x5b, 0x8c, 0xff), (0xb0, 0x6c, 0xff), (0xff, 0x6a, 0xd5)];

/// The color at one place along RAINBOW: 0 is its first, 1 its last, and between two of them a mix of both.
pub fn rainbow(at: f32) -> Tint {
    let along = at.clamp(0.0, 1.0) * (RAINBOW.len() - 1) as f32;
    let from = (along as usize).min(RAINBOW.len() - 2);
    let (a, b, part) = (RAINBOW[from], RAINBOW[from + 1], along - from as f32);
    let mix = |a: u8, b: u8| (a as f32 + (b as f32 - a as f32) * part).round() as u8;
    Tint::of(mix(a.0, b.0), mix(a.1, b.1), mix(a.2, b.2))
}

impl Tint {
    /// A color by its red, green and blue. The nearest of the 256 is worked out: one of the six steps of their cube for each.
    pub fn of(r: u8, g: u8, b: u8) -> Tint {
        let step = |v: u8| (0..6u8).min_by_key(|&i| ([0i32, 95, 135, 175, 215, 255][i as usize] - v as i32).abs()).unwrap_or(0);
        Tint(r, g, b, 16 + 36 * step(r) + 6 * step(g) + step(b))
    }
}

#[derive(Clone, Copy)]
pub struct Style {
    pub on: bool,
    /// The terminal knows 16 million colors.
    pub deep: bool,
}

impl Style {
    pub const PLAIN: Style = Style { on: false, deep: false };

    pub fn detect(fd: i32, wanted: bool) -> Style {
        let dumb = std::env::var("TERM").map(|t| t == "dumb").unwrap_or(false);
        let on = wanted && is_tty(fd) && std::env::var_os("NO_COLOR").is_none() && !dumb;
        let deep = std::env::var("COLORTERM").map(|c| c == "truecolor" || c == "24bit").unwrap_or(false);
        Style { on, deep: on && deep }
    }

    /// The numbers that choose a color: for what is drawn (`ground` false) or for what is behind it.
    pub fn code(&self, tint: Tint, ground: bool) -> String {
        let kind = if ground { 48 } else { 38 };
        if self.deep { format!("{kind};2;{};{};{}", tint.0, tint.1, tint.2) } else { format!("{kind};5;{}", tint.3) }
    }

    pub fn tint(&self, tint: Tint, text: &str) -> String {
        self.paint(&self.code(tint, false), text)
    }

    /// The green of bonsai: what is its own on the screen (the prompt's mark, the line that says what is going on).
    pub fn leaf(&self, text: &str) -> String {
        self.tint(LEAF_2, text)
    }

    fn paint(&self, code: &str, text: &str) -> String {
        if self.on && !text.is_empty() {
            format!("\x1b[{code}m{text}\x1b[0m")
        } else {
            text.to_string()
        }
    }

    pub fn bold(&self, text: &str) -> String {
        self.paint("1", text)
    }

    pub fn dim(&self, text: &str) -> String {
        self.paint("2", text)
    }

    pub fn red(&self, text: &str) -> String {
        self.paint("31", text)
    }

    pub fn green(&self, text: &str) -> String {
        self.paint("32", text)
    }

    pub fn yellow(&self, text: &str) -> String {
        self.paint("33", text)
    }

    pub fn cyan(&self, text: &str) -> String {
        self.paint("36", text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_printed_steers_the_terminal() {
        assert_eq!(clean("a\x1b[31mb\x07c\r\n\td\u{9b}e"), "a[31mbc\n    de");
        assert_eq!(clean("x\u{202e}y"), "x<U+202E>y");
    }

    #[test]
    fn widths_and_cuts() {
        assert_eq!(width("abc"), 3);
        assert_eq!(width("日本"), 4);
        assert_eq!(width("e\u{301}"), 1);
        assert_eq!(cut("hello world", 8), "hello w…");
        assert_eq!(cut("hello", 8), "hello");
        assert_eq!(width(&cut("日本語のテキスト", 7)), 7);
    }

    #[test]
    fn numbers_as_they_are_shown() {
        assert_eq!(counted(0), "0");
        assert_eq!(counted(999), "999");
        assert_eq!(counted(23410), "23,410");
        assert_eq!(counted(1234567), "1,234,567");
        assert_eq!(lasted(75.2), "75 s");
        assert_eq!(lasted(190.0), "3 min 10 s");
    }
}
