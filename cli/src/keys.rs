//! What the keyboard sends, read as keys.

#[derive(Clone, Debug, PartialEq)]
pub enum Key {
    Char(char),
    Enter,
    /// A line break inside the text: Alt-Enter, Shift-Enter where the terminal tells them apart, Ctrl-J.
    Newline,
    Tab,
    /// Shift-Tab.
    BackTab,
    Backspace,
    Delete,
    Left,
    Right,
    Up,
    Down,
    Home,
    End,
    WordLeft,
    WordRight,
    DeleteWord,
    KillToEnd,
    KillToStart,
    CtrlC,
    CtrlD,
    CtrlL,
    Esc,
    /// Text that was pasted, with its line breaks.
    Paste(String),
}

const PASTE_START: &[u8] = b"\x1b[200~";
const PASTE_END: &[u8] = b"\x1b[201~";

#[derive(Default)]
pub struct Decoder {
    buf: Vec<u8>,
    pasting: bool,
    pasted: Vec<u8>,
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

impl Decoder {
    /// True while bytes are held that may be the beginning of a longer key. If no more come, `flush` settles them.
    pub fn pending(&self) -> bool {
        !self.buf.is_empty() && !self.pasting
    }

    /// No more bytes came for a moment: an Escape on its own was the Escape key.
    pub fn flush(&mut self, keys: &mut Vec<Key>) {
        if self.pasting {
            return;
        }
        if self.buf == [0x1b] {
            keys.push(Key::Esc);
        }
        self.buf.clear();
    }

    pub fn feed(&mut self, bytes: &[u8], keys: &mut Vec<Key>) {
        self.buf.extend_from_slice(bytes);
        loop {
            if self.pasting {
                if let Some(end) = find(&self.buf, PASTE_END) {
                    self.pasted.extend_from_slice(&self.buf[..end]);
                    self.buf.drain(..end + PASTE_END.len());
                    self.pasting = false;
                    let text = String::from_utf8_lossy(&std::mem::take(&mut self.pasted)).into_owned();
                    keys.push(Key::Paste(text));
                    continue;
                }
                // all but a tail that may be the beginning of the end mark
                let keep = self.buf.len().saturating_sub(PASTE_END.len() - 1);
                self.pasted.extend(self.buf.drain(..keep));
                return;
            }
            let Some(&first) = self.buf.first() else { return };
            let used = match first {
                0x1b => match self.escape(keys) {
                    Some(used) => used,
                    None => return, // not all of it is here yet
                },
                b'\r' => self.one(keys, Key::Enter),
                b'\n' => self.one(keys, Key::Newline),
                b'\t' => self.one(keys, Key::Tab),
                0x7f | 0x08 => self.one(keys, Key::Backspace),
                0x01 => self.one(keys, Key::Home),
                0x02 => self.one(keys, Key::Left),
                0x03 => self.one(keys, Key::CtrlC),
                0x04 => self.one(keys, Key::CtrlD),
                0x05 => self.one(keys, Key::End),
                0x06 => self.one(keys, Key::Right),
                0x0b => self.one(keys, Key::KillToEnd),
                0x0c => self.one(keys, Key::CtrlL),
                0x0e => self.one(keys, Key::Down),
                0x10 => self.one(keys, Key::Up),
                0x15 => self.one(keys, Key::KillToStart),
                0x17 => self.one(keys, Key::DeleteWord),
                0x00..=0x1f => 1,
                _ => {
                    let len = match first {
                        0x00..=0x7f => 1,
                        0xc0..=0xdf => 2,
                        0xe0..=0xef => 3,
                        0xf0..=0xf7 => 4,
                        _ => 0, // not the first byte of a character
                    };
                    if len == 0 {
                        1
                    } else if self.buf.len() < len {
                        return;
                    } else {
                        if let Ok(text) = std::str::from_utf8(&self.buf[..len]) {
                            keys.extend(text.chars().map(Key::Char));
                        }
                        len
                    }
                }
            };
            self.buf.drain(..used);
        }
    }

    fn one(&self, keys: &mut Vec<Key>, key: Key) -> usize {
        keys.push(key);
        1
    }

    /// A key that begins with Escape. How many bytes it took, or None if it is not all here yet.
    fn escape(&mut self, keys: &mut Vec<Key>) -> Option<usize> {
        let buf = &self.buf;
        let second = *buf.get(1)?;
        match second {
            b'[' => {
                let end = buf[2..].iter().position(|b| (0x40..=0x7e).contains(b))? + 2;
                let body = &buf[2..=end];
                match body {
                    b"A" => keys.push(Key::Up),
                    b"B" => keys.push(Key::Down),
                    b"C" => keys.push(Key::Right),
                    b"D" => keys.push(Key::Left),
                    b"H" | b"1~" | b"7~" => keys.push(Key::Home),
                    b"F" | b"4~" | b"8~" => keys.push(Key::End),
                    b"3~" => keys.push(Key::Delete),
                    b"Z" => keys.push(Key::BackTab),
                    b"1;5C" | b"1;3C" | b"1;2C" => keys.push(Key::WordRight),
                    b"1;5D" | b"1;3D" | b"1;2D" => keys.push(Key::WordLeft),
                    b"13;2u" | b"27;2;13~" | b"13;3u" => keys.push(Key::Newline),
                    b"200~" => {
                        self.pasting = true;
                        self.pasted.clear();
                    }
                    _ => {}
                }
                Some(end + 1)
            }
            b'O' => {
                match *buf.get(2)? {
                    b'A' => keys.push(Key::Up),
                    b'B' => keys.push(Key::Down),
                    b'C' => keys.push(Key::Right),
                    b'D' => keys.push(Key::Left),
                    b'H' => keys.push(Key::Home),
                    b'F' => keys.push(Key::End),
                    _ => {}
                }
                Some(3)
            }
            b'\r' | b'\n' => {
                keys.push(Key::Newline);
                Some(2)
            }
            0x7f | 0x08 => {
                keys.push(Key::DeleteWord);
                Some(2)
            }
            b'b' => {
                keys.push(Key::WordLeft);
                Some(2)
            }
            b'f' => {
                keys.push(Key::WordRight);
                Some(2)
            }
            0x1b => {
                keys.push(Key::Esc);
                Some(1)
            }
            _ => Some(2), // Alt with a key that means nothing here
        }
    }
}

// the start mark is read in `escape`; this keeps the two marks side by side for a reader
const _: () = assert!(PASTE_START.len() == PASTE_END.len());

#[cfg(test)]
mod tests {
    use super::*;

    fn keys(chunks: &[&[u8]]) -> Vec<Key> {
        let (mut d, mut out) = (Decoder::default(), Vec::new());
        for chunk in chunks {
            d.feed(chunk, &mut out);
        }
        out
    }

    #[test]
    fn plain_keys_and_arrows() {
        assert_eq!(keys(&[b"a\xc3\xa9\r"]), vec![Key::Char('a'), Key::Char('é'), Key::Enter]);
        assert_eq!(keys(&[b"\x1b[A\x1b[B\x1b[C\x1b[D\x1bOH\x1b[F\x1b[3~"]),
                   vec![Key::Up, Key::Down, Key::Right, Key::Left, Key::Home, Key::End, Key::Delete]);
        assert_eq!(keys(&[b"\x03\x04\x7f\x17\x15\x0b\t"]),
                   vec![Key::CtrlC, Key::CtrlD, Key::Backspace, Key::DeleteWord, Key::KillToStart, Key::KillToEnd, Key::Tab]);
        assert_eq!(keys(&[b"\x1b\r", b"\x1b[13;2u", b"\n"]), vec![Key::Newline, Key::Newline, Key::Newline]);
        assert_eq!(keys(&[b"\x1b[Z"]), vec![Key::BackTab]);
    }

    #[test]
    fn a_key_that_comes_in_two_pieces() {
        assert_eq!(keys(&[b"\x1b", b"[", b"A"]), vec![Key::Up]);
        assert_eq!(keys(&[b"\xf0\x9f", b"\x8c\xb1"]), vec![Key::Char('🌱')]);
    }

    #[test]
    fn escape_alone_is_the_escape_key_once_nothing_follows() {
        let (mut d, mut out) = (Decoder::default(), Vec::new());
        d.feed(b"\x1b", &mut out);
        assert!(out.is_empty() && d.pending());
        d.flush(&mut out);
        assert_eq!(out, vec![Key::Esc]);
        assert!(!d.pending());
    }

    #[test]
    fn pasted_text_comes_as_one_key_with_its_line_breaks() {
        assert_eq!(keys(&[b"x\x1b[200~one\r\ntwo\x1b[", b"201~y"]),
                   vec![Key::Char('x'), Key::Paste("one\r\ntwo".to_string()), Key::Char('y')]);
        // an Enter inside pasted text sends nothing
        assert!(!keys(&[b"\x1b[200~rm -rf\r"]).contains(&Key::Enter));
    }
}
