//! The engine: bonsai itself (`python3 -m bonsai.engine`), started here and spoken to over a pipe,
//! one JSON object on a line each way. See the top of bonsai/engine.py for what is said.

use std::collections::VecDeque;
use std::io::Write;
use std::os::fd::AsRawFd;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::time::{Duration, Instant};

use crate::json::Json;

const ERR_LINES_KEPT: usize = 30;

pub struct Engine {
    child: Child,
    stdin: Option<ChildStdin>,
    out_fd: i32,
    err_fd: i32,
    out_buf: Vec<u8>,
    err_buf: Vec<u8>,
    /// The last lines the engine wrote where errors go: shown if it stops by itself.
    pub err_tail: VecDeque<String>,
    pub alive: bool,
    out_open: bool,
    err_open: bool,
    /// How it was started, for `doctor` and for an error.
    pub started_as: String,
}

/// The folder that holds bonsai's Python package: named by BONSAI_ROOT, or found above this
/// program's own file, or the one this program was built in.
pub fn root() -> Option<PathBuf> {
    let holds = |dir: &Path| dir.join("bonsai").join("engine.py").is_file();
    if let Some(named) = std::env::var_os("BONSAI_ROOT") {
        return Some(PathBuf::from(named));
    }
    if let Ok(exe) = std::env::current_exe().and_then(std::fs::canonicalize) {
        if let Some(found) = exe.ancestors().skip(1).find(|dir| holds(dir)) {
            return Some(found.to_path_buf());
        }
    }
    let built = Path::new(env!("CARGO_MANIFEST_DIR")).parent()?;
    if holds(built) {
        return Some(built.to_path_buf());
    }
    None
}

pub fn python() -> String {
    std::env::var("BONSAI_PYTHON").ok().filter(|p| !p.is_empty()).unwrap_or_else(|| "python3".to_string())
}

/// A command with bonsai's package where Python finds it.
pub fn with_package(command: &mut Command) {
    if let Some(root) = root() {
        let mut path = root.into_os_string();
        if let Some(more) = std::env::var_os("PYTHONPATH").filter(|p| !p.is_empty()) {
            path.push(":");
            path.push(more);
        }
        command.env("PYTHONPATH", path);
    }
}

fn nonblocking(fd: i32) {
    unsafe {
        let flags = libc::fcntl(fd, libc::F_GETFL);
        libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK);
    }
}

/// Everything that can be read from a pipe right now. False once its other end is closed.
fn drain(fd: i32, into: &mut Vec<u8>) -> bool {
    let mut chunk = [0u8; 65536];
    loop {
        let n = unsafe { libc::read(fd, chunk.as_mut_ptr() as *mut libc::c_void, chunk.len()) };
        if n > 0 {
            into.extend_from_slice(&chunk[..n as usize]);
        } else if n == 0 {
            return false;
        } else {
            let err = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
            if err == libc::EINTR {
                continue;
            }
            return err == libc::EAGAIN || err == libc::EWOULDBLOCK;
        }
    }
}

impl Engine {
    pub fn start() -> Result<Engine, String> {
        // BONSAI_ENGINE names another command to speak to (words split at spaces): the stand-in of measure/cli_standin.py
        let words: Vec<String> = match std::env::var("BONSAI_ENGINE").ok().filter(|c| !c.trim().is_empty()) {
            Some(other) => other.split_whitespace().map(str::to_string).collect(),
            None => vec![python(), "-m".to_string(), "bonsai.engine".to_string()],
        };
        let mut command = Command::new(&words[0]);
        command.args(&words[1..]).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        with_package(&mut command);
        // A group of its own: Ctrl-C at the terminal reaches this program only, which asks the engine to
        // stop in order. The engine ends by itself when this program does (its end of the pipe closes).
        command.process_group(0);
        let started_as = words.join(" ");
        let mut child = command.spawn().map_err(|e| format!("could not start `{started_as}`: {e}"))?;
        let stdin = child.stdin.take();
        let out_fd = child.stdout.as_ref().map(|s| s.as_raw_fd()).unwrap_or(-1);
        let err_fd = child.stderr.as_ref().map(|s| s.as_raw_fd()).unwrap_or(-1);
        nonblocking(out_fd);
        nonblocking(err_fd);
        Ok(Engine { child, stdin, out_fd, err_fd, out_buf: Vec::new(), err_buf: Vec::new(), err_tail: VecDeque::new(),
                    alive: true, out_open: true, err_open: true, started_as })
    }

    pub fn send(&mut self, request: &Json) {
        let mut line = request.line();
        line.push('\n');
        let sent = match self.stdin.as_mut() {
            Some(pipe) => pipe.write_all(line.as_bytes()).and_then(|_| pipe.flush()).is_ok(),
            None => false,
        };
        if !sent {
            self.alive = false;
        }
    }

    /// Wait until the engine or the keyboard has something, or the time is up. Returns whether the keyboard has.
    pub fn wait(&mut self, keyboard: bool, timeout: Duration) -> bool {
        let mut fds = [
            libc::pollfd { fd: if self.out_open { self.out_fd } else { -1 }, events: libc::POLLIN, revents: 0 },
            libc::pollfd { fd: if self.err_open { self.err_fd } else { -1 }, events: libc::POLLIN, revents: 0 },
            libc::pollfd { fd: if keyboard { 0 } else { -1 }, events: libc::POLLIN, revents: 0 },
        ];
        let ms = timeout.as_millis().min(60_000) as libc::c_int;
        let ready = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, ms) };
        ready > 0 && fds[2].revents != 0
    }

    /// The events that have come, in order.
    pub fn events(&mut self) -> Vec<Json> {
        let mut events = Vec::new();
        if self.err_open {
            self.err_open = drain(self.err_fd, &mut self.err_buf);
            while let Some(end) = self.err_buf.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = self.err_buf.drain(..=end).collect();
                self.err_tail.push_back(String::from_utf8_lossy(&line).trim_end().to_string());
                while self.err_tail.len() > ERR_LINES_KEPT {
                    self.err_tail.pop_front();
                }
            }
        }
        if self.out_open {
            self.out_open = drain(self.out_fd, &mut self.out_buf);
            let mut from = 0;
            while let Some(len) = self.out_buf[from..].iter().position(|&b| b == b'\n') {
                let line = String::from_utf8_lossy(&self.out_buf[from..from + len]);
                if let Ok(event) = Json::parse(line.trim()) {
                    events.push(event);
                }
                from += len + 1;
            }
            self.out_buf.drain(..from);
            if !self.out_open {
                self.alive = false;
            }
        }
        events
    }

    /// Wait for an event of one of these kinds, and hand the others to `other`. None if the time runs
    /// out or the engine goes away first.
    pub fn until(&mut self, kinds: &[&str], timeout: Duration, mut other: impl FnMut(&Json)) -> Option<Json> {
        let deadline = Instant::now() + timeout;
        loop {
            for event in self.events() {
                if kinds.contains(&event.get("type").str()) {
                    return Some(event);
                }
                other(&event);
            }
            let now = Instant::now();
            if !self.alive || now >= deadline {
                return None;
            }
            self.wait(false, (deadline - now).min(Duration::from_millis(200)));
        }
    }

    /// Say goodbye. The engine stops a run that is going on and unloads the model, which can take a
    /// few seconds; it does so whether or not this program waits for it.
    pub fn quit(&mut self, patience: Duration) {
        if self.alive {
            self.send(&crate::json::obj(vec![("cmd", "quit".into())]));
        }
        self.stdin = None; // closes the pipe: an engine that missed the word sees the end of it
        let deadline = Instant::now() + patience;
        while Instant::now() < deadline {
            if let Ok(Some(_)) = self.child.try_wait() {
                return;
            }
            self.events();
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// What the engine wrote where errors go, most recent last.
    pub fn complaint(&self) -> String {
        self.err_tail.iter().cloned().collect::<Vec<_>>().join("\n")
    }
}
