# bonsai in the terminal

A coding agent for the terminal, in Rust. Say what you want changed in a project: the model works
on a copy of the folder inside the box, you see the diff, and nothing is written until you say yes.

It is tested with stand-ins for the model. It has not been measured with the real one.

```
cli/build.sh --install        # builds the program and links it into ~/.local/bin

bonsai                        # a prompt in the folder you are in
bonsai "fix the failing test" # ...that starts with this task
bonsai -p "task"              # one task, no prompt; written only with --yes
bonsai runs                   # the earlier runs in this folder
bonsai apply [ID]             # write the change of an earlier run
bonsai doctor                 # what bonsai needs, and whether it is there
bonsai box run COMMAND        # run a command in the box, on a copy of the folder
```

At the prompt: `/ask` a question, `/code` a task, `/diff`, `/apply`, `/undo`, `/run`, `/mode`,
`/model`, `/status`, `/help`. Esc stops whatever is going on.

When a change is ready: `y` writes it, `n` does not, `d` shows the whole diff, `r` tries a command
on a copy that has the change.

## Modes

| | |
|---|---|
| `box` (default) | the change is tried in a fresh box first, then you are asked |
| `ask` | you are shown the change and asked |
| `diff` | the whole diff is shown, and you are asked |
| `no` | the change is kept but not written |
| `yes` | the change is written without asking; `/undo` takes it back |

## How it is built

`cli/` holds the terminal only: keys, drawing, the prompt. It starts bonsai's Python engine
(`bonsai/engine.py`) and talks to it over a pipe, one JSON object a line. The loop, the box and the
checks before a file is written exist once, in Python, and are shared with the window.

## Checks

```
cargo test                                 # unit tests, in cli/
python3 cli/check.py                       # the program at a terminal nobody sees
python3 -m unittest tests.test_engine      # the engine, with a stand-in model
python3 cli/check_box.py                   # the real box against hostile code; needs Docker
```
