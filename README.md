<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/logo-dark.svg">
    <img src="docs/img/logo-light.svg" width="440" alt="bonsai">
  </picture>
</h1>

<p align="center">
  A local AI assistant for ordinary computers: a 9B model on a laptop with 16 to 32 GB of memory,<br>
  answering questions about text far too long for it to read.
</p>

<p align="center">
  <a href="docs/harness.md">Harness</a> ·
  <a href="docs/training.md">Training</a> ·
  <a href="docs/results.md">Results</a> ·
  <a href="#running-it">Running it</a>
</p>

Small models do badly on long tasks mostly because their context fills up. It gets slow, it takes
memory, and answers get worse. bonsai attacks that from two sides:

1. **The harness.** The model never sees the long text. It gets a Python session that holds the
   text, writes code to search and cut it, and calls itself on the pieces that matter.
2. **The model.** A LoRA adapter, trained with supervised fine-tuning (SFT) on traces of good
   harness use, teaches a 9B model to work that way.

## Where it stands

**On the benchmark it was trained for, SFT took the model from 19.4 to 68.4.** LooGLE-v2, 206
held-out real documents of 2 to 5.9 million characters each (company filings, code repositories,
game logs):

| Qwen3.5-9B in the harness | Score | Gave an answer | Turns (median) | Time per question (median, H100) |
|---|---|---|---|---|
| Untrained | 19.4 | 27% | 12 | 157 s |
| With the SFT adapter | **68.4** | 85% | 5 | 39 s |

| Score by kind of document | Code (63) | Finance (108) | Game logs (35) |
|---|---|---|---|
| Untrained | 3.1 | 24.1 | 34.3 |
| With the SFT adapter | 84.0 | 56.5 | 77.1 |

**Outside that benchmark the adapter does not help yet.** It sometimes runs the benchmark's
program on questions it does not fit:

| Questions of my own | Untrained | SFT adapter | Untrained + `search()` |
|---|---|---|---|
| About a code folder (72 runs each) | **78%** | 65% | not run |
| About a 580,000-character library of chats, mail and notes (14 questions asked in all three setups) | 6 | 3 | **12** |

So on everyday files a better tool in the harness has helped more than this round of training.
The next adapter has to be trained on everyday questions, with that tool in the loop.

**There is no reinforcement learning here yet.** Everything trained so far is SFT. RL is a later
step, and [docs/training.md](docs/training.md) says what has to be in place first.

## How a question is answered

```
 question ──▶ model ──writes code──▶ the box: a locked-down container
                ▲                      holds the long text as `context`
                │                      runs the code, prints a short result
                └──────result──────────┘
                                       └─ llm_query(piece): the same model on a small piece
                                       └─ search(query): passages by words and by meaning
```

Model-written code only runs in the box: no network, no folder of your machine, a read-only
system, and limits on memory, processes and time. Its guardrails are tested before each run.

## What is in it

| | State |
|---|---|
| Chat, in a window or a terminal | Works, tested with the real model |
| `ask`: questions about a file or folder | Works, measured (see above) |
| `code`: a change made on a copy, shown as a diff, written only on your yes | Built and tested with a stand-in model; not measured with the real one |
| Personal agent with memory over your own notes and mail | Designed, not built |

On an M3 Pro with 18 GB: 26 to 28 tokens a second, 6 to 7 GB of GPU memory.

## Running it

You need Python 3.11 or later, `llama-server` (`brew install llama.cpp`), Docker for `ask` and
`code`, and the model file `Qwen_Qwen3.5-9B-Q4_K_M.gguf` (6.2 GB, from bartowski on Hugging Face)
in `~/.cache/pocket-rlm/models/qwen3.5-9b-q4_k_m/`. `bin/bonsai --where` shows the config file,
where that path can be changed.

```
bin/bonsai                              # the window, in your browser
bin/bonsai --terminal                   # chat in the terminal
bin/bonsai --box-setup                  # build the box, once
bin/bonsai ask PATH "question" --plain --search    # the best setup so far for your own files
bin/bonsai code PATH "task"             # a change to a project
```

The adapter file is not published here. Without it, use `--plain` with `ask`; the chat starts
with the plain model by itself. bonsai has been developed and run on macOS only.

```
python3 -m unittest discover -s tests   # no model needed; box tests are skipped without Docker
python3 measure/standin.py              # try the window with a stand-in model
```

## Layout

| Folder | |
|---|---|
| `bonsai/` | the program: the loop (`rlm.py`), the sandbox (`box/`), search (`finder.py`), chat, model server |
| `train/` | training and evaluation jobs on [Modal](https://modal.com), and their result tables |
| `measure/` | tests with the real model, their questions and raw results |
| `gui/`, `app/`, `cli/` | the window, the macOS app around it, the terminal program (Rust) |
| `tests/` | unit tests |
| `docs/` | harness, training, results |

## Credits

The harness design, its prompts, the LooGLE training traces and the evaluation come from
[harness-cg](https://github.com/alexzhang13/harness-cg) and its authors (MIT). Parts of
`bonsai/rlm.py`, `bonsai/chain.py` and `bonsai/box/worker.py` are adapted from it. The local
runtime, the sandbox, the search, the 9B adapter and the measurements are this project's.
The model is Qwen3.5-9B.

MIT, see [LICENSE](LICENSE).
