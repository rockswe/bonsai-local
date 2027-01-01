# The harness

## The loop (`bonsai/rlm.py`)

The model sees the question and a description of a Python session, never the document. Each turn
it writes one block of code, the block runs in the box, and the model reads what was printed (cut
at 20,000 characters). In the session it has:

- `context`: the whole text, or the files of a folder
- `llm_query(prompt)` and `llm_query_batched(prompts)`: the same model on a piece of text
- `search(query, k=5)`: the best matching passages, if the run is given it
- `answer`: where it puts the final answer

`bonsai ask` stops at 12 turns or 20 minutes unless told otherwise.

The prompts and message layout follow harness-cg closely, because a model trained in a format
depends on that format. This was checked by replay: 54 recorded runs were fed through this loop,
and 52 came out identical to the character. The other 2 differ only where the code printed a
Python set, whose order changes from run to run.

## What was added to it

- **A best answer at the limit.** A run that is out of turns or time is asked once more for its
  best answer so far. Over 144 runs on a code folder, 65 of 72 gave an answer with this and the
  next change, 55 of 72 without. 53 and 50 were right.
- **The real size of a sub-call.** The prompt tells the plain model how much text a sub-call can
  take on this machine. It then sends smaller pieces: none over 25,000 characters, where 15 of 31
  were before.
- **Search.** `bonsai/finder.py` cuts the text into passages and ranks them by meaning (a 0.6B
  embedding model that runs locally), with a bonus for rare words the query shares. Merging two
  ranked lists, the usual way, did worse here than meaning alone. Names and codes need the bonus.

## The box (`bonsai/box/`)

A Docker container made for one question and removed afterwards:

- no network, no folder of the machine, a read-only system, an unprivileged account
- 2 cores, 2 GB of memory, 128 processes, a scratch folder held in memory
- a system-call filter stricter than Docker's default (323 calls allowed, not 381)
- one way in and out: JSON lines over standard input and output, which the app treats as text
  from a stranger

12 checks try to break out before any model-written code runs, and no code is sent if one fails.
`bin/bonsai --box-check` runs the thorough 18. `cli/check_box.py` plays a hostile model through
the whole coding flow: 69 attempts in the box, all refused.

## Keeping the prompt cheap

Reading is what costs on a laptop: about 250 tokens a second. llama.cpp can only reuse what it
has read if the new prompt begins exactly like the old one. The model's own chat template rewrites
the previous reply each turn, so that reply is read twice. `bonsai/prompt.py` writes past replies
exactly as they were generated. An adapter trained with that layout read 3,412 new tokens per
benchmark question in its main conversation, where the first adapter read 7,472.

Long runs are paced, and held while the processor is over a temperature limit, so the laptop does
not run hot.
