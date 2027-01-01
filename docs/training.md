# Training

## The idea

harness-cg showed that a 27B model gets much better at long texts when it is fine-tuned on traces
of good harness use. The question here was whether that carries down to a 9B model that fits on a
laptop. On the benchmark, it does.

## SFT: what was done

| | |
|---|---|
| Base model | Qwen3.5-9B |
| Data | harness-cg's released LooGLE traces (`a1zhang/synthetic-rlm-sft-data`), written by a 27B teacher on synthetic documents |
| Size | 281 trajectories kept, 13 held out; 1,040 training samples, one per model turn |
| Method | LoRA, rank 32, on the attention and feed-forward layers; 3 epochs, learning rate 1e-4 |
| Cost | 38 minutes on one H100, $3.34. With the first evaluations, $9.97 |
| Result | A 160 MB adapter, loaded beside the unchanged 4-bit model |

On the held-out turns, loss per token went from 1.09 to 0.17 and next-token accuracy from 76% to
95%. It was already at 0.19 after one epoch, so one would probably do.

**What changed in how the model works.** Untrained, it explores one small step at a time and runs
out of turns: 73% of questions end without an answer. Trained, it uses one sub-call to turn the
question into parameters, writes one program that parses the whole document, and answers.

## The runs so far

| Run | What is different | State |
|---|---|---|
| `sft-loogle-a` | The recipe above | Done. This is the adapter in the results |
| `sft-loogle-b` | Past replies written exactly as generated | Done. Same quality within the noise, and less than half the new tokens read in the main conversation |
| `sft-loogle-c` | Plus 3,000 examples of handing a task to a fresh run | Interrupted in its second pass |
| `sft-wide-d` | A mix of all eight task families of the traces | Interrupted early, no result |

The last two stopped when the compute budget ran out.

## RL: not done yet

No model here was trained with reinforcement learning. What has to come first:

1. **Questions worth rewarding.** The adapter learned the programs of one benchmark, not a general
   skill. RL on the same questions would sharpen the same habit. It needs everyday questions with
   answers that can be checked.
2. **SFT on those questions first**, in the harness as it is now, with `search()`.
3. **A test that can see the gain.** Two identical runs on the 54-question sample came out 11
   points apart. A smaller step than that would not show.

## Running it

Jobs run on Modal. The evaluation uses harness-cg, which is not part of this repository:

```
git clone https://github.com/alexzhang13/harness-cg        # beside train/; used at commit 5272afd
uvx modal run train/modal_app.py::fetch --what model
uvx modal run train/modal_app.py::fetch --what data
uvx modal run train/modal_app.py::smoke                    # a tiny model, to test the plumbing
uvx modal run --detach train/modal_app.py::sft --run sft-loogle-a
python3 train/report.py train/results/baseline-all train/results/sft-a-e3-all
```

The header of `train/modal_app.py` lists every job and option.
