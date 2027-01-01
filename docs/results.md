# Results

Raw results are in `train/results/` (cloud) and `measure/results/` (laptop).

## LooGLE-v2, 206 held-out documents

Untrained 19.4, with the SFT adapter 68.4. The trained model did better on 114 questions and worse
on 12. For scale, harness-cg reports 51.4 for an untrained 27B model in the harness and 82.0 for
the same model trained on traces.

**On the 4-bit file a laptop runs**, on a 54-question sample: 73.9, and 62.8 when the same run was
repeated. Full precision scored 70.2 on those questions. In bonsai's own loop with the laptop's
smaller context, the score was 62.0. So nothing large is lost on the way to the laptop, but this
sample cannot show a difference smaller than about 12 points.

**Is the score earned?** I checked for ways it could be too good:

- The model's code cannot reach the expected answers, and none of 284 saved runs tried to.
- Of the multiple-choice answers it gave, 85% were right, where guessing gives 25%.
- No test document was found in the training data. 54 of the 206 were checked.
- But the question formats are not new to it: for 18 of those 54 the question stands word for word
  in the training data, about another document. On finance questions training mostly taught it to
  finish. 74% of the answers it gives are right, before and after.

The score says that a 9B model can learn the programs for a few kinds of document. It does not say
that the model became good at long texts in general.

## Questions about a code folder

Twelve questions about bonsai's own source, asked three times in each of two loop settings:

| | Right |
|---|---|
| Untrained | 56 of 72 (78%) |
| SFT adapter | 47 of 72 (65%) |

In 17 of its 72 runs the adapter ran the benchmark's program on a question it does not fit, and was
right in 5 of those. In its other 55 runs it was right 76% of the time, about as often as the
untrained model.

## Questions about a personal library

An invented person's chats, mail, notes and calendar: 580,000 characters in English, German and
Turkish, five minutes per question, on the laptop.

| | Untrained | SFT adapter | Untrained + search |
|---|---|---|---|
| All 20 questions | 6 | 3 | not finished |
| The 14 asked in all three setups | 6 | 3 | **12** |

With search, 11 of the 12 right answers came before the time limit, in 172 seconds on average. The
model used the function without being trained to. The five questions that need many places in the
library have not been asked with search yet.

## Chat

24 short cases, each asked twice with the adapter off and twice with it on: 44 of 44 checkable
answers right either way. Writing is 16% slower with the adapter.

## What these numbers do not show

- One training run and one full evaluation per setup.
- The folder and library tests are small, and I wrote them. The library is tidier than real files.
- The search weights were chosen on the same library the search was tested on.
- `bonsai code` has not been measured with the real model.
