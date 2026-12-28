# Engineering log

Real bugs (symptom, root cause, fix, lesson) and failed ideas (with numbers), newest last.

## 2 Dec 2026: LightGBM scores saturated at 1.0 and the ranking came down to tie order

- **Symptom.** The same LightGBM on the same features scored validation PR-AUC 0.9805 in one
  script and 0.9511 in another; the only difference was the order DuckDB returned rows within a
  step. A model on fewer features (no hour) scored higher than the full one, at "best iteration
  1". Traced per iteration over three row orders: PR-AUC jumped between 0.90 and 0.99 from one
  iteration to the next, and fell to 0.28 to 0.74 by 400 trees. Training PR-AUC (0.83 to 0.87)
  was below validation.
- **Root cause.** Leaf values exploded: the largest was 41,889 within 60 trees and 2.4 million by
  400. A LightGBM leaf's value is minus the sum of gradients over the sum of hessians; in
  near-pure leaves of rows the model is already sure about, the hessian sum is tiny, and with the
  default L2 penalty of 0 nothing stops the division blowing up. Scores then saturate at exactly
  1.0 for honest and fraud rows alike, and PR-AUC depends on how ties happen to be ordered. Early
  stopping on LightGBM's own average precision (which also disagreed with scikit-learn's: 0.969
  against 0.954 at the same iteration) then picked noisy peaks.
- **Fix.** Experiment 3a: `lambda_l2` 10 keeps the largest leaf at 6, no score reaches 1.0, and
  validation PR-AUC is 0.999 with a spread of 0.002 across row orders, flat from 50 to 400 trees.
  Training uses a fixed 200 rounds and no early stopping. A small synthetic dataset could not
  reproduce the explosion (leaves stayed near 5 with or without the penalty), so the guard is a
  test on the exported model instead.
- **Lesson.** When a metric moves with row order, look at the model, not the metric. Saturated
  probabilities turn a ranking metric into a tie-breaking lottery.

## 2 Dec 2026: the pipeline gave different models on identical runs

- **Symptom.** Running the threshold script twice gave different isotonic calibration levels
  (0.0645 and 0.9965 in one run, 0.0625 and 0.9918 in the next) with no code change.
- **Root cause.** `dataset.load` sorted by `step` only. Within a step, DuckDB returns rows in
  whatever order its threads finish, so the training rows arrived in a different order each
  run, and LightGBM's result depends slightly on row order (floating-point sums in a different
  order; experiment 3a measured a 0.002 PR-AUC spread from order alone). Everything downstream
  (calibration, thresholds) inherited the difference.
- **Fix.** Sort by `step, nameOrig, nameDest, amount`, which is unique in PaySim (0 duplicates
  out of 6,362,620). Two full loads and trainings now give bit-identical raw scores.
- **Lesson.** `ORDER BY` with ties is not an order. A model is reproducible only if its input
  order is.

## 2 Dec 2026: failed idea, thresholds on a calibrated probability at the edge of the cost minimum

- **What I tried.** Choose the review threshold where expected cost is lowest and the block
  threshold where precision reaches 99%, both on isotonic-calibrated probabilities.
- **Numbers.** The calibration had 3 to 14 levels; the chosen review and block thresholds were
  equal (0.9965), leaving no review band, and the same at every review cost from 1 to 1,000 GHS.
  With the validation halves swapped the levels moved (about 0.06 and 1.0 against 0.98 and
  1.0), so the threshold depended on which half fitted the calibration.
  Moving to raw scores, the cost minimum was flat across a gap (-4.63 to 3.52) and taking its
  edge put the threshold on the lowest fraud; the block threshold fell below the review one.
- **Fix.** Thresholds on the raw score; review at the middle of the minimum-cost gap (-0.56);
  block from the lowest score at or above it with 99.9% precision (3.52). Chosen on either half
  of validation and applied to the other: 100% of fraud money caught, 0 honest blocked.
- **Lesson.** When data separates perfectly, "the optimum" is an interval; where you stand in it
  is a decision about robustness, not something the data can choose for you.

## 2 Dec 2026: serde_json read some floats one bit wrong

- **Symptom.** The first Rust parity test failed on case 12: the Rust feature `amount_share`
  was 1.8719126150337975 and the expected value from `model/parity.json` 1.8719126150337977.
- **Root cause.** Not the division: Python and Rust both compute ...975, as IEEE 754 requires.
  The file says ...975 too. serde_json's default float parser is fast but not always correctly
  rounded, and read the file's ...975 as ...977. Without the fix it misread 48 of the 8,000
  feature values in the parity set (48 of 1,000 cases). The same parser would read every tree
  threshold and leaf value in the model bundle, so splits near a threshold could go the wrong
  way.
- **Fix.** serde_json's `float_roundtrip` feature (correctly rounded parsing). All 1,000 cases
  now match bit for bit.
- **Lesson.** "Parse a float" is not one operation; exact round-tripping is a feature you have
  to ask for. Bit-for-bit parity tests find this; tolerance-based ones would have hidden it.
