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
