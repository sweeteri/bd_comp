# PestCLEF step 5: metric optimization

## Scoring implementation

The scorer now follows the organizers’ published evaluation protocol: subject/object predictions must equal one of the reference node’s accepted forms; comparisons ignore case and whitespace but preserve punctuation and inflection. Predicates ignore case, whitespace, and underscores. Predictions that match the same reference edge are deduplicated before scoring. Empty-reference documents score 1 only when the prediction is also empty. See the [PestCLEF overview paper, §2.2](https://ceur-ws.org/Vol-4283/paper319.pdf).

`baseline.py::score` implements these rules, with one-to-one edge association before deduplication. This replaces our earlier permissive scorer, which also removed punctuation and over-counted alias variants. All scores below use the updated scorer.

## Retrieval settings

| Setting | Dev macro-F1 | Dev micro-F1 | 5-fold train mean macro-F1 |
|---|---:|---:|---:|
| TF-IDF, top-1 train neighbor, 600-char window | **0.3901** | 0.3855 | 0.3469 |
| TF-IDF, top-3 train neighbors, 600-char window | 0.3853 | **0.3931** | **0.3583** |
| Lexical edge transfer, 600-char window, `Occurs_on` support ≥3 | 0.3521 | 0.3455 | 0.3367 |

I retained top-3 for the test submission: it gives the best mean macro-F1 across the five fixed, seed-42 folds. Top-1 is slightly better on this one dev split, but has lower cross-validation macro-F1. The five top-3 fold scores are 0.3190, 0.4261, 0.3297, 0.3098, and 0.4066.

## Per-predicate dev results (top-3)

| Predicate | Precision | Recall | F1 |
|---|---:|---:|---:|
| Affects | 0.652 | 0.500 | 0.566 |
| Causes | 0.688 | 0.407 | 0.512 |
| Dispersed_by | 0.000 | 0.000 | 0.000 |
| Found_on | 0.732 | 0.491 | 0.588 |
| Located_in | 0.608 | 0.255 | 0.359 |
| Occurs_on | 0.323 | 0.211 | 0.255 |
| Transmits | 1.000 | 0.200 | 0.333 |

Official deduplication reduced the 400 raw top-3 edges to 336 scored predictions on dev. Of 656 gold dev edges, 111 have an exact normalized predicate plus accepted-alias-set match in train; for 320 edges, train has at least one matching subject alias and one matching object alias.

## Threshold and feature experiments

A coordinate search over per-predicate nearest-source rank cutoffs reached 0.4167 macro-F1 on dev. The selected cutoffs were highly specific to that split. Applied unchanged to the five train folds, they averaged 0.3567 macro-F1, slightly below the shared top-3 threshold’s 0.3583. I did not use them in test predictions.

Layout ablations also did not improve the shared top-3 model: requiring both endpoints to appear in one HTML paragraph gave 0.3760 macro-F1; boosting heading tokens in the TF-IDF representation gave 0.3660. The full-text representation remains selected.

The experimental TBA-trained `Dispersed_by` classifier produced 258 edges at the tested strict threshold, matched none of the 16 dev gold edges, and lowered merged macro-F1 from 0.3853 to 0.3111. It is not included in the submission. `Dispersed_by` remains the clearest target for a better relation model.

## Current artifacts

- `baseline.py`: lexical baseline and official-rule scorer.
- `retrieval_baseline.py`: selected TF-IDF retrieval model and submission generator.
- `tba_dispersed_model.py`: unsuccessful experimental classifier, kept for reference.
- `retrieval_predictions_dev.json`: top-3 dev predictions.
- `retrieval_predictions_test.json`: top-3 test predictions.
- `submission.csv`: current test submission.
- `corpus_report.md`: corpus statistics and relation type constraints.
