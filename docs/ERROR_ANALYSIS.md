# Error Analysis

The project requirements ask for at least 10 analysed errors. We analyse errors of the
baseline and of the main method (XLM-R) on the Bosnian test set, and a few English and
Turkish errors for comparison.

## How to run

    python src/error_analysis.py                  # baseline
    python src/error_analysis.py --method xlmr    # XLM-R, after results/xlmr/predictions_*.csv exist

The script writes:

| File | Contents | In the repository? |
|---|---|---|
| `results/<method>/predictions_<dataset>.csv` | predicted label per aspect | yes |
| `results/error_analysis/<method>_summary.csv` | number of errors per dataset, domain, aspect and kind | yes |
| `data/error_analysis/<method>_<dataset>_errors.csv` | all errors, with text | no (review text) |
| `data/error_analysis/<method>_<dataset>_sample.csv` | random sample of 30 errors for manual analysis | no (review text) |

## Kinds of errors (automatic)

| Kind | Meaning |
|---|---|
| `missed_aspect` | the aspect is in the gold labels, but the model did not find it |
| `false_aspect` | the model found an aspect that is not in the gold labels |
| `wrong_sentiment` | the aspect was found, but with the wrong sentiment |

## Error types (manual)

Open the `*_sample.csv` file and fill the column `error_type` with one of the types below,
and `note` with a short explanation. Use the hints `n_gold_aspects`, `has_negation` and
`n_words`, but always read the sentence.

| Error type | Description | Example |
|---|---|---|
| `language` | the model does not know the words (zero-shot on Bosnian/Turkish) | *"Ćevapi su bili odlični."* → food missed |
| `implicit` | the aspect is not named, only implied | *"Čekali smo 45 minuta."* → staff missed |
| `negation` | negation changes the meaning | *"Hrana nije loša."* |
| `irony` | sarcasm or irony | *"Baš brza usluga, samo sat čekanja."* |
| `multi_aspect` | several aspects in one sentence, one is missed or mixed up | *"Hrana super, ali konobar neljubazan."* |
| `domain` | hotel vocabulary that does not appear in restaurant training data | *"Recepcija je bila ljubazna."* |
| `keyword` | the model reacts to a word, not to the opinion | *"Naručili smo pizzu."* → food predicted |
| `neutral` | the difference between neutral and positive/negative is unclear | *"Hrana je OK."* |
| `annotation` | the gold label itself is questionable | |
| `other` | none of the above (explain in `note`) | |

## In the paper

Report the counts per kind and per error type, and show at least 10 errors in a table:
text (with an English translation for Bosnian), gold label, predicted label, error type.
Quote only short sentences from the Bosnian test set.
