"""
Error analysis: finds the wrong predictions of a method and prepares them for
manual analysis.

What the script does:
1. Gets the predictions of a method for each test set.
   - baseline: trains the TF-IDF baseline (src/baseline.py) and predicts.
   - any other method (e.g. xlmr): reads results/<method>/predictions_<dataset>.csv
2. Compares predictions with the gold labels, one row per (sentence, aspect).
   Three kinds of errors:
     missed_aspect    the aspect is in the gold labels, the model did not find it
     false_aspect     the model found an aspect that is not in the gold labels
     wrong_sentiment  the aspect was found, but with the wrong sentiment
   Gold "conflict" labels: only detection is checked, not sentiment.
3. Saves:
   - results/<method>/predictions_<dataset>.csv   predicted labels (no text)
   - results/error_analysis/<method>_summary.csv  number of errors per
     dataset, domain, aspect and kind of error (no text)
   - data/error_analysis/<method>_<dataset>_errors.csv  all errors with text
   - data/error_analysis/<method>_<dataset>_sample.csv  a random sample of
     errors with empty columns error_type and note, for manual analysis

Files with review text go to data/error_analysis/, which is not in the
repository, because the Bosnian reviews may not be redistributed (see README).

Manual step (done by us, not by the script): open the *_sample.csv file and
fill error_type and note for at least 10 errors, using the error types in
docs/ERROR_ANALYSIS.md. The sample file is never overwritten, so the manual
work is not lost when the script is run again.

Format of a predictions file (the same for every method):
    sentence_id, food, staff, price, location
with the labels none / positive / negative / neutral.

Run from the project root, after src/preprocess.py:
    python src/error_analysis.py                       # baseline, all test sets
    python src/error_analysis.py --method xlmr         # other method
    python src/error_analysis.py --datasets bs_test    # only some test sets
"""
import argparse
import os
import re

import pandas as pd

from baseline import ASPECTS, load, train

SEED = 42
SAMPLE_SIZE = 30            # errors per test set in the sample for manual analysis
TEST_SETS = ["en_test", "tr_test", "bs_test"]

RESULTS_DIR = "results"
SUMMARY_DIR = os.path.join("results", "error_analysis")
TEXT_DIR = os.path.join("data", "error_analysis")   # not in the repository

# Words that turn the meaning around. Used only as a hint for the manual analysis.
NEGATION = re.compile(
    r"\b(ne|nije|nisu|nismo|nisam|nema|nemaju|bez|nikad|nikako|ni"      # Bosnian
    r"|not|no|never|without|nothing|n't"                                 # English
    r"|değil|yok|hiç)\b",                                                # Turkish
    re.IGNORECASE,
)


def baseline_predictions(df, model):
    """Predicted label per aspect: none if the detector says no,
    otherwise the sentiment from the sentiment classifier."""
    det_vec, detectors, sent_vec, sent_clf = model
    X = det_vec.transform(df["text"])
    pred = pd.DataFrame({"sentence_id": df["sentence_id"].values})
    for a in ASPECTS:
        found = detectors[a].predict(X)
        sentiment = sent_clf.predict(sent_vec.transform("__" + a + "__ " + df["text"]))
        pred[a] = ["none" if f == 0 else s for f, s in zip(found, sentiment)]
    return pred


def error_kind(gold, pred):
    """Returns the kind of error, or None if the prediction is correct."""
    if gold == "none" and pred == "none":
        return None
    if gold == "none":
        return "false_aspect"
    if pred == "none":
        return "missed_aspect"
    if gold == "conflict" or gold == pred:
        return None
    return "wrong_sentiment"


def find_errors(df, pred):
    """One row per wrong (sentence, aspect) pair."""
    merged = df.merge(pred, on="sentence_id", suffixes=("", "_pred"))
    if len(merged) != len(df):
        raise ValueError("The predictions do not match the sentences of the test set.")

    rows = []
    for _, r in merged.iterrows():
        n_gold = sum(r[a] != "none" for a in ASPECTS)
        for a in ASPECTS:
            kind = error_kind(r[a], r[a + "_pred"])
            if kind is None:
                continue
            rows.append({
                "sentence_id": r["sentence_id"],
                "domain": r["domain"],
                "text": r["text"],
                "aspect": a,
                "gold": r[a],
                "pred": r[a + "_pred"],
                "error_kind": kind,
                # hints for the manual analysis
                "n_gold_aspects": n_gold,
                "has_negation": bool(NEGATION.search(r["text"])),
                "n_words": len(r["text"].split()),
            })
    return pd.DataFrame(rows)


def make_sample(errors, n, seed):
    """Random sample with errors of every kind (as equal as possible)."""
    kinds = sorted(errors["error_kind"].unique())
    per_kind = max(1, n // len(kinds))
    parts = [g.sample(min(len(g), per_kind), random_state=seed)
             for _, g in errors.groupby("error_kind")]
    sample = pd.concat(parts)
    rest = errors.drop(sample.index)
    if len(sample) < n and len(rest):           # fill up to n from the other errors
        sample = pd.concat([sample, rest.sample(min(len(rest), n - len(sample)), random_state=seed)])
    sample = sample.sort_values("sentence_id").copy()
    sample["error_type"] = ""
    sample["note"] = ""
    return sample


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--method", default="baseline")
    parser.add_argument("--datasets", nargs="+", default=TEST_SETS)
    args = parser.parse_args()

    pred_dir = os.path.join(RESULTS_DIR, args.method)
    for d in (pred_dir, SUMMARY_DIR, TEXT_DIR):
        os.makedirs(d, exist_ok=True)

    model = train(load("en_train")) if args.method == "baseline" else None

    summaries = []
    for name in args.datasets:
        df = load(name)
        if df is None:
            print(f"{name}.csv not found, skipped")
            continue

        pred_path = os.path.join(pred_dir, f"predictions_{name}.csv")
        if model is not None:
            pred = baseline_predictions(df, model)
            pred.to_csv(pred_path, index=False, encoding="utf-8")
        elif os.path.exists(pred_path):
            pred = pd.read_csv(pred_path, encoding="utf-8")
        else:
            print(f"{pred_path} not found, skipped")
            continue

        errors = find_errors(df, pred)
        errors.to_csv(os.path.join(TEXT_DIR, f"{args.method}_{name}_errors.csv"),
                      index=False, encoding="utf-8")

        sample_path = os.path.join(TEXT_DIR, f"{args.method}_{name}_sample.csv")
        if os.path.exists(sample_path):
            print(f"{sample_path} already exists, not overwritten")
        else:
            make_sample(errors, SAMPLE_SIZE, SEED).to_csv(sample_path, index=False, encoding="utf-8-sig")

        counts = (errors.groupby(["domain", "aspect", "error_kind"]).size()
                  .rename("errors").reset_index())
        counts.insert(0, "dataset", name)
        summaries.append(counts)

        by_kind = errors["error_kind"].value_counts().to_dict()
        print(f"{name}: {len(df)} sentences, {len(errors)} errors {by_kind}")

    if summaries:
        summary = pd.concat(summaries)
        summary_path = os.path.join(SUMMARY_DIR, f"{args.method}_summary.csv")
        summary.to_csv(summary_path, index=False)
        print("\nSaved summary to", summary_path)
        print("Saved errors and samples (with text) to", TEXT_DIR)


if __name__ == "__main__":
    main()
