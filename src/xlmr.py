"""
Main method: XLM-RoBERTa fine-tuned on English, tested zero-shot
on Turkish and Bosnian.

1. Aspect detection: one multi-label model for the four aspects.
2. Aspect sentiment: one model that reads the aspect and the sentence
   and predicts positive / negative / neutral.
"""
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup, set_seed)

SEEDS = [42, 43, 44]
MODEL_NAME = "xlm-roberta-base"
MAX_LENGTH = 128
BATCH_SIZE = 16
EPOCHS = 8
LR = 2e-5

PROCESSED_DIR = os.path.join("data", "processed")
OUT_DIR = os.path.join("results", "xlmr")
MODEL_DIR = "models"

ASPECTS = ["food", "staff", "price", "location"]
SENTIMENTS = ["positive", "negative", "neutral"]
TEST_SETS = ["en_val", "en_test", "tr_test", "bs_test"]

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def aspect_labels(df):
    return (df[ASPECTS] != "none").astype(int).values

def sentiment_pairs(df):
    rows = []
    for _, r in df.iterrows():
        for a in ASPECTS:
            if r[a] in SENTIMENTS:
                rows.append((a, r["text"], SENTIMENTS.index(r[a])))
    return rows

def collate(batch):
    texts, labels = zip(*batch)
    enc = tokenizer(list(texts), padding=True, truncation=True,
                    max_length=MAX_LENGTH, return_tensors="pt")
    enc["labels"] = torch.tensor(np.array(labels), dtype=torch.float)
    return enc

def collate_sent(batch):
    aspects, texts, labels = zip(*batch)
    enc = tokenizer(list(aspects), list(texts), padding=True, truncation="only_second",
                    max_length=MAX_LENGTH, return_tensors="pt")
    enc["labels"] = torch.tensor(labels)
    return enc

def predict_aspects(model, loader):
    """Returns 0/1 for each sentence and aspect."""
    model.eval()
    probs = []
    with torch.no_grad():
        for batch in loader:
            logits = model(**batch.to(device)).logits
            probs.append(torch.sigmoid(logits).cpu().numpy())
    return (np.concatenate(probs) >= 0.5).astype(int)


def predict_sentiment(model, loader):
    """Returns the index of the predicted sentiment for each pair."""
    model.eval()
    preds = []
    with torch.no_grad():
        for batch in loader:
            preds.append(model(**batch.to(device)).logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(preds)


def fit(model, train_loader, loss_fn, score_fn):
    """Trains the model and keeps the epoch with the best macro-F1 on en_val."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    best_score, best_state = -1, None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        for batch in train_loader:
            batch = batch.to(device)
            loss = loss_fn(model(**batch).logits, batch["labels"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_loss += loss.item()

        score = score_fn(model)
        print(f"  epoch {epoch}: loss {total_loss / len(train_loader):.3f} | val macro-F1 {score:.3f}")
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model


def train_aspects(train_df, val_df, seed):
    y_train, y_val = aspect_labels(train_df), aspect_labels(val_df)
    train_loader = DataLoader(list(zip(train_df["text"], y_train)),
                              batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(list(zip(val_df["text"], y_val)), batch_size=32, collate_fn=collate)

    # rare aspects get a higher weight (square root of negative / positive)
    pos = y_train.sum(axis=0)
    weight = torch.tensor(np.sqrt((len(y_train) - pos) / pos), dtype=torch.float).to(device)

    set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(ASPECTS),
        problem_type="multi_label_classification").to(device)

    def score(m):
        return f1_score(y_val, predict_aspects(m, val_loader), average="macro", zero_division=0)

    return fit(model, train_loader, torch.nn.BCEWithLogitsLoss(pos_weight=weight), score)


def train_sentiment(train_df, val_df, seed):
    train_pairs, val_pairs = sentiment_pairs(train_df), sentiment_pairs(val_df)
    y_val = [p[2] for p in val_pairs]
    train_loader = DataLoader(train_pairs, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_sent)
    val_loader = DataLoader(val_pairs, batch_size=32, collate_fn=collate_sent)

    # balanced class weights, the same as in the baseline
    counts = np.bincount([p[2] for p in train_pairs], minlength=len(SENTIMENTS))
    weight = torch.tensor(len(train_pairs) / (len(SENTIMENTS) * counts), dtype=torch.float).to(device)

    set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(SENTIMENTS)).to(device)

    def score(m):
        return f1_score(y_val, predict_sentiment(m, val_loader), average="macro", zero_division=0)

    return fit(model, train_loader, torch.nn.CrossEntropyLoss(weight=weight), score)


def predict_all(df, det_model, sent_model):
    """Predictions for every sentence. The review text is not saved (Google Maps terms)."""
    out = df[["review_id", "sentence_id", "language", "domain"]].copy()

    # the zeros only fill the place of the labels, they are not used for prediction
    data = list(zip(df["text"], np.zeros((len(df), len(ASPECTS)))))
    pred = predict_aspects(det_model, DataLoader(data, batch_size=32, collate_fn=collate))
    for i, a in enumerate(ASPECTS):
        out[f"pred_{a}"] = pred[:, i]

    for a in ASPECTS:
        pairs = [(a, text, 0) for text in df["text"]]
        pred = predict_sentiment(sent_model, DataLoader(pairs, batch_size=32, collate_fn=collate_sent))
        out[f"sent_{a}"] = [SENTIMENTS[p] for p in pred]
    return out

def to_labels(pred):
    """One label per aspect, the format used by error_analysis.py."""
    out = pred[["sentence_id"]].copy()
    for a in ASPECTS:
        out[a] = np.where(pred[f"pred_{a}"] == 1, pred[f"sent_{a}"], "none")
    return out

def evaluate(df, pred, name, domain, seed):
    """The same metrics as in baseline.py; sentiment is measured on the gold aspects."""
    y_true = aspect_labels(df)
    y_pred = pred[[f"pred_{a}" for a in ASPECTS]].values
    row = {"seed": seed, "dataset": name, "domain": domain, "sentences": len(df),
           "aspect_micro_f1": f1_score(y_true, y_pred, average="micro", zero_division=0),
           "aspect_macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0)}
    for i, a in enumerate(ASPECTS):
        row[f"f1_{a}"] = f1_score(y_true[:, i], y_pred[:, i], zero_division=0)

    gold, guess = [], []
    for a in ASPECTS:
        mask = df[a].isin(SENTIMENTS)
        gold += list(df.loc[mask, a])
        guess += list(pred.loc[mask, f"sent_{a}"])
    row["sentiment_macro_f1"] = f1_score(gold, guess, labels=SENTIMENTS, average="macro", zero_division=0)
    row["sentiment_accuracy"] = accuracy_score(gold, guess)
    row["sentiment_pairs"] = len(gold)
    return row


def load(name):
    path = os.path.join(PROCESSED_DIR, f"{name}.csv")
    return pd.read_csv(path, encoding="utf-8") if os.path.exists(path) else None


def main():
    train_df, val_df = load("en_train"), load("en_val")
    rows = []
    for seed in SEEDS:
        print(f"\nSeed {seed}: aspect detection")
        det_model = train_aspects(train_df, val_df, seed)
        print(f"Seed {seed}: aspect sentiment")
        sent_model = train_sentiment(train_df, val_df, seed)

        # the saved models are used later by translate_test.py
        det_model.save_pretrained(os.path.join(MODEL_DIR, f"aspect_seed{seed}"))
        sent_model.save_pretrained(os.path.join(MODEL_DIR, f"sentiment_seed{seed}"))

        seed_dir = os.path.join(OUT_DIR, f"seed{seed}")
        os.makedirs(seed_dir, exist_ok=True)
        for name in TEST_SETS:
            df = load(name)
            if df is None:
                print(f"{name}.csv not found, skipped")
                continue
            pred = predict_all(df, det_model, sent_model)
            pred.to_csv(os.path.join(seed_dir, f"{name}.csv"), index=False)
            if seed == SEEDS[0]:  # one seed is used for the error analysis
                to_labels(pred).to_csv(os.path.join(OUT_DIR, f"predictions_{name}.csv"), index=False)
            rows.append(evaluate(df, pred, name, "all", seed))
            if name == "bs_test":  # restaurant vs hotel
                for dom in ["restaurant", "hotel"]:
                    mask = df["domain"] == dom
                    rows.append(evaluate(df[mask], pred[mask], name, dom, seed))

        del det_model, sent_model
        torch.cuda.empty_cache()

    results = pd.DataFrame(rows)
    results.round(3).to_csv(os.path.join(OUT_DIR, "xlmr_results_per_seed.csv"), index=False)

    # mean and standard deviation over the seeds
    metrics = [c for c in results.columns if "f1" in c or "accuracy" in c]
    groups = results.groupby(["dataset", "domain"], sort=False)[metrics]
    mean, std = groups.mean().round(3), groups.std().round(3)
    mean.to_csv(os.path.join(OUT_DIR, "xlmr_results_mean.csv"))
    std.to_csv(os.path.join(OUT_DIR, "xlmr_results_std.csv"))

    print("\nMean over seeds\n", mean.to_string())
    print("\nStandard deviation\n", std.to_string())


if __name__ == "__main__":
    main()