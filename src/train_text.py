"""Part C: ticket text report, TF-IDF + logistic regression, sentence embeddings + PyTorch MLP.

Run:  python -m src.train_text
Writes docs/text_report.md, models/ticket_tfidf_v1.pkl, models/ticket_mlp_v1.pt and
data/processed/ticket_embeddings.npy (cache of the all-MiniLM-L6-v2 vectors).
"""
import os
import re

import joblib
import numpy as np
import pandas as pd
import simplemma
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from src import text as T
from src.data import ROOT, read_tickets
from src.mdutil import md_table, write

RS = 42
PROCESSED = os.path.join(ROOT, "data", "processed")
EMB_PATH = os.path.join(PROCESSED, "ticket_embeddings.npy")
REPORT = os.path.join(ROOT, "docs", "text_report.md")
CLASSES = T.CATEGORIES


def per_class_table(y_true, y_pred):
    rep = classification_report(y_true, y_pred, labels=CLASSES, output_dict=True, zero_division=0)
    df = pd.DataFrame({c: rep[c] for c in CLASSES}).T[["precision", "recall", "f1-score", "support"]]
    df.loc["macro avg"] = [rep["macro avg"]["precision"], rep["macro avg"]["recall"], rep["macro avg"]["f1-score"],
                           rep["macro avg"]["support"]]
    return df, rep["macro avg"]["f1-score"]


def cm_table(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    df = pd.DataFrame(cm, index=[f"true {c}" for c in CLASSES], columns=[f"pred {c}" for c in CLASSES])
    return df, cm


def train_mlp(Xtr, ytr, Xte, yte, epochs=200, lr=1e-3, weight_decay=1e-4, hidden=128, dropout=0.3, batch=64):
    """Train the small PyTorch network; returns (net, history rows, test predictions)."""
    import torch
    import torch.nn as nn
    torch.manual_seed(RS)
    net = T.build_mlp(Xtr.shape[1], hidden, len(CLASSES), dropout)
    criterion = nn.CrossEntropyLoss()                       # takes raw logits and integer class indices
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    xtr, xte = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(Xte, dtype=torch.float32)
    ytr_t, yte_t = torch.tensor(ytr, dtype=torch.long), torch.tensor(yte, dtype=torch.long)
    gen = torch.Generator().manual_seed(RS)
    history = []
    for epoch in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(len(xtr), generator=gen)
        total = 0.0
        for i in range(0, len(xtr), batch):
            idx = perm[i:i + batch]
            optimizer.zero_grad()                           # 1 clear gradients
            logits = net(xtr[idx])                          # 2 forward pass
            loss = criterion(logits, ytr_t[idx])            # 3 loss
            loss.backward()                                 # 4 backward pass
            optimizer.step()                                # 5 parameter update
            total += loss.item() * len(idx)
        if epoch % 10 == 0:
            net.eval()
            with torch.no_grad():
                te_loss = criterion(net(xte), yte_t).item()
                tr_acc = (net(xtr).argmax(1) == ytr_t).float().mean().item()
                te_acc = (net(xte).argmax(1) == yte_t).float().mean().item()
            history.append({"epoch": epoch, "train_loss": total / len(xtr), "test_loss": te_loss,
                            "train_acc": tr_acc, "test_acc": te_acc})
    net.eval()
    with torch.no_grad():                                   # evaluation mode, no gradient updates
        pred = net(xte).argmax(1).numpy()
    return net, history, pred


def fit_tfidf(texts, labels):
    """TF-IDF (word 1-2-grams) + logistic regression; C picked by 5-fold CV macro-F1 on the given (training) texts."""
    pipe = Pipeline([("tfidf", TfidfVectorizer(preprocessor=T.preprocess_text, ngram_range=(1, 2), sublinear_tf=True)),
                     ("lr", LogisticRegression(max_iter=3000, random_state=RS))])
    gs = GridSearchCV(pipe, {"lr__C": [1, 10, 100]}, cv=StratifiedKFold(5, shuffle=True, random_state=RS),
                      scoring="f1_macro", n_jobs=1).fit(texts, labels)
    return gs.best_estimator_, gs


def get_embeddings(df):
    if os.path.exists(EMB_PATH):
        emb = np.load(EMB_PATH)
        if emb.shape[0] == len(df):
            return emb
    emb = T.embed_texts([T.light_clean(s) for s in df.ticket_text])
    assert emb.shape[1] == 384
    np.save(EMB_PATH, emb)
    return emb


def main():
    os.makedirs(T.MODELS_DIR, exist_ok=True)
    tk = read_tickets()
    t = ["# Ticket text report (Part C)\n",
         "Numbers come from `src/train_text.py` on `data/raw/tickets.csv` (900 tickets, `random_state=42`).\n"]

    # --------------------------------------------------------- 1. cleaning
    t.append("## 1. Text cleaning\n")
    t.append("`clean_text` (in order): lowercase; remove web addresses, @mentions, #hashtags and order references "
             "such as `order #ORD000123`; remove punctuation and digits; split into word tokens. `preprocess` then "
             "removes stop words (scikit-learn's English list, **except** the negations not, no, never, cannot, "
             "nothing, nobody, which matter for \"payment not confirmed\") and applies **Porter stemming** "
             "(NLTK, free, needs no data download).\n")
    picks = []
    for pat in [r"https?://", r"order #ORD", r"@support", r"^[A-Z0-9 ,.'#:/@!-]{20,}$", None]:
        m = tk[tk.ticket_text.str.contains(pat, regex=True)] if pat else tk
        m = m[~m.index.isin(picks)]
        picks.append(m.index[0])
    rows = [{"original": tk.ticket_text[i], "clean_text": " ".join(T.clean_text(tk.ticket_text[i])),
             "preprocess": " ".join(T.preprocess(tk.ticket_text[i]))} for i in picks]
    t.append(md_table(pd.DataFrame(rows), index=False))
    t.append("")
    words = pd.Series([w for s in tk.ticket_text for w in T.clean_text(s) if w not in T.STOP_WORDS]).value_counts()
    diff = []
    for w, n in words.items():
        st, le = T.stem(w), simplemma.lemmatize(w, lang="en")
        if st != le:
            diff.append({"word": w, "count in corpus": int(n), "stem (chosen)": st, "lemma (not chosen)": le})
        if len(diff) == 3:
            break
    t.append("Three corpus words where stemming and lemmatization (simplemma, a free dictionary lemmatizer) differ:\n")
    t.append(md_table(pd.DataFrame(diff), index=False))
    t.append("\n**Chosen: stemming.** For routing, tokens only need to be consistent features for a linear "
             "model: inflections such as delayed/delays/delaying collapse to one stem without needing a "
             "dictionary, part-of-speech tags or a data download, it is fast enough for a live chat, and "
             "over-merging (for example deliveri) is harmless because no person reads the stems.\n")

    # ------------------------------------------------ 2. BoW and TF-IDF
    corpus = [T.preprocess_text(s) for s in tk.ticket_text]
    bow = CountVectorizer().fit_transform(corpus)
    tfv = TfidfVectorizer()
    tfidf = tfv.fit_transform(corpus)
    vocab = len(tfv.vocabulary_)

    def zero_pct(M):
        return 100 * (1 - M.nnz / (M.shape[0] * M.shape[1]))
    t.append("## 2. Bag of Words and TF-IDF (all 900 preprocessed tickets, descriptive only)\n")
    t.append(md_table(pd.DataFrame({"vocabulary size": [vocab, vocab], "shape": [str(bow.shape), str(tfidf.shape)],
                                    "zero cells %": [zero_pct(bow), zero_pct(tfidf)]},
                                   index=["Bag of Words (counts)", "TF-IDF"]), index_name="matrix", digits=3))
    t.append("")
    di = next(i for i, c in enumerate(corpus) if "refund" in c.split())
    term = "refund"
    toks = corpus[di].split()
    cnt = toks.count(term)
    df_ = sum(1 for c in corpus if term in c.split())
    tf = cnt / len(toks)
    idf = float(np.log(len(corpus) / df_))
    val = T.tfidf_manual(corpus, di, term)
    t.append("### `tfidf_manual(corpus, doc_index, term)`\n")
    t.append("tf = (count of the term in the document) / (total terms in the document); "
             "idf = ln(total documents / documents containing the term); result = tf x idf.\n")
    t.append(f"Ticket index {di} (`{tk.ticket_text[di]}`), preprocessed to `{corpus[di]}`, term `{term}`:\n")
    t.append(f"1. count of `{term}` in the document = {cnt}; total terms in the document = {len(toks)}")
    t.append(f"2. tf = {cnt} / {len(toks)} = {tf:.6f}")
    t.append(f"3. documents containing `{term}` = {df_}; total documents = {len(corpus)}")
    t.append(f"4. idf = ln({len(corpus)} / {df_}) = {idf:.6f}")
    t.append(f"5. tf x idf = {tf:.6f} x {idf:.6f} = **{tf * idf:.6f}**")
    t.append(f"6. `tfidf_manual` returns **{val:.6f}** (difference {abs(val - tf * idf):.2e})\n")
    top = sorted({w: T.tfidf_manual(corpus, di, w) for w in set(toks)}.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    t.append("Five highest-scoring terms of this ticket under `tfidf_manual`:\n")
    t.append(md_table(pd.DataFrame(top, columns=["term", "tf-idf"]), index=False, digits=6))
    t.append("")

    # ------------------------------------------------ 3. class balance
    t.append("## 3. Class balance\n")
    t.append(md_table(tk.category.value_counts().sort_index().rename("tickets").to_frame(), index_name="category"))
    t.append("\nPerfectly balanced (150 per class), so accuracy and macro-F1 are comparable here.\n")

    # ------------------------------------- 4. classifier 1: TF-IDF + LR
    idx = np.arange(len(tk))
    tr_idx, te_idx = train_test_split(idx, test_size=0.2, random_state=RS, stratify=tk.category)
    Xtr_txt, Xte_txt = tk.ticket_text.iloc[tr_idx].tolist(), tk.ticket_text.iloc[te_idx].tolist()
    ytr, yte = tk.category.iloc[tr_idx].to_numpy(), tk.category.iloc[te_idx].to_numpy()
    pipe, gs = fit_tfidf(Xtr_txt, ytr)   # vectoriser and model are fitted on the 720 training tickets only
    joblib.dump(pipe, T.TFIDF_MODEL)
    p1 = pipe.predict(Xte_txt)
    tab1, f1_1 = per_class_table(yte, p1)
    cm1_df, cm1 = cm_table(yte, p1)
    t.append("## 4. Classifier 1: TF-IDF + logistic regression\n")
    t.append(f"Split: 720 train / 180 test, stratified on category (30 per class in the test set). The TF-IDF vectoriser "
             f"(word 1-2-grams, sublinear tf) and the model are fitted on the training tickets only. `C` chosen by "
             f"5-fold CV on the training tickets (macro-F1): `C={gs.best_params_['lr__C']}`. Saved to "
             "`models/ticket_tfidf_v1.pkl`.\n")
    t.append(md_table(tab1, index_name="class", digits=4))
    t.append(f"\n**Macro-F1 = {f1_1:.4f}**\n")
    t.append(md_table(cm1_df, index_name=""))
    t.append(f"\nRow sums: {cm1.sum(axis=1).tolist()} (true class counts of the test set).\n")

    # ------------------------------------- 5. classifier 2: MiniLM + MLP
    emb = get_embeddings(tk)
    assert emb.shape == (len(tk), 384)
    cidx = {c: i for i, c in enumerate(CLASSES)}
    ytr_i = np.array([cidx[c] for c in ytr])
    yte_i = np.array([cidx[c] for c in yte])
    net, hist, pred_i = train_mlp(emb[tr_idx], ytr_i, emb[te_idx], yte_i)
    import torch
    torch.save({"state_dict": net.state_dict(), "classes": CLASSES, "in_dim": 384, "hidden": 128, "dropout": 0.3},
               T.MLP_MODEL)
    p2 = np.array([CLASSES[i] for i in pred_i])
    tab2, f1_2 = per_class_table(yte, p2)
    cm2_df, cm2 = cm_table(yte, p2)
    t.append("## 5. Classifier 2: sentence embeddings + PyTorch network\n")
    t.append(f"Tickets are lightly cleaned (`light_clean`: no stop-word removal, no stemming) and encoded with "
             f"`{T.EMBED_MODEL_NAME}`; the code asserts the embedding matrix is {emb.shape} (384 columns). Same "
             "split as classifier 1.\n")
    t.append("Network: `Linear(384,128) -> ReLU -> Dropout(0.3) -> Linear(128,6)`. Loss: `nn.CrossEntropyLoss` on raw "
             "logits and integer class indices. Optimiser: Adam, **learning rate 0.001**, weight decay 1e-4, batch size "
             "64, **200 epochs**. Each step does: clear gradients, forward pass, loss, backward pass, parameter "
             "update. **Regularisation: dropout 0.3** (stops the hidden units co-adapting on 720 tickets) plus a "
             "small L2 weight decay. Test evaluation uses `net.eval()` under `torch.no_grad()`. Weights are saved "
             "to `models/ticket_mlp_v1.pt`.\n")
    t.append("Loss every 10 epochs (train loss = mean over the epoch's mini-batches; test loss and accuracy are "
             "measured in evaluation mode for reporting only):\n")
    t.append(md_table(pd.DataFrame(hist), index=False, digits=4))
    first, last = hist[0], hist[-1]
    t.append(f"\nTraining loss falls from {first['train_loss']:.4f} (epoch {first['epoch']}) to "
             f"{last['train_loss']:.4f} (epoch {last['epoch']}) while test loss goes from {first['test_loss']:.4f} "
             f"to {last['test_loss']:.4f}; training accuracy ends at {last['train_acc']:.3f} versus test accuracy "
             f"{last['test_acc']:.3f}. "
             + ("A train accuracy clearly above test accuracy with a rising test loss would signal overfitting; "
                "here " + ("the test loss has stopped improving or risen while the train loss keeps falling, a mild "
                           "sign of overfitting." if last["test_loss"] > min(h["test_loss"] for h in hist) + 0.02
                           else "the test loss stays close to its minimum, so there is no strong overfitting.")) + "\n")
    t.append(md_table(tab2, index_name="class", digits=4))
    t.append(f"\n**Macro-F1 = {f1_2:.4f}**\n")
    t.append(md_table(cm2_df, index_name=""))
    t.append(f"\nRow sums: {cm2.sum(axis=1).tolist()}.\n")

    # ------------------------------------------------ 6. compare + errors
    t.append("## 6. Comparison and error analysis\n")
    comp = pd.DataFrame({"TF-IDF + LR": tab1["f1-score"], "MiniLM + MLP": tab2["f1-score"]})
    comp.loc["macro avg"] = [f1_1, f1_2]
    t.append("F1 per class and macro-F1 on the test set:\n")
    t.append(md_table(comp, index_name="class", digits=4))
    better = "tfidf" if f1_1 >= f1_2 else "mlp"
    names = {"tfidf": "TF-IDF + LR", "mlp": "MiniLM + MLP"}
    preds = {"tfidf": p1, "mlp": p2}
    other = "mlp" if better == "tfidf" else "tfidf"
    tfv_fitted, lr_fitted = pipe.named_steps["tfidf"], pipe.named_steps["lr"]
    fn = np.array(tfv_fitted.get_feature_names_out())

    def cause(i, pred_label):
        text = Xte_txt[i]
        low = text.lower()
        if ", also " in low:
            tail = low.split(", also ", 1)[1]
            base = f"a second, distracting complaint (\"also {tail[:45]}...\") pulls toward `{pred_label}`"
        else:
            base = "short or generic wording with little category-specific vocabulary (ambiguity)"
        row = tfv_fitted.transform([text])
        ci = list(lr_fitted.classes_).index(pred_label)
        contrib = row.multiply(lr_fitted.coef_[ci]).toarray().ravel()
        top3 = [fn[j] for j in np.argsort(-contrib)[:3] if contrib[j] > 0]
        extra = (f"; terms driving the wrong class in the TF-IDF model: {', '.join('`' + w + '`' for w in top3)} "
                 "(vocabulary overlap)") if top3 else ""
        return base + extra

    err_rows, seen = [], set()
    for who in [better, other]:
        for i in np.where(preds[who] != yte)[0]:
            if Xte_txt[i] in seen:
                continue
            if who == other and len(err_rows) >= 8:
                break
            seen.add(Xte_txt[i])
            err_rows.append({"classifier": names[who], "ticket text": Xte_txt[i], "true": yte[i],
                             "predicted": preds[who][i], "likely cause": cause(i, preds[who][i])})
        if len(err_rows) >= 5 and who == better:
            pass
    err_rows = err_rows[:10]
    t.append(f"\nMisclassified test tickets, starting with the better classifier's ({names[better]}) errors, then "
             f"the other's (counts: TF-IDF {int((p1 != yte).sum())}, MLP {int((p2 != yte).sum())}):\n")
    t.append(md_table(pd.DataFrame(err_rows), index=False))
    chosen = better
    t.append(f"\n**Chosen for routing in Parts E and F: {names[chosen]}**, because it has the higher test macro-F1 "
             f"({max(f1_1, f1_2):.4f} versus {min(f1_1, f1_2):.4f}). This is a decision made on the test set, which is "
             "an exception the brief allows; with only 180 test tickets the difference is small and the choice "
             "should be re-checked on fresh tickets. `classify_ticket` in `src/text.py` uses "
             f"`CHOSEN_CLASSIFIER = \"{chosen}\"`.\n")
    if T.CHOSEN_CLASSIFIER != chosen:
        print(f"!! UPDATE src/text.py: CHOSEN_CLASSIFIER should be '{chosen}'")
    t.append("Check: `classify_ticket(\"my order has not arrived and it is late\")` returns "
             f"`{T.classify_ticket('my order has not arrived and it is late', method=chosen)}`.\n")
    write(REPORT, "\n".join(t))
    from src.summary import record
    record("part_c", {"tfidf_macro_f1": float(f1_1), "mlp_macro_f1": float(f1_2), "chosen": chosen,
                      "tfidf_errors": int((p1 != yte).sum()), "mlp_errors": int((p2 != yte).sum())})
    print("\n".join(t))


if __name__ == "__main__":
    main()
