# Ticket text report (Part C)

Numbers come from `src/train_text.py` on `data/raw/tickets.csv` (900 tickets, `random_state=42`).

## 1. Text cleaning

`clean_text` (in order): lowercase; remove web addresses, @mentions, #hashtags and order references such as `order #ORD000123`; remove punctuation and digits; split into word tokens. `preprocess` then removes stop words (scikit-learn's English list, **except** the negations not, no, never, cannot, nothing, nobody, which matter for "payment not confirmed") and applies **Porter stemming** (NLTK, free, needs no data download).

| original | clean_text | preprocess |
|---|---|---|
| incomplete order delivered, the raita is absent https://help.example.com/t/6474 | incomplete order delivered the raita is absent | incomplet order deliv raita absent |
| how many more days will the refund take to reflect, also why is my dinner so delayed, please help order #ORD003456 | how many more days will the refund take to reflect also why is my dinner so delayed please help | day refund reflect dinner delay help |
| kyc verification is stuck and I cannot continue @support #worstservice | kyc verification is stuck and i cannot continue | kyc verif stuck cannot continu |
| GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | got paneer instead of chicken wrong item delivered this is urgent | got paneer instead chicken wrong item deliv urgent |
| I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed | promis refund noth come account disappoint |

Three corpus words where stemming and lemmatization (simplemma, a free dictionary lemmatizer) differ:

| word | count in corpus | stem (chosen) | lemma (not chosen) |
|---|---|---|---|
| received | 86 | receiv | receive |
| solution | 83 | solut | solution |
| delivery | 83 | deliveri | delivery |

**Chosen: stemming.** For routing, tokens only need to be consistent features for a linear model: inflections such as delayed/delays/delaying collapse to one stem without needing a dictionary, part-of-speech tags or a data download, it is fast enough for a live chat, and over-merging (for example deliveri) is harmless because no person reads the stems.

## 2. Bag of Words and TF-IDF (all 900 preprocessed tickets, descriptive only)

| matrix | vocabulary size | shape | zero cells % |
|---|---|---|---|
| Bag of Words (counts) | 176 | (900, 176) | 96.004 |
| TF-IDF | 176 | (900, 176) | 96.004 |

### `tfidf_manual(corpus, doc_index, term)`

tf = (count of the term in the document) / (total terms in the document); idf = ln(total documents / documents containing the term); result = tf x idf.

Ticket index 0 (`I was promised a refund but nothing has come back to my account, very disappointed!!!`), preprocessed to `promis refund noth come account disappoint`, term `refund`:

1. count of `refund` in the document = 1; total terms in the document = 6
2. tf = 1 / 6 = 0.166667
3. documents containing `refund` = 129; total documents = 900
4. idf = ln(900 / 129) = 1.942582
5. tf x idf = 0.166667 x 1.942582 = **0.323764**
6. `tfidf_manual` returns **0.323764** (difference 0.00e+00)

Five highest-scoring terms of this ticket under `tfidf_manual`:

| term | tf-idf |
|---|---|
| come | 0.597253 |
| noth | 0.597253 |
| promis | 0.468902 |
| account | 0.435457 |
| disappoint | 0.423286 |

## 3. Class balance

| category | tickets |
|---|---|
| app_or_account | 150 |
| food_quality | 150 |
| late_delivery | 150 |
| payment_failure | 150 |
| refund_status | 150 |
| wrong_or_missing_item | 150 |

Perfectly balanced (150 per class), so accuracy and macro-F1 are comparable here.

## 4. Classifier 1: TF-IDF + logistic regression

Split: 720 train / 180 test, stratified on category (30 per class in the test set). The TF-IDF vectoriser (word 1-2-grams, sublinear tf) and the model are fitted on the training tickets only. `C` chosen by 5-fold CV on the training tickets (macro-F1): `C=100`. Saved to `models/ticket_tfidf_v1.pkl`.

| class | precision | recall | f1-score | support |
|---|---|---|---|---|
| app_or_account | 0.9355 | 0.9667 | 0.9508 | 30 |
| food_quality | 1 | 0.9667 | 0.9831 | 30 |
| late_delivery | 0.9667 | 0.9667 | 0.9667 | 30 |
| payment_failure | 0.9667 | 0.9667 | 0.9667 | 30 |
| refund_status | 0.9333 | 0.9333 | 0.9333 | 30 |
| wrong_or_missing_item | 0.9667 | 0.9667 | 0.9667 | 30 |
| macro avg | 0.9615 | 0.9611 | 0.9612 | 180 |

**Macro-F1 = 0.9612**

|  | pred app_or_account | pred food_quality | pred late_delivery | pred payment_failure | pred refund_status | pred wrong_or_missing_item |
|---|---|---|---|---|---|---|
| true app_or_account | 29 | 0 | 0 | 1 | 0 | 0 |
| true food_quality | 0 | 29 | 0 | 0 | 1 | 0 |
| true late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| true payment_failure | 0 | 0 | 0 | 29 | 1 | 0 |
| true refund_status | 1 | 0 | 0 | 0 | 28 | 1 |
| true wrong_or_missing_item | 0 | 0 | 1 | 0 | 0 | 29 |

Row sums: [30, 30, 30, 30, 30, 30] (true class counts of the test set).

## 5. Classifier 2: sentence embeddings + PyTorch network

Tickets are lightly cleaned (`light_clean`: no stop-word removal, no stemming) and encoded with `all-MiniLM-L6-v2`; the code asserts the embedding matrix is (900, 384) (384 columns). Same split as classifier 1.

Network: `Linear(384,128) -> ReLU -> Dropout(0.3) -> Linear(128,6)`. Loss: `nn.CrossEntropyLoss` on raw logits and integer class indices. Optimiser: Adam, **learning rate 0.001**, weight decay 1e-4, batch size 64, **200 epochs**. Each step does: clear gradients, forward pass, loss, backward pass, parameter update. **Regularisation: dropout 0.3** (stops the hidden units co-adapting on 720 tickets) plus a small L2 weight decay. Test evaluation uses `net.eval()` under `torch.no_grad()`. Weights are saved to `models/ticket_mlp_v1.pt`.

Loss every 10 epochs (train loss = mean over the epoch's mini-batches; test loss and accuracy are measured in evaluation mode for reporting only):

| epoch | train_loss | test_loss | train_acc | test_acc |
|---|---|---|---|---|
| 10 | 0.3069 | 0.2487 | 0.9472 | 0.9556 |
| 20 | 0.1188 | 0.1006 | 0.9764 | 0.9722 |
| 30 | 0.0804 | 0.0744 | 0.9903 | 0.9778 |
| 40 | 0.0576 | 0.0636 | 0.9986 | 0.9833 |
| 50 | 0.0386 | 0.0598 | 0.9972 | 0.9778 |
| 60 | 0.0304 | 0.0565 | 0.9986 | 0.9778 |
| 70 | 0.0227 | 0.0543 | 0.9986 | 0.9833 |
| 80 | 0.0225 | 0.0525 | 1 | 0.9722 |
| 90 | 0.0191 | 0.0543 | 1 | 0.9778 |
| 100 | 0.0181 | 0.0545 | 1 | 0.9778 |
| 110 | 0.0146 | 0.0551 | 1 | 0.9778 |
| 120 | 0.0124 | 0.0532 | 0.9986 | 0.9778 |
| 130 | 0.0122 | 0.0521 | 1 | 0.9778 |
| 140 | 0.0127 | 0.0558 | 1 | 0.9778 |
| 150 | 0.0132 | 0.0535 | 1 | 0.9778 |
| 160 | 0.0115 | 0.0539 | 1 | 0.9778 |
| 170 | 0.0107 | 0.0536 | 1 | 0.9778 |
| 180 | 0.009 | 0.0581 | 1 | 0.9778 |
| 190 | 0.0092 | 0.0552 | 1 | 0.9778 |
| 200 | 0.0096 | 0.0547 | 1 | 0.9778 |

Training loss falls from 0.3069 (epoch 10) to 0.0096 (epoch 200) while test loss goes from 0.2487 to 0.0547; training accuracy ends at 1.000 versus test accuracy 0.978. A train accuracy clearly above test accuracy with a rising test loss would signal overfitting; here the test loss stays close to its minimum, so there is no strong overfitting.

| class | precision | recall | f1-score | support |
|---|---|---|---|---|
| app_or_account | 0.9355 | 0.9667 | 0.9508 | 30 |
| food_quality | 1 | 0.9667 | 0.9831 | 30 |
| late_delivery | 1 | 0.9667 | 0.9831 | 30 |
| payment_failure | 0.9677 | 1 | 0.9836 | 30 |
| refund_status | 0.9667 | 0.9667 | 0.9667 | 30 |
| wrong_or_missing_item | 1 | 1 | 1 | 30 |
| macro avg | 0.9783 | 0.9778 | 0.9779 | 180 |

**Macro-F1 = 0.9779**

|  | pred app_or_account | pred food_quality | pred late_delivery | pred payment_failure | pred refund_status | pred wrong_or_missing_item |
|---|---|---|---|---|---|---|
| true app_or_account | 29 | 0 | 0 | 1 | 0 | 0 |
| true food_quality | 0 | 29 | 0 | 0 | 1 | 0 |
| true late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| true payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| true refund_status | 1 | 0 | 0 | 0 | 29 | 0 |
| true wrong_or_missing_item | 0 | 0 | 0 | 0 | 0 | 30 |

Row sums: [30, 30, 30, 30, 30, 30].

## 6. Comparison and error analysis

F1 per class and macro-F1 on the test set:

| class | TF-IDF + LR | MiniLM + MLP |
|---|---|---|
| app_or_account | 0.9508 | 0.9508 |
| food_quality | 0.9831 | 0.9831 |
| late_delivery | 0.9667 | 0.9831 |
| payment_failure | 0.9667 | 0.9836 |
| refund_status | 0.9333 | 0.9667 |
| wrong_or_missing_item | 0.9667 | 1 |
| macro avg | 0.9612 | 0.9779 |

Misclassified test tickets, starting with the better classifier's (MiniLM + MLP) errors, then the other's (counts: TF-IDF 7, MLP 4):

| classifier | ticket text | true | predicted | likely cause |
|---|---|---|---|---|
| MiniLM + MLP | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status | app_or_account | a second, distracting complaint ("also the app crashes every time i open the cart, t...") pulls toward `app_or_account`; terms driving the wrong class in the TF-IDF model: `app`, `open`, `time open` (vocabulary overlap) |
| MiniLM + MLP | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | food_quality | refund_status | a second, distracting complaint ("also i was promised a refund but nothing has come ...") pulls toward `refund_status`; terms driving the wrong class in the TF-IDF model: `refund`, `refund noth`, `noth` (vocabulary overlap) |
| MiniLM + MLP | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank | late_delivery | app_or_account | a second, distracting complaint ("also the promo code field does not load and the sc...") pulls toward `app_or_account`; terms driving the wrong class in the TF-IDF model: `screen`, `screen goe`, `promo` (vocabulary overlap) |
| MiniLM + MLP | unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761 | app_or_account | payment_failure | a second, distracting complaint ("also the wallet payment did not go through yet mon...") pulls toward `payment_failure`; terms driving the wrong class in the TF-IDF model: `payment`, `wallet payment`, `wallet` (vocabulary overlap) |
| TF-IDF + LR | card was charged and the app says payment pending, also refund shows processed but I have not received it in my bank order #ORD003576 | payment_failure | refund_status | a second, distracting complaint ("also refund shows processed but i have not receive...") pulls toward `refund_status`; terms driving the wrong class in the TF-IDF model: `refund`, `not receiv`, `receiv` (vocabulary overlap) |
| TF-IDF + LR | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | refund_status | wrong_or_missing_item | a second, distracting complaint ("also they packed the wrong item and forgot the ext...") pulls toward `wrong_or_missing_item`; terms driving the wrong class in the TF-IDF model: `wrong`, `item`, `wrong item` (vocabulary overlap) |
| TF-IDF + LR | MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice | wrong_or_missing_item | late_delivery | a second, distracting complaint ("also the delivery partner is taking forever and th...") pulls toward `late_delivery`; terms driving the wrong class in the TF-IDF model: `take`, `take forev`, `partner` (vocabulary overlap) |

**Chosen for routing in Parts E and F: MiniLM + MLP**, because it has the higher test macro-F1 (0.9779 versus 0.9612). This is a decision made on the test set, which is an exception the brief allows; with only 180 test tickets the difference is small and the choice should be re-checked on fresh tickets. `classify_ticket` in `src/text.py` uses `CHOSEN_CLASSIFIER = "mlp"`.

Check: `classify_ticket("my order has not arrived and it is late")` returns `('late_delivery', 0.9998490810394287)`.
