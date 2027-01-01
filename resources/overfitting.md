# Overfitting of the learned metrics, and our countermeasure

All numbers are validation accuracies on new people from the 62 development people (20 photos per training person).
**"Euclidean" is the baseline:** the Euclidean distance on whitened PCs. Whitening is preprocessing here, all methods below start from it.
Sections 1 to 3 use the tuning of step 3, section 4 the one of step 3b. **The results on the test people are in section 5,** and the report uses those.

## 1. What we saw

With few training people, a metric learned from labels is **worse** than the Euclidean baseline, which uses no labels.
Best settings of each method, kNN, 10 enrolled photos per new person:

| Training people | Euclidean | LDA | LMNN |
|---|---|---|---|
| 10 | **45.5%** | 40.1% | 43.8% |
| 20 | 45.7% | 49.7% | **49.9%** |
| 40 | 46.3% | **53.9%** | 53.7% |

- The baseline hardly gains from more people. LDA and LMNN gain a lot.
- With 10 people, LDA is 5.4 points worse than the baseline (95% interval 2.1 to 8.7). For LMNN the 1.8 points are within the noise.
- With only 1 enrolled photo, the learned metrics are not worse even with 10 people (LMNN 24.9%, LDA 24.1%, Euclidean 22.8%).

## 2. Why this is overfitting

10 training people, "training people" against "new people", with the best other settings for every number of PCs:

| PCs | Euclidean: training | Euclidean: new | LMNN: training | LMNN: new |
|---|---|---|---|---|
| 20 | 55% | 39.5% | 66% | 43.1% |
| 30 | 55% | 41.8% | 79% | **43.8%** |
| 50 | 52% | 44.9% | 96% | 42.5% |
| 100 | 39% | 45.5% | 100% | 37.4% |
| 150 | 23% | 44.3% | 100% | 30.8% |

*Training: leave-one-out, nearest photo, among 10 people. New: kNN, 10 enrolled photos, among 12 or 13 people. Compare the trends, not the levels.*

- **With more PCs, LMNN becomes perfect on its training people and worse on new ones.** LDA does the same: 98% against 34.3% at 100 PCs.
  The baseline does not: on new people it hardly changes from 50 PCs on.
- **More training people delay it, but do not remove it.** With 40 people, LDA is best at 70 PCs (53.9%) and falls to 49.4% at 150, while its training
  accuracy rises from 57 to 74%. It stays above the baseline there (43.6%).

**Our explanation** (fits the data, but not tested directly):

- The metric keeps what separates the training people. With 10 people, part of that is specific to them. Directions
  that would separate new people are weakened, because they were not needed.
- LDA has at most (people - 1) directions, so only 9 with 10 people. Everything else about a face is lost.
- The baseline never sees who is who, so it cannot overfit to that. It can use 70 to 100 PCs, where LMNN has to stop at about 30.
- What counts is the number of **people**, not only of photos: 10 people show few of the ways in which faces differ.

## 3. What did not help enough

We tuned the number of PCs, the number of LDA directions, the push weight and the trace norm. The results in section 1
already include all of them.

- **Fewer PCs** help most, but also throw away information that the baseline uses.
- **The trace norm** gained at most 0.3 points over a weight of 0, for every training size and number of enrolled photos.

A likely reason: in theory, these regularisers favour fewer directions. The trace norm pulls M towards **zero**. The overall
shrinking has no effect, because we scale all features to total variance 1; only the balance between directions changes.

## 4. The countermeasure: pull towards the Euclidean distance instead

$$d^2 = (1-a)\,d^2_{\text{Euclidean}} + a\,d^2_{\text{learned}}$$

- a = 0 is the Euclidean baseline and a = 1 the learned metric. Both parts are first scaled to total variance 1. a is tuned by the same
  cross-validation as all other settings.
- As matrices on the whitened PCs, this mixes the identity and M_learned, each divided by its total variance. In code we put both
  sets of features side by side, scaled by √(1 - a) and √a (`blend` in `features.py`).
- **Idea:** with little data, stay close to a default that already works, and move away only as far as the data justifies.
  This is the same principle as in ITML, which penalises the distance from a starting metric M₀, for example the
  identity. Ours is simpler: we learn first and mix afterwards.
- It is a bias-variance trade-off. The Euclidean distance ignores the labels but is stable, the learned metric uses them but depends
  strongly on the few training people.

**Results of the full run** (step 3b). Best settings of each method, kNN:

| Training people | Enrolled photos | Euclidean | LDA | LMNN | Blended LDA | Blended LMNN |
|---|---|---|---|---|---|---|
| 10 | 1 | 22.8 | 24.1 | 24.9 | **27.0** | 26.9 |
| 10 | 10 | 45.5 | 40.1 | 43.8 | **50.2** | **50.2** |
| 20 | 1 | 23.1 | 27.9 | 27.6 | **29.7** | 29.4 |
| 20 | 10 | 45.7 | 49.7 | 49.9 | **54.3** | 53.5 |
| 40 | 1 | 23.3 | 30.2 | 30.2 | 31.4 | **31.5** |
| 40 | 10 | 46.3 | 53.9 | 53.7 | **56.4** | **56.4** |

- **The blend is ahead in every case we tried** (3 training sizes, 1, 2, 5 and 10 photos, kNN and SVM).
- **It turns harm into help:** with 10 people and 10 photos, LMNN alone is not better than the baseline (-1.8 points, within the noise), blended it is 4.6 points better
  (95% interval 3.0 to 6.2). For LDA it goes from -5.4 to +4.7.
- **Blended LMNN is clearly ahead of plain LMNN in every case** with kNN. The gain is largest with 10 people and 10 photos (6.4 points) and smallest with 40
  people and 1 photo (1.4).
- **Blended LDA and blended LMNN are level:** they differ by at most 0.8 points. Pulling
  towards the Euclidean distance matters more than how the metric was learned.
- **Against a plain SVM** (whitened PCs, trained on the new people), blended LMNN + kNN wins with 1 photo for every training size, and with 2 photos for 20 and 40
  people. With 10 photos the SVM wins.
- **Outlook:** the blend also helps an SVM: with 10 photos 61.8 / 64.9 / 67.0% for 10 / 20 / 40 people, against 58.5 / 59.4 / 64.0% for the best unblended features.

**How a changes the overfitting.** LMNN with push 0.1 and no trace norm, 100 PCs, kNN with k = 5, 10 enrolled photos:

| Training people | | a = 0 | 0.1 | 0.25 | 0.5 | 0.75 | a = 1 |
|---|---|---|---|---|---|---|---|
| 10 | training people | 39.0 | 62.7 | 88.6 | 99.7 | 100.0 | 100.0 |
| 10 | new people | 45.5 | 47.7 | **49.0** | 47.4 | 41.2 | 31.7 |
| 20 | training people | 39.7 | 51.6 | 66.6 | 85.8 | 94.0 | 95.0 |
| 20 | new people | 44.0 | 46.8 | 49.4 | **51.6** | 49.4 | 44.8 |
| 40 | training people | 34.3 | 40.3 | 48.5 | 59.4 | 67.3 | 71.9 |
| 40 | new people | 44.1 | 46.5 | 49.3 | 51.5 | **52.2** | 50.9 |

- Accuracy on the training people always rises with a, on new people it rises and then falls: the usual picture of overfitting.
- **More training people, more trust in the learned part.** In this table the best a goes from 0.25 over 0.5 to 0.75. With all settings tuned, blended LMNN goes
  from 0.25 (10 people) to 0.5 (20 and 40) for 5 and 10 photos, and to 0.75 with 40 people and 2 photos.
- **1 photo wants a larger a:** 0.5 to 0.75.

## 5. What the test says, and what we can claim

81 test people, kNN, 20 draws of training people (`notebooks/04_test.ipynb`):

| Training people | Enrolled photos | Euclidean | LDA | LMNN | Blended LDA | Blended LMNN |
|---|---|---|---|---|---|---|
| 10 | 1 | 28.0 | 27.4 | 28.3 | **31.7** | 31.1 |
| 10 | 10 | 54.2 | 45.0 | 49.1 | **58.1** | 57.6 |
| 20 | 1 | 28.5 | 31.0 | 31.4 | **34.4** | 33.9 |
| 20 | 10 | 54.9 | 56.0 | 55.9 | **60.3** | 58.9 |
| 40 | 1 | 28.7 | 35.0 | 34.2 | 36.1 | **36.2** |
| 40 | 10 | 54.6 | 61.6 | 59.4 | 63.0 | **63.6** |

- **The overfitting is confirmed, and stronger than in validation:** with 10 people and 10 photos, LMNN is 5.1 points behind the baseline (95% interval 2.6 to 7.5) and LDA 9.2 (6.2 to 12.0). From 30 to 150 PCs, LMNN loses 12.0 points on
  new people and goes from 76 to 100% on training people.
- **It is not caused by unfinished fits:** with 100 PCs and push 0.1, 19 of 20 fits converged, and LMNN still loses 10.2 points.
- **The blend is confirmed:** blended LMNN is clearly ahead of LMNN (2.0 to 8.5 points) and of the baseline (3.2 to 9.0) in all 12 cases.
- **Cannot:** that lost directions are the cause (section 2). It fits the data, but was not tested directly.
- **Search window:** the best push weight for blended LMNN is 0.003 or 0.01, with worse results on both sides. We did not try
  0.03 and 0.3, or the trace norm together with the blend, so blended LMNN could be slightly better than shown.

## 6. For the report

One sentence: *A metric learned from few people overfits to them; pulling it towards the Euclidean distance keeps what it learned
without losing the rest.*

Figures (`notebooks/03_results.ipynb`), each for 10, 20 and 40 people:

- `accuracy_by_components`: training and new people against the number of PCs, with the best settings for every number of PCs. LMNN still overfits: with
  10 people it falls from 43.8% (30 PCs) to 30.8% (150 PCs). So this is not caused by badly chosen settings.
- `accuracy_by_weight`: new people against a, with the best settings for every a. The blend beats both ends at their best.
- `accuracy_by_weight_fixed` (appendix): the last table of section 4, where only a changes.
- All three use kNN. The SVM on learned metrics is an outlook (`svm_on_metrics`, appendix).
