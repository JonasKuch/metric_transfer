# Metric transfer: recognising new people from a few photos

MATH-412 Statistical Machine Learning (EPFL, fall 2026), group project on distance learning.

> **When does a metric learned on some people help recognise new people from a few photos?**

## Idea

A classifier such as an SVM has to be trained on the people it should recognise. A learned metric
only says how similar two photos are, so it can also be used on people it has never seen.

1. **Learn** a metric on one group of people, then freeze it.
2. **Enrol** new people with 1, 2, 5 or 10 labelled photos each.
3. **Recognise** their other photos, and compare:

| Method | Uses labels of the first group? | Trained on the new people? |
|---|---|---|
| Euclidean + kNN | no | no |
| Mahalanobis (whitened PCA) + kNN | no | no |
| LDA + kNN | yes | no |
| LMNN + kNN | yes | no |
| SVM | no | yes |
| SVM on LDA features | yes | yes |
| SVM on LMNN features | yes | yes |
| Blended LDA or LMNN + kNN | yes | no |
| SVM on blended LDA or LMNN features | yes | yes |

LMNN learns $d_M^2(x,x') = (x-x')^\top M (x-x') = \|Lx-Lx'\|^2$ with $M = L^\top L$. "LMNN features"
are the transformed photos $Lx$. Its loss has three parts, and the last two weights are tuned:

$$(1-\text{push})\cdot\text{pull} + \text{push}\cdot\text{hinge} + \text{trace}\cdot\mathrm{tr}(M)$$

The trace norm $\mathrm{tr}(M) = \|L\|_F^2$ is a regulariser: it favours metrics that use few directions. A weight of 0 is plain LMNN.

**Blended** metrics pull a learned metric towards whitening, which uses no labels and so cannot overfit to who is who:

$$M = (1-a)\,M_{\text{whitened}} + a\,M_{\text{learned}}$$

Both parts have total variance 1. The weight $a$ is tuned; $a=0$ is whitening and $a=1$ is plain LDA or LMNN.

## What we want to find out

1. **Transfer:** does the metric still help on people it was not trained on?
2. **Regimes:** from how many photos per person is a new SVM better than the metric with kNN?
3. **Combination:** does an SVM on LMNN features beat both? Does it also beat an SVM on LDA
   features, or is any use of the labels enough?
4. **Limits:** how many people are needed to learn a metric that transfers?

## What the pilot shows

`scripts/pilot.py`, summarised by `scripts/pilot_summary.py` (full output in `results/pilot/summary.txt`).
Nested cross-validation on the development people, so **not the final results**. Accuracy on about 12 new
people at a time (guessing: about 8%), in %, mean over 5 outer splits, standard errors 0.4 to 1.7:

| Photos per new person | 1 | 2 | 5 | 10 |
|---|---|---|---|---|
| Euclidean + kNN | 22.0 | 26.6 | 34.7 | 41.2 |
| Mahalanobis + kNN | 23.0 | 28.3 | 37.2 | 44.7 |
| LDA + kNN | **29.4** | 36.8 | 47.2 | 55.2 |
| LMNN + kNN | 28.3 | 34.9 | 45.0 | 52.8 |
| SVM on pixels | 22.0 | 28.8 | 42.1 | 54.1 |
| SVM on whitened PCs | 23.0 | 31.1 | 46.8 | 58.1 |
| SVM on LDA features | **29.4** | **41.2** | **55.4** | **63.8** |
| SVM on LMNN features | 28.3 | 38.2 | 53.5 | 63.2 |

- Labels of other people help new people: LDA and LMNN features beat whitened PCs for every number of photos.
- LMNN + kNN beats the SVM on whitened PCs for 1 or 2 photos, and loses for 10.
- LMNN is not better than LDA. LDA is ahead for 2 and 5 photos; for 1 and 10 the gap is within the noise.
- Limiting the number of directions helps LDA but not LMNN: with 10 to 30 directions (trained that way, or
  cut afterwards) LMNN is no better than with all of them, so the final search uses the full LMNN
  (`scripts/pilot_rank_summary.py`, output in `results/pilot/rank_summary.txt`).
- More PCs make LMNN better on known people and worse on new ones.

## Data and protocol

[LFW funneled](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_lfw_people.html),
grey-level images of 62 x 47 pixels.

- **Preprocessing, one photo at a time:** crop to the face, shrink to 62 x 47, subtract the photo's mean and
  divide by its standard deviation. No colour and no data augmentation.
- **Split by person:** the people used to learn the metric and the new people never overlap.
- **Tuning** happens on development people only (62 people), see below.
- **Final test:** run once, on people set aside from the start. The pilots used all 62 people
  with at least 20 photos, so these are other people: the 81 with 11 to 19 photos.
- **Always report** training and validation accuracy, and check that LMNN converges.

## Tuning

Every method is tuned with the same procedure, not set to the same values.

| Method | Tuned parameters |
|---|---|
| Euclidean + kNN | k |
| Mahalanobis + kNN | number of PCs, k |
| LDA + kNN | number of PCs, number of directions, k |
| LMNN + kNN | number of PCs, push weight, trace weight, k |
| SVM on pixels | kernel, C, gamma |
| SVM on whitened PCs | number of PCs, kernel, C, gamma |
| SVM on LDA features | number of PCs, number of directions, kernel, C, gamma |
| SVM on LMNN features | number of PCs, push weight, trace weight, kernel, C, gamma |
| Blended LDA (kNN or SVM) | number of PCs, number of directions, blend weight, and k or kernel, C, gamma |
| Blended LMNN (kNN or SVM) | number of PCs, push weight, blend weight, and k or kernel, C, gamma |

| Parameter | Tried in the pilots | Window for the final search |
|---|---|---|
| PCs (whitened, LDA, LMNN) | 10 to 300 | 10, 20, 30, 40, 50, 70, 100, 150 |
| LDA directions | 5, 10, 15, 20, 30, all | 5, 7, 9, 12, 15, 19, 25, 30, all |
| LMNN push weight (pull weight = 1 - push) | 0.003 to 0.7 | 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.6 |
| LMNN trace weight | 0 to 3 (short trial) | 0, 0.1, 0.3, 1, 3 |
| Blend weight a | 0 to 1 (short trial) | 0.1, 0.25, 0.5, 0.75 |
| k in kNN | 1 (1 or 2 photos); 1, 3, 5 (5 photos); 1 to 10 (10 photos) | 1; 1, 3, 5; 1, 3, 5, 7, 9 |
| SVM kernel | linear, RBF | linear, RBF |
| SVM C | 0.1, 1, 10, 100 | 0.3, 1, 3, 10, 30 |
| SVM gamma (RBF, features scaled to total variance 1) | 0.3, 1, 3 | 0.3, 0.5, 1, 2, 4 |

For 1 photo, the lowest push weight tried (0.003) was still the best, so the final window goes lower. The windows are the
same for 10, 20 and 40 training people (`scripts/tune.py`). Settings where LMNN maps all photos to one point are left out.

Blended LMNN uses push weights 0.001, 0.003, 0.01, 0.1 and 0.6 and no trace norm, which hardly helped plain LMNN. The blend
already regularises.

With 1 photo per person, every SVM gives the same answers as the closest photo, so there is nothing to tune.

- **Chosen separately for each number of photos** (1, 2, 5, 10), and for each combination of features
  and classifier. Ties in the kNN vote go to the closest photo.
- **Fixed, not tuned:** 3 target neighbours in LMNN, chosen with the whitened distance.
- **Not the same thing:** *k in kNN* is how many enrolled photos vote; *target neighbours* are how many
  photos of the same person LMNN pulls each photo towards.
- **Pilots** (`scripts/pilot.py`): nested cross-validation over people. The outer split (5 folds) gives
  about 12 new people to score the methods; the inner split (5 folds, on the other 50 people) chooses the
  parameters. The test people are never loaded.
- **Final:** choose the parameters by 5-fold cross-validation on the 62 development people, learn the metric on
  10, 20 or 40 of them, then test once on the 81 test people. See `plans/overview.md`.

## Structure

| Path | Content |
|---|---|
| `src/metric_transfer/` | reusable code: data, metrics, evaluation, plots |
| `scripts/` | experiments, each writes to `results/` |
| `notebooks/` | load results, make figures, interpret |
| `results/` | saved results and figures |
| `tests/` | checks, e.g. the LMNN gradient and no shared people between splits |
| `resources/` | guidelines, papers, `protocol_explained.md`: the experiment step by step, `report_points.md`: arguments for the report |
| `data/` | local LFW copy (not committed) |

## Setup

```bash
uv sync
uv run pytest
uv run jupyter lab
```

## References

- Weinberger & Saul (2009), *Distance metric learning for large margin nearest neighbor classification*, JMLR 10.
- Guillaumin, Verbeek & Schmid (2009), *Is that you? Metric learning approaches for face identification*, ICCV.
- Kulis (2012), *Metric learning: a survey*. Bellet, Habrard & Sebban (2013), arXiv:1306.6709.
