# Metric transfer: recognising new people from a few photos

MATH-412 Statistical Machine Learning (EPFL, fall 2026), group project on distance learning.

> **In which settings is it worth learning a distance instead of using a direct classification method?**

We answer it for one example: when is a learned metric with kNN better than an SVM trained on the new people?

The argument from question to answer, step by step: [`STORYLINE.md`](STORYLINE.md). The report: [`report/report.pdf`](report/report.pdf).

The code also tests LDA, kNN and SVM on pixels, and the SVM on LDA and LMNN features. They are not in the report.

## Idea

A classifier such as an SVM has to be trained on the people it should recognise. A learned metric
only says how similar two photos are, so it can also be used on people it has never seen.

1. **Learn** a metric on one group of people, then freeze it.
2. **Enrol** new people with 1, 2, 5 or 10 labelled photos each.
3. **Recognise** their other photos, and compare:

| Method | Uses labels of the first group? | Trained on the new people? |
|---|---|---|
| Euclidean on pixels + kNN | no | no |
| Euclidean + kNN (baseline) | no | no |
| LDA + kNN | yes | no |
| LMNN + kNN | yes | no |
| SVM | no | yes |
| SVM on LDA features | yes | yes |
| SVM on LMNN features | yes | yes |
| Blended LMNN or LDA + kNN | yes | no |
| SVM on blended LMNN or LDA features | yes | yes |

All methods except the two on pixels start from the same kind of preprocessing: PCA and whitening, fitted on the photos of the first group without their labels.

**LMNN** is the metric learning algorithm we study. **LDA** can be read as a learned metric too. It is only in the notebooks, not in the report.

LMNN learns $d_M^2(x,x') = (x-x')^\top M (x-x') = \|Lx-Lx'\|^2$ with $M = L^\top L$. "LMNN features"
are the transformed photos $Lx$. Its loss has three parts, and the last two weights are tuned:

$$(1-\text{push})\cdot\text{pull} + \text{push}\cdot\text{hinge} + \text{trace}\cdot\mathrm{tr}(M)$$

The trace norm $\mathrm{tr}(M) = \|L\|_F^2$ is a regulariser: it favours metrics that use few directions. A weight of 0 is plain LMNN.

**Blended** metrics pull a learned metric towards the Euclidean distance, which uses no labels and so cannot overfit to who is who. We added them because LMNN and LDA alone overfit when there are few training people:

$$d^2 = (1-a)\,d^2_{\text{Euclidean}} + a\,d^2_{\text{learned}}$$

Both parts are first scaled to total variance 1. The weight $a$ is tuned; $a=0$ is the Euclidean baseline and $a=1$ is plain LMNN or LDA.

## What we want to find out

1. **Photos:** up to how many photos per new person is the metric with kNN better than a new SVM?
2. **Training people:** how many people are needed to learn a metric that helps on others?

**Outlook, not the main point:** both can be combined, by training an SVM on the features of a learned metric.

## Results

`notebooks/04_test.ipynb` compares learned metrics with kNN against a plain SVM on the 81 test people, for 10, 20 and 40 training people. Accuracy in % with 40:

| Photos per new person | 1 | 2 | 5 | 10 |
|---|---|---|---|---|
| Euclidean + kNN (baseline) | 28.7 | 35.2 | 46.3 | 54.6 |
| LDA + kNN | 35.0 | 42.9 | 53.1 | 61.6 |
| LMNN + kNN | 34.2 | 41.2 | 50.8 | 59.4 |
| Blended LMNN + kNN | **36.2** | **43.8** | 55.3 | 63.6 |
| SVM on pixels | 27.4 | 36.4 | 51.7 | 64.2 |
| SVM on whitened PCs | 28.7 | 39.9 | **56.5** | **67.6** |

- **With 1 or 2 photos, a learned metric with kNN is better than an SVM trained on the new people:** blended LMNN is ahead by 7.5 and 3.9 points. With 5 there is no clear difference, with 10 the SVM wins.
- **With only 10 training people** this holds for 1 photo only, and LMNN or LDA alone overfit to them.

The claims and the rules that judge them were fixed before the test (`src/metric_transfer/claims.py`). `notebooks/03_results.ipynb` shows the same figures for the validation results. Both notebooks only need the small files in
`results/summary/` and `results/test_summary/`.

## Data and protocol

[LFW funneled](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_lfw_people.html),
grey-level images of 62 x 47 pixels.

- **Preprocessing, one photo at a time:** crop to the face, shrink to 62 x 47, subtract the photo's mean and
  divide by its standard deviation. No colour and no data augmentation.
- **Split by person:** the people used to learn the metric and the new people never overlap.
- **Tuning** happens on development people only (62 people), see below.
- **Final test:** run once, on people never used for any choice: the 81 with 11 to 19 photos. The 62 development people
  have at least 20.
- **Always report** training and validation accuracy, and check that LMNN converges.

## Tuning

Every method is tuned with the same procedure, not set to the same values.

| Method | Tuned parameters |
|---|---|
| Euclidean on pixels + kNN | k |
| Euclidean + kNN (baseline) | number of PCs, k |
| LDA + kNN | number of PCs, number of directions, k |
| LMNN + kNN | number of PCs, push weight, trace weight, k |
| SVM on pixels | kernel, C, gamma |
| SVM on whitened PCs | number of PCs, kernel, C, gamma |
| SVM on LDA features | number of PCs, number of directions, kernel, C, gamma |
| SVM on LMNN features | number of PCs, push weight, trace weight, kernel, C, gamma |
| Blended LDA (kNN or SVM) | number of PCs, number of directions, blend weight, and k or kernel, C, gamma |
| Blended LMNN (kNN or SVM) | number of PCs, push weight, blend weight, and k or kernel, C, gamma |

| Parameter | Search window |
|---|---|
| PCs (all methods except on pixels) | 10, 20, 30, 40, 50, 70, 100, 150 |
| LDA directions | 5, 7, 9, 12, 15, 19, 25, 30, all |
| LMNN push weight (pull weight = 1 - push) | 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.6 |
| LMNN trace weight | 0, 0.1, 0.3, 1, 3 |
| Blend weight a | 0.1, 0.25, 0.5, 0.75 |
| k in kNN | 1 (1 or 2 photos); 1, 3, 5 (5 photos); 1, 3, 5, 7, 9 (10 photos) |
| SVM kernel | linear, RBF |
| SVM C | 0.3, 1, 3, 10, 30 |
| SVM gamma (RBF, features scaled to total variance 1) | 0.3, 0.5, 1, 2, 4 |

The windows come from early trials on the development people and are the
same for 10, 20 and 40 training people (`scripts/tune.py`). Settings where LMNN maps all photos to one point are left out.

Blended LMNN uses push weights 0.001, 0.003, 0.01, 0.1 and 0.6 and no trace norm, which hardly helped plain LMNN. The blend
already regularises.

With 1 photo per person, every SVM gives the same answers as the closest photo, so there is nothing to tune.

- **Chosen separately for each number of photos** (1, 2, 5, 10), and for each combination of features
  and classifier. Ties in the kNN vote go to the closest photo.
- **Fixed, not tuned:** 3 target neighbours in LMNN, chosen with the Euclidean distance on whitened PCs.
- **Not the same thing:** *k in kNN* is how many enrolled photos vote; *target neighbours* are how many
  photos of the same person LMNN pulls each photo towards.
- **Final:** choose the parameters by 5-fold cross-validation on the 62 development people, learn the metric on
  10, 20 or 40 of them, then test once on the 81 test people. Step by step: [`resources/protocol_explained.md`](resources/protocol_explained.md).

## Structure

| Path | Content |
|---|---|
| `src/metric_transfer/` | reusable code: data, metrics, evaluation, plots |
| `scripts/` | experiments, each writes to `results/` |
| `notebooks/` | load results, make figures, interpret |
| `results/summary/` | best settings, accuracies and loss curves from tuning, and the check of the error bars (`error_bars.json`) |
| `results/test_summary/` | results on the 81 test people, made once by `scripts/test.py` |
| `results/figures/` | figures, made by the notebooks |
| `results/test/`, `results/dry_run/` | every fit of the final test and of its dry run (not committed) |
| `results/tuning/` | every trained model, about 680 MB (not committed, `scripts/tune.py` makes them again) |
| `report/` | the report (LaTeX) and its PDF, with the figures of `results/figures/` |
| `tests/` | checks, e.g. the LMNN gradient and no shared people between splits |
| `resources/` | `protocol_explained.md`: the experiment step by step, `overfitting.md`: why metrics overfit and what helps. The rest of `resources/` (guidelines, papers, notes) is not committed |
| `data/` | local LFW copy (not committed) |

## Setup

```bash
uv sync
uv run pytest
uv run jupyter lab
```

The notebooks work with the committed results. To make the results again:

```bash
uv run python scripts/tune.py              # tuning on the development people
uv run python scripts/check_error_bars.py  # check of the error bars, development people only
uv run python scripts/check_convergence.py # LMNN from other starts, development people only
uv run python scripts/test.py              # dry run of the final test, development people only
```

Tuning and the test save every fit and continue where they stopped. The real test (`scripts/test.py --people test`) has been run
once and should not be used for any further choice.

## Build the report

Needs a LaTeX distribution with `latexmk`, for example TeX Live or MacTeX:

```bash
cd report
latexmk -pdf -outdir=build main
```

This writes `report/build/main.pdf` (not committed). `report/report.pdf` is a copy of the final version. The figures are loaded
from `results/figures/`.

## References

- Weinberger & Saul (2009), *Distance metric learning for large margin nearest neighbor classification*, JMLR 10.
- Guillaumin, Verbeek & Schmid (2009), *Is that you? Metric learning approaches for face identification*, ICCV.
- Kulis (2012), *Metric learning: a survey*. Bellet, Habrard & Sebban (2013), arXiv:1306.6709.
