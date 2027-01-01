# Storyline

The one place that defines what this project is about. Plans, figures and the report follow it. Change the focus only after asking Jonas.

> **In which settings is it worth learning a distance instead of using a direct classification method?**

We answer it for one example: when is a learned metric with kNN better than an SVM trained on the new people?

**Main comparison:** a learned metric with kNN against a plain SVM (on pixels or whitened PCs).
The SVM has to be trained on the people it should recognise. The metric is learned once, on other people, and new people are only enrolled.

**Who plays which part:**
- **LMNN is the main method:** the project is about metric learning, and LMNN is its textbook algorithm. **Blended LMNN** is our improvement of it.
- **LDA is not in the report:** it adds nothing essential to the question, and the SVM and kNN are methods from the course too. The results stay here and in the notebooks. It can be read as a learned metric too. Blended LDA only shows that the blend does
  not depend on LMNN (`accuracy_by_weight` and the full table).
- The **SVM** is the direct classification method we compare with. We do not claim an answer for all classifiers.
- **kNN with the Euclidean distance** is the baseline: it shows whether learning the distance gained anything. It never beats the SVM on whitened PCs, so any lead over the SVM has to come from learning.
- **Whitening is preprocessing,** not a metric of its own. All methods start from whitened PCs, except the pixel versions of kNN and the SVM. "Euclidean" below means on whitened PCs.

**Outlook, not the main point:** an SVM on top of a learned metric. It scores highest, but it has to be trained on the new people again.

## The argument

Accuracies are for the **81 test people**, with settings fixed in tuning (`notebooks/04_test.ipynb`). **Tested** = the claim and its rule were fixed before the test (`claims.py`) and it holds. **Measured** = on the 62 development
people only.
**Our explanation** = fits the data, but was not tested directly. Figures are in `results/figures/test/`, those of the validation in `results/figures/`.
The report shows, all without LDA (`*_report.pdf`): `accuracy_by_photos`, `gain_over_svm`, which gives the answer, `accuracy_by_components` and `accuracy_by_weight`. Its appendix has `lmnn_convergence`, `accuracy_by_weight_fixed` and tables with all numbers. The other figures are only in the notebooks.
The report tells rows 2 to 8 with LMNN alone first, then the blend, and never mentions LDA, ITML or the methods on pixels.

| | Step | Evidence | Status |
|---|---|---|---|
| 1 | **Why a metric at all?** With few photos of a new person, an SVM has little to learn from. A metric brings knowledge from other people. | the idea behind the project | our explanation |
| 2 | **It can transfer.** With 40 training people and kNN, LMNN beats the Euclidean baseline by 4.5 to 6.0 points for every number of photos. LDA does the same (6.3 to 7.7). | `accuracy_by_photos`, `paired_gains` | tested |
| 3 | **But it overfits to few training people.** With 10 people, LMNN falls from 49.1% (30 PCs) to 37.1% (150 PCs) on new people, while it reaches 100% on the training people. Even with its best settings it is then no better than the Euclidean baseline from 2 photos on, and clearly worse with 5 and 10 (-2.4 and -5.1). LDA overfits even more (-9.2 with 10 photos). | `accuracy_by_components`, `paired_gains` | tested |
| 4 | **Why?** With few training people the metric finds patterns that only separate these people, and weakens directions that new people need. With more people such patterns are harder to find. | | our explanation |
| 5 | **The usual regularisers are not enough.** With 10 people and 10 photos, LMNN needs 30 PCs and is then not clearly behind the Euclidean baseline with the same 30 (49.1% against 49.3%). But the baseline can use 70 PCs and reaches 54.2% (+4.9, interval 3.1 to 6.8). So fewer PCs limit the overfitting, but also throw away directions that help with new people. In validation, the trace norm adds at most 0.3 points. In theory, it favours fewer directions too. | `accuracy_by_components`; `resources/overfitting.md`, section 3 | PCs: seen in the test, but no claim fixed before it. Trace norm: validation only |
| 6 | **So we pull towards the Euclidean distance instead of towards zero:** d² = (1 - a) d²_Euclidean + a d²_learned, both scaled to total variance 1. The Euclidean distance uses no labels, so it cannot overfit to who is who, and it keeps the other directions. | `resources/overfitting.md`, section 4 | our idea, related to ITML |
| 7 | **The blend beats both ends.** Blended LMNN is clearly ahead of LMNN and of the Euclidean baseline for every number of people and photos. With 10 people and 10 photos: 57.6%, against 49.1% (LMNN) and 54.2% (Euclidean). With 10 photos, tuning chose a = 0.25 (10 people) and 0.5 (20 and 40). | `accuracy_by_weight`, `accuracy_by_photos` | tested (the choice of a: measured) |
| 8 | **Answer: use a learned metric with kNN when there are few photos per new person and enough training people.** Blended LMNN with 40 people is ahead of the SVM on whitened PCs by 7.5 points (1 photo) and 3.9 (2), with no clear difference at 5 (-1.2, interval -3.0 to 0.8), and 4.0 behind at 10. With 10 people it is clearly ahead for 1 photo only (3.2). | `accuracy_by_photos`, `paired_gains` | tested, but open at 5 photos |

## Do not claim

- That test and validation numbers can be compared directly: other people are recognised, and accuracies are higher for almost all methods, also for the Euclidean baseline. Compare the gains.
- That the baseline or the SVM on whitened PCs use nothing from the training people: whitening is fitted on their photos, without names.
- That the two methods are proven level at 5 photos and 40 people. The test cannot decide it.
- That kNN with a metric is better in general, or that it saves computing time: retraining the SVM is cheap.
- That LMNN beats LDA in general: with kNN it does so only with 10 training people (2.5 to 4.0 points, from 2 photos on). With 40, **LDA is ahead** by 1.7 to 2.3 points from 2 photos on, which validation did not show.
  Blended LMNN and blended LDA are almost level: at most 1.5 points apart, and where the difference is clear (2 of 12 cases), blended LDA is ahead.
- That the blend proves that lost directions are the reason why LMNN is worse on new people (row 4). It only supports it.
