# Storyline

The one place that defines what this project is about. Plans, figures and the report follow it. Change the focus only after asking Jonas.

> **When does a metric learned on some people help recognise new people from a few photos?**

**Main comparison:** a learned metric with kNN against a plain SVM (on pixels or whitened PCs).
The SVM has to be trained on the people it should recognise. The metric is learned once, on other people, and new people are only enrolled.

**Who plays which part:**
- **LMNN is the main method:** the project is about metric learning, and LMNN is its textbook algorithm. **Blended LMNN** is our improvement of it.
- **LDA is the comparison from the course:** the closest method we know from class. It can be read as a learned metric too. Blended LDA only shows that the blend does
  not depend on LMNN (figure 2 and the full table).
- **Whitening** is the reference without labels, the **SVM** the alternative without metric learning.

**Outlook, not the main point:** an SVM on top of a learned metric. It scores highest, but it has to be trained on the new people again.

## The argument

Accuracies are for new people, with the best validation settings. **Measured** = on the 62 development people; the final test can still change it.
**Our explanation** = fits the data, but was not tested directly. Figures are in `results/figures/`.
Main report: `accuracy_by_photos`, `accuracy_by_weight`, `accuracy_by_components` and `paired_gains`, which gives the answer. The others go to the appendix.

| | Step | Evidence | Status |
|---|---|---|---|
| 1 | **Why a metric at all?** With few photos of a new person, an SVM has little to learn from. A metric brings knowledge from other people. | the idea behind the project | our explanation |
| 2 | **It can transfer.** With 40 training people and kNN, LMNN beats whitening by about 7 points for every number of photos. LDA does the same. | `accuracy_by_photos`, `paired_gains` | measured |
| 3 | **But it overfits to few training people.** With 10 people, LMNN falls from 43.8% (30 PCs) to 30.8% (150 PCs) on new people, while it reaches 100% on the training people. Even with its best settings it is then no better than whitening from 2 photos on. LDA overfits as well. | `accuracy_by_components`, `paired_gains` | measured |
| 4 | **Why?** The metric keeps what separates the training people and weakens directions that new people need. | | our explanation |
| 5 | **The usual regularisers are not enough.** The results in row 3 already use the best number of PCs and trace weight. The trace norm adds at most 0.3 points. In theory, both favour fewer directions. | `resources/overfitting.md`, section 3 | measured |
| 6 | **So we pull towards whitening instead of towards zero:** M = (1 - a) M_whitened + a M_learned. Whitening uses no labels, so it cannot overfit to who is who, and it keeps the other directions. | `resources/overfitting.md`, section 4 | our idea, related to ITML |
| 7 | **The blend beats both ends.** Blended LMNN is clearly ahead of LMNN and of whitening for every number of people and photos. With 10 people and 10 photos: 50.2%, against 43.8% (LMNN) and 45.5% (whitening). With 10 photos, the best a grows from 0.25 (10 people) to 0.5 (20 and 40). | `accuracy_by_weight`, `accuracy_by_photos` | measured |
| 8 | **Answer: use a learned metric with kNN when there are few photos per new person and enough training people.** Blended LMNN with 40 people is ahead of the SVM on whitened PCs by 8.2 points (1 photo) and 5.1 (2), level at 5, and 3.4 behind at 10. With 10 people it is clearly ahead for 1 photo only. | `accuracy_by_photos`, `paired_gains` | measured |

## Do not claim

- That the validation numbers are the final result. The blend was also designed after seeing validation results.
- That kNN with a metric is better in general, or that it saves computing time: retraining the SVM is cheap.
- That LMNN beats LDA in general: with kNN it does so only with 10 training people (2.0 to 3.6 points, from 2 photos on), and with 20 or 40 they are level. Blended LMNN and blended LDA are always level.
- That lost directions are proven to be the cause of the overfitting (row 4).
