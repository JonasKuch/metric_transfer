# The experiment protocol, explained

**Question:** When does a metric learned on some people help recognise new people from a few photos?

**In one line:** cross-validation chooses the settings, training draws and rounds produce the results, and the
bootstrap says how far we can trust them.

Accuracies marked *(made up)* only illustrate the idea. Everything else is what the code does: `scripts/tune.py` for the tuning, `scripts/test.py` for the test. Fixed before the test:
**20 draws** of training people, **20 rounds** per draw and **10,000** bootstrap picks.

## Contents

1. [The people](#1-the-people)
2. [Tuning: cross-validation chooses the settings](#2-tuning-cross-validation-chooses-the-settings)
3. [Final training: several draws of training people](#3-final-training-several-draws-of-training-people)
4. [Test: groups and rounds](#4-test-groups-and-rounds)
5. [Error bars: the bootstrap](#5-error-bars-the-bootstrap)
6. [Everything together](#6-everything-together)
7. [Questions we may be asked](#7-questions-we-may-be-asked)

## 1. The people

| Photos per person | People | Photos | Used for |
|---|---|---|---|
| 20 or more | **62** | 3,023 | Development: tuning and learning the metric |
| 11 to 19 | **81** | 1,151 | Test, once |
| 2 to 10 | 1,537 | | Not used |
| Only 1 | 4,069 | 4,069 | Not used |
| **Total** | **5,749** | **13,233** | |

- **At least 20 for development:** every training person contributes the same number of photos, up to 20.
- **At least 11 for the test:** up to 10 photos are enrolled, and at least 1 must be left to score.

**Words we use**

| Word | Meaning |
|---|---|
| Training people | The metric is learned from their photos |
| Validation people | "New people" during tuning, used to choose the settings |
| Test people | The 81 people we do not touch until everything is fixed |
| Enrolled photos | The 1, 2, 5 or 10 labelled photos we have of a new person |
| Scored photos | The photos we try to recognise. 10 photos per person are always set aside for enrolment, also if fewer are enrolled. All others are scored |

| Setting | Meaning |
|---|---|
| PCs | Number of principal components: a photo is described by the directions in which photos vary most, not by 2,914 pixels |
| Whitening | Every principal component is rescaled to variance 1. Preprocessing for all methods except those on pixels. Uses no names. kNN with the Euclidean distance after it is our baseline |
| Push, trace | Weights in the loss of LMNN. The *loss* is the number LMNN minimises: pull photos of one person together, push other people away. Trace keeps the metric small |
| *k* | How many of the closest enrolled photos vote in kNN |
| *C*, gamma | Settings of the SVM: how much it punishes mistakes, and how local it is |

## 2. Tuning: cross-validation chooses the settings

The settings are the number of PCs, the push weight, *k*, *C* and so on. To choose them we need people the metric
has not seen, but we must not touch the test people. Cross-validation (CV) gives us such people.

**Example: how many PCs for "10 training people"?** For each candidate, say 20, 30 or 50 PCs:

| Fold | Learn the metric from | Check it on |
|---|---|---|
| 1 | 10 of the ~50 other people | 12 or 13 people not used for learning |
| 2 | 10 of the ~50 other people | the next 12 or 13 people |
| … | | |
| 5 | 10 of the ~50 other people | the last 12 or 13 people |

We average over the 5 folds for each candidate and keep the best one. More precisely, we average over all 62 people: each
of them is a validation person exactly once, and every person counts the same.

This is done separately for every number of enrolled photos (1, 2, 5, 10) and every pair of features and classifier, for example "LMNN + kNN with 2 photos". Within a fold, the score is
averaged over 10 random choices of enrolled photos (*rounds*, see section 4). A setting for which LMNN collapses in any fold (section 3) is left out.

**Who is in which fold?**

| | How they are chosen | Can someone appear in several folds? |
|---|---|---|
| Validation people | The 62 are divided into 5 fixed parts, one per fold | No, everyone is used exactly once |
| Training people | Drawn at random from the ~50 others | Yes, but only once within a fold |

- Within one fold, nobody is in training *and* validation. Every fold starts from scratch with a new metric.
- Within one fold, every setting and every method gets the same people and the same photos. So a better result
  does not come from easier people.

**Three separate CVs,** one each for 10, 20 and 40 training people, because the best settings probably differ. With
10 people there are only 200 photos, so fewer PCs may work better than with 40 people and 800 photos.

| | Tune with | Then learn the final metric with |
|---|---|---|
| Wrong | 50 people | 10 people, with the settings that were best for 50 |
| Right | 10 people | 10 people, with the settings that were best for 10 |

In the wrong version, "10 people" might do badly only because its settings were made for a larger training set.

**"10 people" means 10 people for every part of the method.** LMNN has two stages: PCA/whitening, then LMNN on the
result. Both learn from photos.

| | PCA learns from | LMNN learns from | Fair? |
|---|---|---|---|
| Wrong | all ~50 people | the 10 people | No, "10 people" secretly uses more data |
| Right | the 10 people | the 10 people | Yes |

**Why 10, 20 and 40?**

- Doubling each time makes the steps easy to compare.
- Every training person gives 20 photos, so more people also means more photos: 200, 400 or 800.
- Up to 49 people would be possible in every fold, but the closer we get to everyone, the more alike the
  draws become (see section 3).

**Blended metrics** mix a learned metric with the Euclidean distance on the same whitened PCs. The weight a is one more setting and is chosen in the same CV. Both parts
learn from the same 10, 20 or 40 people.

The metrics learned during CV are thrown away. CV gives us the settings and the validation figures (`notebooks/03_results.ipynb`). Their error bars only cover the 62 people, because there is just one
draw of training people per fold.

## 3. Final training: several draws of training people

Now we have settings, but no final metric yet. The simplest version would be one metric per size:

1. Draw 10 of the 62 people.
2. Learn the metric with the settings chosen for "10 people".
3. Test it on the 81.

**The problem is luck.** If the 10 people happen to be similar, for example all older men in similar light, the metric
may turn out badly. With 10 others it might be much better. So we repeat the three steps **20 times**:

| Draw | Training people | Settings | Accuracy on the 81 *(made up)* |
|---|---|---|---|
| 1 | 10 random people | the same | 31% |
| 2 | 10 others | the same | 26% |
| 3 | 10 others | the same | 33% |
| … | | | |
| 20 | 10 others | the same | 30% |
| **Average** | | | **29.6%** |

- The average is the point in our plot. The spread goes into the error bar.
- We **never pick the best draw.** That would be choosing on the test people.
- The same is done for 20 and 40 people, and for every method.
- The smaller sets are inside the larger ones: draw 40 people, then 20 of those, then 10 of those.
- All settings the figures need are learned on every draw, also the best ones for each number of PCs and each blend weight. They come from tuning and are never chosen again. One appendix figure changes only the blend weight and
  fixes the rest by hand (100 PCs, push 0.1, no trace, k = 5).

**What if LMNN goes wrong?** We decided this before the test:

| Problem | What it means | What we do |
|---|---|---|
| It collapses | The optimiser finished, but its loss is less than 0.01% below that of mapping all photos to one point, M = 0 | The fit stays in the average and counts as M_learned = 0. LMNN alone then guesses. Blended LMNN keeps its whitened part |
| It does not converge | The optimiser stops before it is finished, mostly at the limit of 2,000 iterations | We use the metric as it is, like in tuning |

We count both cases and report them. We never draw again or leave a fit out, because that would make LMNN look better than it is.

**Limit: all draws come from the same 62 people.** Two draws of 40 people share about 26 of them (65%), two draws of 10 only 1 to 2 (16%). So the 20 draws show how much it matters *which of
these 62* we learn from, but not what 62 completely different people would give.

## 4. Test: groups and rounds

### Groups: keep the task the same as in tuning

The score depends on how many people there are to choose from:

- **During tuning,** a photo is matched to one of 12 or 13 people. Guessing gives about 8%.
- **With all 81 at once,** guessing gives about 1%, and every method looks much worse, only because there are more
  options.

So we split the 81 people into 7 groups of 11 or 12 (4 x 12 + 3 x 11 = 81). Each group is its own small task:
"which of these people is this?" The groups are drawn again in every round (see below), so that no result depends on one lucky split. In each round they are the same for every method.

Without groups we could not compare validation with test accuracy. If validation gives 45% and the test 20%
*(made up)*, is that overfitting or just the harder task?

### Rounds: change the enrolled photos

If the one enrolled photo of a person is clear and frontal, recognising them is easy. If it is blurry, it is hard. With
one try, the result would depend on which photo we happened to pick.

**One round:**

1. Split the 81 people into 7 new groups.
2. For each person, set aside 10 random photos. Only the others are scored.
3. Enrol the first 1, 2, 5 or 10 of those 10 photos.
4. For every scored photo, ask "which of the 11 or 12 people in the group is this?" and note whether it was right. kNN only compares photos. The SVM is trained again on the enrolled photos.

We do 20 rounds per metric and average. The metric stays the same, so this is cheap. Every draw of training people gets its own 20 rounds, 400 in total. We use rounds during tuning too: 10 are
enough there, because the development people have more photos to score.

Because 10 photos are always set aside, 1, 2, 5 and 10 enrolled photos are compared on the same scored photos.

**Example: a person with only 11 photos.** Only one photo is scored per round, chosen at random each time:

| Round | Set aside for enrolment | Scored |
|---|---|---|
| 1 | photos 1 to 10 | photo 11 |
| 2 | photos 2 to 11 | photo 1 |
| 3 | all except photo 6 | photo 6 |
| … | another random choice | another photo |

With one round, this person's score is 0% or 100%. After 20 rounds, most of their 11 photos have been scored at least
once. 16 of the 81 test people have exactly 11 photos.

**Every person counts the same.** Someone with 19 photos has 9 to score, someone with 11 has 1. If we counted photos,
the first person would count 9 times as much. So we first compute each person's accuracy, then average over people.

Rounds do not replace having more people: it is still the same person and the same 11 photos.

**Which numbers use rounds?**

| Number | Uses rounds? |
|---|---|
| Accuracy on new people | Yes: one person's accuracy with one metric is the average over 20 rounds |
| Differences between two methods | Yes, both methods have the same rounds |
| Error bars | Only indirectly, see section 5 |
| Accuracy on *training* people (overfitting figure) | No: every training photo is compared with all other training photos |
| Learning the metric | No, it is finished before the first round |

## 5. Error bars: the bootstrap

The bootstrap learns nothing and tests nothing. It only does arithmetic with saved results, and answers one question: **how much would our average change if we had
happened to get other people?**

Ideally we would repeat the whole project many times with completely new people. We cannot, so the bootstrap imitates
this by picking from the results we already have.

**Small example** with only 3 metrics *(made up)*: their accuracies are 31, 26 and 33%. Pick 3 numbers from this list, *with repeats allowed*, and average them:

| Pick | Metrics picked | Average |
|---|---|---|
| 1 | 1, 1, 3 | (31 + 31 + 33) / 3 = 31.7 |
| 2 | 2, 3, 2 | (26 + 33 + 26) / 3 = 28.3 |
| 3 | 3, 1, 2 | (33 + 31 + 26) / 3 = 30.0 |
| … | 10,000 times | … |

The range that contains the middle 95% of these averages is the error bar. It says how uncertain the *average* is, not how much single results differ.

- Results close together: the averages barely move, short error bar.
- Results far apart: the averages move a lot, long error bar.

**Our real case has two kinds of luck at once:** which people we learned from, and which people we tested on. For one
method, one size and one number of enrolled photos, the saved results form a table *(made up)*:

| | Person 1 | Person 2 | … | Person 81 |
|---|---|---|---|---|
| Metric from draw 1 | 40% | 10% | … | 65% |
| Metric from draw 2 | 45% | 15% | … | 60% |
| … | | | | |
| Metric from draw 20 | 35% | 5% | … | 70% |

1. The average of the table is the point in the plot. Every person counts the same.
2. Pick 20 whole rows and 81 whole columns, with repeats, and average again.
3. Do this 10,000 times. The middle 95% of these averages is the error bar.

**Comparing two methods:** subtract their two tables first, then do the same with the table of differences. People who are easy for one method are usually easy for all, and
this cancels. The rules, fixed before the test:

| We say | if the error bar of the difference |
|---|---|
| ahead (behind) | is completely above (below) 0 |
| level | contains 0 and lies completely within ±3 points |
| not better | is not completely above 0, and ends below +3 points |
| open | none of these: the test cannot decide |

Finding no difference is not a proof that there is none, so "level" also needs a short error bar. Our main claim is only one: with 40 training people and 1 or 2 photos, blended LMNN is ahead of the SVM.
All other comparisons are extra information. With so many of them, a few can look clear by luck.

**Why not treat all 20 x 81 = 1,620 numbers as independent?** Each row is one metric. If it happens to be good, all 81 people do well together. Counting them as separate
evidence would make the error bars too small. So rows are only picked as a whole, and columns too.

**Where is the luck with the enrolled photos?** Already inside. What 20 rounds do not average out makes the numbers in the table scatter, and the bootstrap sees that. This works because every
draw has its own rounds. Adding an extra error for the rounds would count it twice. (Picking rows and columns separately already counts
this scatter a bit too often, so the error bars are rather slightly too long.)

**Why not more than 20 draws?** More draws only remove the luck with the training people and enrolled photos. With endless draws, every test person would have one exact value, but we would still average only 81 people.
In a pilot on development people (blended LMNN minus SVM, 40 people, 2 photos), these values had a standard deviation of about 10 points. That alone gives an error bar of
1.96 x 10.1 / √81 = ±2.2 points. With 20 draws we expect ±2.3. With 10 training people the draws matter more (one example: ±1.4 with 20 draws, ±1.2 with 40), but there too most of the gain is reached.

### Why pick single people and not the 7 groups?

The groups only keep the task as hard as in tuning. For the bootstrap, 7 numbers are too few to judge the spread. In simulated tests, 95% error bars from 7 groups contained the true value in only
88% of the cases, those from 81 people in 94%.

But picking single people assumes that one person's score says little about another's. People in one group are each other's candidates, so this is not obvious. We checked it on development people
(`scripts/check_error_bars.py`):

1. Learn a metric and split the other people at random into two equal groups (24 and 24 people, or 11 and 11 with 40 training people).
2. Run the recognition separately in each half. How much the two averages differ, over many splits, estimates the *real* error.
3. Compare it with the error *predicted* from single people.

The table is at the end of `notebooks/04_test.ipynb`. The real error is 0.87 to 1.04 times the predicted one. It is a check, not a proof, so we call the error bars approximate.

### Three things that are easy to mix up

| | What changes | Learn a new metric? | Run the recognition again? |
|---|---|---|---|
| **Training draw** | The people we learn from | Yes | Yes |
| **Round** | The groups, and which photos are enrolled and which are scored | No | Yes |
| **Bootstrap** | Which saved results go into the average | No | No |

Rounds are not a bootstrap. They draw *without* replacement: no photo is enrolled twice, or enrolled and scored. With
replacement, "5 enrolled photos" could contain the same photo twice, or a photo could be enrolled and scored, which
would make recognising it trivial. The bootstrap picks *with* replacement, and only re-averages saved results.

## 6. Everything together

| Stage | People | What happens |
|---|---|---|
| **1. Tuning** | the 62, in 5 folds | CV chooses the settings, separately for 10, 20 and 40 training people |
| **2. Final training** | 10, 20 or 40 of the 62 | Learn the metric with those settings, for 20 draws |
| **3. Test** | the 81, in 7 groups | Score every metric, averaged over 20 rounds with new groups |
| **4. Error bars** | none | Bootstrap: pick whole draws and single test people from the saved results |

| Kind of luck | Question | What we do about it |
|---|---|---|
| Which people we **learn** from | Did we draw 10 good training people? | 20 training draws |
| Which **photos** we enrol | Did we pick a good photo of this person? | 20 rounds per draw, averaged |
| Which people we **test** on | Are these people easy to recognise? | 81 people, and error bars that show how much they differ |

## 7. Questions we may be asked

**Why no nested cross-validation?**
It is needed when the same data must both choose and score the settings. We have separate test people who played no
part in any choice, so ordinary CV is enough. Early trials also used only the 62 development people.

**Why not choose the settings on the training people?**
The metric would look much too good. With 40 training people, going from 70 to 150 PCs raises LMNN's accuracy on
the training people from 59% to 89%, while on new people it falls from 53.7% to 48.4% (kNN, 10 photos). We would have picked the wrong setting.

**Why not choose the settings on the test people?**
Then they would no longer be an independent test.

**If you only had 10 people, could you tune like this?**
No, and we say so. The metric is learned from 10 people, but its settings were chosen with the help of all 62. Tuning
within 10 people would leave only 2 "new" people per fold, so the choice would be mostly luck. Our design asks "how good
is a metric learned from 10 people, given reasonable settings?" The test answers that fairly. But someone who really has only 10 or 20 people could not tune this well, and might do worse.

**Are the test people comparable with the development people?**
The groups were split by number of photos, not at random. The photos come from the news, so people with more photos were
in the news more often. The two groups may differ slightly, but all methods are tested on the same people, so the
comparison between methods is fair.

**What if LMNN collapses or does not converge?**
The fit stays in the average, see section 3. We report how often it happens.

**Are the 81 people completely unseen?**
In this project, yes. Our earlier face verification project used a wider part of the same dataset, but no setting was
taken from it.
