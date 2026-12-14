# Predicting Hospital Readmission for Patients with Diabetes, and Checking for Patient Leakage

**Domenic Jernigan** · UC San Diego, COGS 109 (Modeling and Data Analysis), Fall 2026
Built on a three-person group project (see [Credits](#credits))

> **TL;DR.** On about 100,000 hospital encounters from 130 US hospitals, a tuned LightGBM model predicts whether a patient with diabetes will be readmitted with **AUC 0.700** on patients it has never seen (accuracy 0.645 vs. a 0.522 baseline), ahead of an elastic-net logistic regression (AUC 0.688) and catching 646 more readmitted patients on the test set. Before trusting those numbers I checked how the data was split: it has one row per *encounter*, so a random split put **42% of test rows** in the hands of patients the model had already trained on. I switched to a patient-grouped split (approved by the instructor and adopted by the group) and measured the leak over 10 random splits: it inflated AUC by only **0.002 to 0.003**. The strongest predictor in every model was the same: **how many times the patient had been an inpatient in the past year.**

![LightGBM and logistic ROC curves](figures/roc.png)

## 1. Question

Which factors predict whether a patient with diabetes is readmitted to the hospital, and how well can we predict it for a **new** patient?

Readmissions are costly, and US hospitals are penalized for avoidable ones. A risk score at discharge can help decide who gets extra follow-up.

## 2. Data

- **Source:** *Diabetes 130-US Hospitals for Years 1999–2008*, UCI Machine Learning Repository ([doi:10.24432/C5230J](https://doi.org/10.24432/C5230J)), CC BY 4.0. Introduced by Strack et al. (2014).
- **Unit:** one row per inpatient encounter: 101,766 encounters from 71,518 patients.
- **Outcome:** `readmitted_any` = 1 if the encounter was followed by any readmission (within 30 days or later), else 0. 46.8% positive after cleaning.
- **Cleaning** ([`src/readmission/data.py`](src/readmission/data.py)): drop `weight` (97% missing) and two single-value drug columns; keep "not tested" and "missing" as their own categories where missingness carries information; group ICD-9 codes in `diag_1–3` into body systems; remove encounters that ended in death (those patients cannot be readmitted); drop 10 drugs almost nobody took; merge categories with fewer than 100 rows. Result: **100,114 encounters from 70,439 patients, 34 predictors** (8 numeric, 26 categorical, 151 columns after dummy coding).

## 3. Methods

Every model uses the same **patient-grouped** split: 80% of patients for training, 20% for testing, and 5 cross-validation folds that are also grouped by patient and stratified on the outcome. All tuning used the training folds only; the test set was scored once.

| Model | What was tuned | Choice |
|---|---|---|
| Baseline | — | always predict the majority class |
| Elastic-net logistic regression ([notebook 01](notebooks/01_elastic_net.ipynb)) | penalty λ (8 values) × L1 share (0.25, 0.5, 0.75) | one-standard-error rule → λ = 193, L1 share 0.5 (keeps 33 of 34 predictors) |
| **LightGBM** ([notebook 02](notebooks/02_lightgbm.ipynb)) | number of trees, 25 to 3,000 (learning rate 0.05, ≤ 8 leaves, ≥ 10 rows per leaf) | one-standard-error rule (ISLP §6.1.3) → **1,200 trees** |

The one-standard-error rule picks the simplest setting whose CV error is within one standard error of the best, so the model isn't tuned to CV noise.

![LightGBM CV error by number of trees](figures/lightgbm_cv.png)

Variable importance is **permutation importance** on the test set (drop in accuracy when one predictor is shuffled), with a categorical predictor's dummy columns summed so it isn't penalized for being split across many columns.

### The leakage check ([notebook 03](notebooks/03_patient_leakage.ipynb))

23% of patients have more than one encounter, and they account for 46% of rows. A random row split can therefore put the same patient on both sides, so the test score partly measures how well the model *recognizes returning patients*. I compared three setups with the same models:

| Setup | Rows | Test rows whose patient is also in training |
|---|---|---|
| **A. Random row split** (the common default, and the course's original setup) | all encounters | **41.7%** |
| **B. Patient-grouped split** (`GroupShuffleSplit` + `StratifiedGroupKFold` on `patient_nbr`) | all encounters | 0% |
| **C. First encounter only** (the approach in Strack et al., 2014) | one per patient | 0% |

I proposed **B** to the instructor because it removes the leak without throwing away 30% of the data and without relying on `encounter_id` being in time order. It was approved and the whole group switched to it.

## 4. Results

### Final models (patient-grouped split, 20,203 test encounters from 14,088 new patients)

| Model | Accuracy | AUC | Precision | Recall | True positives |
|---|---|---|---|---|---|
| Baseline (majority class) | 0.522 | 0.500 | — | 0.000 | 0 |
| Elastic-net logistic regression | 0.635 | 0.688 | 0.659 | 0.490 | 4,728 |
| **LightGBM** | **0.645** | **0.700** | 0.649 | **0.557** | **5,374** |

At the same 0.5 cutoff, LightGBM finds 646 more of the 9,650 readmitted patients (recall +14% relative) for a one-point drop in precision.

### How much did patient overlap inflate the scores?

One split per setup:

| Model | A. Row split | B. Patient-grouped | C. First encounter |
|---|---|---|---|
| LightGBM AUC | 0.693 | 0.700 | 0.668 |
| Logistic regression AUC | 0.679 | 0.688 | 0.658 |

Single splits are noisy (A even scores *below* B here, because the test sets differ), so I repeated A and B over **10 random seeds** with fixed settings:

| Model | A. Row split, mean AUC (SD) | B. Patient-grouped, mean AUC (SD) | Inflation |
|---|---|---|---|
| LightGBM (1,200 trees) | 0.698 (0.002) | 0.695 (0.003) | +0.002 |
| Logistic regression | 0.683 (0.002) | 0.680 (0.003) | +0.003 |

- The leak was real (42% of test rows) but its effect on AUC was **small, about the size of split-to-split noise**. The models were not memorizing patients, likely because the strongest predictors describe a patient's *history* (prior visits) rather than identifying them.
- The grouped split is still the right default: it costs nothing and makes the reported score an honest estimate for new patients.
- First-encounter-only (C) scores lower mostly because the question changes: a first recorded stay has little prior-visit history, and `number_inpatient`'s importance drops by more than half (0.056 → 0.024).

### What predicts readmission?

![Permutation importance, top 10](figures/importance.png)

`number_inpatient` (prior inpatient visits in the past year) dominates: shuffling it costs 5.6 points of accuracy, six times more than the next predictor. The rest of the top five are how the patient arrived (`admission_source_id`), the admitting specialty, where they were discharged to, and prior emergency visits. The elastic net agrees: `number_inpatient` has its largest coefficient.

![Partial dependence on number_inpatient](figures/pdp_number_inpatient.png)

The effect is strongly nonlinear: average predicted risk rises from about 41% with no prior inpatient stays to about 63% with two, then levels off near 85% after eight. A tree model captures this curve directly; the linear model can't without hand-built terms.

None of the diabetes-medication columns made the top ten.

## 5. Limitations

- AUC 0.70 is a moderate, screening-level signal, not a clinical decision tool.
- The data is from 1999–2008 and may not reflect current care.
- The outcome combines readmissions within 30 days and later ones; the 30-day window is the one hospitals are penalized on and would be a natural next step.
- Permutation importance and partial dependence show association, not causal effect.
- `patient_nbr` is the only patient identifier; if one person had several IDs, some overlap would remain.

## 6. Repository layout

```
src/readmission/
  data.py        download, attach patient IDs, clean
  split.py       row split, patient-grouped split, first-encounter filter
  model.py       design matrix, models, 1-SE tuning, metrics, grouped permutation importance
notebooks/
  01_elastic_net.ipynb       linear baseline
  02_lightgbm.ipynb          final model
  03_patient_leakage.ipynb   setups A / B / C and the 10-seed repeat
data/
  patient_ids.csv            encounter_id and patient_nbr for each raw row (see data/README.md)
figures/                     plots used in this README
results/                     chosen settings and test metrics written by notebooks 01 and 02
```

## 7. Reproduce

```bash
git clone https://github.com/Domenicj1/diabetes-readmission-prediction.git
cd diabetes-readmission-prediction
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/
```

Run the notebooks in order (02 reads the elastic-net settings that 01 saves). The first run downloads the dataset from UCI. On a 4-core laptop, 01 takes about 15 minutes and 02 and 03 about 5 minutes each.

## Credits

This repository is my own rewrite and extension of my part of a COGS 109 group project at UC San Diego.

- **My two group partners** (not named here for their privacy). We agreed on the outcome, cleaning, and comparison design together. One built a random forest (test AUC 0.689 on the same split) and the other ran a PCA that grouped the predictors into "prior hospital use" and "stay intensity"; both reached the same conclusion that prior inpatient visits matter most. Their work is not reproduced here.
- **Prof. Lai** and the COGS 109 staff, for the project framework and for approving the patient-grouped split.
- **Data:** Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). *Diabetes 130-US Hospitals for Years 1999-2008* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J
- **Paper:** Strack, B., DeShazo, J. P., Gennings, C., Olmo, J. L., Ventura, S., Cios, K. J., & Clore, J. N. (2014). Impact of HbA1c measurement on hospital readmission rates: Analysis of 70,000 clinical database patient records. *BioMed Research International*, 2014, 781670.

Code is MIT licensed ([LICENSE](LICENSE)); the data is CC BY 4.0.
