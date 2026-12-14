# Data

- `diabetes_raw.csv` is **not** in the repo. `readmission.data.load_raw()` downloads it from the UCI Machine Learning Repository (dataset 296) with `ucimlrepo` on first run and caches it here.
- `patient_ids.csv` maps each row of the raw data to its `encounter_id` and `patient_nbr`, in UCI's original row order. `ucimlrepo` returns the features without these IDs, and `patient_nbr` is needed to split by patient. It was extracted from UCI's `diabetic_data.csv`.

Both come from: Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). *Diabetes 130-US Hospitals for Years 1999-2008* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
