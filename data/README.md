# Insurance cost prediction: data

Data for the insurance cost prediction project. The files are stored on
[DagsHub](https://dagshub.com/EnricoCecchini/Insurance_Prediction) and versioned with DVC. Git holds only
their pointers (`data/raw/insurance.csv.dvc`, `dvc.lock`). The code, settings and documentation are on
[GitHub](https://github.com/EnricoCecchini/2026-IE-MLOps-Course-Group4).

## What is stored on DagsHub

| File | Contents |
| --- | --- |
| `data/raw/insurance.csv` | The original dataset: 1,338 rows, one per insured person. Never edited |
| `models/model.joblib` | The model bundle (preprocessing and model) from the last run that passed the quality gate |

## What the pipeline recreates

`dvc repro` writes these locally. They are not stored on DagsHub:

| File | Contents |
| --- | --- |
| `data/processed/processed.csv` | The cleaned dataset |
| `data/inference/inference.csv` | The reserved rows without `charges`, used to show inference |
| `reports/predictions.csv` | One prediction for each row of `inference.csv` |

## Columns of the raw data

| Column | Meaning |
| --- | --- |
| `age` | Age in years |
| `sex` | `female` or `male`. Not used by the model: it is a protected characteristic |
| `bmi` | Body mass index |
| `children` | Number of children |
| `smoker` | `yes` or `no` |
| `region` | `northeast`, `northwest`, `southeast` or `southwest` |
| `charges` | Medical insurance cost billed to the person, yearly. This is the target |

`bmi` and `smoker` are health data. See "Personal data" in the project README before using real records.

**Source:** [Kaggle](https://www.kaggle.com/datasets/mosapabdelghany/medical-insurance-cost-dataset). Its licence,
owner and whether the records are simulated are still to be confirmed.

## Get the data

Set your DagsHub credentials as described in the project README, then run:

```bash
dvc pull
```
