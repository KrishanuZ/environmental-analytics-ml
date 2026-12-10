# Mumbai AQI Analytics

End-to-end air quality modeling for Mumbai built on 29,040 hourly atmospheric records (2022–2025).

## Project Scope

This dataset supports two distinct problems, organized as a multi-stage pipeline on the same base data:

| Stage | Problem | Inputs | Target | Status |
| :--- | :--- | :--- | :--- | :--- |
| **v1.0 (Tabular ML)** | **Sensor-Free AQI Estimation** | Meteorology, satellite `AOD`, and calendar/seasonal signals *(ground pollutants excluded to prevent EPA formula leakage)* | Current `US_AQI` (regression) & 6-class `AQI_Category` (classification) | **Active** |
| **v2.0+** | **Multi-Horizon AQI Forecasting** | Chronological windows of historical weather + raw pollutants (`PM2.5`, `PM10`, gases) | Future `US_AQI` (6–24h ahead) | Planned |

> **Current:** Validating **v1.0.0-alpha.1** (leak-free tuned XGBoost models + interactive Streamlit dashboard) ahead of live deployment for **v1.0.0**.

* **Dashboard:** Complete (`app.py` running locally via `streamlit run app.py`; live deployment queued for `v1.0.0`).

---

## Model Progression

Models were benchmarked across 9 runs—starting with a single Decision Tree, moving to Random Forest, and the last (10th iteration) finishing with XGBoost—with SMOTE added to the classifier branch to handle rare `Good` and `Hazardous` classes.

| Model (Tuned) | R² | MAE | Accuracy | Macro Recall | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Decision Tree** | `86.36%` | `11.11` | `83.26%` | `76%` | `72%` |
| **Random Forest** *(+ SMOTE)* | `92.11%` | `8.54` | `89.96%` | `85%` | `83%` |
| **XGBoost (Final)** *(+ SMOTE)* | `93.54%` | `8.66` | `89.51%` | `87%` | `85%` |

* **Decision Tree:** Useful baseline, but single trees overfit synthetic SMOTE samples and dropped to `72%` Macro F1 after tuning.
* **Random Forest:** Bagging cut variance sharply (`+5.75%` R², `-2.57` MAE) and handled SMOTE much better (`+11%` Macro F1), reaching `89.96%` accuracy once SMOTE was scoped inside CV folds.
* **XGBoost:** Cleared both models on R² (`93.54%`), Macro F1 (`85%`), and minority-class recall—catching all `6/6` `Hazardous` test cases while pushing Macro Recall to `87%`.

Visual charts are in [**docs/02-model-progression.md**](docs/02-model-progression.md), and full iteration logs are in [**docs/01-experiments.md**](docs/01-experiments.md), explaining the making and breaking of the models.

---

## Final Model (XGBoost)

Evaluated on an 80/20 train-test split (`5,807` test rows). SMOTE was applied strictly inside the classifier's training folds via `ImbPipeline`, and hyperparameters were tuned with 5-fold `RandomizedSearchCV` (`r2` for regression, `f1_macro` for classification).

| Model | Target | Results |
| :--- | :--- | :--- |
| `XGBRegressor` | `US_AQI` | R²: `93.54%`, MAE: `8.66` AQI points, MSE: `204.24` |
| `XGBClassifier` | `AQI_Category` | Accuracy: `89.51%`, Macro Recall: `87%`, Macro F1: `85%` |

* Caught all `6/6` `Hazardous` samples in the test set (`1.00` recall, `0.75` precision).
* Reached `0.83` recall and `0.93` precision on the `Good` minority class (`65` samples).

> [!IMPORTANT]
> **Why this model over Iteration 3 (`90.12%` accuracy)?**
>
> Iteration 3 (XGBoost, run 9) scored slightly higher on raw accuracy (`90.12%` vs `89.51%`) and regression (`93.69%` R² / `8.39` MAE), but Iteration 4 was chosen for deployment for three reasons:
>
> * **Better minority recall:** Optimizing directly for `f1_macro` inside `ImbPipeline` pushed `Good` recall from `0.74` up to `0.83` (`0.88` F1) while keeping `1.00` recall on `Hazardous` (`6/6`).
> * **Explicit regularization:** Iteration 4 tunes L1/L2 penalties (`reg_alpha`, `reg_lambda`), split pruning (`gamma`), and feature/row subsampling (`colsample_bytree`, `subsample`), which generally generalizes better to unseen weather inputs than an unregularized grid.
> * **Small trade-off:** Giving up `0.61%` accuracy (`35` rows out of `5,807`) is worth prioritizing minority-class recall on an imbalanced AQI dataset.

![Confusion Matrix](images/07-Final-Confusion-Matrix.png)

### Hyperparameters

| Parameter | `XGBRegressor` | `XGBClassifier` |
| :--- | :---: | :---: |
| `n_estimators` | `200` | `200` |
| `learning_rate` | `0.1` | `0.2` |
| `max_depth` | `8` | `8` |
| `min_child_weight` | `5` | `3` |
| `subsample` | `0.9` | `1.0` |
| `colsample_bytree` | `1.0` | `0.8` |
| `gamma` | `0` | `0.1` |
| `reg_alpha` | `0.1` | `0.1` |
| `reg_lambda` | `0.1` | `1` |

---

## Dataset

* **File**: `INDIA_AQI_COMPLETE_20251126.csv`
* **Source**: [Kaggle: Air Quality Dataset - Indian Cities (2022-2025)](https://www.kaggle.com/datasets/bhautikvekariya21/air-quality-dataset-indian-cities-2022-2025?resource=download)

---

## Preprocessing

* **Localization**: Filtered to `Mumbai` (`29,040` rows).
* **Null columns**: Dropped `Temp_80m_C`, `Temp_120m_C`, `Temp_180m_C`, `Wind_Speed_80m_kmh`, `Wind_Speed_120m_kmh`, `UV_Index`, `NH3_ugm3`, and `Inversion_Strength_C` (all empty).
* **Direct target leakage**: Dropped pre-computed sub-indices and parallel targets (`US_AQI_PM25`, `US_AQI_PM10`, `US_AQI_NO2`, `US_AQI_O3`, `US_AQI_CO`, `EU_AQI`, `EU_AQI_PM25`, `EU_AQI_PM10`, and `PM25_Category_India`).
* **EPA formula leakage**: Dropped ground-level pollutant concentrations (`PM2_5_ugm3`, `PM10_ugm3`, `PM_Ratio`, `CO_ugm3`, `NO2_ugm3`, `SO2_ugm3`, `O3_ugm3`, and `Dust_ugm3`), retaining satellite `AOD` and meteorology.
* **Zero variance**: Dropped `City`, `State`, `Temp_Inversion` *(plus constant `Latitude` and `Longitude` in the training pipeline)*.
* **Missing targets**: Dropped `5` rows where `US_AQI` and `AQI_Category` were null (`29,035` rows left).
* **Feature engineering**:
  * Dropped `Datetime` since its parts were already separate columns.
  * One-hot encoded `Season`, `Time_of_Day`, `Humidity_Category`, and `Wind_Category`.
  * Dropped `Day_Name` instead of one-hot encoding to avoid extra columns.

---

## Setup

```bash
git clone https://github.com/KrishanuZ/environmental-analytics-ml.git
cd environmental-analytics-ml
python -m venv ml
.\ml\Scripts\activate
pip install -r requirements.txt
```
