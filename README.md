# Topic

## Multi-Stage Data Fusion Architecture for Urban Environmental Analytics: Integrating Spatio-Temporal Regression and Hazard Anomaly Classification

---

## Dataset

* **File**: `INDIA_AQI_COMPLETE_20251126.csv`
* **Source**: [Kaggle: Air Quality Dataset - Indian Cities (2022-2025)](https://www.kaggle.com/datasets/bhautikvekariya21/air-quality-dataset-indian-cities-2022-2025?resource=download)

---

## Pre Processing

* **Localization**: The dataset has been locallized to `Mumbai` city only, with `29040` entries.
* **NULL features**: `Temp_80m_C`, `Temp_120m_C`, `Temp_180m_C`, `Wind_Speed_80m_kmh`, `Wind_Speed_120m_kmh`, `UV_Index`, `NH3_ugm3`, `Inversion_Strength_C` have been dropped due to zero entries.
* **Data Leak**: Dropped `US_AQI_PM25`, `US_AQI_PM10`, `US_AQI_NO2`, `US_AQI_O3`, `US_AQI_CO`, `EU_AQI`, `EU_AQI_PM25`, `EU_AQI_PM10` and `PM25_Category_India` to prevent data leakage.
* **Zero Variance Columns**: Dropped `City`, `State` and `Temp_Inversion` to remove dummy features.
* **Subset Drop**: Dropped the `5` rows where `US_AQI` and `AQI_Category` had NULL entries.
* **Feature Engineering** :
  * **Datetime**: Dropped as its consituents were present as separate features.
  * **One Hot Encoding**: Done for categorial columns(`Season`, `Time_of_Day`, `Humidity_Category`, `Wind_Category`)
  * **Day_Name**: Dropped instead of One Hot Encoding, in order not to generate extra columns.

---

## Training the Model

* **Target Features**: `US_AQI`, `AQI_Category`

### **Pipeline 1:**

* **Models used**: Decision Tree -> RandomForest -> XGBoost
* **Evaluation Strategy**:
  * **Regression** (`US_AQI`): R-Squared (R2) and Mean Absolute Error (MAE).
  * **Classification** (`AQI_Category`): Recall-focused evaluation handling extreme class imbalance via SMOTE.
