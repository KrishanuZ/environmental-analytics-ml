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
