# Trees

## Decision Tree

### Iteration 1(DT)

* **Model**: Baseline Decision Tree.
* **Regression**: `US_AQI`
  * **R2 Score**: `83.86%`
  * **Mean Absolute Error**: `10.24` AQI points
* **Classifier**: `AQI_Category`
  * **Accuracy Score**: `85.41%`
  * **Macro Avg Recall**: `83%`
  * **Macro Avg F1-Score**: `82%`
* **Insight**: Nails `Moderate` and catches all `Hazardous` cases (`100%` recall), but still gets tripped up around `Unhealthy_Sensitive` and `Very_Unhealthy`.

### Iteration 2(DT)

* **Model**: Baseline Decision Tree (using SMOTE).
* **Classifier**: `AQI_Category`
  * **Accuracy Score**: `81.68%` (`-3.73%`)
  * **Macro Avg Recall**: `78%` (`-5%`)
  * **Macro Avg F1-Score**: `70%` (`-12%`)
* **Insight**: SMOTE backfires here. It still catches all `Hazardous` cases (`100%` recall), but oversampling triggers too many false alarms on `Good` and `Hazardous`—dragging accuracy and macro F1 down.

### Iteration 3(DT)

* **Model**: Tuned Decision Tree (`GridSearchCV` on Regressor, `RandomizedSearchCV` + SMOTE Pipeline on Classifier).
* **Regression**: `US_AQI`
  * **R2 Score**: `86.36%` (`+2.50%`)
  * **Mean Absolute Error**: `11.11` (`+0.87`) AQI points
* **Classification**: `AQI_Category`
  * **Accuracy Score**: `83.26%` (`-2.15%`)
  * **Macro Average Recall**: `76%` (`-7%`)
  * **Macro Average F1-Score**: `72%` (`-10%`)

**Conclusion:**

* For Regression, tuning bumps `R2` up (`+2.50%`), but at a trade of `MAE` (`+0.87` AQI points).
* For Classification, tuning cleans up some of the mess from Iteration 2's raw SMOTE run (`83.26%` vs `81.68%`), yet it still trails the plain Iteration 1 baseline (`85.41%` accuracy, `82%` macro F1) and misses `2/6` `Hazardous` cases (`67%` recall).

---

## Random Forest

### Iteration 1(RF)

* **Model**: Baseline Random Forest.
* **Regression**: `US_AQI`
  * **R2 Score**: `92.26%` (`+8.40%`)
  * **Mean Absolute Error**: `8.45` (`-1.79`) AQI points
* **Classification**: `AQI_Category`
  * **Accuracy**: `88.17%` (`+2.76%`)
  * **Macro Average Recall**: `73%` (`-10%`)
  * **Macro Average F1-Score**: `77%` (`-5%`)
* **Insight**:
  * The model slaps `Moderate` because the trees grow infinitely in depth.
  * **Anomaly**: `Hazardous` class has a better recall than `Good`, even with a drastically lower support count (`6` vs `65`).

### Iteration 2(RF)

* **Model**: Baseline Random Forest (using SMOTE)
* **Classifier**: `AQI_Category`
  * **Accuracy Score**: `87.88%` (`+2.47%`)
  * **Macro Average Recall**: `84%` (`+1%`)
  * **Macro Average F1-Score**: `83%` (`+1%`)
* **Insights**:
  * Cured Accuracy Paradox (slight accuracy dip from the baseline RF, `88.17%` to `87.88%`, for a big jump in macro recall from `73%` to `84%`).
  * Increased `Recall` for all the minority classes (`Good` jumped from `42%` to `70%`).
  * Model now knows what `Hazardous` class is (`100%` recall).

### Iteration 3(RF)

* **Model**: Tuned Random Forest (`RandomizedSearchCV` on Regressor, `RandomizedSearchCV` + SMOTE Pipeline on Classifier)
* **Regressor**: `US_AQI`
  * **R2 Score**: `92.11%` (`+8.25%`)
  * **Mean Absolute Error**: `8.54` (`-1.70`) AQI points
* **Classification**: `AQI_Category`
  * **Accuracy Score**: `89.96%` (`+4.55%`)
  * **Macro Average Recall**: `85%` (`+2%`)
  * **Macro Average F1-Score**: `83%` (`+1%`)
* **Insights**:
  * Best Fold's Score:
    * For `Regression` (Using RandomizedSearchCV): `91.1626%`
    * For `Classification` (Using RandomizedSearchCV + SMOTE Pipeline): `87.1180%`
  * SMOTE improved generalization (`87.74%` → `89.96%` test accuracy), pushing `Good` recall from `42%` to `82%` while catching `5/6` (`83%`) `Hazardous` cases.

---

## XGBoost

### Iteration 1(XGB)

* **Model**: Baseline XGBoost.
* **Regression**: `US_AQI`
  * **R2 Score**: `91.18%` (`+7.32%`)
  * **Mean Absolute Error**: `10.74` (`+0.50`) AQI points.
* **Classification**: `AQI_Category`
  * **Accuracy Score**: `89.70%` (`+4.29%`)
  * **Macro Average Recall**: `86%` (`+3%`)
  * **Macro Average F1-Score**: `87%` (`+5%`)
* **Insights**:
  * The baseline model has great `Recall` for the minority classes `Hazardous` (`6/6`) and `78%` recall (`100%` precision) on `Good`.

### Iteration 2(XGB)

* **Model**: Baseline XGB (with SMOTE).
* **Classification**: `AQI_Category`
  * **Accuracy Score**: `87.57%` (`+2.16%`)
  * **Macro Average Recall**: `86%` (`+3%`)
  * **Macro Average F1-Score**: `84%` (`+2%`)
* **Insights**:
  * After using SMOTE, `Accuracy` dropped (`89.70%` to `87.57%`) as the model takes more risks on the minority classes—pulling macro F1 down slightly too (`87%` to `84%`).
  * It doesn't just catch the extreme minority class (`Hazardous` holds `100%` recall), it also pushes `Good` recall up from `78%` to `82%` (`98%` precision).

### Iteration 3(XGB)

* **Model**: Tuned XGB Model (`RandomizedSearchCV` on Regressor, `RandomizedSearchCV` + SMOTE Pipeline on Classifier)
* **Regressor**: `US_AQI`
  * **R2 Score**: `93.69%` (`+0.83%`)
  * **Mean Absolute Error**: `8.39` (`-1.05`) AQI points.
* **Classifier**: `AQI_Category`
  * **Accuracy Score**: `90.12%` (`+0.71%`)
  * **Macro Average Recall**: `86%` (`+3%`)
  * **Macro Average F1-Score**: `85%` (`+3%`)
* **Insights**: The tuned `XGBClassifier` (with SMOTE inside `ImbPipeline`) pushes accuracy to `90.12%` and Macro Recall to `86%`, catching all `6/6` `Hazardous` cases (`1.00` recall) and `74%` of `Good` cases (`0.94` precision) without CV fold leakage.

### Iteration 4(XGB)

* **Model**: Final Tuned XGB Model (native XGBoost params + `f1_macro` scoring & SMOTE for `Classifier`)
* **Regressor**: `US_AQI`
  * **R2 Score**: `93.5409%` (`+9.6855%`)
  * **Mean Absolute Error**: `8.6579` (`-1.5825`) AQI points.
  * **Mean Squared Error**: `204.2437`
  * **Best Parameters**: `n_estimators=200`, `learning_rate=0.1`, `max_depth=8`, `min_child_weight=5`, `subsample=0.9`, `colsample_bytree=1.0`, `gamma=0`, `reg_alpha=0.1`, `reg_lambda=0.1`
* **Classifier**: `AQI_Category`
  * **Accuracy Score**: `89.7021%` (`+4.2879%`)
  * **Macro Average Recall**: `87%` (`+4%`)
  * **Macro F1-Score**: `85%` (`+3%`)
  * **Best Parameters**: `n_estimators=200`, `learning_rate=0.2`, `max_depth=8`, `min_child_weight=3`, `subsample=1.0`, `colsample_bytree=0.8`, `gamma=0.1`, `reg_alpha=0.1`, `reg_lambda=1`
* **Insights**:
  * Tuning for `f1_macro` gives better recall on `Good` (`0.77` vs `0.75`) and `Unhealthy_Sensitive` (`0.80` vs `0.79`) compared to Iteration 3, while still catching all `6/6` `Hazardous` cases (`100%` recall).
  * Overall accuracy drops slightly (`89.70%` vs `90.06%`) with a small dip on `Very_Unhealthy` recall (`0.83` vs `0.85`), keeping Macro Recall (`87%`) and Macro F1 (`85%`) tied with Iteration 3.
  * Regression stays close to Iteration 3, just slightly lower (`93.54%` R2 and `8.66` MAE vs `93.69%` and `8.39`).
  