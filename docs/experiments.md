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

* **Model**: Tuned Decision Tree (GridSearchCV + SMOTE on Classifier).
* **Regression**: `US_AQI`
  * **R2 Score**: `86.36%` (`+2.50%`)
  * **Mean Absolute Error**: `11.11` (`+0.87`) AQI points
* **Classification**: `AQI_Category`
  * **Accuracy Score**: `83.38%` (`-2.03%`)
  * **Macro Average Recall**: `76%` (`-7%`)
  * **Macro Average F1-Score**: `72%` (`-10%`)

**Conclusion:**

* For Regression, tuning bumps `R2` up(`+2.50%`), but at a trade of `MAE` (`+0.87` AQI points).
* For Classification, tuning cleans up some of the mess from Iteration 2's raw SMOTE run (`83.38%` vs `81.68%`), yet it still trails the plain Iteration 1 baseline (`85.41%` accuracy, `82%` macro F1) and misses `2/6` `Hazardous` cases (`67%` recall).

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

* **Model**: Tuned Random Forest (using SMOTE)
* **Regressor**: `US_AQI`
  * **R2 Score**: `92.11%` (`+8.25%`)
  * **Mean Absolute Error**: `8.54` (`-1.70`) AQI points
* **Classifier**: `AQI_Category`
  * **Accuracy Score**: `87.74%` (`+2.33%`)
  * **Macro Average Recall**: `82%` (`-1%`)
  * **Macro Average F1-Score**: `82%` (`0%`)
* **Insights**:
  * Best Fold's Score:
    * For `Regression` (Using RandomizedSearchCV): `91.1626%`
    * For `Classification` (Using RandomizedSearchCV): `94.9481%`
  * For Classification, the model learns more about the minority classes and takes more risks in predicting them compared to baseline RF (`Good` recall jumps from `42%` to `72%`, and `Hazardous` hits `83%` on `5/6` cases).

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

* **Model**: Tuned XGB Model (with SMOTE for `Classifier`)
* **Regressor**: `US_AQI`
  * **R2 Score**: `93.69%` (`+9.83%`)
  * **Mean Absolute Error**: `8.39` (`-1.85`) AQI points.
* **Classifier**: `AQI_Category`
  * **Accuracy Score**: `90.06%` (`+4.65%`)
  * **Macro Average Recall**: `87%` (`+4%`)
  * **Macro Average F1-Score**: `85%` (`+3%`)
* **Insights**: The tuned XGBoostClassifier boosts the Macro Recall up to `87%` (while crossing `90%` accuracy), proving it targets and identifies the delicate minority classes rather than defaulting to the majority class.

### Iteration 4(XGB)

* **Model**: Final Tuned XGB Model (native XGBoost search space + `f1_macro` optimization & SMOTE for `Classifier`)
* **Regressor**: `US_AQI`
  * **Best CV Fold Score**: `94.8158%`
  * **R2 Score**: `95.3976%` (+8.5876%)
  * **Mean Absolute Error**: `7.0952` (-2.9848) AQI points.
  * **Mean Squared Error**: `145.5330`
  * **Best Parameters**: `n_estimators=200`, `learning_rate=0.1`, `max_depth=8`, `min_child_weight=5`, `subsample=0.9`, `colsample_bytree=1.0`, `gamma=0`, `reg_alpha=0.1`, `reg_lambda=0.1`
* **Classifier**: `AQI_Category`
  * **Best CV Fold Score**: `97.7205%`
  * **Accuracy Score**: `92.4229%` (+7.9729%)
  * **Macro Average Recall**: `91%` (+15%)
  * **Macro F1-Score**: `90%` (+14%)
  * **Best Parameters**: `n_estimators=200`, `learning_rate=0.2`, `max_depth=8`, `min_child_weight=3`, `subsample=1.0`, `colsample_bytree=0.8`, `gamma=0.1`, `reg_alpha=0.1`, `reg_lambda=1`
* **Insights**:
  * Switching to native XGBoost regularization/sampling parameters and optimizing directly for `f1_macro` finally broke the `88%` Macro Recall plateau—reaching `91%` Macro Recall, `90%` Macro F1, and `92.4229%` Accuracy while catching all `6/6` `Hazardous` test cases (`1.00` Recall, `0.86` Precision).
  * Confusion matrix analysis shows `427` of the `440` misclassifications (`97.0%`) fall strictly into adjacent AQI tiers, with only `13` out of `5,807` test predictions off by two categories and zero severe multi-tier misses.
  * The regressor achieved the highest $R^2$ (`95.3976%`) across all iterations with a slight MAE trade-off (`7.0952` vs `6.96` in Iteration 3).
