# Trees

## Decision Tree

### Iteration 1(DT)

* **Model**: Baseline Decision Tree.
* **Regression**: `US_AQI`
  * **R2 Score**: `86.8105%`
  * **Mean Absolute Error**: `10.0801` AQI points
* **Classifier**: `AQI_Category`
  * **Accuracy Score**: `84.4498%`
  * **Macro Avg Recall**: `76%`
  * **Macro Avg F1-Score**: `76%`
* **Insight**: The model slaps `Moderate` during prediction.

### Iteration 2(DT)

* **Model**: Baseline Decision Tree(using SMOTE)
* **Classifier**: `AQI_Category`
  * **Accuracy Score**: `84.5531%`(+0.1033%)
  * **Macro Avg Recall**: `82%`(`+6%)
  * **Macro Avg F1-Score**: `80%`(+4%)
* **Insight**: The model stops guessing `Moderate` and takes risks on the Minority classes. (`Hazardous` has a recall of 100%)

### Iteration 3(DT)

* **Model**: Tuned Decision Tree
* **Regression**: `US_AQI`
  * **R2 Score**: `88.2460%`(+1.436%)
  * **Mean Absolute Error**: `10.7590`(+0.6789) AQI points
* **Classification**: `AQI_Category`
  * **Accuracy Score**: `82.7450%`(-1.7048%)
  * **Macro Average Recall**: `74%`(-2%)
  * **Macro Average F1-Score**: `74%`(-2%)

  **Conclusion:**
  * Decision Tree stays balanced for the Regression part, but it memorizes the data for the Classification part.
  * Even after selecting the best parameter settings using `GridSearchCV`, it results in overfitting. The best setting is still `None`(or maximum avaiable depth).

---

## Random Forest

### Iteration 1(RF)

* **Model**: Baseline Random Forest.
* **Regression**: `US_AQI`
  * **R2 Score**: `94.0379%`(+7.2274%)
  * **Mean Absolute Error**: `7.7677`(-2.3124) AQI points.
* **Classification**: `AQI_Category`
  * **Accuracy**: `91.1831%`(+6.7331%)
  * **Macro Average Recall**: `82%`(+6%)
  * **Macro Average F1-Score**: `85%`(+9%)
* **Insight**:
  * The model slaps `Moderate` because the trees grow infinitely in depth.
  * **Anomaly**: `Hazardous` class has a better recall than `Good`, even with a drastically lower support count.

### Iteration 2(RF)

* **Model**: Baseline Random Forest(using SMOTE)
* **Classifier**: `AQI_Category`
  * **Accuracy Score**: `91.6652%`(+7.2152%)
  * **Macro Average Recall**: `90%`(+14%)
  * **Macro Average F1-Score**: `91%`(+15%)
* **Insights**:
  * Cured Accuracy Paradox(even achieved a slight better accuracy from the baseline model)
  * Increased `Recall` for all the classes.
  * Model knows what `Hazardous` class is.

### Iteration 3(RF)

* **Model**: Tuned Random Forest(using SMOTE)
* **Regressor** `US_AQI`
  * **R2 Score:** `93.8545%`(+7.0445%)
  * **Mean Asbolute Error**: `7.8608`(-2.2192) AQI points
* **Classifier**: `AQI_Category`
  * **Accuracy Score:** `90.8903%`(+6.4403%)
  * **Macro Average Recall**: `90%`(+14%)
  * **Macro Average F1-Score**: `88%`(+12%)
* **Insights**:
  * GridSearchCV chooses the best depth of the tree as `30` rather than `None`.
  * Best Fold's Score:
    * For `Regression`(Using GridSearchCV): `93.1824%`
    * For `Classification`(Using RandomizedSearchCV): `96.9054%`
  * For Classification, the model learns more about the minority classes and takes more risks in predicing them.(Increased Recall)

---

## XGBoost

### Iteration 1(XGB)

* **Model**: Baseline XGBoost.
* **Regression**: `US_AQI`
  * **R2 Score**: `94.1263%`(+7.3163%)
  * **Mean Absolute Error**: `8.3891`(-1.6909) AQI points.
* **Classification** `AQI_Category`
  * **Accuracy Score**: `91.9408%`
  * **Macro Average Recall**: `88%`(+12%)
  * **Macro Average F1-Score**: `90%`(+14%)
* **Insights**
  * The Baseline model has a great `Recall` for the minority classes when compared to the baseline Decision Tree.

### Iteration 2(XGB)

* **Model**: Baseline XGB(with SMOTE).
* **Classification**: `AQI_Category`
  * **Accuracy Score**: `90.8731%`(+6.4231%)
  * **Macro Average Recall**: `87%`(+11%)
  * **Macro Average F1-Score**: `86%`(+10%)
* **Insights**:
  * After using SMOTE, `Accuracy` has dropped slighty which signifies the model takes more risks on the minority classes.
  * The model doesn't just guesses the extreme minority class, but also targets the other minority classes.

### Iteration 3(XGB)

* **Model**: Tuned XGB Model(with SMOTE for `Classifier`)
* **Regressor**: `US_AQI`
  * **R2 Score**:  `95.3448%`(+8.5348)
  * **Mean Asbolute Error**: `6.96`(-3.12) AQI points.
* **Classifier**: `AQI_Category`
  * **Accuracy Score**: `92.0785%`(+7.6265%)
  * **Macro Average Recall**: `88%`(+12%)
  * **Macro F1-Score**: `88%`(+12%)
* **Insights**: The tuned XGBoostClassifier maintains the Macro Recall, proving it actively targets and identifies the delicate minority classes rather than defaulting to the majority class.
