# Explanation of the features

## 1) The US EPA Standards

The United States Environmental Protection Agency (EPA) calculates an index for individual pollutants. The overall AQI for a given day is simply the highest value among these individual sub-indices.

* **US_AQI**: The overall Air Quality Index value based on US standards.
* **US_AQI_PM25**: The specific sub-index calculated solely from fine particulate matter (<2.5 micrometers).
* **US_AQI_PM10**: The sub-index calculated solely from coarse particulate matter (<10 micrometers).
* **US_AQI_NO2**: The sub-index for Nitrogen Dioxide.
* **US_AQI_O3**: The sub-index for Ozone.
* **US_AQI_CO**: The sub-index for Carbon Monoxide.

## 2) The European Union Standards (`EU_AQI` prefix)

Europe uses a slightly different mathematical formula and breakpoint system for calculating pollution severity.

* **EU_AQI**: The overall Air Quality Index based on European standards.
* **EU_AQI_PM25** & **EU_AQI_PM10**: The EU-specific sub-indices for those particulates.

## 3) The Categorical Labels (Classification Targets)

These columns translate the continuous numbers into human-readable hazard tiers.

* **AQI_Category**: A text label (e.g., "Good", "Moderate", "Severe") representing the overall US or EU index bracket. (This is the exact target variable for Module B's Random Forest classifier).

* **PM25_Category_India**: A text label specifically mapping the PM2.5 levels to the Indian Central Pollution Control Board (CPCB) national standards.
