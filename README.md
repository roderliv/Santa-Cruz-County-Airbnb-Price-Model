# Airbnb Santa Cruz County Price Model

Predicting Airbnb price per night across Santa Cruz County, California, and identifying which listing characteristics actually drive price.

## The Question

Short-term rental pricing is a classic hedonic pricing problem: a listing's price reflects a bundle of individual characteristics (size, location, room type, host policy) rather than any single factor. This project asks two things:

1. How accurately can price be predicted from listing characteristics alone?
2. Once those characteristics are accounted for, which ones actually matter most, and does location carry the weight it's often assumed to?

## The Data

Listings data comes from [Inside Airbnb](https://insideairbnb.com/), a free, open dataset of scraped Airbnb listings, filtered to Santa Cruz County. The county file includes the cities of Santa Cruz and Capitola, along with surrounding unincorporated areas and smaller communities like Aptos, Soquel, and Watsonville.

Starting from 1,795 listings, rows missing a price quote were dropped (a check confirmed missingness wasn't concentrated in any particular room type, so dropping was preferable to imputing a target variable), leaving roughly 1,600 usable listings.

## Approach

**Target transformation.** Raw price per night is heavily right-skewed: most listings cluster under $600 a night, with a thin tail stretching past $3,000. Modeling on raw price would let mean absolute error (MAE) get dominated by the handful of expensive outliers, since a fixed dollar error matters far more on a cheap listing than an expensive one. Log-transforming price corrects this, making errors roughly proportional across the price range rather than dominated by outliers. All modeling was done on log price, with predictions converted back to dollars before evaluation.

**Feature selection.** The raw dataset has around 90 columns, most of which are scrape metadata, IDs, or text with no modeling value. Columns were sorted into listing characteristics (kept), host policy characteristics (kept), and two categories deliberately excluded:

- **Leakage risk columns** — fields like `estimated_revenue_l365d`, review counts, and availability metrics, which are either arithmetically derived from price or are outcomes of price rather than causes of it.
- **Review scores** — excluded on the reasoning that a pricing model's practical use case is helping set a price *before* a listing has an established history. A brand-new listing wouldn't have review scores available at the point a price prediction is actually needed.

**Cardinality control.** An early version of the model found a single rare property type (`Campsite`, 14 listings) dominating the entire feature importance ranking — a sign of the model overfitting to a tiny sample rather than learning a generalizable pattern. Property types with fewer than 20 listings were grouped into an "Other" category to correct this.

**Modeling and evaluation.** Missing numeric values were imputed with the median (robust to outliers); categorical variables were one-hot encoded. A Random Forest and an XGBoost model were compared using 5-fold cross-validation, chosen over a single train/validation split given the modest size of the dataset.

## Results

| Model | Cross-validated MAE |
|---|---|
| Random Forest (single split, baseline) | $168.84 |
| Random Forest (cross-validated) | $148.45 |
| XGBoost, default settings | $147.16 |
| **XGBoost, tuned** (`n_estimators=500`, `learning_rate=0.025`) | **$146.59** |

Tuned XGBoost produced the lowest error and was carried forward as the final model. The margin over Random Forest was modest, roughly $2 on cross-validated MAE, rather than dramatic. The gap between the single-split baseline and every cross-validated result is itself worth noting: it's a concrete illustration of how much noise a single train/validation split can introduce on a dataset this size, and why cross-validation was used for every comparison that mattered.

## What Drives Price

Feature importances from the final model point to a clear hierarchy:

1. **Guest capacity (`accommodates`) is the dominant predictor**, roughly three times more influential than any other single feature. Larger-capacity listings command higher nightly rates by a wide margin.
2. **Host-set stay policy** (minimum nights) and **room type** (entire home vs. private room vs. hotel room) form the next tier.
3. **Physical size** (bedrooms, bathrooms) and **host scale** (number of listings managed) follow closely behind.
4. **Location matters far less than expected.** Neighborhood and city categories, including Santa Cruz, Capitola, Watsonville, and unincorporated areas, all rank well below listing characteristics like size and room type. Once what's actually being rented is controlled for, which specific sub-area a listing sits in has only a minor effect on price.

That last finding is the most interesting result of the project: in a coastal market where location is often assumed to be the dominant price factor, capacity and room type explain far more of the variation than geography does.

## Tools

Python, pandas, scikit-learn, XGBoost, Jupyter. Preprocessing and modeling were built as a single scikit-learn pipeline (`ColumnTransformer` + imputation + one-hot encoding + model), evaluated with 5-fold cross-validation using a custom scorer to report error in real dollars rather than log-transformed units.

