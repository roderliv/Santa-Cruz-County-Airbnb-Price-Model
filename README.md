# What Makes a Santa Cruz Airbnb Expensive?

I'm from San Jose, about 40 minutes from Santa Cruz, where everyone assumes the answer to "why is this Airbnb $900 a night?" is "it's near the beach." So I built a model to predict nightly prices across Santa Cruz County and then asked it what actually matters.

It turns out the beach is not doing as much work as everyone thinks. How many people a place sleeps is.

**[See the full analysis in the notebook](airbnb-santa-cruz-county-price-model.ipynb)**

![What drives Airbnb prices in Santa Cruz County](docs/what_drives_price.png)

*How much worse the model's predictions get (in dollars per night) when each feature is scrambled. Location is fourth.*

## The short version

- The final model (XGBoost) predicts a listing's nightly price within **about $147** on average.
- That's **53.5% less error than just guessing the median price** ($465) for every listing, so the listing details carry real signal.
- **Guest capacity matters most.** Scrambling it adds $72 a night to the model's error.
- **Location matters, but much less than you'd think.** Scrambling latitude, longitude, and neighborhood all at once only adds $19. Capacity, size, and stay policy each matter about three to four times as much.

## The data

Listings come from [Inside Airbnb](https://insideairbnb.com/), a free dataset of scraped Airbnb listings. The Santa Cruz County file covers Santa Cruz, Capitola, Aptos, Soquel, Watsonville, and the unincorporated areas around them. I started with 1,795 listings and dropped the ones without a price, leaving about 1,600. Before dropping them, I checked that the missing prices weren't concentrated in one type of listing, so dropping them wouldn't skew the results.

![Distribution of nightly prices](docs/price_distribution.png)

*Most listings are under $600 a night. A few are over $3,000. Someone is paying that.*

## Decisions that mattered

**Predicting log price instead of price.** Prices are extremely skewed. Training on raw dollars would make the model obsess over the few $3,000 mansions, because that's where its biggest dollar mistakes happen, even though a $50 miss on a $100 listing is a much bigger deal than a $50 miss on a $2,000 one. Training on log price makes errors roughly proportional. All results are converted back to real dollars before reporting.

**Not letting the model cheat.** The raw data has about 90 columns, and some of them quietly give away the answer. Estimated yearly revenue, for example, is basically price times bookings. I removed anything calculated from price or caused by it (revenue, availability, review counts), plus anything useless (URLs, IDs, scrape dates).

**Leaving out review scores.** The realistic use for a pricing model is helping a new host pick a price before they've had any guests. A new listing doesn't have reviews yet, so the model shouldn't depend on them.

**The campsite incident.** An early version of the model decided the single most important factor in Airbnb pricing was whether the listing was a campsite. There were 14 campsites. The model had memorized a tiny group instead of learning anything useful. I grouped every property type with fewer than 20 listings into "Other", and the campsites stopped running the show.

**Cross-validation instead of one test split.** With only 1,600 listings, one random train/test split can be lucky or unlucky. My first Random Forest scored $168.84 on a single split and $148.45 averaged over 5 folds. That $20 gap was just luck of the split, which is why every model comparison used 5-fold cross-validation.

## Results

| Model | Average error (MAE) |
|---|---|
| Guess the median price every time | $315.15 |
| Random Forest, single split | $168.84 |
| Random Forest, 5-fold CV | $148.45 |
| XGBoost, default settings, 5-fold CV | $147.16 |
| **XGBoost, tuned, 5-fold CV** (`n_estimators=500`, `learning_rate=0.025`) | **$146.59** |

XGBoost won, but only by about $2 over Random Forest. The real jump is from guessing to modeling, not from one model to the other.

## What actually drives price

XGBoost's built-in feature importance first told me location barely mattered. But that comparison wasn't fair: location is spread across latitude, longitude, and about nine neighborhood columns, so each piece got a small slice of credit and none of them ranked high.

So I tested it properly with **permutation importance**: shuffle a feature's values so they're meaningless, and see how much worse the predictions get. I shuffled related columns as a group (latitude, longitude, and neighborhood together) so location was tested as a whole.

| Shuffled | Added error per night |
|---|---|
| Guest capacity | +$72 |
| Size (bedrooms, bathrooms, beds) | +$62 |
| Stay policy (minimum and maximum nights) | +$58 |
| Location (latitude, longitude, neighborhood) | +$19 |
| Host scale (how many listings the host runs) | +$13 |
| Property type | +$7 |
| Room type | +$4 |

**Location holds up as a minor factor.** Even tested together, it matters about a quarter as much as capacity. Within Santa Cruz County, *what* you're renting matters far more than *where* it is.

**Stay policy was the surprise.** Minimum and maximum nights matter almost as much as the size of the place. My guess is that it separates different kinds of rentals: weekend beach houses with 2-night minimums versus monthly rentals priced per night.

**Room type looks unimportant, but that's partly an illusion.** "Entire home vs. private room" obviously affects price. The model can figure it out from capacity, size, and property type, though, so shuffling room type alone barely hurts.

## What this can't tell you

- **It's summer pricing.** The prices are quotes for specific dates, scraped in July. In a beach town, February probably looks very different.
- **Amenities aren't used yet.** Hot tubs, ocean views, and parking are all in the data as messy text lists. Turning them into features is the obvious next step, and they might be where the "near the beach" effect actually hides.
- **Importance isn't causation.** Shuffling a feature shows what the model relies on, not what would happen to the price if a host added a bedroom.

## Running it

1. Install the packages:
   ```bash
   pip install -r requirements.txt
   ```
2. Download `listings.csv.gz` for Santa Cruz County from [Inside Airbnb](https://insideairbnb.com/get-the-data/) and put it in a folder called `data/`.
3. Open the notebook and run all the cells.

## Built with

Python, pandas, scikit-learn (pipelines, `ColumnTransformer`, cross-validation, permutation importance), XGBoost, matplotlib, and Jupyter.

Livia Roder, Statistics & Data Science at UCLA
