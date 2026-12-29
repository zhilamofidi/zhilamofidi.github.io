# Edmonton Restaurant Reviews Near Tourist Attractions

**Toronto Metropolitan University · Data Analytics Capstone · 2024 · Project grade A**

**What do Yelp reviews reveal about sentiment at Edmonton restaurants near tourist attractions, and how do patterns vary over time, by cuisine and by location?**

[Sentiment analysis notebook](https://github.com/zhilamofidi/edmonton-restaurants-sentiment-analysis/blob/main/notebooks/04_sentiment_modeling_and_forecasting.ipynb) · [Location analysis](https://github.com/zhilamofidi/edmonton-restaurants-sentiment-analysis/blob/main/notebooks/02_attraction_data_preprocessing.ipynb) · [Reports and presentation](https://github.com/zhilamofidi/edmonton-restaurants-sentiment-analysis/tree/main/reports)

Python · NLP · Geospatial analysis · K-means clustering · Association rules · Time-series forecasting

## 1. What sentiment predominated?

In the 2008–2021 evaluation, 15,080 of 18,795 review records had four or five stars. All three text models also classified a majority as positive. The original selection focused on restaurants near attractions, so these proportions should not be generalized to all Edmonton diners.

![What sentiment predominated?](charts/sentiment.svg)

## 2. How did sentiment change, and what did the models forecast?

Mean VADER sentiment fell from 0.900 in 2008 to 0.800 in 2021, with some increases along the way. The original ARIMA projection stayed fairly level through 2026. SARIMA and Prophet projected a gradual decline. These were forecasts made from historical data. The analysis did not verify them against later reviews.

![How did sentiment change, and what did the models forecast?](charts/trend.svg)

## 3. Which cuisines appeared most often?

In the notebook’s keyword analysis, American, vegan and Italian were the most common named labels in positive reviews. Another 7,224 fell under “other.” Each review received its first matching label. The report’s association rules examined a different question and highlighted Chinese, Italian and Indian cuisines. Neither method establishes customer preferences or sales.

![Which cuisines appeared most often?](charts/cuisine.svg)

The saved cuisine table totals 15,373 positive records, while the model evaluation predicts 15,309 positives with DistilBERT. The cause is unresolved. The chart shows the saved keyword counts separately.

## 4. How did ratings vary with distance?

In the December 2026 follow-up, the 926 businesses within 1 km of an attraction averaged 3.67 stars. The 1,159 farther away averaged 3.46. I used straight-line geographic distance to the nearest of 56 attractions. Other factors, including neighbourhood mix, could explain the 0.21-star gap.

![How did ratings vary with distance?](charts/location.svg)

## 5. Do highly rated restaurants near attractions receive more positive reviews?

This remains open. The original indicator required both proximity and a business rating above 3.5. Comparing that indicator with the same rating cannot answer a question about review text. A stronger test would compare text sentiment at nearby businesses above and below the threshold, using earlier ratings and later reviews.

## 6. How did the models compare, and what did the features add?

TextBlob, VADER and DistilBERT each reached about 82% accuracy against labels based on review stars. DistilBERT caught the most low-star reviews. A separate random forest used TF-IDF text features to predict five star levels, so its score is not directly comparable. The project did not isolate the benefit of each added feature.

![How did the models compare, and what did the features add?](charts/recall.svg)

## Application for restaurant managers

All three models scored about **82% accuracy** on the same 18,795 reviews. That similarity hides a practical difference. DistilBERT flagged 1,401 of the 1,640 low-star reviews, more than twice as many as VADER. It also flagged many more reviews with three or more stars.



| Model | Low-star reviews flagged | Share of low-star reviews found | Total reviews flagged for follow-up |
| --- | ---: | ---: | ---: |
| TextBlob | 597 | 36.4% | 995 |
| VADER | 626 | 38.2% | 1,002 |
| DistilBERT | 1,401 | 85.4% | 3,486 |

I used one or two stars as a proxy for negative sentiment, three for neutral and four or five for positive. These labels reflect star ratings, so they may miss complaints within positive reviews. DistilBERT used a two-class model with no neutral option. Positive reviews made up 80.2% of the sample, which explains why accuracy alone tells us little about finding complaints.

![Review workload by model and star rating](charts/workload.svg)

**Recommendation** — For a team with limited review time, start with VADER. If missing a complaint is more costly, test DistilBERT and plan for a larger queue. Have staff check a sample of flagged and unflagged reviews before choosing a model.

## Distance check · December 2026

The original indicator required both a nearby attraction and a rating above 3.5. That identifies highly rated places near attractions, but using it to compare ratings builds the outcome into the groups. The follow-up uses distance alone.

<details>
<summary>Reproduce the distance comparison in Python</summary>

Run this from the repository root with pandas and NumPy installed.

```python
import numpy as np
import pandas as pd

business = pd.read_csv("data/edmonton_cleaned_business.csv")
places = pd.read_csv("data/attractions.csv")
assert business.business_id.is_unique
lat, lon = np.radians(business[["latitude", "longitude"]].values.T)[:, :, None]
x, y = np.radians(places[["LATITUDE", "LONGITUDE"]].values.T)
a = np.sin((lat-x)/2)**2 + np.cos(lat)*np.cos(x)*np.sin((lon-y)/2)**2
nearest_km = 2 * 6371 * np.arcsin(np.sqrt(a)).min(axis=1)
print(business.groupby(nearest_km <= 1).stars.agg(["size", "mean"]))
```

</details>

## Project scope

The original project also explored cuisine patterns, geographic clusters and sentiment trends over time. The notebooks use Python, pandas, scikit-learn, Folium, TextBlob, VADER, Hugging Face Transformers, ARIMA, SARIMA and Prophet. Some notebooks reference Google Drive paths that need to be adjusted for local use.

The sentiment counts come from the saved classification results. Review records may repeat because the notebook merged dates using review text. The December 2026 review used AI assistance to check the saved results, create charts, rerun the distance comparison and prepare this summary.
