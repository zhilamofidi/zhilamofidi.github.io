# Edmonton Restaurant Reviews Near Tourist Attractions

**Toronto Metropolitan University · Data Analytics Capstone · 2024 · Project grade A**

Which sentiment model helps restaurant managers find complaints, and how do restaurant ratings vary with distance from Edmonton attractions?

[Sentiment analysis notebook](https://github.com/zhilamofidi/edmonton-restaurants-sentiment-analysis/blob/main/notebooks/04_sentiment_modeling_and_forecasting.ipynb) · [Location analysis](https://github.com/zhilamofidi/edmonton-restaurants-sentiment-analysis/blob/main/notebooks/02_attraction_data_preprocessing.ipynb) · [Reports and presentation](https://github.com/zhilamofidi/edmonton-restaurants-sentiment-analysis/tree/main/reports)

## Finding complaints in Yelp reviews

All three models scored about **82% accuracy** on the same 18,795 reviews. That similarity hides a practical difference. DistilBERT flagged 1,401 of the 1,640 low-star reviews, more than twice as many as VADER. It also flagged many more reviews with three or more stars.

![Share of low-star reviews flagged by each model](charts/recall.svg)

| Model | Low-star reviews flagged | Share of low-star reviews found | Total reviews flagged for follow-up |
| --- | ---: | ---: | ---: |
| TextBlob | 597 | 36.4% | 995 |
| VADER | 626 | 38.2% | 1,002 |
| DistilBERT | 1,401 | 85.4% | 3,486 |

I used one or two stars as a proxy for negative sentiment, three for neutral and four or five for positive. These labels reflect star ratings, so they may miss complaints within positive reviews. DistilBERT used a two-class model with no neutral option. Positive reviews made up 80.2% of the sample, which explains why accuracy alone tells us little about finding complaints.

![Review workload by model and star rating](charts/workload.svg)

**Recommendation** — For a team with limited review time, start with VADER. If missing a complaint is more costly, test DistilBERT and plan for a larger queue. Have staff check a sample of flagged and unflagged reviews before choosing a model.

## Location and ratings · December 2026 follow-up

Using the repository’s 2,085 business records and 56 attractions, I compared each business with its nearest attraction. Each business counts once, regardless of review volume.

| Distance to nearest attraction | Businesses | Average rating |
| --- | ---: | ---: |
| Within 1 km | 926 | 3.67 |
| More than 1 km | 1,159 | 3.46 |

![Mean ratings within and beyond one kilometre](charts/location.svg)

Businesses within 1 km averaged **0.21 stars higher**. The difference describes this sample. Neighbourhood, cuisine and other factors could also explain the gap.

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

The sentiment counts above come from the saved classification results. The December 2026 review used AI assistance to check those counts, rerun the distance comparison and prepare this summary.
