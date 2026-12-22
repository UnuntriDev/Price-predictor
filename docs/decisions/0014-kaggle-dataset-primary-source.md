# 14. Kaggle dataset instead of scraping

- Status: accepted
- Date: 2026-05-19, amended 2026-12-22

## Context

The first plan was to scrape Otodom. The site is protected by DataDome,
which serves automated clients a page without listing data. Working
around that would take the project away from its goal, and nobody else
could reproduce the data.

## Decision

Use the public dataset "Apartment Prices in Poland"
(`krzysztofjamroz/apartment-prices-in-poland`): 195,568 sale listings
from 15 cities, in monthly snapshots from August 2023 to June 2024. The
scraper is removed.

The model predicts `price_pln` from 24 features:

- 14 numbers: area, rooms, floor, floors in the building, build year,
  distance to the centre, number of amenities nearby and the distance to
  seven kinds of them. Missing values get the median.
- 5 categories: city, building type, ownership, material and condition.
  Missing values become their own category.
- 5 flags: parking, balcony, elevator, security and storage. Missing
  values become "no".

## Consequences

- Anyone with a Kaggle account can get the data.
- The data is a snapshot and gets older. It ends in June 2024.
- Much is missing: condition in 75% of rows, material in 40%, building
  type in 22%, floor in 18% and build year in about 16%.
- The same listing appears in several months, so training, calibration
  and test sets are split by listing `id`, not by row.
