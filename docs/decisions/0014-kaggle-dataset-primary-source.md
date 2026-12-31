# 14. Kaggle dataset instead of scraping

- Status: accepted
- Date: 2026-05-19, amended 2026-12-31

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

The model predicts `price_pln` from 24 features of the listing, plus the
snapshot month (a request is priced at the latest one):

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
- The same listing appears in several months, and the same flat under
  several ids: 56% of rows share their coordinates with another id.
  Training, calibration and test sets are therefore split by groups of
  listings connected by an id or by coordinates. A group is not always
  one building: the largest in the test set has 2,078 listings at 49
  places in Warsaw, 10% of the test rows.
- Two simpler splits were too kind. Split by row, the first model reported
  an MAE of 82,005 PLN, with 63% of its test rows being apartments it had
  already seen. Split by listing, the XGBoost model reported 85,384 PLN
  instead of 91,228, because re-listed flats were on both sides.
- Coordinates are not model inputs. The API still accepts `latitude` and
  `longitude`, marked as deprecated, and ignores them.
- `centreDistance` is measured from one point per city, up to 2.5 km
  from the coordinates usually given for it. The form uses the same
  points, fitted to the data.
- There is no floor 0. The share of listings without a floor falls with
  the height of the building (29% with two floors, 9% with eight), as
  ground-floor flats would. A floor of 0 in a request is therefore
  treated as missing. The building type `apartmentBlock` never occurs
  and is no longer accepted.
