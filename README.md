# Used Car Price Estimator

Estimates the resale price of a used car in India from its brand, age, kilometres, fuel, transmission, ownership and engine specs, with a Streamlit app to try it.

This is a rework of my first version, which used plain linear regression with brands coded as the numbers 1–31. That model was never properly evaluated, and when I tested it, it predicted a **negative price for 86 of 1,344 test cars**. The new version fixes the encoding, models log price, and compares five models on the same held-out data.

## Results

6,717 listings after cleaning, 80/20 train-test split (random seed 42), plus 5-fold cross-validation on the training set:

| Model | Test R² | CV R² | MAE (₹) | Typical error (MAPE) | Negative predictions |
|---|---|---|---|---|---|
| Median baseline | -0.03 | -0.04 | 2,70,783 | 80.5% | 0 |
| Linear regression on raw price (old approach) | 0.757 | 0.687 | 1,35,642 | 47.5% | 86 |
| Ridge on log price | 0.887 | 0.849 | 91,465 | 20.7% | 0 |
| Random forest on log price | 0.926 | 0.888 | 73,427 | 17.0% | 0 |
| **Gradient boosting on log price** | **0.926** | **0.892** | **71,825** | **16.2%** | **0** |

I picked the final model by cross-validation score on the training data, not by the test set, so the test numbers are an honest estimate. Gradient boosting and random forest are almost tied; gradient boosting has the slightly lower error.

![Actual vs predicted prices on the test set](reports/actual_vs_predicted.png)

The points sit close to the line across the whole range, from ₹30,000 hatchbacks to ₹60 lakh luxury cars. The model is least accurate on cheap, old cars, where condition matters more than anything in the data.

## What I changed and why

- **Log price as the target.** Prices range from ₹30,000 to ₹1 crore, so a raw-price model is dominated by a few expensive cars. Training on log(price) makes errors relative, and converting back with exp() means a prediction can never be negative.
- **One-hot encoding instead of numbering brands 1–31.** Numbering told the model that brand 31 (Opel) is "more" than brand 1 (Maruti), which means nothing. Brands with fewer than 10 cars are grouped together, so a rare or unseen brand doesn't break the model.
- **Owner as an ordered feature** (first < second < third owner), since that order really does matter.
- **Car age** instead of year, measured from 2020, the newest year in the data.
- **Duplicates removed before splitting.** 1,200+ listings were exact duplicates; leaving them in would put the same car in both train and test and inflate the score.
- **One shared cleaning function** (`features.py`) used by both training and the app, so they can't drift apart.

## Run it

```bash
pip install -r requirements.txt
python train.py            # trains all models, prints the table above, saves model.pkl (about 20 seconds)
streamlit run car_price_app.py
```

The app shows the estimate in lakh with a likely range based on the model's typical error, and warns you when the brand is rare in the data.

```bash
pytest                     # cleaning, no negative prices, unseen brands
```

## Data

`Cardetails.csv`: 8,128 used-car listings from CarDekho (a widely used Kaggle dataset), with name, year, selling price, kilometres, fuel, seller type, transmission, owner, mileage, engine, max power, torque and seats. I dropped torque (inconsistent units) and rows with missing specs.

## Limitations

- Prices are from listings up to 2020 and aren't adjusted for today's market.
- Listing prices are what sellers asked, not what cars actually sold for.
- The data has no information about condition, accidents or location, which explains a lot of the remaining error.

## Files

```
train.py              trains and compares the models, saves model.pkl and reports/
features.py           cleaning shared by training and the app
car_price_app.py      Streamlit app
Car_Price_Model.ipynb my original notebook (first version, kept for reference)
reports/              metrics.json and the actual-vs-predicted chart
tests/
```

---
Nishnat Dangoria · [LinkedIn](https://www.linkedin.com/in/nishnat-d/)
