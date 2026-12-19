import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import RFE
print('start')
df = pd.read_csv("data/processed/rcn_cities.csv")
FEATURES = ["LOK_POW_UZYT", "rooms", "floor", "centreDistance", "year",
            "market_primary", "market_unknown"] + sorted(c for c in df.columns if c.startswith("city_"))
X = df[FEATURES]
y = df["LOK_CENA_BRUTTO"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
rf = RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=42)

rfe = RFE(rf, n_features_to_select=1, step=1)
rfe.fit(X_train, y_train)

ranking = pd.Series(rfe.ranking_, index=FEATURES).sort_values()
print(ranking)
ranking.to_csv("reports/rfe_ranking.csv", header=["rank"])
