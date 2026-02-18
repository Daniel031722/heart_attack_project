import xgboost as xgb
import pandas as pd

MODEL = "xgb_model.json"

model = xgb.Booster()
model.load_model(MODEL)

importance = model.get_score(importance_type="gain")

df = pd.DataFrame(importance.items(), columns=["feature", "gain"])
df = df.sort_values("gain", ascending=False)

df.to_csv("feature_importance.csv", index=False)
print(df)
