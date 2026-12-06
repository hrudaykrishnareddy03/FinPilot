import pandas as pd

df = pd.read_csv("data/paysim_full.csv")
df = df[df["type"].isin(["TRANSFER", "CASH_OUT"])]       # fraud only occurs here

fraud = df[df["isFraud"] == 1]                           # keep every fraud row
normal = df[df["isFraud"] == 0].sample(80_000, random_state=42)
sample = pd.concat([fraud, normal]).sample(frac=1, random_state=42)

sample.to_csv("data/paysim_sample.csv", index=False)
print(sample["isFraud"].value_counts(), len(sample))