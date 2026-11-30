"""Clean the Titanic passenger dataset (raw -> cleaned) and print an audit log."""
import pandas as pd, numpy as np, re

RAW, OUT = "data/raw/titanic_raw.csv", "data/cleaned/titanic_cleaned.csv"
df = pd.read_csv(RAW)
log = []
def note(msg): log.append(msg); print(msg)

# ---------- 1. AUDIT ----------
note(f"Rows/cols (raw): {df.shape}")
note(f"Missing values:\n{df.isna().sum()[df.isna().sum()>0].to_string()}")
note(f"Exact duplicate rows: {df.duplicated().sum()}")
note(f"Duplicate PassengerId: {df.PassengerId.duplicated().sum()}")
note(f"Duplicate Name (case/space-insensitive): "
     f"{df.Name.str.strip().str.lower().str.replace(r'\s+',' ',regex=True).duplicated().sum()}")

# ---------- 2. DUPLICATES ----------
df = df.drop_duplicates().drop_duplicates(subset="PassengerId")

# ---------- 3. TEXT / WHITESPACE ----------
for c in ["Name", "Ticket", "Cabin", "Sex", "Embarked"]:
    before = df[c].copy()
    df[c] = df[c].str.strip().str.replace(r"\s+", " ", regex=True)
    note(f"Whitespace fixed in {c}: {(before.fillna('') != df[c].fillna('')).sum()} rows")

# ---------- 4. INCONSISTENT VALUES ----------
# 4a. Standardise categorical codes
df["Sex"] = df["Sex"].str.lower()
df["Embarked"] = df["Embarked"].map({"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"})
df["Survived_label"] = df["Survived"].map({0: "No", 1: "Yes"})

# 4b. Extract + harmonise title (Mlle/Ms -> Miss, Mme -> Mrs, rare -> Other)
title = df["Name"].str.extract(r",\s*([^.]+)\.")[0].str.strip()
title = title.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs", "Lady": "Mrs",
                       "the Countess": "Mrs", "Sir": "Mr", "Don": "Mr"})
rare = {"Dr", "Rev", "Major", "Col", "Capt", "Jonkheer"}
df["Title"] = title.where(~title.isin(rare), "Other")
note(f"Titles after harmonising: {df.Title.value_counts().to_dict()}")

# 4c. Cabin: keep first cabin's deck letter; flag multi-cabin entries
df["Deck"] = df["Cabin"].str[0]
df["Multiple_Cabins"] = df["Cabin"].str.contains(" ", na=False)

# 4d. Impossible/suspicious values
zero_fare = (df["Fare"] == 0).sum()
note(f"Fare == 0 rows: {zero_fare} (treated as missing: unlikely real ticket price)")
df.loc[df["Fare"] == 0, "Fare"] = np.nan
df["Age_is_estimated"] = (df["Age"].notna()) & (df["Age"] % 1 != 0) & (df["Age"] >= 1)  # e.g. 34.5 => estimate
df["Family_Size"] = df["SibSp"] + df["Parch"] + 1

# ---------- 5. MISSING VALUES ----------
# Flags first, so imputation is always transparent
df["Age_was_missing"] = df["Age"].isna()
df["Fare_was_missing"] = df["Fare"].isna()
df["Age"] = df.groupby(["Pclass", "Sex", "Title"])["Age"].transform(lambda s: s.fillna(s.median()))
df["Age"] = df["Age"].fillna(df["Age"].median())          # fallback for tiny groups
df["Fare"] = df.groupby("Pclass")["Fare"].transform(lambda s: s.fillna(s.median()))
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df["Cabin"] = df["Cabin"].fillna("Unknown")
df["Deck"] = df["Deck"].fillna("Unknown")

# ---------- 6. DATA TYPES ----------
df["Age"] = df["Age"].round(1)
df["Fare"] = df["Fare"].round(2)
for c in ["Survived", "Pclass", "Sex", "Embarked", "Title", "Deck", "Survived_label"]:
    df[c] = df[c].astype("category")
for c in ["PassengerId", "SibSp", "Parch", "Family_Size"]:
    df[c] = df[c].astype("int32")
df["Survived"] = df["Survived"].astype(int)  # keep 0/1 numeric for modelling
df["Pclass"] = df["Pclass"].astype(int)

# ---------- 7. VALIDATE ----------
assert df.PassengerId.is_unique
assert df[["Age", "Fare", "Embarked"]].notna().all().all()
assert df.Age.between(0, 100).all() and (df.Fare > 0).all()

df.to_csv(OUT, index=False)
note(f"Rows/cols (cleaned): {df.shape} -> {OUT}")
open("data/cleaning_log.txt", "w").write("\n".join(log))
