# SWYNEX-Data-Cleaning-Preparation

Task 1: Data Cleaning & Preparation (Titanic passenger dataset)

**Source:** [datasciencedojo/datasets – titanic.csv](https://github.com/datasciencedojo/datasets/blob/master/titanic.csv) (public, 891 passengers, 12 columns)
**Tool:** Python 3 + pandas

## Repository structure
```
data/raw/titanic_raw.csv           original, untouched
data/cleaned/titanic_cleaned.csv   cleaned output (891 rows, 20 columns)
data/cleaning_log.txt              audit output printed by the script
src/clean_titanic.py               reproducible cleaning script
```
Run: `pip install pandas numpy && python src/clean_titanic.py`

## Issues found and how they were handled

| Issue type | Finding | Action |
|---|---|---|
| **Missing values** | `Age` 177 (19.9%), `Cabin` 687 (77.1%), `Embarked` 2 | **Age:** median of the passenger's Pclass + Sex + Title group; `Age_was_missing` flag added. **Cabin:** filled with `"Unknown"` (too sparse to impute). **Embarked:** filled with the mode (Southampton). |
| **Hidden missing values** | 15 passengers have `Fare = 0`, which is implausible for a ticket | Set to missing, imputed with the median fare of their Pclass; `Fare_was_missing` flag added. |
| **Duplicate records** | Checked exact duplicate rows, duplicate `PassengerId`, duplicate names (case/space-insensitive): **0 found** | Dedup logic kept in the script as a safeguard. `Ticket` repeats 210 times, but this is legitimate (families/groups share tickets), so those rows were kept. |
| **Incorrect data types** | `Survived`, `Pclass`, `Sex`, `Embarked` are categorical but stored as int/string; `Age`/`Fare` had excess float precision | Categorical columns cast to `category` (in the CSV, the saved values are the labels); IDs and counts cast to `int32`; `Age` rounded to 1 dp and `Fare` to 2 dp. `Survived` and `Pclass` remain numeric in the CSV for modelling. |
| **Inconsistent values** | Leading/trailing/double spaces in 2 `Name` values; `Embarked` uses single-letter codes (S/C/Q); titles mix French and rare forms (Mlle, Mme, Ms, Lady, Sir, Don, Countess, Dr, Rev…); `Cabin` sometimes holds several cabins in one cell | Whitespace trimmed; `Embarked` mapped to full port names; `Title` extracted from `Name` and harmonised (Mlle/Ms→Miss, Mme/Lady/Countess→Mrs, Sir/Don→Mr, rare professions/ranks→Other); `Deck` (first letter of cabin) and `Multiple_Cabins` flag created. |
| **Suspicious values** | 18 ages with fractional values ≥ 1 (e.g. 34.5), which are estimates in the source | Kept, flagged in `Age_is_estimated`. |

## New columns
`Survived_label`, `Title`, `Deck`, `Multiple_Cabins`, `Family_Size` (SibSp + Parch + 1), `Age_was_missing`, `Age_is_estimated`, `Fare_was_missing`.

## Validation (asserted in the script)
- `PassengerId` is unique; no missing `Age`, `Fare` or `Embarked`
- `Age` in 0–100; `Fare` > 0
- Row count unchanged at 891 (no rows dropped)

## Notes and limitations
- Imputed ages and fares are estimates. Filter on the `*_was_missing` flags if you need only observed values.
- This version of the Titanic dataset is already relatively tidy, so no duplicates were found. The script reports that honestly instead of inventing issues.
