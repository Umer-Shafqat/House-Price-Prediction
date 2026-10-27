"""Create a noisy copy of the real Zameen dataset: missing values, text noise, numeric noise,
outliers, invalid values and duplicates. Same columns and format as zameen-updated.csv."""
import sys
import numpy as np, pandas as pd
src, dst, report = sys.argv[1], sys.argv[2], sys.argv[3]
rng = np.random.default_rng(2026)
df = pd.read_csv(src)
n = len(df)
log = []
def pick(frac):
    return rng.choice(n, size=int(n * frac), replace=False)

# ---------- 1. text noise: random UPPER / lower / Title case + extra spaces ----------
for col in ["city", "location", "property_type", "purpose"]:
    idx = pick(0.12)
    styles = rng.integers(0, 4, len(idx))
    vals = df.loc[idx, col].astype(str).values
    out = []
    for v, s in zip(vals, styles):
        if s == 0: out.append(v.upper())
        elif s == 1: out.append(v.lower())
        elif s == 2: out.append("  " + v + " ")
        else: out.append(v.replace(" ", "  ").swapcase())
    df.loc[idx, col] = out
    log.append(f"Text noise (case / extra spaces) in '{col}': {len(idx):,} rows")

# ---------- 2. numeric noise (small random measurement error) ----------
idx = pick(0.10)
df.loc[idx, "price"] = (df.loc[idx, "price"] * rng.normal(1, 0.05, len(idx))).round(-3)
log.append(f"Random ±5% noise added to 'price': {len(idx):,} rows")
idx = pick(0.10)
df.loc[idx, "latitude"] += rng.normal(0, 0.002, len(idx))
df.loc[idx, "longitude"] += rng.normal(0, 0.002, len(idx))
log.append(f"Small GPS noise added to latitude/longitude: {len(idx):,} rows")

# ---------- 3. outliers and invalid values ----------
idx = pick(0.004); df.loc[idx, "price"] = df.loc[idx, "price"] * rng.choice([100, 1000], len(idx))
log.append(f"Price outliers (x100 / x1000 typing errors): {len(idx):,} rows")
idx = pick(0.003); df.loc[idx, "price"] = rng.choice([0, 1, 100, -5000000], len(idx))
log.append(f"Invalid prices (0, 1, 100, negative): {len(idx):,} rows")
idx = pick(0.002); df.loc[idx, "Area Size"] = df.loc[idx, "Area Size"] * 100
df.loc[idx, "area"] = [f"{s:g} {t}" for s, t in zip(df.loc[idx, "Area Size"], df.loc[idx, "Area Type"])]
log.append(f"Area outliers (x100): {len(idx):,} rows")
idx = pick(0.002); df.loc[idx, "bedrooms"] = rng.integers(25, 70, len(idx))
log.append(f"Bedroom outliers (25-70): {len(idx):,} rows")
idx = pick(0.002); df.loc[idx, "baths"] = rng.integers(30, 90, len(idx))
log.append(f"Bathroom outliers (30-90): {len(idx):,} rows")
idx = pick(0.002); df.loc[idx, ["latitude", "longitude"]] = 0.0
log.append(f"Invalid coordinates (0, 0): {len(idx):,} rows")

# ---------- 4. missing values ----------
for col, frac in [("bedrooms", 0.08), ("baths", 0.08), ("location", 0.02), ("price", 0.01),
                  ("date_added", 0.01), ("property_type", 0.005), ("city", 0.003)]:
    idx = pick(frac); df.loc[idx, col] = np.nan
    log.append(f"Missing values in '{col}': {len(idx):,} rows ({frac:.1%})")
idx = pick(0.03); df.loc[idx, ["latitude", "longitude"]] = np.nan
log.append(f"Missing latitude/longitude: {len(idx):,} rows (3.0%)")
idx = pick(0.015); df.loc[idx, ["Area Size", "area"]] = np.nan
log.append(f"Missing area: {len(idx):,} rows (1.5%)")

# ---------- 5. invalid date formats ----------
idx = pick(0.005)
idx = idx[df.loc[idx, "date_added"].notna().values]
d = pd.to_datetime(df.loc[idx, "date_added"], format="%m-%d-%Y", errors="coerce")
df.loc[idx, "date_added"] = d.dt.strftime("%Y/%d/%m") + " ??"
log.append(f"Corrupted date text: {len(idx):,} rows")

# ---------- 6. duplicates ----------
dup = df.iloc[pick(0.02)]
df = pd.concat([df, dup], ignore_index=True).sample(frac=1, random_state=7).reset_index(drop=True)
log.append(f"Duplicate rows added: {len(dup):,}")

for c in ["bedrooms", "baths", "price"]:
    df[c] = df[c].astype("Float64").round(0).astype("Int64")
df.to_csv(dst, index=False)
total_missing = int(df.isna().sum().sum())
head = [f"Noisy dataset created from the real Kaggle Zameen.com data (zameen-updated.csv)",
        f"Original rows: {n:,}   Noisy rows: {len(df):,}   Columns: {df.shape[1]}",
        f"Total missing cells: {total_missing:,}", "", "Injected problems:"]
open(report, "w", encoding="utf-8").write("\n".join(head + ["- " + l for l in log]) + "\n")
print("\n".join(head + ["- " + l for l in log]))
