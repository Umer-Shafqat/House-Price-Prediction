"""
Pakistan House Price Prediction — command-line prediction tool
================================================================
Uses the ALREADY TRAINED model in saved_models/ — no training needed.
In a terminal with the venv activated:

    python predict.py

Every prediction is saved to prediction_history.csv, and past predictions
can be viewed from the menu.

Text input is case-insensitive: LAHORE, lahore and Lahore give the same result.
Small spelling mistakes are corrected automatically (e.g: "lahor" -> "lahore").
"""
import os
import re
import csv
import difflib
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import joblib

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "saved_models")
HISTORY_FILE = os.path.join(HERE, "prediction_history.csv")
HISTORY_COLUMNS = ["timestamp", "city", "location", "property_type", "purpose", "area", "unit",
                   "area_marla", "bedrooms", "baths", "target_year", "price_2019_pkr",
                   "predicted_price_pkr", "low_pkr", "high_pkr", "model"]


# ----------------------------------------------------------------------------- helpers
def clean_text(value):
    """Lower-case, trim and collapse spaces — the same rule used on the training data."""
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip().lower()


def unit_to_marla_factor(unit):
    u = clean_text(unit)
    if "kanal" in u:
        return 20.0
    if "marla" in u:
        return 1.0
    if "yd" in u or "yard" in u:
        return 9.0 / 225.0
    if "ft" in u or "feet" in u:
        return 1.0 / 225.0
    return None


def format_pkr(amount):
    if amount >= 1e7:
        return f"PKR {amount / 1e7:,.2f} Crore"
    if amount >= 1e5:
        return f"PKR {amount / 1e5:,.2f} Lakh"
    return f"PKR {amount:,.0f}"


# ----------------------------------------------------------------------------- load model
def load_system():
    meta_path = os.path.join(MODEL_DIR, "metadata.joblib")
    if not os.path.exists(meta_path):
        raise SystemExit("saved_models/metadata.joblib not found.\n"
                         "Run the notebook completely once (Run All), then run this script again.")
    meta = joblib.load(meta_path)
    check_versions(meta)
    try:
        preprocessor = joblib.load(os.path.join(MODEL_DIR, "preprocessor.joblib"))
    except Exception as e:
        raise SystemExit(f"Could not load the saved preprocessor ({e}).\n"
                         "Your scikit-learn version differs from the one used for training. Either run:\n"
                         f"    pip install scikit-learn=={meta.get('versions', {}).get('scikit-learn', '1.9.1')}\n"
                         "or run the notebook once (Run All) to retrain on your computer.")
    kind = meta["model_kind"]

    if kind == "sklearn":
        model = joblib.load(os.path.join(MODEL_DIR, "best_model.joblib"))
        predict_log = lambda X: model.predict(X)

    elif kind == "pytorch":
        import torch
        import torch.nn as nn
        layers, n_in = [], meta["nn_input_dim"]
        for units in meta["nn_hidden"]:
            layers += [nn.Linear(n_in, units), nn.ReLU()]
            if meta["nn_dropout"] > 0:
                layers.append(nn.Dropout(meta["nn_dropout"]))
            n_in = units
        layers.append(nn.Linear(n_in, 1))
        net = nn.Sequential(*layers)
        net.load_state_dict(torch.load(os.path.join(MODEL_DIR, "best_model.pt"), map_location="cpu"))
        net.eval()

        def predict_log(X):
            with torch.no_grad():
                out = net(torch.tensor(np.asarray(X), dtype=torch.float32)).numpy().ravel()
            return out * meta["y_std"] + meta["y_mean"]

    else:  # NumPy ANN written from scratch
        w = joblib.load(os.path.join(MODEL_DIR, "best_model.joblib"))

        def predict_log(X):
            A = np.asarray(X, dtype=np.float64)
            for i, (W, b) in enumerate(zip(w["W"], w["b"])):
                Z = A @ W + b
                A = Z if i == len(w["W"]) - 1 else np.maximum(0, Z)
            return A.ravel() * meta["y_std"] + meta["y_mean"]

    return meta, preprocessor, predict_log


def check_versions(meta):
    """Warn if the installed library versions differ from the ones used for training."""
    saved = meta.get("versions", {})
    if not saved:
        return
    import sklearn
    installed = {"scikit-learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__}
    diff = [f"{k}: trained with {saved[k]}, installed {installed[k]}"
            for k in installed if k in saved and saved[k] != installed[k]]
    if diff:
        print("Note: library versions differ from training —", "; ".join(diff))
        print("If loading fails, run:  pip install scikit-learn==" + saved.get("scikit-learn", "") + "\n")


# ----------------------------------------------------------------------------- history
def save_to_history(row):
    new_file = not os.path.exists(HISTORY_FILE)
    with open(HISTORY_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_COLUMNS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def show_history(last=20):
    if not os.path.exists(HISTORY_FILE):
        print("\nNo past predictions yet.\n")
        return
    hist = pd.read_csv(HISTORY_FILE)
    if hist.empty:
        print("\nNo past predictions yet.\n")
        return
    print(f"\nPast predictions (last {min(last, len(hist))} of {len(hist)}) — full list in prediction_history.csv")
    print("-" * 100)
    for _, r in hist.tail(last).iterrows():
        loc = r["location"] if isinstance(r["location"], str) and r["location"] else "unknown"
        print(f"{r['timestamp']:16s} | {str(r['property_type']).title():13s} | {r['area']:g} {r['unit']:6s} | "
              f"{loc.title()[:22]:22s} | {str(r['city']).title():10s} | {str(r['purpose']).title():8s} | "
              f"{int(r['target_year'])}: {format_pkr(float(r['predicted_price_pkr']))}")
    print("-" * 100 + "\n")


# ----------------------------------------------------------------------------- matching
def match_value(meta, user_text, known_values, field, cutoff=0.75):
    """Case-insensitive match of user text to a known category, with typo correction."""
    text = clean_text(user_text)
    if text == "":
        return None, f"{field} cannot be empty"
    text = meta["aliases"].get(field, {}).get(text, text)
    if text in known_values:
        return text, None
    close = difflib.get_close_matches(text, known_values, n=1, cutoff=cutoff)
    if close:
        return close[0], f"'{user_text}' interpreted as '{close[0]}'"
    contains = [v for v in known_values if text in v or v in text]
    if contains:
        return contains[0], f"'{user_text}' interpreted as '{contains[0]}'"
    return None, f"'{user_text}' not recognised"


# ----------------------------------------------------------------------------- input
def ask(prompt, default=""):
    value = input(f"{prompt} [{default}]: ").strip()
    return value if value else str(default)


def ask_choice(meta, prompt, known, field, default):
    while True:
        value, msg = match_value(meta, ask(prompt, default), known, field)
        if value:
            if msg:
                print("   ->", msg)
            return value
        print(f"   ! {msg}. Options: {', '.join(k.title() for k in known)}")


def ask_number(prompt, default, cast=float, minimum=None, allow_blank=False):
    while True:
        text = ask(prompt, default)
        if allow_blank and text == "":
            return None
        try:
            value = cast(text)
            if minimum is not None and value < minimum:
                raise ValueError
            return value
        except ValueError:
            print("   ! Please enter a valid number" + (f" (minimum {minimum})" if minimum is not None else ""))


def ask_unit(default="Marla"):
    while True:
        unit = ask("Area unit (Marla / Kanal / Sq Ft / Sq Yd)", default)
        factor = unit_to_marla_factor(unit)
        if factor:
            return unit, factor
        print("   ! Use Marla, Kanal, Sq Ft or Sq Yd")


# ----------------------------------------------------------------------------- predict
def predict(meta, preprocessor, predict_log, city, location, ptype, purpose,
            area_marla, bedrooms, baths, target_year):
    base_year = meta["base_year"]
    if location:
        lat, lon = meta["loc_coords"][f"{city}|{location}"]
    else:
        lat, lon = meta["city_coords"][city]
    row = pd.DataFrame([{
        "area_marla": area_marla, "log_area": np.log1p(area_marla),
        "bedrooms": np.nan if not bedrooms else float(bedrooms),
        "baths": np.nan if not baths else float(baths),
        "latitude": lat, "longitude": lon, "year": base_year, "month": meta["base_month"],
        "city": city, "property_type": ptype, "purpose": purpose,
        "city_location": f"{city} | {location if location else 'unknown'}",
    }])[meta["features"]]
    base_price = float(np.expm1(predict_log(preprocessor.transform(row))[0]))
    growth = meta["growth_rate"]
    yearly = {yr: base_price * (1 + growth) ** (yr - base_year) for yr in range(base_year, target_year + 1)}
    return base_price, yearly


def main():
    meta, preprocessor, predict_log = load_system()
    print("=" * 66)
    print("   PAKISTAN HOUSE PRICE PREDICTION  (pre-trained model, no training)")
    print(f"   Model: {meta['best_model_name']}  |  data up to {meta['base_date']}"
          f"  |  growth {meta['growth_rate']:.0%}/year")
    print("   Capital or small letters do not matter. Press Enter to accept [default].")
    print("=" * 66)

    while True:
        choice = clean_text(ask("\n1 = New prediction   2 = View past predictions   3 = Model info   4 = Exit", "1"))
        if choice in ("4", "exit", "q", "quit"):
            print("Goodbye!")
            break
        if choice in ("2", "h", "history"):
            show_history()
            continue
        if choice in ("3", "info", "model"):
            from show_models import show_models
            show_models()
            continue
        if choice not in ("1", "new", "n"):
            print("   ! Type 1, 2, 3 or 4")
            continue
        predict_once(meta, preprocessor, predict_log)


def predict_once(meta, preprocessor, predict_log):
    print("\nCities         :", ", ".join(c.title() for c in meta["known_cities"]))
    print("Property types :", ", ".join(t.title() for t in meta["known_types"]))
    print("Purpose        : Sale / Rent\n")
    city = ask_choice(meta, "City", meta["known_cities"], "city", "Lahore")
    print("   Popular locations:", ", ".join(l.title() for l in meta["top_locations"][city][:12]))
    loc_input = ask("Location / society", "Bahria Town")
    location, msg = match_value(meta, loc_input, meta["locations_by_city"][city], "location", cutoff=0.7)
    if msg:
        print("   ->", msg + ("" if location else " — using the city-wide average"))
    ptype = ask_choice(meta, "Property type", meta["known_types"], "property_type", "House")
    purpose = ask_choice(meta, "Purpose (Sale / Rent)", meta["known_purposes"], "purpose", "Sale")
    area = ask_number("Area size (number)", 10, float, minimum=0.1)
    unit, factor = ask_unit()
    beds = ask_number("Bedrooms (blank if unknown)", "", int, minimum=0, allow_blank=True)
    baths = ask_number("Bathrooms (blank if unknown)", "", int, minimum=0, allow_blank=True)
    year = ask_number("Target year (e.g. 2026, 2028, 2030)", 2028, int, minimum=meta["base_year"])

    area_marla = area * factor
    base_price, yearly = predict(meta, preprocessor, predict_log, city, location, ptype,
                                 purpose, area_marla, beds, baths, year)
    price = yearly[year]
    err = meta["test_mdape"]
    per = " / month" if purpose == "for rent" else ""

    print("\n" + "=" * 66)
    print(f" {ptype.title()} | {area:g} {clean_text(unit)} ({area_marla:.1f} marla) | "
          f"{(location or 'unknown location').title()}, {city.title()} | {purpose.title()}")
    print("-" * 66)
    print(f" Estimated price in {meta['base_year']} (data year) : {format_pkr(base_price)}{per}")
    print(f" PREDICTED PRICE IN {year}             : {format_pkr(price)}{per}")
    print(f" Likely range                         : {format_pkr(price * (1 - err))} - "
          f"{format_pkr(price * (1 + err))}{per}")
    if year >= 2026:
        print("-" * 66)
        for yr in range(2026, year + 1):
            print(f"   {yr}: {format_pkr(yearly[yr])}{per}")
    print("=" * 66)

    save_to_history({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"), "city": city, "location": location or "",
        "property_type": ptype, "purpose": purpose, "area": area, "unit": clean_text(unit),
        "area_marla": round(area_marla, 2), "bedrooms": beds if beds else "", "baths": baths if baths else "",
        "target_year": year, "price_2019_pkr": round(base_price), "predicted_price_pkr": round(price),
        "low_pkr": round(price * (1 - err)), "high_pkr": round(price * (1 + err)),
        "model": meta["best_model_name"]})
    print("Saved to prediction_history.csv")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\nStopped.")
