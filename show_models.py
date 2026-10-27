"""
Show what is inside the trained models in saved_models/
========================================================
.joblib / .pt files are binary and cannot be opened in VS Code.
Run this script instead to read them:

    python show_models.py
"""
import os
import warnings

import joblib

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "saved_models")


def size_mb(path):
    return os.path.getsize(path) / 1_048_576


def show_models():
    meta_path = os.path.join(MODEL_DIR, "metadata.joblib")
    if not os.path.exists(meta_path):
        print("saved_models/metadata.joblib not found. Run the training notebook once.")
        return

    meta = joblib.load(meta_path)
    prep = joblib.load(os.path.join(MODEL_DIR, "preprocessor.joblib"))

    line = "=" * 70
    print(line)
    print("  SAVED MODELS — Pakistan House Price Prediction")
    print(line)

    # ---- files in the folder
    print("\nFiles in saved_models/:")
    for name in sorted(os.listdir(MODEL_DIR)):
        print(f"  {name:28s} {size_mb(os.path.join(MODEL_DIR, name)):8.2f} MB")

    # ---- best model
    print("\nBest model (used by predict.py)")
    print(f"  Name            : {meta['best_model_name']}")
    print(f"  Type            : {meta['model_kind']}")
    if meta["model_kind"] == "sklearn":
        model = joblib.load(os.path.join(MODEL_DIR, "best_model.joblib"))
        print(f"  Object          : {type(model).__name__}")
        for attr, label in [("n_iter_", "Boosting rounds"), ("n_estimators", "Trees"),
                            ("learning_rate", "Learning rate"), ("max_leaf_nodes", "Max leaves per tree"),
                            ("l2_regularization", "L2 regularization")]:
            if hasattr(model, attr):
                print(f"  {label:16s}: {getattr(model, attr)}")
    elif meta["model_kind"] == "pytorch":
        print(f"  Layers          : {meta['nn_input_dim']} -> {' -> '.join(map(str, meta['nn_hidden']))} -> 1")
        print(f"  Dropout         : {meta['nn_dropout']}")

    # ---- performance and settings
    print("\nPerformance and settings")
    print(f"  Typical error (test MdAPE) : {meta['test_mdape']:.1%}")
    print(f"  Data up to (base date)     : {meta['base_date']}")
    print(f"  Growth rate for future     : {meta['growth_rate']:.0%} per year")
    print(f"  Library versions (training): {meta.get('versions', 'not recorded')}")

    # ---- features
    print("\nInput features (before preprocessing):")
    print("  " + ", ".join(meta["features"]))
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    print(f"\nFeatures after encoding and scaling ({len(names)}):")
    print("  " + ", ".join(names))

    # ---- preprocessing details
    num = prep.named_transformers_["num"]
    medians = dict(zip(meta["features"][:8], num.named_steps["impute"].statistics_))
    print("\nTraining medians used to fill missing values:")
    for k, v in medians.items():
        print(f"  {k:12s}: {v:,.3f}")

    # ---- categories
    print("\nKnown cities    :", ", ".join(c.title() for c in meta["known_cities"]))
    print("Property types  :", ", ".join(t.title() for t in meta["known_types"]))
    print("Purposes        :", ", ".join(p.title() for p in meta["known_purposes"]))
    print("\nLocations per city:")
    for city, locs in meta["locations_by_city"].items():
        top = ", ".join(l.title() for l in meta["top_locations"][city][:5])
        print(f"  {city.title():12s}: {len(locs):5d} locations  (popular: {top})")

    # ---- other models
    others = [f for f in ["gradient_boosting.joblib", "linear_regression.joblib",
                          "random_forest.joblib", "pytorch_nn.pt"]
              if os.path.exists(os.path.join(MODEL_DIR, f))]
    print("\nOther trained models kept for comparison:", ", ".join(others) if others else "none")
    print(line)


if __name__ == "__main__":
    show_models()
