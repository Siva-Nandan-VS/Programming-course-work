import argparse
import json
from pathlib import Path
import pickle
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, accuracy_score

TARGETS = ["label", "attack_type"]
CATS = ["protocol_type", "service", "flag"]
BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "ML Result"
COMPARISON_PATH = BASE_DIR / "model_comparison.pkl"
REGISTRY_PATH = BASE_DIR / "model_registry.json"
DATA_DIR = BASE_DIR

def encode(df, cols, encoded=None):
    x = df[cols].copy()
    cats = [c for c in cols if c in CATS]
    x[cats] = x[cats].astype(str)
    x = pd.get_dummies(x, columns=cats, dtype=float)
    return x if encoded is None else x.reindex(columns=encoded, fill_value=0)

def train(train_path, test_path, model_path=COMPARISON_PATH, report_path=RESULT_DIR / "ML model.txt"):
    model_path = model_path.resolve()
    report_path = report_path.resolve()
    train_df = pd.read_csv(train_path)
    test_df  = pd.read_csv(test_path)

    cols = [c for c in train_df if c not in TARGETS]
    X_train = encode(train_df, cols)
    encoded = list(X_train.columns)
    X_test  = encode(test_df, cols, encoded)

    y_train = train_df["label"].astype(int)
    y_test  = test_df["label"].astype(int)

    models = {
        "decision_tree": DecisionTreeClassifier(class_weight="balanced", random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                                random_state=42, n_jobs=-1)
    }

    accuracies = {}
    reports = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, pred)
        accuracies[name] = accuracy
        title = name.replace("_", " ").title()
        report = classification_report(
            y_test, pred, labels=[0, 1], target_names=["normal", "attack"], zero_division=0
        )
        section = f"{title}\nAccuracy: {accuracy * 100:.2f}%\n\n{report}"
        reports.append(section)
        print(f"\n{section}")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    if model_path.exists():
        try:
            with model_path.open("rb") as model_file:
                bundle = pickle.load(model_file)
        except (pickle.PickleError, EOFError, OSError):
            bundle = {}
    else:
        bundle = {}
    bundle.setdefault("models", {}).update(models)
    bundle.update({"features": cols, "encoded": encoded})
    with open(model_path, "wb") as f:
        pickle.dump(bundle, f)

    try:
        if REGISTRY_PATH.exists():
            registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        else:
            registry = {}
    except (json.JSONDecodeError, OSError):
        registry = {}

    model_relative = model_path.relative_to(BASE_DIR).as_posix()
    for name, accuracy in accuracies.items():
        registry[name] = {
            "accuracy": round(float(accuracy) * 100, 4),
            "kind": "sklearn",
            "model": str(model_path),
            "model_relative": model_relative
        }
    REGISTRY_PATH.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    report_path.write_text("\n\n".join(reports), encoding="utf-8")
    print(f"\nAccuracy registry saved -> {REGISTRY_PATH}")
    print(f"Results saved -> {report_path}")
    print(f"\nModel saved -> {model_path}")

def predict(model_path, input_path, output_path, algorithm="decision_tree"):
    with open(model_path, "rb") as f:
        bundle = pickle.load(f)

    data = pd.read_csv(input_path)
    X = encode(data, bundle["features"], bundle["encoded"])
    model = bundle["models"][algorithm]

    labels = model.predict(X)
    data["predicted_label"] = labels
    data["predicted_class"] = ["attack" if l == 1 else "normal" for l in labels]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False)
    print(f"Predictions saved → {output_path}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train",  type=Path, default=DATA_DIR / "Train.csv")
    p.add_argument("--test",   type=Path, default=DATA_DIR / "Test.csv")
    p.add_argument("--model",  type=Path, default=COMPARISON_PATH)
    p.add_argument("--predict",type=Path)
    p.add_argument("--output", type=Path, default=RESULT_DIR / "predictions.csv")
    p.add_argument("--algorithm", choices=["decision_tree","random_forest"], default="decision_tree")
    args = p.parse_args()

    if args.predict:
        predict(args.model, args.predict, args.output, args.algorithm)
    else:
        train(args.train, args.test, args.model)
