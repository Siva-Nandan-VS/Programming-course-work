import argparse
from pathlib import Path
import pickle
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, accuracy_score

TARGETS = ["label", "attack_type"]
CATS = ["protocol_type", "service", "flag"]

def encode(df, cols, encoded=None):
    x = df[cols].copy()
    cats = [c for c in cols if c in CATS]
    x[cats] = x[cats].astype(str)
    x = pd.get_dummies(x, columns=cats, dtype=float)
    return x if encoded is None else x.reindex(columns=encoded, fill_value=0)

def train(train_path, test_path, model_path):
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

    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        print(f"\n{name.replace('_',' ').title()}")
        print(f"Accuracy: {accuracy_score(y_test, pred)*100:.2f}%")
        print(classification_report(y_test, pred, target_names=["normal","attack"]))

    model_path.parent.mkdir(parents=True, exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump({"models": models, "features": cols, "encoded": encoded}, f)
    print(f"\nModel saved → {model_path}")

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
    p.add_argument("--train",  type=Path, default=Path("Train.csv"))
    p.add_argument("--test",   type=Path, default=Path("Test.csv"))
    p.add_argument("--model",  type=Path, default=Path("intrusion_detector.pkl"))
    p.add_argument("--predict",type=Path)
    p.add_argument("--output", type=Path, default=Path("predictions.csv"))
    p.add_argument("--algorithm", choices=["decision_tree","random_forest"], default="decision_tree")
    args = p.parse_args()

    if args.predict:
        predict(args.model, args.predict, args.output, args.algorithm)
    else:
        train(args.train, args.test, args.model)