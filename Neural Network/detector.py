import argparse
import json
import pickle
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

TARGETS = ["label", "attack_type"]
CATS = ["protocol_type", "service", "flag"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BASE_DIR = Path(__file__).resolve().parent
torch.manual_seed(42)

class Detector(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        return self.net(x).squeeze(1)

def encode(df, cols=None, encoded=None):
    cols = cols or [c for c in df.columns if c not in TARGETS]
    x = df[cols].copy()
    cats = [c for c in CATS if c in cols]
    x[cats] = x[cats].astype(str)
    x = pd.get_dummies(x, columns=cats, dtype=float)
    if encoded is not None:
        x = x.reindex(columns=encoded, fill_value=0)
    return x, cols, list(x.columns)

def train(train_path, test_path, model_path, output_path):
    train_df = pd.read_csv(train_path)
    test_df  = pd.read_csv(test_path)

    X, cols, encoded = encode(train_df)
    y = train_df["label"].astype(np.float32).values

    scaler = StandardScaler()
    X = scaler.fit_transform(X).astype(np.float32)

    X = torch.tensor(X, device=DEVICE)
    y = torch.tensor(y, device=DEVICE)

    model = Detector(X.shape[1]).to(DEVICE)
    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    losses = []

    for epoch in range(15):
        model.train()
        loss = loss_fn(model(X), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        print(f"Epoch {epoch+1}/15  loss: {loss.item():.4f}")

    model_path.parent.mkdir(parents=True, exist_ok=True)
    state = {key: value.cpu() for key, value in model.state_dict().items()}
    checkpoint = {
        "state": state,
        "model": state,
        "cols": cols,
        "columns": cols,
        "encoded": encoded,
        "encoded_columns": encoded,
        "scaler": scaler,
        "n_features": X.shape[1],
        "input_size": X.shape[1]
    }
    if model_path.suffix.lower() == ".pt":
        torch.save(checkpoint, model_path)
    else:
        with model_path.open("wb") as model_file:
            pickle.dump(checkpoint, model_file)

    # Keep the comparison models together in the shared comparison pickle.
    comparison_path = BASE_DIR.parent / "normal model" / "intrusion_detector.pkl"
    if comparison_path.exists():
        with comparison_path.open("rb") as model_file:
            bundle = pickle.load(model_file)
        bundle.setdefault("models", {})["neural_network"] = checkpoint
        with comparison_path.open("wb") as model_file:
            pickle.dump(bundle, model_file)
        registry_path = BASE_DIR.parent / "model_registry.json"
        try:
            registry = json.loads(registry_path.read_text(encoding="utf-8")) if registry_path.exists() else {}
        except (json.JSONDecodeError, OSError):
            registry = {}
        registry["neural_network"] = {
            "accuracy": registry.get("neural_network", {}).get("accuracy", 0),
            "kind": "neural_network",
            "model": str(comparison_path),
            "model_relative": comparison_path.relative_to(BASE_DIR.parent).as_posix()
        }
        registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(losses) + 1), losses, marker="o")
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Binary cross-entropy loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path.parent / "training_loss.png", dpi=150)
    plt.close()

    predict(model_path, test_path, output_path)

def predict(model_path, input_path, output_path):
    if model_path.suffix.lower() == ".pt":
        saved = torch.load(model_path, map_location=DEVICE, weights_only=False)
    else:
        with model_path.open("rb") as model_file:
            saved = pickle.load(model_file)
    data = pd.read_csv(input_path)

    cols = saved.get("cols", saved.get("columns"))
    encoded = saved.get("encoded", saved.get("encoded_columns"))
    n_features = saved.get("n_features", saved.get("input_size"))

    if cols is None or encoded is None or n_features is None:
        raise KeyError("Checkpoint is missing columns, encoded columns, or input size")

    X, _, _ = encode(data, cols, encoded)
    X = saved["scaler"].transform(X).astype(np.float32)

    model = Detector(n_features).to(DEVICE)
    state = saved.get("state", saved.get("model"))
    if state is None:
        raise KeyError("Checkpoint is missing model weights")

    state = {
        (key.replace("layers.", "net.", 1) if key.startswith("layers.") else key): value
        for key, value in state.items()
    }
    model.load_state_dict(state)
    model.eval()

    with torch.no_grad():
        prob = torch.sigmoid(model(torch.tensor(X, device=DEVICE))).cpu().numpy()

    labels = (prob >= 0.5).astype(int)
    data["predicted_label"] = labels
    data["predicted_class"] = np.where(labels == 1, "attack", "normal")
    data["attack_probability"] = np.round(prob * 100, 2)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts = pd.Series(data["predicted_class"]).value_counts().reindex(
        ["normal", "attack"], fill_value=0
    )
    plt.figure(figsize=(7, 5))
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, legend=False,
                palette={"normal": "#4C72B0", "attack": "#C44E52"})
    plt.title("Predicted Class Distribution")
    plt.xlabel("Predicted class")
    plt.ylabel("Number of rows")
    plt.tight_layout()
    plt.savefig(output_path.parent / "prediction_distribution.png", dpi=150)
    plt.close()

    if "label" in data:
        y_true = data["label"].astype(int)
        accuracy = accuracy_score(y_true, labels)
        report = classification_report(
            y_true, labels, labels=[0, 1], target_names=["normal", "attack"],
            zero_division=0
        )
        print(f"Accuracy: {accuracy*100:.2f}%")
        print(report)

        with (output_path.parent / "metrics.txt").open("w", encoding="utf-8") as metrics_file:
            metrics_file.write(f"Accuracy: {accuracy*100:.2f}%\n\n{report}")
        registry_path = BASE_DIR.parent / "model_registry.json"
        try:
            if registry_path.exists():
                registry = json.loads(registry_path.read_text(encoding="utf-8"))
            else:
                registry = {}
        except (json.JSONDecodeError, OSError):
            registry = {}
        registry["neural_network"] = {
            "accuracy": round(float(accuracy) * 100, 4),
            "kind": "neural_network",
            "model": str(model_path),
            "model_relative": model_path.relative_to(BASE_DIR.parent).as_posix()
            if model_path.is_relative_to(BASE_DIR.parent) else str(model_path)
        }
        registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")

        matrix = confusion_matrix(y_true, labels, labels=[0, 1])
        plt.figure(figsize=(6, 5))
        sns.heatmap(
            matrix, annot=True, fmt="d", cmap="Blues",
            xticklabels=["normal", "attack"],
            yticklabels=["normal", "attack"]
        )
        plt.title("Confusion Matrix")
        plt.xlabel("Predicted label")
        plt.ylabel("Actual label")
        plt.tight_layout()
        plt.savefig(output_path.parent / "confusion_matrix_heatmap.png", dpi=150)
        plt.close()

    data.to_csv(output_path, index=False)
    print(f"Predictions saved to {output_path}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train",  type=Path, default=BASE_DIR / "Train.csv")
    p.add_argument("--test",   type=Path, default=BASE_DIR / "Test.csv")
    p.add_argument("--model",  type=Path, default=BASE_DIR / "RESULT/network_detector.pkl")
    p.add_argument("--output", type=Path, default=BASE_DIR / "RESULT/predictions.csv")
    p.add_argument("--predict",type=Path)
    args = p.parse_args()

    if args.predict:
        predict(args.model, args.predict, args.output)
    else:
        train(args.train, args.test, args.model, args.output)
