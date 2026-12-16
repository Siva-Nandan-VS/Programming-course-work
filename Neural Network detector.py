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
from sklearn.metrics import classification_report, accuracy_score

TARGETS = ["label", "attack_type"]
CATS = ["protocol_type", "service", "flag"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "Neural Network Result"
COMPARISON_PATH = BASE_DIR / "model_comparison.pkl"
REGISTRY_PATH = BASE_DIR / "model_registry.json"
DATA_DIR = BASE_DIR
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

def save_feature_correlation_heatmap(train_df, output_dir):
    # Use input features only. One-hot encoding keeps category codes from being
    # treated as ordered numeric measurements.
    feature_columns = [column for column in train_df.columns if column not in TARGETS]
    features = train_df[feature_columns].copy()
    categories = [column for column in CATS if column in features]
    features[categories] = features[categories].astype(str)
    features = pd.get_dummies(features, columns=categories, dtype=float)
    correlation = features.corr(numeric_only=True)

    side = max(18, min(26, len(correlation) * 0.18))
    fig, ax = plt.subplots(figsize=(side, side * 0.86))
    sns.heatmap(
        correlation, cmap="vlag", center=0, vmin=-1, vmax=1, square=True,
        linewidths=0.15, cbar_kws={"label": "Pearson correlation"}, ax=ax
    )
    ax.set_title("Training Dataset: Feature Correlation Heatmap", fontsize=16, pad=16)
    ax.tick_params(axis="x", labelrotation=90, labelsize=5)
    ax.tick_params(axis="y", labelrotation=0, labelsize=5)
    fig.text(
        0.5, 0.01,
        "Train.csv · Input features only; categorical features one hot encoded; target columns excluded.",
        ha="center", fontsize=9
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "feature_correlation_heatmap.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

def train(train_path, test_path, model_path, output_path):
    train_df = pd.read_csv(train_path)
    test_df  = pd.read_csv(test_path)
    save_feature_correlation_heatmap(train_df, output_path.parent)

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
    comparison_path = COMPARISON_PATH
    comparison_path.parent.mkdir(parents=True, exist_ok=True)
    if comparison_path.exists():
        with comparison_path.open("rb") as model_file:
            bundle = pickle.load(model_file)
    else:
        bundle = {"models": {}, "features": cols, "encoded": encoded}
    bundle.setdefault("models", {})["neural_network"] = checkpoint
    with comparison_path.open("wb") as model_file:
        pickle.dump(bundle, model_file)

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
        try:
            if REGISTRY_PATH.exists():
                registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
            else:
                registry = {}
        except (json.JSONDecodeError, OSError):
            registry = {}
        registry["neural_network"] = {
            "accuracy": round(float(accuracy) * 100, 4),
            "kind": "neural_network",
            "model": str(COMPARISON_PATH),
            "model_relative": COMPARISON_PATH.relative_to(BASE_DIR).as_posix()
        }
        REGISTRY_PATH.write_text(json.dumps(registry, indent=2), encoding="utf-8")

    data.to_csv(output_path, index=False)
    print(f"Predictions saved to {output_path}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train",  type=Path, default=DATA_DIR / "Train.csv")
    p.add_argument("--test",   type=Path, default=DATA_DIR / "Test.csv")
    p.add_argument("--model",  type=Path, default=RESULT_DIR / "network_detector.pkl")
    p.add_argument("--output", type=Path, default=RESULT_DIR / "predictions.csv")
    p.add_argument("--predict",type=Path)
    args = p.parse_args()

    if args.predict:
        predict(args.model, args.predict, args.output)
    else:
        train(args.train, args.test, args.model, args.output)
