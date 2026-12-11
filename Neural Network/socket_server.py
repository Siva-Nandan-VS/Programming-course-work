import argparse
import json
import pickle
import socket
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from detector import BASE_DIR, DEVICE, Detector, encode


HOST = "127.0.0.1"
PORT = 65432
REGISTRY_PATH = BASE_DIR.parent / "model_registry.json"
MODEL_PATH = BASE_DIR / "RESULT" / "network_detector.pkl"


def load_model(model_path):
    with model_path.open("rb") as model_file:
        saved = pickle.load(model_file)

    if "models" in saved and "neural_network" in saved["models"]:
        saved = saved["models"]["neural_network"]

    cols = saved.get("cols", saved.get("columns"))
    encoded = saved.get("encoded", saved.get("encoded_columns"))
    n_features = saved.get("n_features", saved.get("input_size"))
    state = saved.get("state", saved.get("model"))
    if cols is None or encoded is None or n_features is None or state is None:
        raise KeyError("Pickle file is missing model weights or preprocessing data")

    model = Detector(n_features).to(DEVICE)
    model.load_state_dict(state)
    model.eval()
    return model, saved["scaler"], cols, encoded


def predict_record(record, model, scaler, cols, encoded):
    features, _, _ = encode(pd.DataFrame([record]), cols, encoded)
    features = scaler.transform(features).astype(np.float32)
    with torch.no_grad():
        logits = model(torch.tensor(features, device=DEVICE))
        probability = torch.sigmoid(logits).item()

    label = int(probability >= 0.5)
    return {
        "predicted_label": label,
        "predicted_class": "attack" if label else "normal",
        "attack_probability": round(probability * 100, 2),
    }


def main():
    parser = argparse.ArgumentParser(description="Serve neural-network predictions over a local socket.")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()

    if args.model:
        selected = args.model
        selected_name = "command-line model"
        selected_kind = "neural_network"
        if REGISTRY_PATH.exists():
            registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
            try:
                resolved_model = args.model.resolve()
            except OSError:
                resolved_model = args.model
            for name, entry in registry.items():
                entry_path = (BASE_DIR.parent / entry.get("model_relative", "")).resolve()
                if entry_path == resolved_model:
                    selected_name = name
                    selected_kind = entry["kind"]
                    break
    elif REGISTRY_PATH.exists():
        registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        candidates = [
            (entry["accuracy"], name, entry)
            for name, entry in registry.items()
            if "accuracy" in entry and "model_relative" in entry
        ]
        if not candidates:
            selected = MODEL_PATH
            selected_name = "neural_network"
            selected_kind = "neural_network"
            print("No accuracy registry entries found; using the neural-network model.")
        else:
            accuracy, selected_name, entry = max(candidates, key=lambda candidate: candidate[0])
            selected = BASE_DIR.parent / entry["model_relative"]
            selected_kind = entry["kind"]
            print(f"Selected {selected_name} with test accuracy {accuracy:.2f}%")
    else:
        selected = MODEL_PATH
        selected_name = "neural_network"
        selected_kind = "neural_network"
        print("No accuracy registry found; using the neural-network model.")

    if selected_kind == "neural_network":
        model, scaler, cols, encoded = load_model(selected)
        predict_mode = "neural_network"
        print(f"Loaded neural-network model from {selected}")
    else:
        with selected.open("rb") as model_file:
            bundle = pickle.load(model_file)
        model = bundle["models"][selected_name]
        scaler = None
        cols = bundle["features"]
        encoded = bundle["encoded"]
        predict_mode = "sklearn"
        print(f"Loaded {selected_name} model from {selected}")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind((args.host, args.port))
        server.listen()
        print(f"Server listening on {args.host}:{args.port}; press Ctrl+C to stop.")
        try:
            while True:
                connection, address = server.accept()
                with connection:
                    print(f"Connected by {address}")
                    with connection.makefile("rwb") as stream:
                        request = stream.readline()
                        if not request:
                            continue
                        record = json.loads(request)
                        if predict_mode == "neural_network":
                            result = predict_record(record, model, scaler, cols, encoded)
                        else:
                            data = pd.DataFrame([record])
                            features = data[cols].copy()
                            cats = [column for column in cols if column in ["protocol_type", "service", "flag"]]
                            features[cats] = features[cats].astype(str)
                            features = pd.get_dummies(features, columns=cats, dtype=float)
                            features = features.reindex(columns=encoded, fill_value=0)
                            probability = (
                                float(model.predict_proba(features)[0][1])
                                if hasattr(model, "predict_proba")
                                else float(model.predict(features)[0])
                            )
                            label = int(probability >= 0.5)
                            result = {
                                "predicted_label": label,
                                "predicted_class": "attack" if label else "normal",
                                "attack_probability": round(probability * 100, 2),
                            }
                        stream.write(json.dumps(result).encode("utf-8") + b"\n")
                        stream.flush()
                    print(
                        f"Prediction: {result['predicted_class']} "
                        f"(attack probability: {result['attack_probability']}%)"
                    )
        except KeyboardInterrupt:
            print("\nServer stopped.")


if __name__ == "__main__":
    main()
