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
MODEL_PATH = BASE_DIR / "RESULT" / "network_detector.pkl"


def load_model(model_path):
    with model_path.open("rb") as model_file:
        saved = pickle.load(model_file)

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
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()

    model, scaler, cols, encoded = load_model(args.model)
    print(f"Loaded neural-network model from {args.model}")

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
                        result = predict_record(record, model, scaler, cols, encoded)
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
