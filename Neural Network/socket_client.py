import argparse
import json
import random
import socket
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
HOST = "127.0.0.1"
PORT = 65432
TARGETS = {"label", "attack_type"}


def main():
    parser = argparse.ArgumentParser(description="Send a random Test.csv row for neural-network analysis.")
    parser.add_argument("--csv", type=Path, default=BASE_DIR / "Test.csv")
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()

    data = pd.read_csv(args.csv)
    if data.empty:
        raise ValueError(f"No records found in {args.csv}")

    row_index = random.randrange(len(data))
    row = data.iloc[row_index]
    feature_columns = [column for column in data.columns if column not in TARGETS]
    record = {
        column: value.item() if isinstance(value, np.generic) else value
        for column, value in row[feature_columns].items()
    }
    print(
        f"Selected CSV line {row_index + 2} "
        f"(data row {row_index + 1}) from {args.csv}"
    )

    with socket.create_connection((args.host, args.port)) as client:
        with client.makefile("rwb") as stream:
            stream.write(json.dumps(record).encode("utf-8") + b"\n")
            stream.flush()
            response = stream.readline()

    if not response:
        raise ConnectionError("Server closed the connection without returning a prediction")

    result = json.loads(response)
    if "label" in data.columns:
        actual = "attack" if int(row["label"]) == 1 else "normal"
        print(f"Actual class: {actual}")
    print(f"Predicted class: {result['predicted_class']}")
    print(f"Attack probability: {result['attack_probability']}%")


if __name__ == "__main__":
    main()
