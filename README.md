# Programming Course Work

This folder contains two related intrusion-detection projects:

- `Neural Network/` - PyTorch neural network with a local socket demo.
- `normal model/` - separate traditional machine-learning implementation.

This README and [CODE_GUIDE.md](CODE_GUIDE.md) document the neural-network and socket workflow. The two projects have different model formats and their artifacts are not interchangeable.

## Run the neural-network project

In PowerShell, from this folder:

```powershell
Set-Location ".\Neural Network"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python detector.py
```

Training reads `Train.csv` and `Test.csv` from `Neural Network/`, then saves `RESULT/network_detector.pkl` and evaluation outputs in `Neural Network/RESULT/`.

## Run the socket demo

Train first if `Neural Network\RESULT\network_detector.pkl` does not exist. Open two PowerShell windows in the `Neural Network` folder.

Window 1:

```powershell
python socket_server.py
```

Window 2:

```powershell
python socket_client.py
```

The client chooses a random row from `Test.csv`, prints its CSV line number, and sends its feature fields to the local server. The server predicts normal/attack and returns an attack probability.

Use the neural-network pickle at `Neural Network\RESULT\network_detector.pkl`. Do not substitute `normal model\intrusion_detector.pkl`; it contains different models and a different data structure.

## Documentation

- [README.txt](README.txt) - plain-text setup and run instructions.
- [CODE_GUIDE.md](CODE_GUIDE.md) - relevant files, workflow, and key source line references.
- `normal model/README.md` - details for the traditional-model subproject.

Before publishing to GitHub, verify that you may redistribute the CSV datasets. Generated model files and plots can be recreated by running the scripts. Only load pickle files from sources you trust.
