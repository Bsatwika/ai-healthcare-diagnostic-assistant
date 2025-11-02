# AI‑Based Healthcare Diagnostic Assistant (CNN + Flask)

Train a CNN on chest X‑ray data, then serve predictions with Flask.

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python train.py --epochs 2  # with dataset path for real training
python app.py
```
