# Scenty Constellation V3 — final results

All 21 notebook exports are included in v3_results/. No retraining required.
Open this folder in VS Code on macOS. Run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000. If port 5000 is busy, change the last line of app.py to port 5001.

The original lighter HTML layout is preserved. The classifier uses the exported depth-4 CatBoost with the base fitted binary-note, TF-IDF and normalized material-family features, ignoring unknown notes. It was selected by standalone inductive validation NMI, not by test scores. The transductive V3 blend cannot directly classify arbitrary note sets using these exports. Models are loaded only from trusted local notebook exports. If deserialization fails, match the scikit-learn and CatBoost versions used during training.

Held-out metrics: depth-4 CatBoost NMI 0.61695, accuracy 0.75; V3 blend NMI 0.60193, accuracy 0.74662. Selected unsupervised K-means NMI 0.42343. Recommendation scores are similarity and normalized personalized PageRank, not measured recommendation accuracy.
