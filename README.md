# CineMatch ML

CineMatch is a MovieLens recommender that combines ratings and movie metadata. It uses PyTorch matrix factorization for collaborative signals and TF-IDF for content similarity, then blends the scores to rank movies and explain why they were recommended.

## Try it

- Browse the catalog and compare collaborative, content-based, and hybrid recommendations.
- Rate movies in the Taste Mixer to try recommendations without building up a long rating history.
- Inspect recommendation factors and compare model metrics in the dashboard. The FastAPI backend stores user profiles and ratings in SQLite.

## Run locally

Use a Python virtual environment and a Node.js version supported by the [frontend dependencies](frontend/package.json). From the repository root:

```bash
python -m pip install -r requirements.txt
python ml/train_pipeline.py --epochs 20 --dim 32 --lr 0.005
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8008 --reload
```

The training command obtains MovieLens and writes the model and evaluation artifacts. In a second terminal:

```bash
cd frontend
npm ci
npm run dev -- --host 127.0.0.1 --port 5174
```

Open the [local app](http://127.0.0.1:5174) or [API docs](http://127.0.0.1:8008/docs). For configuration options, see [the environment template](.env.example).

## Evaluation and limits

The [evaluation report](docs/evaluation_report.md) documents the temporal split, rating-prediction metrics, and ranking comparison against a popularity baseline. See the [recorded metrics](artifacts/evaluation/metrics.json) for the run output and the [architecture notes](docs/architecture.md) for the training and serving flow. For UI-only commands, see the [frontend guide](frontend/README.md).

This is an offline evaluation on MovieLens, not evidence of performance with live users. Personalization is limited without initial ratings, and new ratings do not instantly retrain the underlying matrix-factorization model.

## Verification

Run `python -m pytest backend/tests` from the root. Use the [smoke-test script](scripts/e2e_smoke_test.py) to exercise the app with its services running.
