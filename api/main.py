import csv
import json
import random
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
MODELS = ["Logistic Regression", "SVM", "Random Forest", "XGBoost"]
CATEGORICAL = {"proto", "service", "state"}
MODEL_FILES = {
    "Logistic Regression": "Logistic_Regression.joblib",
    "SVM": "SVM.joblib",
    "Random Forest": "Random_Forest.joblib",
    "XGBoost": "XGBoost.joblib",
}

app = FastAPI(title="Threat Archive API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


def _number(value: str) -> Any:
    if value == "True":
        return True
    if value == "False":
        return False
    try:
        number = float(value)
    except (TypeError, ValueError):
        return value
    return int(number) if number.is_integer() else number


@lru_cache(maxsize=None)
def _records(name: str) -> list[dict[str, Any]]:
    path = RESULTS / name
    if not path.is_file():
        raise HTTPException(status_code=503, detail=f"Required result file is missing: results/{name}")
    with path.open(newline="", encoding="utf-8-sig") as file:
        return [{key: _number(value) for key, value in row.items()} for row in csv.DictReader(file)]


@lru_cache(maxsize=None)
def _json(name: str) -> dict[str, Any]:
    path = RESULTS / name
    if not path.is_file():
        raise HTTPException(status_code=503, detail=f"Required result file is missing: results/{name}")
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _features() -> list[str]:
    return [row["feature"] for row in _records("feature_dictionary.csv")]


@lru_cache(maxsize=1)
def _test_data() -> pd.DataFrame:
    path = PROCESSED / "test_clean.csv"
    if not path.is_file():
        raise HTTPException(status_code=503, detail="The held-out sample is missing: data/processed/test_clean.csv")
    return pd.read_csv(path)


@lru_cache(maxsize=1)
def _eda_data() -> pd.DataFrame:
    path = PROCESSED / "eda_sample.csv"
    if not path.is_file():
        raise HTTPException(status_code=503, detail="The EDA sample is missing: data/processed/eda_sample.csv")
    return pd.read_csv(path)


@lru_cache(maxsize=1)
def _prediction_data() -> pd.DataFrame:
    path = RESULTS / "test_predictions.csv"
    if not path.is_file():
        raise HTTPException(status_code=503, detail="The test predictions file is missing: results/test_predictions.csv")
    return pd.read_csv(path)


@lru_cache(maxsize=1)
def _models() -> dict[str, Any]:
    loaded: dict[str, Any] = {}
    for model_name, filename in MODEL_FILES.items():
        path = MODELS_DIR / filename
        if not path.is_file():
            raise HTTPException(status_code=503, detail=f"Saved model is missing: models/{filename}")
        try:
            loaded[model_name] = joblib.load(path)
        except Exception as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Could not load {model_name} from models/{filename}: {type(exc).__name__}: {exc}",
            ) from exc
    return loaded


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/dashboard")
def dashboard_data() -> dict[str, Any]:
    summary = _json("summary.json")
    metric_rows = _records("experiment_a.csv")
    hidden_rows = _records("zero_day_results.csv")
    recall_rows = _records("recall_by_family_experiment_a.csv")
    importance = sorted(
        _records("feature_importance.csv"),
        key=lambda row: row.get("xgb_importance", 0),
        reverse=True,
    )[:12]
    family_recall = []
    for row in recall_rows:
        family = row.get("")
        if not family:
            continue
        scores = {model: row[model] for model in MODELS if model in row}
        family_recall.append(
            {
                "family": family,
                "rows": row.get("rows_in_test", 0),
                "models": scores,
                "mean": sum(scores.values()) / len(scores) if scores else 0,
            }
        )
    return {
        "summary": summary,
        "models": MODELS,
        "metrics": metric_rows,
        "hiddenResults": hidden_rows,
        "familyRecall": family_recall,
        "featureImportance": importance,
        "families": [
            {"name": name, "count": count}
            for name, count in sorted(summary["families"].items(), key=lambda item: item[1], reverse=True)
        ],
    }


@app.get("/api/hidden-family-analysis")
def hidden_family_analysis() -> dict[str, Any]:
    recall_by_family = {
        str(row[""]): row
        for row in _records("recall_by_family_experiment_a.csv")
        if row.get("")
    }
    results = []

    for row in _records("zero_day_results.csv"):
        family = row.get("hidden_family")
        model = row.get("model")
        if not family or model not in MODELS:
            raise HTTPException(
                status_code=503,
                detail="zero_day_results.csv contains a row without a recognized family or model",
            )

        baseline = recall_by_family.get(family, {}).get(model)
        if baseline is None and row.get("is_group"):
            baseline = row.get("recall_A")
        unseen = row.get("recall_unseen")
        if baseline is None or unseen is None:
            raise HTTPException(
                status_code=503,
                detail=f"Experiment A or hidden recall is missing for {model} / {family}",
            )

        results.append(
            {
                "family": family,
                "model": model,
                "recall_A": float(baseline),
                "recall_unseen": float(unseen),
                "loss": float(baseline) - float(unseen),
                "n_unseen_test": int(row["n_unseen_test"]),
                "is_group": bool(row["is_group"]),
            }
        )

    runs_by_family: dict[str, set[str]] = {}
    for row in results:
        runs_by_family.setdefault(row["family"], set()).add(row["model"])
    incomplete = [family for family, models in runs_by_family.items() if models != set(MODELS)]
    if incomplete:
        raise HTTPException(
            status_code=503,
            detail=f"zero_day_results.csv is missing model runs for: {', '.join(incomplete)}",
        )

    neighbors = []
    for row in _records("family_neighbors_experiment_b.csv"):
        family = row.get("hidden_family")
        share = row.get("share_of_neighbours_that_are_normal")
        mean_recall = row.get("mean_unseen_recall")
        if not family or share is None or mean_recall is None:
            raise HTTPException(
                status_code=503,
                detail="family_neighbors_experiment_b.csv is missing required family or metric values",
            )
        neighbors.append(
            {
                "family": family,
                "share_of_neighbours_that_are_normal": float(share),
                "mean_unseen_recall": float(mean_recall),
            }
        )

    return {"results": results, "neighbors": neighbors}


@app.get("/api/features")
def feature_data() -> dict[str, Any]:
    features = _records("feature_dictionary.csv")
    data = _test_data()
    options = {
        field: sorted(data[field].dropna().astype(str).unique().tolist())
        for field in CATEGORICAL
        if field in data.columns
    }
    return {"features": features, "categoricalOptions": options}


@app.get("/api/evidence")
def evidence_data(
    family: str = Query(default="Fuzzers"),
    feature: str = Query(default="sttl"),
) -> dict[str, Any]:
    summary = _json("summary.json")
    if family not in summary["families"]:
        raise HTTPException(status_code=400, detail=f"Unknown family: {family}")
    data = _eda_data()
    if feature not in _features():
        raise HTTPException(status_code=400, detail=f"Unknown feature: {feature}")
    selected = data[data["attack_cat"] == family]
    normal = data[data["attack_cat"] == "Normal"]
    if feature in CATEGORICAL:
        categories = (
            pd.concat([normal[feature], selected[feature]])
            .value_counts()
            .head(8)
            .index.astype(str)
            .tolist()
        )

        def category_share(group: pd.DataFrame) -> dict[str, float]:
            counts = group[feature].astype(str).value_counts(normalize=True)
            return {value: float(counts.get(value, 0)) for value in categories}

        series = [
            {"name": "Normal", "values": category_share(normal)},
            {"name": family, "values": category_share(selected)},
        ]
        distribution = {"kind": "category", "categories": categories, "series": series}
    else:
        normal_values = np.log1p(normal[feature].clip(lower=0).dropna().to_numpy(dtype=float))
        family_values = np.log1p(selected[feature].clip(lower=0).dropna().to_numpy(dtype=float))
        combined = np.concatenate([normal_values, family_values])
        low, high = float(combined.min()), float(combined.max())
        if low == high:
            high = low + 1
        edges = np.linspace(low, high, 25)

        def histogram(values: np.ndarray) -> list[float]:
            counts, _ = np.histogram(values, bins=edges)
            return (counts / max(int(counts.sum()), 1)).tolist()

        distribution = {
            "kind": "numeric",
            "bins": [float((edges[index] + edges[index + 1]) / 2) for index in range(len(edges) - 1)],
            "series": [
                {"name": "Normal", "values": histogram(normal_values)},
                {"name": family, "values": histogram(family_values)},
            ],
        }

    recalls = next((row for row in _records("recall_by_family_experiment_a.csv") if row.get("") == family), {})
    return {
        "family": family,
        "feature": feature,
        "rows": int(summary["families"][family]),
        "share": summary["families"][family] / summary["rows"],
        "knownRecall": {model: recalls.get(model) for model in MODELS},
        "distribution": distribution,
    }


@app.get("/api/cases/random")
def random_case(family: str = Query(default="Any")) -> dict[str, Any]:
    data = _test_data()
    valid_families = set(data["attack_cat"].dropna().unique())
    if family not in {"Any", "Attack"} and family not in valid_families:
        raise HTTPException(status_code=400, detail=f"Unknown family: {family}")
    if family == "Attack":
        subset = data[data["label"] == 1]
    else:
        subset = data if family == "Any" else data[data["attack_cat"] == family]
    if subset.empty:
        raise HTTPException(status_code=404, detail=f"No held-out examples found for {family}")
    row = subset.iloc[random.randrange(len(subset))]
    feature_names = _features()
    return {
        "caseId": int(row.name) + 1,
        "family": str(row["attack_cat"]),
        "label": int(row["label"]),
        "features": {name: _number(str(row[name])) for name in feature_names},
    }


@app.get("/api/cases/hard-fuzzers")
def hard_fuzzers_case() -> dict[str, Any]:
    predictions = _prediction_data()
    prediction_columns = [
        f"pred_{model.replace(' ', '_')}"
        for model in MODELS
    ]
    required_columns = {"row_in_test", "attack_cat", "label", *prediction_columns}
    missing_columns = sorted(required_columns - set(predictions.columns))
    if missing_columns:
        raise HTTPException(
            status_code=503,
            detail=f"test_predictions.csv is missing required columns: {', '.join(missing_columns)}",
        )

    fuzzers = predictions[
        (predictions["attack_cat"] == "Fuzzers") & (predictions["label"] == 1)
    ].copy()
    if fuzzers.empty:
        raise HTTPException(status_code=404, detail="No held-out Fuzzers attack examples were found.")
    fuzzers["miss_count"] = (fuzzers[prediction_columns] == 0).sum(axis=1)
    hard_cases = fuzzers[fuzzers["miss_count"] >= 2]
    if hard_cases.empty:
        raise HTTPException(
            status_code=404,
            detail="No Fuzzers test connection is missed by at least two models.",
        )
    candidate = hard_cases.sort_values(
        ["miss_count", "row_in_test"],
        ascending=[False, True],
    ).iloc[0]

    row_index = int(candidate["row_in_test"])
    data = _test_data()
    if row_index < 0 or row_index >= len(data):
        raise HTTPException(
            status_code=503,
            detail=f"test_predictions.csv row index is outside the held-out data: {row_index}",
        )
    row = data.iloc[row_index]
    if str(row["attack_cat"]) != "Fuzzers" or int(row["label"]) != 1:
        raise HTTPException(
            status_code=503,
            detail=f"test_predictions.csv does not align with the held-out Fuzzers row at index {row_index}",
        )

    feature_names = _features()
    return {
        "caseId": int(row.name) + 1,
        "family": str(row["attack_cat"]),
        "label": int(row["label"]),
        "features": {name: _number(str(row[name])) for name in feature_names},
    }


class PredictionRequest(BaseModel):
    features: dict[str, Any]
    selectedModel: str


@app.post("/api/predict")
def predict(request: PredictionRequest) -> dict[str, Any]:
    if request.selectedModel not in MODELS:
        raise HTTPException(status_code=400, detail=f"Unknown model: {request.selectedModel}")
    feature_names = _features()
    missing = [feature for feature in feature_names if feature not in request.features]
    extra = sorted(set(request.features) - set(feature_names))
    if missing or extra:
        raise HTTPException(
            status_code=422,
            detail={"missingFeatures": missing, "unexpectedFeatures": extra},
        )
    values: dict[str, Any] = {}
    for feature in feature_names:
        value = request.features[feature]
        if feature in CATEGORICAL:
            if not isinstance(value, str):
                raise HTTPException(status_code=422, detail=f"{feature} must be a text category")
            values[feature] = value
        else:
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise HTTPException(status_code=422, detail=f"{feature} must be numeric") from exc
            if not np.isfinite(number):
                raise HTTPException(status_code=422, detail=f"{feature} must be finite")
            values[feature] = number
    frame = pd.DataFrame([{name: values[name] for name in feature_names}], columns=feature_names)
    results = []
    for name, model in _models().items():
        label = int(model.predict(frame)[0])
        if hasattr(model, "predict_proba"):
            score = float(model.predict_proba(frame)[0, 1])
            score_kind = "probability"
        else:
            score = float(model.decision_function(frame)[0])
            score_kind = "decision score"
        results.append(
            {"model": name, "label": label, "score": score, "scoreKind": score_kind}
        )
    return {"selectedModel": request.selectedModel, "results": results}


@app.get("/api/alarm-budget")
def alarm_budget(budget: float = Query(default=0.01, ge=0.005, le=0.20)) -> dict[str, Any]:
    predictions = _prediction_data()
    labels = predictions["label"].to_numpy(dtype=int)
    normal = labels == 0
    attack = labels == 1
    output = []
    for model in MODELS:
        score_column = f"score_{model.replace(' ', '_')}"
        if score_column not in predictions:
            raise HTTPException(status_code=503, detail=f"Prediction score column is missing: {score_column}")
        scores = predictions[score_column].to_numpy(dtype=float)
        threshold = float(np.quantile(scores[normal], 1 - budget))
        recall = float((scores[attack] > threshold).mean())
        output.append({"model": model, "recall": recall})
    return {"budget": budget, "attackCount": int(attack.sum()), "models": output}
