"""Where MLflow runs go: the team's shared MLflow server, or a local SQLite file.

Set MLFLOW_TRACKING_URI, MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD in .env to log to
the shared server; MLflow reads the login itself. Without them, runs go to mlflow.db as in
Milestone 1, so a clone and CI need no server.
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import mlflow

LOCAL_URI = "sqlite:///mlflow.db"
ARTIFACT_FOLDER = "mlartifacts"


def tracking_uri() -> str:
    return os.environ.get("MLFLOW_TRACKING_URI", "").strip() or LOCAL_URI


def is_local(uri: str) -> bool:
    return uri.startswith(("sqlite:", "file:")) or "://" not in uri


def use_tracking() -> str:
    """Point MLflow at the shared server or the local file, and return the URI used."""
    uri = tracking_uri()
    mlflow.set_tracking_uri(uri)
    return uri


def get_experiment(name: str) -> str:
    """Return an experiment's ID, creating it if needed.

    Locally, artifacts go in mlartifacts/ next to mlflow.db. The shared server picks the artifact
    store itself (Supabase Storage), so no location is given there.
    """
    experiment = mlflow.get_experiment_by_name(name)
    if experiment:
        return experiment.experiment_id
    if is_local(mlflow.get_tracking_uri()):
        return mlflow.create_experiment(name, artifact_location=f"{ARTIFACT_FOLDER}/{name}")
    return mlflow.create_experiment(name)


def make_artifact_paths_relative(database: Path) -> None:
    """MLflow saves full paths. Relative ones keep artifacts working after a clone."""
    if not database.exists():
        return
    marker = f"/{ARTIFACT_FOLDER}/"
    connection = sqlite3.connect(database)
    with connection:
        for table, column in (("experiments", "artifact_location"), ("runs", "artifact_uri")):
            query = f"select rowid, {column} from {table} where {column} like ?"
            for rowid, value in connection.execute(query, (f"%{marker}%",)).fetchall():
                relative = f"./{ARTIFACT_FOLDER}/" + value.split(marker, 1)[1]
                connection.execute(
                    f"update {table} set {column} = ? where rowid = ?", (relative, rowid)
                )
    connection.close()


def finish(root: Path) -> None:
    """Tidy the local database after a run. The shared server needs nothing."""
    if is_local(mlflow.get_tracking_uri()):
        make_artifact_paths_relative(root / "mlflow.db")


def log_build(record: dict, experiment: str = "runtime-builds") -> bool:
    """Log a paper built at runtime to the shared server. Skipped without one; never raises."""
    uri = tracking_uri()
    if is_local(uri):
        return False
    try:
        mlflow.set_tracking_uri(uri)
        quality = record.get("quality") or {}
        stats = record.get("stats") or {}
        with mlflow.start_run(experiment_id=get_experiment(experiment), run_name=record["id"]):
            mlflow.log_params({
                "paper_id": record["id"],
                "arxiv": record["anchor"].get("arxiv"),
                "title": (record["anchor"].get("title") or "")[:250],
                "citing_papers": len(record["papers"]),
                "passages": record["manifest"].get("passages"),
                "setup": record["manifest"].get("setup"),
                "quality_judge": quality.get("judge"),
            })
            metrics = {
                "quality_faithfulness": quality.get("faithfulness"),
                "quality_relevancy": quality.get("relevancy"),
                "candidates": stats.get("candidates"),
                "related_candidates": stats.get("related"),
                "build_seconds": stats.get("seconds"),
                "build_cost_usd": stats.get("cost_usd"),
            }
            mlflow.log_metrics({k: v for k, v in metrics.items() if v is not None})
            mlflow.set_tags({"source": "runtime-build", "featured": "false"})
            mlflow.log_dict(record, "record.json")
        return True
    except Exception as error:  # noqa: BLE001 - logging must never break a build
        print(f"MLflow logging skipped: {type(error).__name__}: {error}", flush=True)
        return False
