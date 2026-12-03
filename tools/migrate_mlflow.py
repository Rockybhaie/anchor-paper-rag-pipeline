"""Copy the Milestone 1 runs from the local mlflow.db to the team's shared MLflow server.

Each run keeps its name, parameters, tags, full metric history, artifacts, status and times.
Nested runs stay under their parents. A run that was already copied is skipped, so the script is
safe to run again after a failure.

Needs MLFLOW_TRACKING_URI, MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD in .env.
Run from the repository root: python tools/migrate_mlflow.py   (add --dry-run to only count)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from mlflow.entities import Metric, Param, RunTag
from mlflow.tracking import MlflowClient
from mlflow.utils.file_utils import local_file_uri_to_path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.tracking import LOCAL_URI, is_local, tracking_uri  # noqa: E402

MIGRATED_FROM = "migrated_from_run"
PARENT = "mlflow.parentRunId"
BATCH = 100


def chunks(items: list, size: int = BATCH):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def target_experiment(target: MlflowClient, experiment) -> str:
    found = target.get_experiment_by_name(experiment.name)
    if found:
        return found.experiment_id
    tags = {k: v for k, v in experiment.tags.items() if not k.startswith("mlflow.")}
    return target.create_experiment(experiment.name, tags=tags)


def copied_runs(target: MlflowClient, experiment_id: str) -> dict[str, str]:
    """Map each source run ID already on the target to its new ID."""
    runs = target.search_runs([experiment_id], max_results=5000)
    return {r.data.tags[MIGRATED_FROM]: r.info.run_id for r in runs if MIGRATED_FROM in r.data.tags}


def local_artifacts(run, root: Path) -> Path | None:
    uri = run.info.artifact_uri
    if "://" in uri and not uri.startswith("file:"):
        return None
    path = Path(local_file_uri_to_path(uri))
    path = path if path.is_absolute() else root / path
    return path if path.is_dir() and any(path.iterdir()) else None


def copy_run(source: MlflowClient, target: MlflowClient, run, experiment_id: str,
             new_ids: dict[str, str], root: Path) -> str:
    """Copy one run. The migrated tag is set last, so a half-copied run is never skipped."""
    tags = dict(run.data.tags)
    if PARENT in tags:
        tags[PARENT] = new_ids[tags[PARENT]]
    created = target.create_run(
        experiment_id, start_time=run.info.start_time, tags=tags, run_name=run.info.run_name
    )
    run_id = created.info.run_id
    try:
        params = [Param(k, v) for k, v in run.data.params.items()]
        for batch in chunks(params):
            target.log_batch(run_id, params=batch)
        metrics: list[Metric] = []
        for key in run.data.metrics:
            metrics += [
                Metric(m.key, m.value, m.timestamp, m.step)
                for m in source.get_metric_history(run.info.run_id, key)
            ]
        for batch in chunks(metrics, 1000):
            target.log_batch(run_id, metrics=batch)
        # Tags were set at creation; log them again only if MLflow dropped a long one.
        missing = [RunTag(k, v) for k, v in tags.items() if k not in created.data.tags]
        for batch in chunks(missing):
            target.log_batch(run_id, tags=batch)
        folder = local_artifacts(run, root)
        if folder:
            target.log_artifacts(run_id, str(folder))
        target.set_tag(run_id, MIGRATED_FROM, run.info.run_id)
        target.set_terminated(run_id, status=run.info.status, end_time=run.info.end_time)
    except Exception:
        target.delete_run(run_id)
        raise
    return run_id


def migrate(source_uri: str, target_uri: str, root: Path = ROOT, dry_run: bool = False) -> dict:
    """Copy every active run, parents first. Return how many were copied and skipped."""
    source, target = MlflowClient(source_uri), MlflowClient(target_uri)
    counts = {"copied": 0, "skipped": 0}
    for experiment in source.search_experiments():
        runs = source.search_runs([experiment.experiment_id], max_results=5000)
        if not runs:
            continue
        if dry_run:
            print(f"{experiment.name}: {len(runs)} runs")
            counts["copied"] += len(runs)
            continue
        experiment_id = target_experiment(target, experiment)
        new_ids = copied_runs(target, experiment_id)
        # Parents first, so a nested run can point at its parent's new ID.
        for run in sorted(runs, key=lambda r: (PARENT in r.data.tags, r.info.start_time)):
            if run.info.run_id in new_ids:
                counts["skipped"] += 1
                continue
            new_ids[run.info.run_id] = copy_run(source, target, run, experiment_id, new_ids, root)
            counts["copied"] += 1
            print(f"{experiment.name}: copied {run.info.run_name}")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Only count the runs.")
    args = parser.parse_args()
    # MLflow prints an emoji with each run's link, which a Windows console cannot encode.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    os.chdir(ROOT)
    target = tracking_uri()
    if is_local(target) and not args.dry_run:
        sys.exit("Set MLFLOW_TRACKING_URI to the shared server in .env first.")
    counts = migrate(LOCAL_URI, target, ROOT, dry_run=args.dry_run)
    print(f"Done: {counts['copied']} copied, {counts['skipped']} already there.")


if __name__ == "__main__":
    main()
