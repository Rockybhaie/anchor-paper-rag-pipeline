import importlib.util
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "migrate_mlflow.py"
spec = importlib.util.spec_from_file_location("migrate_mlflow", SCRIPT)
migrate_mlflow = importlib.util.module_from_spec(spec)
spec.loader.exec_module(migrate_mlflow)


def make_source(folder: Path) -> str:
    uri = f"sqlite:///{(folder / 'source.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    experiment = mlflow.create_experiment(
        "stage-1", artifact_location=(folder / "art").as_uri()
    )
    note = folder / "note.txt"
    note.write_text("hello", encoding="utf-8")
    with mlflow.start_run(experiment_id=experiment, run_name="parent"):
        mlflow.log_param("top_k", 8)
        for step, value in enumerate([0.5, 0.7]):
            mlflow.log_metric("faithfulness", value, step=step)
        mlflow.log_artifact(str(note))
        with mlflow.start_run(experiment_id=experiment, run_name="child", nested=True):
            mlflow.log_metric("latency", 1.5)
    return uri


def test_migrate_copies_runs_once_and_keeps_nesting(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the target keeps its artifacts in ./mlruns
    source = make_source(tmp_path)
    target = f"sqlite:///{(tmp_path / 'target.db').as_posix()}"

    first = migrate_mlflow.migrate(source, target, tmp_path)
    again = migrate_mlflow.migrate(source, target, tmp_path)

    assert first == {"copied": 2, "skipped": 0}
    assert again == {"copied": 0, "skipped": 2}
    client = MlflowClient(target)
    experiment = client.get_experiment_by_name("stage-1")
    runs = {r.info.run_name: r for r in client.search_runs([experiment.experiment_id])}
    parent, child = runs["parent"], runs["child"]
    assert parent.data.params == {"top_k": "8"}
    history = client.get_metric_history(parent.info.run_id, "faithfulness")
    assert [m.value for m in history] == [0.5, 0.7]
    assert child.data.tags["mlflow.parentRunId"] == parent.info.run_id
    assert parent.info.status == "FINISHED"
    assert [a.path for a in client.list_artifacts(parent.info.run_id)] == ["note.txt"]


def test_dry_run_only_counts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = make_source(tmp_path)
    target = f"sqlite:///{(tmp_path / 'target.db').as_posix()}"

    assert migrate_mlflow.migrate(source, target, tmp_path, dry_run=True)["copied"] == 2
    assert MlflowClient(target).get_experiment_by_name("stage-1") is None


def load_tool(name):
    tool_spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(tool_spec)
    tool_spec.loader.exec_module(module)
    return module


def test_create_logins_only_adds_missing_members(tmp_path):
    class FakeServer:
        def __init__(self):
            self.users = {"Ateeb30": "old"}

        def exists(self, name):
            return name in self.users

        def create(self, name, password):
            self.users[name] = password

    users = load_tool("mlflow_users")
    fake, path = FakeServer(), tmp_path / "logins.txt"

    assert users.create_logins(fake, ["Ateeb30", "Notgafarr08"], path) == ["Notgafarr08"]
    assert users.create_logins(fake, ["Ateeb30", "Notgafarr08"], path) == []
    assert fake.users["Ateeb30"] == "old"
    assert len(fake.users["Notgafarr08"]) >= 20
    assert path.read_text(encoding="utf-8") == f"Notgafarr08  {fake.users['Notgafarr08']}\n"
