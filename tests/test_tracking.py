import mlflow

from src import tracking


def test_tracking_falls_back_to_the_local_database(monkeypatch):
    assert tracking.tracking_uri() == "sqlite:///mlflow.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "  ")
    assert tracking.tracking_uri() == "sqlite:///mlflow.db"


def test_tracking_uses_the_shared_server_when_set(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://mlflow.example.com")
    assert tracking.tracking_uri() == "https://mlflow.example.com"
    assert not tracking.is_local("https://mlflow.example.com")
    assert tracking.is_local("sqlite:///mlflow.db")
    assert tracking.is_local("file:///tmp/mlruns")


def test_local_experiments_keep_artifacts_next_to_the_database(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert tracking.use_tracking() == "sqlite:///mlflow.db"
    experiment_id = tracking.get_experiment("demo")

    assert tracking.get_experiment("demo") == experiment_id
    location = mlflow.get_experiment(experiment_id).artifact_location
    assert location.replace("\\", "/").endswith("mlartifacts/demo")
