"""Manage the logins of the team's shared MLflow server.

  create    The admin (Abdullah) creates the other members' logins once. Each gets a random
            first password, written to mlflow_logins.txt (kept out of git) to send privately.
  password  Any member changes their own password. Asks for the current and the new one.

Needs MLFLOW_TRACKING_URI, MLFLOW_TRACKING_USERNAME and MLFLOW_TRACKING_PASSWORD in .env.
Run from the repository root: python tools/mlflow_users.py create
"""

from __future__ import annotations

import argparse
import getpass
import os
import secrets
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
MEMBERS = ["Ateeb30", "Notgafarr08"]
LOGINS_FILE = ROOT / "mlflow_logins.txt"


class ServerLogins:
    """The user endpoints of MLflow's basic-auth app, called with an admin's or member's login."""

    def __init__(self, uri: str, username: str, password: str):
        self.base = uri.rstrip("/") + "/api/2.0/mlflow/users"
        self.auth = (username, password)

    def _call(self, method: str, path: str, **kwargs) -> requests.Response:
        return requests.request(method, f"{self.base}/{path}", auth=self.auth, timeout=60, **kwargs)

    def exists(self, name: str) -> bool:
        response = self._call("GET", "get", params={"username": name})
        if response.status_code == 404:
            return False
        response.raise_for_status()
        return True

    def create(self, name: str, password: str) -> None:
        body = {"username": name, "password": password}
        self._call("POST", "create", json=body).raise_for_status()

    def change_password(self, name: str, new: str, current: str) -> None:
        body = {"username": name, "password": new, "current_password": current}
        self._call("PATCH", "update-password", json=body).raise_for_status()


def server_logins() -> ServerLogins:
    uri = os.environ.get("MLFLOW_TRACKING_URI", "")
    if not uri.startswith("http"):
        sys.exit("Set MLFLOW_TRACKING_URI to the shared server in .env first.")
    username = os.environ.get("MLFLOW_TRACKING_USERNAME") or input("Username: ")
    password = os.environ.get("MLFLOW_TRACKING_PASSWORD") or getpass.getpass("Password: ")
    return ServerLogins(uri, username, password)


def create_logins(server, members: list[str] = MEMBERS, path: Path = LOGINS_FILE) -> list[str]:
    """Create each missing member with a random password. Return the names created."""
    created, lines = [], []
    for name in members:
        if server.exists(name):
            continue
        password = secrets.token_urlsafe(18)
        server.create(name, password)
        created.append(name)
        lines.append(f"{name}  {password}")
    if lines:
        with path.open("a", encoding="utf-8") as file:
            file.write("\n".join(lines) + "\n")
    return created


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["create", "password"])
    args = parser.parse_args()

    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    server = server_logins()
    if args.action == "create":
        created = create_logins(server)
        print(f"Created {created or 'nobody (all exist)'}.")
        if created:
            print(f"First passwords are in {LOGINS_FILE.name}. Send each privately, then delete.")
        return

    current = getpass.getpass("Current password: ")
    new = getpass.getpass("New password (12 or more characters): ")
    if new != getpass.getpass("New password again: "):
        sys.exit("The new passwords differ.")
    server.change_password(server.auth[0], new, current)
    print("Password changed. Put the new one in MLFLOW_TRACKING_PASSWORD in your .env.")


if __name__ == "__main__":
    main()
