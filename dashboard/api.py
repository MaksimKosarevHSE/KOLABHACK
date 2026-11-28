"""HTTP client for the Superset API."""

from __future__ import annotations

from typing import Any

import requests

from dashboard.config import BASE_URL, USERNAME, PASSWORD


class Superset:
    def __init__(self) -> None:
        self.session = requests.Session()
        self.token = ""
        self._login()

    def _login(self) -> None:
        response = self.session.post(
            f"{BASE_URL}/api/v1/security/login",
            json={
                "username": USERNAME,
                "password": PASSWORD,
                "provider": "db",
                "refresh": True,
            },
            timeout=30,
        )
        response.raise_for_status()
        self.token = response.json()["access_token"]
        self.session.headers.update(
            {"Authorization": f"Bearer {self.token}"}
        )
        csrf = self.session.get(
            f"{BASE_URL}/api/v1/security/csrf_token/", timeout=30
        )
        if csrf.ok:
            self.session.headers.update(
                {"X-CSRFToken": csrf.json().get("result", "")}
            )

    def request(self, method: str, path: str, **kwargs: Any) -> Any:
        response = self.session.request(
            method, f"{BASE_URL}{path}", timeout=120, **kwargs
        )
        if not response.ok:
            raise RuntimeError(
                f"{method} {path} -> {response.status_code}: {response.text[:800]}"
            )
        return response.json() if response.content else {}

    def list(self, path: str, page_size: int = 200) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        page = 0
        while True:
            payload = self.request(
                "GET",
                path,
                params={
                    "q": f"(page:{page},page_size:{page_size})",
                },
            )
            batch = payload.get("result", [])
            result.extend(batch)
            if len(result) >= payload.get("count", 0) or not batch:
                return result
            page += 1
