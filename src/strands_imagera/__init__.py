"""Imagera's image, video, audio and 3D models as tools for Strands agents."""

from __future__ import annotations

import os
import threading
import time
import uuid
from typing import Any, Literal
from urllib.parse import quote

import httpx
from strands import tool

__all__ = ["ImageraError", "ImageraTools"]
__version__ = "0.1.0"

API_URL = "https://api.imagera.ai"
KEYS_URL = "https://platform.imagera.ai/keys"

_FINISHED = {"COMPLETED", "FAILED", "CANCELLED"}
_ATTEMPTS = 3
_HOLD_SECONDS = 50  # how long the API keeps a submit open while the run finishes
# When the line drops, that submit is still held, and the same key is refused until it ends: 12 looks, 5 seconds apart.
_CONFLICT_ATTEMPTS, _CONFLICT_PAUSE = 12, 5
_POLL_SECONDS = 3.0


class ImageraError(Exception):
    """A refused request or a failed run. The agent reads the message, so it says what to do next."""

    def __init__(self, message: str, code: str | None = None, *, refused: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.refused = refused  # the API said no, so nothing is running and nothing is charged


class ImageraTools:
    """Four tools for an agent: find a model, read its inputs, run it, look up a run.

    Every run is priced before it starts. A run that could take the total past ``budget_usd`` is refused, and
    nothing is charged for it. Failed runs cost nothing and give their share of the budget back.

    Args:
        api_key: An Imagera API key. Defaults to the environment variable ``IMAGERA_API_KEY``.
        budget_usd: The most all runs of this object may cost together.
        wait_seconds: How long ``generate_media`` waits for a run. A longer run keeps going, and the agent gets its
            request id.
        client: An ``httpx.Client`` of your own, for a proxy or for tests.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        budget_usd: float = 1.0,
        wait_seconds: float = 600,
        client: httpx.Client | None = None,
    ) -> None:
        key = (api_key or os.environ.get("IMAGERA_API_KEY", "")).strip()
        if not key:
            raise ValueError(f"Set IMAGERA_API_KEY or pass api_key. Create a key at {KEYS_URL}")
        self.budget_usd = budget_usd
        self.spent_usd = 0.0
        self._wait_seconds = wait_seconds
        self._lock = threading.Lock()
        self._open: dict[str, tuple[float, float]] = {}  # runs whose end is not known yet: id -> (price, set aside)
        self._http = client or httpx.Client(timeout=httpx.Timeout(_HOLD_SECONDS + 30, connect=10))
        self._headers = {"Authorization": f"Key {key}", "User-Agent": f"strands-imagera/{__version__}"}

    @property
    def tools(self) -> list[Any]:
        """All four tools, ready for ``Agent(tools=...)``."""
        return [self.find_media_models, self.describe_media_model, self.generate_media, self.get_media_run]

    @tool
    def find_media_models(
        self,
        output: Literal["image", "video", "audio", "model3d"],
        capability: str = "",
        search: str = "",
        limit: int = 10,
    ) -> dict[str, Any]:
        """List models that make images, videos, audio or 3D models, cheapest first.

        Args:
            output: What the model should make.
            capability: Narrow the list to one job: "text-to-image", "image-to-image", "text-to-video",
                "image-to-video", "text-to-speech", "text-to-music", "text-to-sfx", "text-to-3d", "image-to-3d",
                "upscale-image" or "upscale-video".
            search: One word or phrase from the model's name or description, for example "seedream".
            limit: How many models to list, 1 to 50.
        """
        asked = {"output_type": output, "capability": capability.strip(), "q": search.strip()}
        page = self._call("GET", "/v1/models", params={name: value for name, value in asked.items() if value})
        models = [
            {
                "model": m["id"],
                "name": m["name"],
                "what": m.get("description"),
                "capabilities": m.get("capabilities") or [],
                "usd": _price_range(m),
            }
            for m in page["data"]
        ]
        models.sort(key=lambda m: m["usd"]["from"] if m["usd"] else float("inf"))
        return {"models": models[: max(1, min(limit, 50))], "total": len(models)}

    @tool
    def describe_media_model(self, model: str) -> dict[str, Any]:
        """Read which inputs a model takes. Do this before the first run of a model.

        Args:
            model: The model's id from find_media_models, for example "z-image".
        """
        found = self._call("GET", f"/v1/models/{quote(model, safe='')}")
        return {
            "model": found["id"],
            "name": found["name"],
            "usd": _price_range(found),
            "input_schema": found["input_schema"],
        }

    @tool
    def generate_media(self, model: str, input: dict[str, Any]) -> dict[str, Any]:
        """Run a model and return links to the files it made. This spends money from the user's balance.

        Args:
            model: The model's id, for example "z-image".
            input: The model's inputs as named by describe_media_model, for example {"prompt": "a paper boat"}.
        """
        path = quote(model, safe="")
        price = self._call("POST", f"/v1/estimate/{path}", json=input)
        usd = float(price["usd"])
        # A backup server may finish the run at a higher price, never above held_usd. The budget has to hold that too.
        most = float(price.get("held_usd") or usd)
        self._reserve(usd, most)
        try:
            run = self._call(
                "POST",
                f"/v1/queue/{path}",
                json=input,
                headers={"Idempotency-Key": str(uuid.uuid4()), "Prefer": f"wait={_HOLD_SECONDS}"},
            )
        except ImageraError as error:
            if error.refused:  # without an answer the run may be going: its price stays counted
                self._change(-most)
            raise
        run_id = run["request_id"]
        self._open[run_id] = (usd, most)
        status = run["status"]
        give_up = time.monotonic() + self._wait_seconds
        while status not in _FINISHED:
            if time.monotonic() > give_up:
                return {
                    "status": status,
                    "request_id": run_id,
                    "usd": usd,
                    "next": "Still running. Call get_media_run with this request_id in a minute.",
                }
            time.sleep(_POLL_SECONDS)
            status = self._call("GET", f"/v1/queue/requests/{run_id}/status")["status"]
        return self._read(run_id, status)

    @tool
    def get_media_run(self, request_id: str) -> dict[str, Any]:
        """Look up a run that generate_media reported as still running.

        Args:
            request_id: The request_id that generate_media returned.
        """
        run_id = quote(request_id, safe="")
        status = self._call("GET", f"/v1/queue/requests/{run_id}/status")["status"]
        if status not in _FINISHED:
            return {"status": status, "request_id": request_id}
        return self._read(run_id, status)

    def _read(self, run_id: str, status: str) -> dict[str, Any]:
        if status != "COMPLETED":
            self._settle(run_id, 0.0)
            raise ImageraError(f"The run {run_id} ended as {status}. It was not charged.", status)
        result = self._call("GET", f"/v1/queue/requests/{run_id}")
        usd = self._settle(run_id, (result.get("cost") or {}).get("usd"))
        files = [
            {"kind": kind, "url": item["url"]}
            for field, kind in (("images", "image"), ("videos", "video"), ("audio", "audio"), ("files", "file"))
            for item in result.get(field) or []
        ]
        # What a model makes beside its result when asked, such as last_frame or usdz_model.
        files += [{"kind": name, "url": item["url"]} for name, item in (result.get("extras") or {}).items()]
        return {"status": status, "request_id": run_id, "files": files, "usd": usd}

    def _reserve(self, usd: float, most: float) -> None:
        with self._lock:
            left = self.budget_usd - self.spent_usd
            if most > left + 1e-9:
                backup = f", up to ${most:.4f} if a backup server has to finish it," if most > usd else ""
                raise ImageraError(
                    f"This run costs ${usd:.4f}{backup} and ${max(left, 0):.4f} of the ${self.budget_usd:.2f} budget is "
                    "left. Nothing was started. Use a cheaper model or setting, or ask the user.",
                    "over_budget",
                )
            self.spent_usd += most

    def _change(self, usd: float) -> None:
        with self._lock:
            self.spent_usd = max(0.0, self.spent_usd + usd)

    def _settle(self, run_id: str, cost: float | None) -> float | None:
        """Puts what the run really cost in the place of what was set aside for it."""
        price, most = self._open.pop(run_id, (None, None))
        if most is None:
            return cost
        cost = price if cost is None else float(cost)
        self._change(cost - most)
        return cost

    def _call(self, method: str, path: str, *, headers: dict[str, str] | None = None, **request: Any) -> Any:
        """One request, repeated when the line drops or the API is busy. A submit repeats with the same key."""
        for attempt in range(1, _CONFLICT_ATTEMPTS + 1):
            try:
                reply = self._http.request(
                    method, API_URL + path, headers={**self._headers, **(headers or {})}, **request
                )
            except httpx.TransportError as error:
                if attempt >= _ATTEMPTS:
                    raise ImageraError(f"No answer from the Imagera API: {error}") from error
                time.sleep(attempt)
                continue
            if reply.is_success:
                return reply.json()
            error = _refusal(reply)
            held = error.code == "idempotency_conflict"
            # A spending limit also answers 429, but it stays until the day or the month ends.
            busy = (reply.status_code == 429 and error.code != "spend_limit_exceeded") or reply.status_code >= 500
            if not (held or busy) or attempt >= (_CONFLICT_ATTEMPTS if held else _ATTEMPTS):
                raise error
            after = reply.headers.get("Retry-After", "")
            pause = min(float(after), 30) if after.isdigit() else attempt
            time.sleep(max(pause, _CONFLICT_PAUSE) if held else pause)
        raise AssertionError("unreachable")


def _price_range(model: dict[str, Any]) -> dict[str, float | None] | None:
    """Dollars a run costs at least and at most. ``to`` is None when the length of the user's file decides."""
    usd = (model.get("pricing") or {}).get("usd") or {}
    least = usd.get("min", usd.get("from"))
    return None if least is None else {"from": least, "to": usd.get("max")}


def _refusal(reply: httpx.Response) -> ImageraError:
    """The API's problem document as one sentence, with every wrong field named."""
    try:
        problem = reply.json()
    except ValueError:
        problem = {}
    text = problem.get("detail") or problem.get("title") or f"HTTP {reply.status_code}"
    fields = [f"{e.get('path') or 'input'}: {e.get('message')}" for e in problem.get("errors") or []]
    code = problem.get("code")
    # A conflict means that the first submit is still open, so its run may be going.
    refused = reply.status_code < 500 and code != "idempotency_conflict"
    return ImageraError(" ".join([text, *fields]), code, refused=refused)
