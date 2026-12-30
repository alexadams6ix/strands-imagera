"""Imagera's image, video, audio and 3D models as tools for Strands agents."""

from __future__ import annotations

import json
import math
import os
import threading
import time
import uuid
from typing import Any, Literal
from urllib.parse import quote

import httpx
from strands import ToolContext, tool

__all__ = ["ImageraError", "ImageraTools"]
__version__ = "0.1.1"

API_URL = "https://api.imagera.ai"
KEYS_URL = "https://platform.imagera.ai/keys"

_FINISHED = {"COMPLETED", "FAILED", "CANCELLED"}
_ATTEMPTS = 3
_HOLD_SECONDS = 50  # how long the API keeps a submit open while the run finishes
# When the line drops, that submit is still held, and the same key is refused until it ends: 14 looks, 5 seconds apart.
_CONFLICT_ATTEMPTS, _CONFLICT_PAUSE = 14, 5
_POLL_SECONDS = 3.0
_WORDS = 500  # no text from an answer goes to the agent longer than this
_KEY_SECONDS = 23 * 3600  # the API knows an idempotency key for 24 hours
_TIMEOUT = httpx.Timeout(_HOLD_SECONDS + 30, connect=10)
_FIELDS = (("images", "image"), ("videos", "video"), ("audio", "audio"), ("files", "file"))
# Codes of 5xx answers that say: nothing is running and nothing was charged.
_NOT_CHARGED = {"price_unavailable", "wallet_unavailable", "not_implemented", "provider_error"}


class ImageraError(Exception):
    """A refused request or a failed run. The agent reads the message, so it says what to do next."""

    def __init__(
        self,
        message: str,
        code: str | None = None,
        *,
        refused: bool = False,
        busy: bool = False,
        after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.refused = refused  # nothing is running and nothing is charged
        self.busy = busy  # the same request may work in a moment, after this many seconds if the API names them
        self.after = after


class ImageraTools:
    """Four tools for an agent: find a model, read its inputs, run it, look up a run.

    Every run is priced before it starts. A run that could take the total past ``budget_usd`` is refused, and
    nothing is charged for it. Failed runs cost nothing and give their share of the budget back.

    Args:
        api_key: An Imagera API key. Defaults to the environment variable ``IMAGERA_API_KEY``.
        budget_usd: The most all runs of this object may cost together.
        wait_seconds: How long ``generate_media`` waits for a run. A longer run keeps going, and the agent gets its
            request id.
        client: An ``httpx.Client`` of your own, for a proxy or for tests. The time limits stay the ones of this class.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        budget_usd: float = 1.0,
        wait_seconds: float = 600,
        client: httpx.Client | None = None,
    ) -> None:
        key = (os.environ.get("IMAGERA_API_KEY", "") if api_key is None else api_key).strip()
        if not key:
            raise ValueError(f"Set IMAGERA_API_KEY or pass api_key. Create a key at {KEYS_URL}")
        if not (budget_usd >= 0 and wait_seconds >= 0):
            raise ValueError("budget_usd and wait_seconds are numbers from 0 up")
        self.budget_usd = budget_usd
        self.spent_usd = 0.0
        self._wait_seconds = wait_seconds
        self._lock = threading.Lock()
        self._open: dict[str, tuple[float, float]] = {}  # runs whose end is not known yet: id -> (price, set aside)
        # Runs that may have started without an answer: model and input -> (key, price, set aside, when)
        self._unsure: dict[str, tuple[str, float, float, float]] = {}
        self._http = client or httpx.Client()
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
                "what": (m.get("description") or "")[:_WORDS],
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

    @tool(context=True)
    def generate_media(
        self, model: str, input: dict[str, Any], tool_context: ToolContext | None = None
    ) -> dict[str, Any]:
        """Run a model and return links to the files it made. This spends money from the user's balance.

        Args:
            model: The model's id, for example "z-image".
            input: The model's inputs as named by describe_media_model, for example {"prompt": "a paper boat"}.
        """
        stop = getattr(tool_context, "cancel_signal", None) or threading.Event()
        path = quote(model, safe="")
        same = json.dumps([model, input], sort_keys=True, default=str)
        key, usd, most, since = self._unsure.pop(same, ("", 0.0, 0.0, 0.0))
        again = bool(key) and time.monotonic() - since < _KEY_SECONDS
        if not again:
            price = self._call("POST", f"/v1/estimate/{path}", json=input)
            asked = _amount(price.get("usd"))
            if asked is None:
                raise ImageraError("The API named no price for this run. Nothing was started.", "price_unavailable")
            # A backup server may finish the run at a higher price, never above held_usd. The budget has to hold that.
            key, usd, most = str(uuid.uuid4()), asked, max(asked, _amount(price.get("held_usd")) or 0.0)
            if stop.is_set():
                raise ImageraError("Cancelled. Nothing was started.", "cancelled")
            self._reserve(usd, most)
        give_up = time.monotonic() + self._wait_seconds
        hold = int(min(_HOLD_SECONDS, self._wait_seconds))
        headers = {"Idempotency-Key": key, **({"Prefer": f"wait={hold}"} if hold else {})}
        try:
            run = self._call("POST", f"/v1/queue/{path}", json=input, headers=headers, unclear=again)
            run_id = run.get("request_id")
            if not run_id:
                raise ImageraError("The API's answer names no run.")
        except ImageraError as error:
            if error.refused:
                self._change(-most)
                raise
            self._unsure[same] = (key, usd, most, time.monotonic())
            raise ImageraError(
                f"{error} The run may have started, so its price stays counted. Do not change the input: call "
                "generate_media again with exactly the same one. That finds the same run and is not charged twice.",
                error.code,
            ) from None
        held = _amount((run.get("cost") or {}).get("held_usd")) or 0.0
        if held > most:  # the price rose between the question and the start
            self._change(held - most)
            most = held
        self._open[run_id] = (usd, most)
        try:
            while run.get("status") not in _FINISHED:
                if time.monotonic() > give_up or stop.wait(_POLL_SECONDS):
                    return self._later(run_id, run.get("status"), usd, "Still running.")
                run = self._call("GET", f"/v1/queue/requests/{run_id}/status")
            return self._read(run_id, run)
        except ImageraError as error:
            if error.code in _FINISHED:
                raise
            return self._later(run_id, run.get("status"), usd, f"Started, but: {error}")

    @tool
    def get_media_run(self, request_id: str) -> dict[str, Any]:
        """Look up a run that generate_media reported as still running.

        Args:
            request_id: The request_id that generate_media returned.
        """
        run_id = quote(request_id, safe="")
        run = self._call("GET", f"/v1/queue/requests/{run_id}/status")
        if run.get("status") not in _FINISHED:
            return {"status": run.get("status"), "request_id": request_id}
        return self._read(run_id, run)

    def _later(self, run_id: str, status: str | None, usd: float, why: str) -> dict[str, Any]:
        """The answer for a run that is paid for and not in hand yet. An error would make the agent pay again."""
        return {
            "status": status,
            "request_id": run_id,
            "usd": usd,
            "next": f"{why} Call get_media_run with this request_id in a minute. Do not start the run again.",
        }

    def _read(self, run_id: str, run: dict[str, Any]) -> dict[str, Any]:
        status = run["status"]
        if status != "COMPLETED":
            self._settle(run_id, 0.0)
            why = run.get("error") or {}
            told = f" {str(why.get('message'))[:_WORDS]} ({why.get('code')})" if why else ""
            raise ImageraError(f"The run {run_id} ended as {status}. It was not charged.{told}", status)
        # A submit that waited long enough has answered with the result itself.
        if not any(run.get(field) for field, _ in _FIELDS):
            run = self._call("GET", f"/v1/queue/requests/{run_id}")
        usd = self._settle(run_id, _amount((run.get("cost") or {}).get("usd")))
        found = [(kind, item) for field, kind in _FIELDS for item in run.get(field) or []]
        # What a model makes beside its result when asked, such as last_frame or usdz_model.
        found += list((run.get("extras") or {}).items())
        files = [{"kind": kind, "url": item["url"]} for kind, item in found if isinstance(item, dict) and "url" in item]
        return {"status": status, "request_id": run_id, "files": files, "usd": usd}

    def _reserve(self, usd: float, most: float) -> None:
        with self._lock:
            left = self.budget_usd - self.spent_usd
            if not most <= left + 1e-9:  # so that a budget that is no number holds everything back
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
        """Puts what the run really cost in the place of what was set aside for it. Without a cost, all of it stays."""
        price, most = self._open.pop(run_id, (None, 0.0))
        if price is None:
            return cost
        if cost is None:
            return price
        self._change(cost - most)
        return cost

    def _call(
        self, method: str, path: str, *, headers: dict[str, str] | None = None, unclear: bool = False, **request: Any
    ) -> dict[str, Any]:
        """One request, repeated when the line drops or the API is busy. A submit repeats with the same key.

        ``unclear`` means that an earlier try may have reached the API. A refusal then says nothing about that one.
        """
        tries = looks = 0
        while True:
            answer = self._once(method, path, headers={**self._headers, **(headers or {})}, **request)
            if not isinstance(answer, ImageraError):
                return answer
            unclear = unclear or not answer.refused
            if answer.code == "idempotency_conflict":
                looks += 1
                last = looks >= _CONFLICT_ATTEMPTS
                pause = max(answer.after or 0, _CONFLICT_PAUSE)
            else:
                tries += 1
                last = not answer.busy or tries >= _ATTEMPTS
                pause = tries if answer.after is None else answer.after
            if last:
                answer.refused = not unclear
                raise answer
            time.sleep(pause)

    def _once(self, method: str, path: str, **request: Any) -> dict[str, Any] | ImageraError:
        """What the API answers, or what went wrong. The error is returned, not raised in the except block: an error
        of httpx holds the request with the key in it, and would travel along."""
        try:
            reply = self._http.request(method, API_URL + path, timeout=_TIMEOUT, **request)
            data = reply.json()
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as error:
            words, sent = str(error), False
        except httpx.TransportError as error:
            words, sent = str(error) or type(error).__name__, True
        except ValueError:  # a page of a proxy instead of the API's answer
            return _refusal(reply, {}) if reply.is_error else ImageraError("The API's answer was cut off.", busy=True)
        else:
            if reply.is_success and isinstance(data, dict) and data.get("code") != "request_not_ready":
                return data
            return _refusal(reply, data if isinstance(data, dict) else {})
        return ImageraError(f"No answer from the Imagera API: {words}", refused=not sent, busy=True)


def _amount(value: Any) -> float | None:
    """A sum of money from an answer. Anything that is no plain number from 0 up counts as missing."""
    plain = isinstance(value, (int, float)) and not isinstance(value, bool)
    return float(value) if plain and 0 <= value < math.inf else None


def _price_range(model: dict[str, Any]) -> dict[str, float | None] | None:
    """Dollars a run costs at least and at most. ``to`` is None when the length of the user's file decides."""
    usd = (model.get("pricing") or {}).get("usd") or {}
    least = usd.get("min", usd.get("from"))
    return None if least is None else {"from": least, "to": usd.get("max")}


def _refusal(reply: httpx.Response, problem: dict[str, Any]) -> ImageraError:
    """The API's problem document as one sentence, with every wrong field named."""
    code, status = problem.get("code"), reply.status_code
    errors = [e for e in problem.get("errors") or [] if isinstance(e, dict)][:10]
    fields = [f"{e.get('path') or 'input'}: {e.get('message')}" for e in errors]
    words = [str(problem.get("detail") or problem.get("title") or f"HTTP {status}"), *fields]
    try:
        after = min(max(0.0, float(reply.headers["Retry-After"])), 30.0)
    except (KeyError, ValueError):  # missing, or a date
        after = None
    busy = problem.get("retryable")
    if not isinstance(busy, bool):
        busy = status in (202, 429) or (status >= 500 and status != 501)
    return ImageraError(
        " ".join(text[:_WORDS] for text in words),
        code,
        # A conflict means that the first submit is still open, so its run may be going.
        refused=code in _NOT_CHARGED or (400 <= status < 500 and code != "idempotency_conflict"),
        # A spending limit also answers 429, but it stays until the day or the month ends.
        busy=busy and code != "spend_limit_exceeded",
        after=after,
    )
