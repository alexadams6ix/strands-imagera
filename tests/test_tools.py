"""The tools against a stand-in for the API: no network, no key, no cost."""

import json
import threading
from types import SimpleNamespace

import httpx
import pytest
from strands import Agent
from strands.models.openai import OpenAIModel

import strands_imagera
from strands_imagera import ImageraError, ImageraTools

BOAT = {"prompt": "a paper boat"}


class FakeApi:
    """Answers like api.imagera.ai and keeps every request."""

    def __init__(self, *, usd=0.008, held_usd=None, costs=(), statuses=("COMPLETED",), submit=None):
        self.usd, self.held_usd, self.costs = usd, held_usd, list(costs)
        self.statuses, self.submit, self.seen = list(statuses), submit, []
        self.extras = {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        path = request.url.path
        if path == "/v1/models":
            models = [
                {"id": "unpriced", "name": "Unpriced"},
                {"id": "by-length", "name": "By length", "pricing": {"usd": {"from": 0.1}}},
                {"id": "z-image", "name": "Z-Image", "pricing": {"usd": {"min": 0.008, "max": 0.008}}},
            ]
            return httpx.Response(200, json={"data": models, "total": 3, "next_cursor": None})
        if path == "/v1/models/z-image":
            return httpx.Response(200, json={"id": "z-image", "name": "Z-Image", "input_schema": {"type": "object"}})
        if path.startswith("/v1/estimate/"):
            reserve = {"held_usd": self.held_usd} if self.held_usd else {}
            return httpx.Response(200, json={"usd": self.usd, "currency": "usd", **reserve})
        if path == "/v1/queue/z-image":
            if self.submit:
                return self.submit(request)
            return httpx.Response(202, json={"request_id": "req_1", "status": self.statuses.pop(0)})
        if path.endswith("/status"):
            return httpx.Response(200, json={"request_id": "req_1", "status": self.statuses.pop(0)})
        cost = {"cost": {"usd": self.costs.pop(0), "status": "settled"}} if self.costs else {}
        images = [{"url": "https://files.example/boat.png"}]
        return httpx.Response(200, json={"request_id": "req_1", "images": images, **self.extras, **cost})

    def sent(self, path):
        return [r for r in self.seen if r.url.path == path]


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(strands_imagera.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(strands_imagera, "_POLL_SECONDS", 0)


def make(api, **options):
    return ImageraTools("ima_sk_test_example", client=httpx.Client(transport=httpx.MockTransport(api)), **options)


def test_find_sends_the_filters_and_lists_the_cheapest_first():
    api = FakeApi()
    found = make(api).find_media_models(output="image", capability="text-to-image", search=" boat ")
    assert dict(api.seen[0].url.params) == {"output_type": "image", "capability": "text-to-image", "q": "boat"}
    assert [m["model"] for m in found["models"]] == ["z-image", "by-length", "unpriced"]
    assert [m["usd"] for m in found["models"]] == [{"from": 0.008, "to": 0.008}, {"from": 0.1, "to": None}, None]
    assert found["total"] == 3
    assert len(make(api).find_media_models(output="image", limit=1)["models"]) == 1


def test_a_run_is_priced_then_submitted_once_with_a_key():
    api = FakeApi(statuses=["IN_PROGRESS", "IN_PROGRESS", "COMPLETED"])
    media = make(api)
    result = media.generate_media(model="z-image", input=BOAT)
    assert result["files"] == [{"kind": "image", "url": "https://files.example/boat.png"}]
    assert result["usd"] == media.spent_usd == 0.008
    (submit,) = api.sent("/v1/queue/z-image")
    assert json.loads(submit.content) == BOAT
    assert submit.headers["Idempotency-Key"]
    assert submit.headers["Prefer"].startswith("wait=")
    assert submit.headers["Authorization"] == "Key ima_sk_test_example"


def test_a_submit_whose_line_dropped_is_found_again_and_stays_counted():
    conflict = httpx.Response(409, json={"detail": "Still open.", "code": "idempotency_conflict"})
    answers = [conflict] * 13 + [httpx.Response(202, json={"request_id": "req_1", "status": "COMPLETED"})]

    def submit(request):
        if len(api.sent("/v1/queue/z-image")) == 1:
            raise httpx.ReadTimeout("The line dropped.")
        return answers.pop(0)

    api = FakeApi(submit=submit)
    media = make(api)
    assert media.generate_media(model="z-image", input=BOAT)["files"]
    assert len({r.headers["Idempotency-Key"] for r in api.sent("/v1/queue/z-image")}) == 1
    assert media.spent_usd == 0.008

    media = make(FakeApi(submit=lambda request: conflict))
    with pytest.raises(ImageraError, match="Still open."):
        media.generate_media(model="z-image", input=BOAT)
    assert media.spent_usd == 0.008  # the run may be going, so its price stays counted


def test_a_spending_limit_is_not_asked_again():
    limit = httpx.Response(429, json={"detail": "Past your limit.", "code": "spend_limit_exceeded"})
    api = FakeApi(submit=lambda request: limit)
    media = make(api)
    with pytest.raises(ImageraError, match="Past your limit."):
        media.generate_media(model="z-image", input=BOAT)
    assert len(api.sent("/v1/queue/z-image")) == 1 and media.spent_usd == 0


def test_files_beside_the_result_are_handed_on():
    api = FakeApi()
    api.extras = {"extras": {"last_frame": {"url": "https://files.example/last.png"}}}
    files = make(api).generate_media(model="z-image", input=BOAT)["files"]
    assert files == [
        {"kind": "image", "url": "https://files.example/boat.png"},
        {"kind": "last_frame", "url": "https://files.example/last.png"},
    ]


def test_a_run_past_the_budget_is_never_submitted():
    api = FakeApi(usd=0.4)
    media = make(api, budget_usd=1.0)
    for _ in range(2):
        api.statuses = ["COMPLETED"]
        media.generate_media(model="z-image", input=BOAT)
    with pytest.raises(ImageraError, match=r"costs \$0\.4000 and \$0\.2000 of the \$1\.00 budget is left"):
        media.generate_media(model="z-image", input=BOAT)
    assert len(api.sent("/v1/queue/z-image")) == 2


def test_the_budget_holds_the_price_of_a_backup_server():
    api = FakeApi(usd=0.25, held_usd=0.4, costs=[0.25, 0.4])
    media = make(api, budget_usd=0.3)
    with pytest.raises(
        ImageraError, match=r"costs \$0\.2500, up to \$0\.4000 if a backup server has to finish it, and"
    ):
        media.generate_media(model="z-image", input=BOAT)
    assert not api.sent("/v1/queue/z-image")
    media.budget_usd = 1.0
    assert media.generate_media(model="z-image", input=BOAT)["usd"] == media.spent_usd == 0.25
    api.statuses = ["COMPLETED"]
    assert media.generate_media(model="z-image", input=BOAT)["usd"] == 0.4
    assert media.spent_usd == pytest.approx(0.65)


def test_a_failed_run_gives_its_share_back():
    media = make(FakeApi(statuses=["IN_QUEUE", "FAILED"]))
    with pytest.raises(ImageraError, match="was not charged"):
        media.generate_media(model="z-image", input=BOAT)
    assert media.spent_usd == 0


def test_wrong_inputs_are_named_and_cost_nothing():
    problem = {
        "detail": "One or more parameters were rejected.",
        "code": "invalid_request",
        "errors": [{"path": "/size", "rule": "enum", "message": "Not one of 1K, 2K."}],
    }
    media = make(FakeApi(submit=lambda request: httpx.Response(422, json=problem)))
    with pytest.raises(ImageraError, match="/size: Not one of 1K, 2K.") as refused:
        media.generate_media(model="z-image", input=BOAT)
    assert refused.value.code == "invalid_request"
    assert media.spent_usd == 0


def test_a_lost_submit_is_repeated_with_the_same_key():
    lost = []

    def submit(request):
        lost.append(request.headers["Idempotency-Key"])
        if len(lost) == 1:
            raise httpx.ReadError("connection reset")
        return httpx.Response(202, json={"request_id": "req_1", "status": "COMPLETED"})

    media = make(FakeApi(submit=submit))
    assert media.generate_media(model="z-image", input=BOAT)["status"] == "COMPLETED"
    assert len(lost) == 2 and lost[0] == lost[1]
    assert media.spent_usd == 0.008


def test_a_start_without_an_answer_is_picked_up_by_the_same_call_and_paid_once():
    answers = [httpx.ReadError("reset")] * 3 + [httpx.Response(429, json={"title": "Too many", "code": "x"})] * 3
    api = FakeApi(costs=[0.007])

    def submit(request):
        answer = answers.pop(0) if answers else httpx.Response(202, json={"request_id": "req_1", "status": "COMPLETED"})
        if isinstance(answer, Exception):
            raise answer
        return answer

    api.submit = submit
    media = make(api, budget_usd=0.01)
    with pytest.raises(ImageraError, match="exactly the same one"):
        media.generate_media(model="z-image", input=BOAT)
    assert media.spent_usd == 0.008
    with pytest.raises(ImageraError, match="budget is left"):
        media.generate_media(model="z-image", input={"prompt": "another boat"})
    with pytest.raises(ImageraError, match="Too many .*exactly the same one"):  # says nothing about the first try
        media.generate_media(model="z-image", input=BOAT)
    assert media.spent_usd == 0.008
    assert media.generate_media(model="z-image", input=BOAT)["files"]
    assert media.spent_usd == 0.007
    assert len({r.headers["Idempotency-Key"] for r in api.sent("/v1/queue/z-image")}) == 1
    assert len(api.sent("/v1/estimate/z-image")) == 2


def test_a_start_that_never_left_gives_its_share_back():
    def submit(request):
        raise httpx.ConnectError("no route")

    media = make(FakeApi(submit=submit))
    with pytest.raises(ImageraError, match="No answer.*no route$"):
        media.generate_media(model="z-image", input=BOAT)
    assert media.spent_usd == 0


@pytest.mark.parametrize("code, spent", [("price_unavailable", 0), ("provider_error", 0), ("internal_error", 0.008)])
def test_only_an_unclear_refusal_stays_counted(code, spent):
    media = make(FakeApi(submit=lambda request: httpx.Response(503, json={"title": "No.", "code": code})))
    with pytest.raises(ImageraError):
        media.generate_media(model="z-image", input=BOAT)
    assert media.spent_usd == spent


def test_dropped_lines_and_conflicts_are_counted_apart():
    conflict = httpx.Response(409, json={"title": "Open.", "code": "idempotency_conflict"})
    answers = ["drop", conflict, conflict, conflict, "drop", conflict]

    def submit(request):
        answer = answers.pop(0) if answers else httpx.Response(202, json={"request_id": "req_1", "status": "COMPLETED"})
        if answer == "drop":
            raise httpx.ReadTimeout("dropped")
        return answer

    assert make(FakeApi(submit=submit)).generate_media(model="z-image", input=BOAT)["files"]


@pytest.mark.parametrize("trouble", ["/status", "/req_1"])
def test_trouble_after_the_start_hands_back_the_id(trouble):
    api = FakeApi(statuses=["IN_PROGRESS", "COMPLETED"])
    media = make(lambda request: httpx.Response(500) if request.url.path.endswith(trouble) else api(request))
    pending = media.generate_media(model="z-image", input=BOAT)
    assert pending["request_id"] == "req_1" and "Do not start the run again" in pending["next"]
    assert media.spent_usd == 0.008
    media._http = httpx.Client(transport=httpx.MockTransport(api))
    api.statuses = ["COMPLETED"]
    assert media.get_media_run(request_id="req_1")["files"]


def test_a_result_that_is_not_ready_is_no_empty_result():
    late = httpx.Response(202, json={"title": "Not ready", "status": 202, "code": "request_not_ready"})
    api = FakeApi()
    media = make(lambda request: late if request.url.path.endswith("/req_1") else api(request))
    pending = media.generate_media(model="z-image", input=BOAT)
    assert "files" not in pending and pending["request_id"] == "req_1"
    assert media.spent_usd == 0.008


def test_a_run_that_finishes_at_once_is_not_asked_for_again():
    done = {
        "request_id": "req_1",
        "status": "COMPLETED",
        "images": [{"url": "https://files.example/boat.png"}, None, {}],
        "cost": {"usd": 0.005},
    }
    api = FakeApi(submit=lambda request: httpx.Response(200, json=done))
    media = make(api)
    result = media.generate_media(model="z-image", input=BOAT)
    assert result["files"] == [{"kind": "image", "url": "https://files.example/boat.png"}]
    assert media.spent_usd == 0.005 and len(api.seen) == 2


def test_a_price_that_rose_is_held_and_stays_when_no_cost_is_named():
    cost = {"usd": 0.2, "held_usd": 0.9, "status": "held"}
    answer = {"request_id": "req_1", "status": "IN_PROGRESS", "cost": cost}
    api = FakeApi(usd=0.2, statuses=["COMPLETED"], submit=lambda request: httpx.Response(202, json=answer))
    media = make(api)
    assert media.generate_media(model="z-image", input=BOAT)["usd"] == 0.2
    assert media.spent_usd == pytest.approx(0.9)


@pytest.mark.parametrize("usd", ["NaN", "-1", "Infinity", "null", "true", '"0.1"'])
def test_a_price_that_is_no_price_starts_nothing(usd):
    api = FakeApi()
    odd = httpx.Response(200, content=f'{{"usd": {usd}}}')
    media = make(lambda request: odd if "/estimate/" in request.url.path else api(request))
    with pytest.raises(ImageraError, match="Nothing was started"):
        media.generate_media(model="z-image", input=BOAT)
    assert not api.seen and media.spent_usd == 0


def test_a_budget_that_is_no_number_starts_nothing():
    with pytest.raises(ValueError):
        make(FakeApi(), budget_usd=float("nan"))
    api = FakeApi()
    media = make(api)
    media.budget_usd = float("nan")
    with pytest.raises(ImageraError, match="Nothing was started"):
        media.generate_media(model="z-image", input=BOAT)
    assert not api.sent("/v1/queue/z-image")


def test_a_cancelled_agent_starts_nothing_and_does_not_wait():
    stop = threading.Event()
    context = SimpleNamespace(cancel_signal=stop)
    api = FakeApi(statuses=["IN_PROGRESS"] * 3)

    def cancel_after_two_looks(request):
        if len(api.statuses) == 1:
            stop.set()
        return api(request)

    media = make(cancel_after_two_looks)
    pending = media.generate_media(model="z-image", input=BOAT, tool_context=context)
    assert pending["status"] == "IN_PROGRESS" and media.spent_usd == 0.008
    with pytest.raises(ImageraError, match="Cancelled"):
        media.generate_media(model="z-image", input=BOAT, tool_context=context)
    assert len(api.sent("/v1/queue/z-image")) == 1


@pytest.mark.parametrize("seconds, asked", [(600, "wait=50"), (5, "wait=5"), (0, None)])
def test_a_submit_is_held_no_longer_than_the_agent_waits(seconds, asked):
    api = FakeApi()
    make(api, wait_seconds=seconds).generate_media(model="z-image", input=BOAT)
    (submit,) = api.sent("/v1/queue/z-image")
    assert submit.headers.get("Prefer") == asked
    assert submit.extensions["timeout"]["read"] > 50


def test_the_reason_of_a_failed_run_is_told():
    why = {"code": "content_policy", "message": "The picture was refused." + "!" * 9000}
    failed = {"request_id": "req_1", "status": "FAILED", "error": why}
    media = make(FakeApi(submit=lambda request: httpx.Response(202, json=failed)))
    with pytest.raises(ImageraError, match="not charged. The picture was refused.*content_policy") as told:
        media.generate_media(model="z-image", input=BOAT)
    assert len(str(told.value)) < 1000 and media.spent_usd == 0


def test_no_error_carries_the_key():
    def submit(request):
        raise httpx.ReadTimeout("dropped", request=request)

    with pytest.raises(ImageraError) as raised:
        make(FakeApi(submit=submit)).generate_media(model="z-image", input=BOAT)
    error = raised.value
    while error:
        assert not isinstance(error, httpx.HTTPError)
        error = error.__cause__ or error.__context__


@pytest.mark.parametrize(
    "body, headers", [("[]", {}), ("null", {}), ("<html>", {"Retry-After": "Tue, 29 Dec 2026 08:00:00 GMT"})]
)
def test_an_odd_refusal_is_still_a_refusal(body, headers):
    media = make(FakeApi(submit=lambda request: httpx.Response(429, content=body, headers=headers)))
    with pytest.raises(ImageraError, match="HTTP 429"):
        media.generate_media(model="z-image", input=BOAT)
    assert media.spent_usd == 0


def test_a_long_run_hands_back_its_id():
    api = FakeApi(usd=0.5, held_usd=0.9, costs=[0.5, 0.5], statuses=["IN_PROGRESS"] * 9)
    media = make(api, wait_seconds=0)
    pending = media.generate_media(model="z-image", input=BOAT)
    assert pending["status"] == "IN_PROGRESS" and pending["request_id"] == "req_1"
    assert media.get_media_run(request_id="req_1") == {"status": "IN_PROGRESS", "request_id": "req_1"}
    assert media.spent_usd == 0.9
    for _ in range(2):  # the second look must not count anything again
        api.statuses = ["COMPLETED"]
        assert media.get_media_run(request_id="req_1")["files"][0]["kind"] == "image"
        assert media.spent_usd == 0.5


def test_no_key_is_said_at_once(monkeypatch):
    monkeypatch.delenv("IMAGERA_API_KEY", raising=False)
    with pytest.raises(ValueError, match="platform.imagera.ai/keys"):
        ImageraTools()


def test_an_empty_key_is_never_replaced_by_the_one_of_the_environment(monkeypatch):
    monkeypatch.setenv("IMAGERA_API_KEY", "ima_sk_test_" + "0" * 64)
    with pytest.raises(ValueError, match="platform.imagera.ai/keys"):
        ImageraTools(api_key="")


def test_an_agent_sees_four_tools_and_can_call_them():
    media = make(FakeApi())
    model = OpenAIModel(client_args={"api_key": "unused"}, model_id="unused")
    agent = Agent(model=model, tools=media.tools, callback_handler=None)
    assert sorted(agent.tool_names) == [
        "describe_media_model",
        "find_media_models",
        "generate_media",
        "get_media_run",
    ]
    schema = media.generate_media.tool_spec["inputSchema"]["json"]
    assert sorted(schema["properties"]) == sorted(schema["required"]) == ["input", "model"]
    answer = agent.tool.generate_media(model="z-image", input=BOAT)
    assert answer["status"] == "success"
    assert "https://files.example/boat.png" in answer["content"][0]["text"]
    media.budget_usd = 0
    refused = agent.tool.generate_media(model="z-image", input=BOAT)
    assert refused["status"] == "error"
    assert "budget is left" in refused["content"][0]["text"]
