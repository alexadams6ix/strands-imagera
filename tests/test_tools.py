"""The tools against a stand-in for the API: no network, no key, no cost."""

import json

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
    answers = [conflict] * 11 + [httpx.Response(202, json={"request_id": "req_1", "status": "COMPLETED"})]

    def submit(request):
        if len(api.sent("/v1/queue/z-image")) == 1:
            raise httpx.ReadTimeout("The line dropped.")
        return answers.pop(0)

    api = FakeApi(submit=submit)
    answers.pop(0)  # the dropped line was the first of the twelve looks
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


def test_without_an_answer_the_price_stays_counted():
    def submit(request):
        raise httpx.ConnectError("no route")

    media = make(FakeApi(submit=submit))
    with pytest.raises(ImageraError, match="No answer"):
        media.generate_media(model="z-image", input=BOAT)
    assert media.spent_usd == 0.008


def test_a_long_run_hands_back_its_id():
    api = FakeApi(usd=0.5, held_usd=0.9, costs=[0.5, 0.5], statuses=["IN_PROGRESS"] * 9)
    media = make(api, wait_seconds=-1)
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
    answer = agent.tool.generate_media(model="z-image", input=BOAT)
    assert answer["status"] == "success"
    assert "https://files.example/boat.png" in answer["content"][0]["text"]
    media.budget_usd = 0
    refused = agent.tool.generate_media(model="z-image", input=BOAT)
    assert refused["status"] == "error"
    assert "budget is left" in refused["content"][0]["text"]
