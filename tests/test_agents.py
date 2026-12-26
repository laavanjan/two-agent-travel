"""Tests for the two agents. They need no API key: a fake model plays Gemini.

Everything else is real: the loop, the tools, the token check and A2A.
"""

from datetime import date, timedelta
from types import SimpleNamespace

import httpx
import pytest
from google.genai import types

import flight_agent
from agent_loop import MAX_STEPS, Tool, run_agent, user_message
from travel_agent import FlightAgentClient

TOKEN = "test-token"
DAY = (date.today() + timedelta(days=30)).isoformat()


class FakeGemini:
    """Gives back prepared replies, and remembers what it was sent."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []
        self.aio = SimpleNamespace(models=self)

    async def generate_content(self, model, contents, config):
        self.seen.append(list(contents))
        part = self.replies.pop(0)
        content = types.Content(role="model", parts=[part])
        return types.GenerateContentResponse(candidates=[types.Candidate(content=content)])


def say(text):
    return types.Part(text=text)


def call(name, **args):
    return types.Part(function_call=types.FunctionCall(id="1", name=name, args=args))


def search(**extra):
    return call("search_flights", from_airport="CMB", to_airport="DXB", day=DAY, **extra)


def connect(gemini, token=TOKEN):
    """A travel-side client talking to a real flight agent app, without a port."""
    http = httpx.AsyncClient(
        transport=httpx.ASGITransport(flight_agent.make_app(gemini, TOKEN)),
        headers={"Authorization": f"Bearer {token}"},
    )
    log = []
    return FlightAgentClient(http, show=log.append), log


# ---------- Search tool ----------


def test_search_uses_the_limits_and_sorts_by_price():
    flights = flight_agent.search_flights("CMB", "DXB", DAY, max_price_usd=400)
    assert [f["flight"] for f in flights] == ["DJ220", "SA101"]
    direct = flight_agent.search_flights("cmb", "dxb", DAY, 400, max_stops=0)
    assert [f["flight"] for f in direct] == ["SA101"]


@pytest.mark.parametrize(
    "inputs", [("Colombo", "DXB", DAY), ("CMB", "DXB", "2020-01-01"), ("CMB", "DXB", "soon")]
)
def test_search_rejects_bad_inputs(inputs):
    with pytest.raises(ValueError):
        flight_agent.search_flights(*inputs)


# ---------- Agent to agent ----------


async def test_task_is_sent_and_result_comes_back():
    client, log = connect(FakeGemini(search(max_price_usd=400), say("Two flights found.")))
    result = await client.ask("Flights CMB to DXB under $400")
    assert result["status"] == "done"
    assert result["answer"] == "Two flights found."
    assert [f["flight"] for f in result["flights"]] == ["DJ220", "SA101"]
    assert log[0].startswith("[found] Flight Agent")
    assert any("2 found" in line for line in log)


async def test_question_and_answer_stay_in_the_same_task():
    gemini = FakeGemini(
        call("ask_question", question="Which date?"), search(), say("Three flights.")
    )
    client, _ = connect(gemini)
    first = await client.ask("Flights from Colombo to Dubai")
    assert first == {"status": "question", "question": "Which date?"}

    second = await client.ask(DAY)
    assert second["status"] == "done"
    # The flight agent still remembers the first message.
    assert gemini.seen[1][0].parts[0].text == "Flights from Colombo to Dubai"
    assert gemini.seen[1][-1].parts[0].text == DAY


async def test_a_new_task_starts_with_no_memory():
    gemini = FakeGemini(say("First."), say("Second."))
    client, _ = connect(gemini)
    await client.ask("one")
    await client.ask("two")
    assert len(gemini.seen[1]) == 1


async def test_failure_does_not_leak_details():
    client, _ = connect(FakeGemini())  # No replies, so the model call crashes.
    result = await client.ask("hello")
    assert result == {"status": "failed", "reason": "The flight agent had a problem."}


async def test_wrong_token_is_blocked_before_the_model_runs():
    gemini = FakeGemini(say("secret"))
    client, _ = connect(gemini, token="wrong")
    result = await client.as_tool().run(message="hello")
    assert result == {"error": "Could not reach the flight agent."}
    assert gemini.seen == []


async def test_card_pointing_elsewhere_is_refused(monkeypatch):
    client, _ = connect(FakeGemini())
    monkeypatch.setattr("travel_agent.FLIGHT_AGENT_URL", "http://other.test/")
    with pytest.raises(ValueError, match="do not trust"):
        await client.ask("hello")


async def test_both_agents_together():
    flight = FakeGemini(search(max_stops=0, max_price_usd=400), say("SA101 is $385."))
    client, _ = connect(flight)
    travel = FakeGemini(
        call("ask_flight_agent", message=f"CMB to DXB, {DAY}, direct, under $400"),
        say("Take SA101 for $385."),
    )
    history = [user_message("Direct flight to Dubai under $400, please")]
    answer = await run_agent(travel, "test", history, [client.as_tool()])
    assert answer == "Take SA101 for $385."
    result = travel.seen[1][-1].parts[0].function_response.response
    assert [f["flight"] for f in result["flights"]] == ["SA101"]


# ---------- The loop ----------


async def test_wrong_tool_calls_go_back_to_the_model_as_errors():
    async def run(city):
        return {"ok": city}

    tool = Tool("t", "", {"type": "object"}, run)
    gemini = FakeGemini(call("missing"), call("t", wrong=1), say("done"))
    history = [user_message("hi")]
    assert await run_agent(gemini, "", history, [tool]) == "done"
    assert "no tool called" in history[2].parts[0].function_response.response["error"]
    assert "error" in history[4].parts[0].function_response.response


async def test_loop_stops_after_the_step_limit():
    gemini = FakeGemini(*[call("missing")] * (MAX_STEPS + 1))
    with pytest.raises(RuntimeError, match="did not finish"):
        await run_agent(gemini, "", [user_message("hi")], [])
    assert len(gemini.seen) == MAX_STEPS
