"""Agent 2: the flight agent. It is a small web server that speaks A2A.

Start it with:  python flight_agent.py
"""

import hmac
import json
import logging
import os
from datetime import date
from pathlib import Path

import uvicorn
from a2a.helpers import new_data_part, new_task_from_user_message, new_text_part
from a2a.server.agent_execution import AgentExecutor
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    HTTPAuthSecurityScheme,
    SecurityRequirement,
    SecurityScheme,
    StringList,
)
from a2a.utils.constants import AGENT_CARD_WELL_KNOWN_PATH
from dotenv import load_dotenv
from google import genai
from starlette.applications import Starlette
from starlette.responses import JSONResponse

from agent_loop import NeedInput, Tool, run_agent, user_message

HOST, PORT = "127.0.0.1", 9001
URL = f"http://{HOST}:{PORT}/"
FLIGHTS = json.loads((Path(__file__).parent / "flights.json").read_text())

INSTRUCTIONS = """You are a flight agent. Another agent sends you requests.
Today is {today}.
- Use search_flights to find flights. Never invent flights, prices or times.
- You need a from city, a to city and a date. If one is missing, use ask_question.
- Turn city names into 3-letter airport codes yourself, like Colombo = CMB.
- If nothing matches, say so and say which limit (price or stops) caused it.
- You can only search. You cannot book, so never say that you booked a flight.
- Reply in a few short lines."""


# ---------- The tools ----------


def search_flights(from_airport, to_airport, day, max_price_usd=None, max_stops=None):
    """Find flights. The code checks every input, because a model can be wrong."""
    for code in (from_airport, to_airport):
        if not (isinstance(code, str) and len(code) == 3 and code.isalpha()):
            raise ValueError(f"{code!r} is not a 3-letter airport code.")
    if date.fromisoformat(day) < date.today():
        raise ValueError(f"{day} is in the past.")

    matches = [
        flight
        for flight in FLIGHTS
        if flight["from"] == from_airport.upper()
        and flight["to"] == to_airport.upper()
        and (max_price_usd is None or flight["price_usd"] <= max_price_usd)
        and (max_stops is None or flight["stops"] <= max_stops)
    ]
    matches.sort(key=lambda flight: flight["price_usd"])
    return [{"date": day, **flight} for flight in matches]


def make_tools(updater: TaskUpdater, found: list) -> list[Tool]:
    async def search(**inputs):
        flights = search_flights(**inputs)
        await updater.start_work(
            updater.new_agent_message(
                [new_text_part(f"Searched {inputs}: {len(flights)} found")]
            )
        )
        found[:] = flights
        return {"flights": flights}

    async def ask_question(question: str):
        raise NeedInput(question)

    return [
        Tool(
            name="search_flights",
            description="Search flights for one route on one day. Read only.",
            parameters={
                "type": "object",
                "properties": {
                    "from_airport": {"type": "string", "description": "Like CMB"},
                    "to_airport": {"type": "string", "description": "Like DXB"},
                    "day": {"type": "string", "description": "YYYY-MM-DD"},
                    "max_price_usd": {"type": "number"},
                    "max_stops": {"type": "integer", "description": "0 = direct only"},
                },
                "required": ["from_airport", "to_airport", "day"],
            },
            run=search,
        ),
        Tool(
            name="ask_question",
            description="Ask the other agent for a missing detail. "
            "Use only when you cannot search without it.",
            parameters={
                "type": "object",
                "properties": {"question": {"type": "string"}},
                "required": ["question"],
            },
            run=ask_question,
        ),
    ]


# ---------- The A2A part ----------


class FlightAgent(AgentExecutor):
    def __init__(self, gemini):
        self.gemini = gemini
        self.waiting = {}  # Task id -> history, for tasks waiting on an answer.

    async def execute(self, context, event_queue):
        """A2A calls this each time another agent sends us a message."""
        if context.current_task is None:
            await event_queue.enqueue_event(new_task_from_user_message(context.message))
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        await updater.start_work()

        def say(text):
            return updater.new_agent_message([new_text_part(text)])

        history = self.waiting.pop(context.task_id, [])
        history.append(user_message(context.get_user_input()))
        found = []  # The last search result, straight from the data.
        try:
            answer = await run_agent(
                self.gemini,
                INSTRUCTIONS.format(today=date.today().isoformat()),
                history,
                make_tools(updater, found),
            )
        except NeedInput as question:
            self.waiting[context.task_id] = history
            await updater.requires_input(say(str(question)))
            return
        except Exception:
            # The details stay in our log. The other agent gets a safe message.
            logging.exception("Task failed")
            await updater.failed(say("The flight agent had a problem."))
            return

        # Send the text AND the raw data, so prices do not depend on the model.
        await updater.add_artifact(
            [new_text_part(answer), new_data_part({"flights": found})], name="flights"
        )
        await updater.complete()

    async def cancel(self, context, event_queue):
        self.waiting.pop(context.task_id, None)
        await TaskUpdater(event_queue, context.task_id, context.context_id).cancel()


# The Agent Card: a "business card" that other agents read first.
CARD = AgentCard(
    name="Flight Agent",
    description="Searches flights by route, date, price and stops. Cannot book.",
    version="1.0.0",
    supported_interfaces=[
        AgentInterface(url=URL, protocol_binding="JSONRPC", protocol_version="1.0")
    ],
    capabilities=AgentCapabilities(streaming=True),
    default_input_modes=["text/plain"],
    default_output_modes=["text/plain", "application/json"],
    skills=[
        AgentSkill(
            id="search_flights",
            name="Search flights",
            description="Finds flights for one route on one day.",
            tags=["travel", "flights"],
            examples=["Flights from Colombo to Dubai on 5 January under $400"],
        )
    ],
    security_schemes={
        "token": SecurityScheme(
            http_auth_security_scheme=HTTPAuthSecurityScheme(scheme="bearer")
        )
    },
    security_requirements=[SecurityRequirement(schemes={"token": StringList()})],
)


class CheckToken:
    """Blocks every request without the shared token. Only the card is public."""

    def __init__(self, app, token: str):
        self.app = app
        self.expected = f"Bearer {token}".encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"] != AGENT_CARD_WELL_KNOWN_PATH:
            sent = dict(scope["headers"]).get(b"authorization", b"")
            if not hmac.compare_digest(sent, self.expected):
                response = JSONResponse({"error": "Wrong or missing token"}, 401)
                return await response(scope, receive, send)
        await self.app(scope, receive, send)


def make_app(gemini, token: str):
    handler = DefaultRequestHandler(
        agent_executor=FlightAgent(gemini),
        task_store=InMemoryTaskStore(),
        agent_card=CARD,
    )
    routes = create_agent_card_routes(CARD) + create_jsonrpc_routes(handler, "/")
    return CheckToken(Starlette(routes=routes), token)


if __name__ == "__main__":
    load_dotenv()
    for name in ("GEMINI_API_KEY", "FLIGHT_AGENT_TOKEN"):
        if not os.getenv(name):
            raise SystemExit(f"{name} is missing. Add it to your .env file.")
    print(f"Flight agent is ready. Its card: {URL.rstrip('/')}{AGENT_CARD_WELL_KNOWN_PATH}")
    uvicorn.run(
        make_app(genai.Client(), os.environ["FLIGHT_AGENT_TOKEN"]),
        host=HOST,
        port=PORT,
        log_level="warning",
    )
