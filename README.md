# Two AI agents that talk to each other

A small demo in Python. A **travel agent** talks to you, and asks a **flight agent** for help. They send messages using **A2A** (Agent2Agent), an open standard for agent-to-agent communication. Both use **Gemini**.

The flight data is made up (`flights.json`). The agents can search flights but cannot book them.

```
You <--> Travel agent  <--- A2A messages --->  Flight agent --> search_flights
         travel_agent.py                       flight_agent.py    flights.json
```

## Run it

You need Python 3.10 or newer and a [Gemini API key](https://aistudio.google.com/apikey).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
```

Open `.env` and fill in the two values. Then use two terminals, with the virtual environment active in both:

```bash
python flight_agent.py           # terminal 1
python travel_agent.py           # terminal 2
```

Try: `Find me a flight from Colombo to Dubai under $400`

## What you will see

The lines in brackets are the messages between the agents. The exact words change, because the model writes them.

```
You: Find me a flight from Colombo to Dubai under $400
[found] Flight Agent: Searches flights by route, date, price and stops. Cannot book.
[travel -> flight] Flights from Colombo to Dubai, under $400
[flight: working]
[flight: input_required] Which date?

Travel agent: What date do you want to fly?

You: 5 January, direct only
[travel -> flight] The date is 2027-01-05. Direct flights only.
[flight: working]
[flight: working] Searched {'from_airport': 'CMB', 'to_airport': 'DXB', ...}: 1 found
[flight: completed]

Travel agent: I found one: Sample Air SA101, 10:00 to 13:05, $385. I cannot book it for you.
```

## How the agents communicate

| Step | What happens | Where in the code |
|---|---|---|
| 1. Find | The travel agent reads the flight agent's **Agent Card** | `FlightAgentClient.connect` |
| 2. Prove identity | It sends a shared token | `CheckToken` |
| 3. Send a task | It sends the goal, the details and the limits | `FlightAgentClient.ask` |
| 4. Work | The flight agent uses its own model and tools | `FlightAgent.execute` |
| 5. Ask or update | It can ask a question (`input_required`) in the same task | `ask_question` tool |
| 6. Return the result | It sends text and the raw flight data | `updater.add_artifact` |

## Files

- `agent_loop.py`: the **harness**. It runs the tools the model asks for, and repeats until there is an answer. Both agents use it.
- `flight_agent.py`: the flight agent, as an A2A server.
- `travel_agent.py`: the travel agent, as an A2A client with a chat.
- `flights.json`: the made-up flights. Every flight runs every day.
- `tests/`: tests that use a fake model, so they need no API key.

## Design choices

- **Few tools.** The travel agent has 1 tool and the flight agent has 2.
- **Facts come from code.** Flight data goes back as data next to the model's text, so prices can be checked.
- **Safety is in code, not only in the prompt.** Tool inputs are checked, requests need a token, the only data tool is read-only, and the loop stops after 6 steps.
- **No shared memory.** The flight agent knows only what it is sent. It remembers a task only while it waits for an answer.

Two agents are more than this small problem needs. One agent with `search_flights` would be faster and cheaper. The split makes sense when another team or company owns the flight agent, and here it shows how A2A works.

## Limits

This is a learning demo, not a production system. It runs on one computer over plain HTTP, uses one shared token, and keeps tasks in memory, so they are lost on restart. A real system would need HTTPS, a separate identity for each agent, a database for tasks, and rate limits.

## Run the tests

```bash
pip install -r requirements-dev.txt
pytest
```
