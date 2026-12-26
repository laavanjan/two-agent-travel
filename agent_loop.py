"""The harness: the loop around the AI model. Both agents use this file.

The model only ASKS for a tool. This code runs the tool, gives the result
back to the model, and repeats until the model has a final answer.
"""

import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from google.genai import types

MAX_STEPS = 6  # Stops an agent that would otherwise loop forever.


@dataclass
class Tool:
    name: str
    description: str  # The model reads this to decide when to use the tool.
    parameters: dict  # JSON Schema for the inputs.
    run: Callable[..., Awaitable[dict]]


class NeedInput(Exception):
    """A tool raises this when the agent must stop and ask a question."""


def user_message(text: str) -> types.Content:
    return types.Content(role="user", parts=[types.Part(text=text)])


async def run_agent(gemini, instructions: str, history: list, tools: list[Tool]) -> str:
    """Run one agent until it gives a final answer. Adds each step to `history`."""
    by_name = {tool.name: tool for tool in tools}
    config = types.GenerateContentConfig(
        system_instruction=instructions,
        tools=[
            types.Tool(
                function_declarations=[
                    types.FunctionDeclaration(
                        name=tool.name,
                        description=tool.description,
                        parameters_json_schema=tool.parameters,
                    )
                    for tool in tools
                ]
            )
        ],
    )

    for _ in range(MAX_STEPS):
        reply = await gemini.aio.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
            contents=history,
            config=config,
        )
        content = reply.candidates[0].content if reply.candidates else None
        if not content or not content.parts:
            raise RuntimeError("Gemini returned an empty reply.")
        history.append(content)

        calls = [part.function_call for part in content.parts if part.function_call]
        if not calls:
            return "".join(p.text for p in content.parts if p.text and not p.thought)

        results, question = [], None
        for call in calls:
            try:
                result = await _run_tool(by_name, call)
            except NeedInput as need:
                question = need
                result = {"output": "Question sent. Wait for the answer."}
            results.append(
                types.Part(
                    function_response=types.FunctionResponse(
                        id=call.id, name=call.name, response=result
                    )
                )
            )
        history.append(types.Content(role="user", parts=results))
        if question:
            raise question

    raise RuntimeError(f"The agent did not finish in {MAX_STEPS} steps.")


async def _run_tool(by_name: dict[str, Tool], call) -> dict:
    """Run one tool. Mistakes go back to the model as text, so it can fix them."""
    tool = by_name.get(call.name)
    if tool is None:
        return {"error": f"There is no tool called {call.name}."}
    try:
        return await tool.run(**(call.args or {}))
    except (TypeError, ValueError) as error:
        return {"error": str(error)}
