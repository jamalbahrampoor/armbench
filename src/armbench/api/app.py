"""HTTP API for the agent: send an instruction, get back what happened.

Run it locally:
    uvicorn armbench.api.app:app --reload
then open http://127.0.0.1:8000/docs for an interactive page where you can try it.

Design choices (the interview version):
  - The task endpoint is a plain `def`, not `async def`. The agent and PyBullet BLOCK
    for several seconds. FastAPI runs plain `def` endpoints in a worker thread, so one
    slow request doesn't freeze the server. A blocking `async def` would freeze it.
  - Every request gets its OWN fresh sim (from the world factory), so two requests
    never share robot state.
  - The Claude client and the world come from FastAPI dependencies (`get_client`,
    `get_world`). Tests swap in FakeClient and StubSim, exactly like run_agent and
    the eval runner: the API is tested without spending a cent.
  - Requests are validated by Pydantic BEFORE anything runs: an empty instruction or
    an unknown model never reaches the robot and never costs money.
"""

import os
from typing import Annotated

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from armbench.agent import AgentRun, run_agent
from armbench.agent.loop import DEFAULT_MODEL, LLMClient
from armbench.domain import WorldState
from armbench.evals.pricing import PRICES, cost_usd
from armbench.evals.runner import WorldFactory, real_world

load_dotenv()  # reads ANTHROPIC_API_KEY from .env when running locally

app = FastAPI(
    title="ArmBench",
    description="Command a simulated robot arm in plain language. Claude plans, the sim acts.",
    version="0.1.0",
)


# ---------- request and response formats ----------


class TaskRequest(BaseModel):
    instruction: str = Field(
        min_length=1, max_length=500, examples=["put the red cube on the left side"]
    )
    seed: int = Field(default=0, ge=0, le=10_000, description="Where the cube starts")
    model: str = Field(default=DEFAULT_MODEL, description="A model listed in pricing.py")

    @field_validator("model")
    @classmethod
    def model_must_be_known(cls, value: str) -> str:
        if value not in PRICES:
            raise ValueError(f"unknown model {value!r}; choose one of {sorted(PRICES)}")
        return value


class TaskResponse(BaseModel):
    seed: int  # echoed back so the run can be replayed: python -m armbench.replay
    completed: bool  # Claude ended the run itself (not stopped by budget or safety)
    run: AgentRun  # what the agent did: stop reason, every tool call, tokens
    final_state: WorldState  # ground truth after the run, from the sim
    cost_usd: float | None


# ---------- dependencies (tests replace these) ----------


def get_client() -> LLMClient:
    """The real Claude client. Fails clearly if the server has no API key."""
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise HTTPException(status_code=503, detail="ANTHROPIC_API_KEY is not set on the server")
    from anthropic import Anthropic

    return Anthropic()


def get_world() -> WorldFactory:
    """The real world: a headless PyBullet sim, fresh for every request."""
    return real_world


# ---------- endpoints ----------


@app.get("/health")
def health() -> dict[str, str]:
    """Is the server up? Used by Docker and cloud platforms to check the service."""
    return {"status": "ok"}


@app.post("/tasks")
def create_task(
    request: TaskRequest,
    client: Annotated[LLMClient, Depends(get_client)],
    world: Annotated[WorldFactory, Depends(get_world)],
) -> TaskResponse:
    """Run one instruction on a fresh robot world and return what happened."""
    with world(request.seed) as sim:
        try:
            run = run_agent(request.instruction, sim, client, model=request.model)
        except Exception as e:  # noqa: BLE001  (e.g. the Claude API is down)
            raise HTTPException(
                status_code=502, detail=f"agent failed: {type(e).__name__}: {e}"
            ) from e
        final_state = sim.get_state()

    return TaskResponse(
        seed=request.seed,
        completed=run.completed,
        run=run,
        final_state=final_state,
        cost_usd=cost_usd(request.model, run.input_tokens, run.output_tokens),
    )
