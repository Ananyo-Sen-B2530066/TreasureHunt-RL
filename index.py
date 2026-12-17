import csv
from datetime import datetime, timezone
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from dashboard.game import ROOT, TreasureHuntEnv, frame, guide, model_path, restore, snapshot, trained_action

app = FastAPI(title="Treasure Hunt")
app.mount("/ui", StaticFiles(directory=ROOT / "web"), name="ui")
app.mount("/sprites", StaticFiles(directory=ROOT / "env/assets"), name="sprites")

Level = Literal["easy", "medium", "hard"]
Mode = Literal["manual", "guide", "dqn"]
MAX_STEPS = 1000
Tile = Annotated[int, Field(ge=0, le=6)]
MapRow = Annotated[list[Tile], Field(max_length=30)]


class Start(BaseModel):
    level: Level
    mode: Mode


class TrapState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pos: tuple[int, int]
    remaining_moves: int = Field(ge=0, le=1000)


class RoundState(BaseModel):
    """The complete environment state needed to resume a round without server storage."""

    model_config = ConfigDict(extra="forbid")

    map: Annotated[list[MapRow], Field(max_length=30)]
    agent_pos: tuple[int, int]
    lifelines: int = Field(ge=-100, le=1000)
    score: int = Field(ge=-1_000_000, le=1_000_000)
    steps: int = Field(ge=0, le=MAX_STEPS)
    active_traps: Annotated[list[TrapState], Field(max_length=4)]
    wall_hit_count: int = Field(ge=0, le=100_000)
    last_min_distance: float | None = None
    final_treasure_pos: tuple[int, int] | None = None
    final_treasure_unlocked: bool
    visited_cells: Annotated[list[tuple[int, int]], Field(max_length=900)]


class Step(BaseModel):
    level: Level
    mode: Mode
    total: float = Field(ge=-1_000_000, le=1_000_000, allow_inf_nan=False)
    action: int | None = Field(default=None, ge=0, le=3)
    state: RoundState


def restored_env(level: Level, state: RoundState):
    """Validate a client-supplied snapshot against the level before using it."""
    try:
        env = restore(level, state.model_dump())
    except Exception as error:
        raise HTTPException(422, "Invalid round state.") from error

    if len(env.map) != env.rows or any(len(row) != env.cols for row in env.map):
        raise HTTPException(422, "Board dimensions do not match this difficulty.")
    if not (0 <= env.agent_pos[0] < env.rows and 0 <= env.agent_pos[1] < env.cols):
        raise HTTPException(422, "Agent position is outside the board.")
    if any(not (0 <= r < env.rows and 0 <= c < env.cols) for r, c in env.visited_cells):
        raise HTTPException(422, "Visited cells are outside the board.")
    if any(not (0 <= trap["pos"][0] < env.rows and 0 <= trap["pos"][1] < env.cols)
           for trap in env.active_traps):
        raise HTTPException(422, "Trap position is outside the board.")
    if env.final_treasure_pos is not None and not (
        0 <= env.final_treasure_pos[0] < env.rows and 0 <= env.final_treasure_pos[1] < env.cols
    ):
        raise HTTPException(422, "Final treasure position is outside the board.")
    return env


@app.get("/")
def home():
    return FileResponse(ROOT / "web/index.html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse(ROOT / "env/assets/agent.png", media_type="image/png")


@app.get("/api/health")
def health():
    return {"ok": True, "storage": "browser"}


@app.get("/api/models")
def models():
    return [level for level in ("easy", "medium", "hard") if model_path(level).is_file()]


@app.get("/api/training/{level}")
def training(level: Level, download: bool = False):
    path = ROOT / "analysis/logs" / f"dqn_training_{level}.csv"
    if download:
        return FileResponse(path, filename=path.name, media_type="text/csv")
    with path.open() as stream:
        return list(csv.DictReader(stream))


@app.post("/api/rounds", status_code=201)
def start(body: Start):
    """Create a fresh round. The client stores it; the server keeps no state."""
    if body.mode == "dqn" and not model_path(body.level).is_file():
        raise HTTPException(409, "No trained model for this difficulty.")

    env = TreasureHuntEnv(body.level, headless=True)
    env.reset()
    record = {
        "id": str(uuid4()),
        "level": body.level,
        "mode": body.mode,
        "created": datetime.now(timezone.utc).isoformat(),
        "step": 0,
        "total": 0,
        "reason": "",
    }
    return {**record, "frame": frame(env), "state": snapshot(env)}


@app.post("/api/rounds/step")
def step(body: Step):
    """Advance a supplied round state by one move without persisting anything."""
    if body.mode == "dqn" and not model_path(body.level).is_file():
        raise HTTPException(409, "No trained model for this difficulty.")

    env = restored_env(body.level, body.state)
    if env.steps >= MAX_STEPS:
        raise HTTPException(409, "Round has already ended.")

    if body.mode == "manual":
        if body.action is None:
            raise HTTPException(422, "Choose a direction.")
        action = body.action
    else:
        action = guide(env) if body.mode == "guide" else trained_action(env)

    _, reward, done, truncated, info = env.step(action)
    total = body.total + reward
    reason = info.get("reason", "Round complete") if done or truncated else ""
    if not reason and env.steps >= MAX_STEPS:
        reason = "Step limit reached"

    return {
        "frame": frame(env, action, reward, total, reason),
        "state": snapshot(env),
        "total": total,
        "reason": reason,
    }
