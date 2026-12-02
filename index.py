import csv
import io
from datetime import datetime, timezone
from typing import Annotated, Literal
from uuid import UUID, uuid4

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import select

from dashboard.game import ROOT, TreasureHuntEnv, frame, guide, model_path, restore, snapshot, trained_action
from dashboard.store import database, frames, rounds

app = FastAPI(title="Treasure Hunt")
app.mount("/ui", StaticFiles(directory=ROOT / "web"), name="ui")
app.mount("/sprites", StaticFiles(directory=ROOT / "env/assets"), name="sprites")
Level = Literal["easy", "medium", "hard"]
Mode = Literal["manual", "guide", "dqn"]
Owner = Annotated[UUID, Header(alias="X-Player-Key")]


class Start(BaseModel):
    level: Level
    mode: Mode


class Move(BaseModel):
    step: int = Field(ge=0)
    action: int | None = Field(default=None, ge=0, le=3)


@app.get("/")
def home():
    return FileResponse(ROOT / "web/index.html")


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
def start(body: Start, owner: Owner):
    if body.mode == "dqn" and not model_path(body.level).is_file():
        raise HTTPException(409, "No trained model for this difficulty.")
    env = TreasureHuntEnv(body.level, headless=True)
    env.reset()
    record = dict(id=str(uuid4()), level=body.level, mode=body.mode,
                  created=datetime.now(timezone.utc).isoformat(), step=0)
    initial = frame(env)
    with database().begin() as conn:
        conn.execute(rounds.insert().values(**record, owner=str(owner), total=0,
                                            reason="", state=snapshot(env)))
        conn.execute(frames.insert().values(round_id=record["id"], step=0, data=initial))
    return {**record, "frame": initial}


@app.get("/api/rounds")
def records(owner: Owner, offset: Annotated[int, Query(ge=0)] = 0):
    c = rounds.c
    query = (select(c.id, c.level, c.mode, c.created, c.step, c.total, c.reason)
             .where(c.owner == str(owner)).order_by(c.created.desc()).limit(30).offset(offset))
    with database().connect() as conn:
        return [dict(row) for row in conn.execute(query).mappings()]


def owned(conn, rid, owner):
    row = conn.execute(rounds.select().where(
        rounds.c.id == str(rid), rounds.c.owner == str(owner))).mappings().first()
    if row is None:
        raise HTTPException(404, "Round not found for this browser.")
    return row


@app.get("/api/rounds/{rid}")
def view(rid: UUID, owner: Owner, step: Annotated[int | None, Query(ge=0)] = None):
    with database().connect() as conn:
        row = owned(conn, rid, owner)
        data = conn.scalar(select(frames.c.data).where(
            frames.c.round_id == str(rid), frames.c.step == (row["step"] if step is None else step)))
        if data is None:
            raise HTTPException(404, "Frame not recorded.")
        return {**{k: row[k] for k in ("id", "level", "mode", "created", "step")}, "frame": data}


@app.post("/api/rounds/{rid}/moves")
def move(rid: UUID, owner: Owner, body: Move):
    with database().begin() as conn:
        row = owned(conn, rid, owner)
        if row["reason"] or row["step"] != body.step:
            raise HTTPException(409, "Round has advanced or ended.")
        env = restore(row["level"], row["state"])
        if row["mode"] == "manual":
            if body.action is None:
                raise HTTPException(422, "Choose a direction.")
            action = body.action
        else:
            action = guide(env) if row["mode"] == "guide" else trained_action(env)
        _, reward, done, truncated, info = env.step(action)
        total = row["total"] + reward
        reason = info.get("reason", "Round complete") if done or truncated else ""
        if not reason and env.steps >= 1000:
            reason = "Step limit reached"
        data = frame(env, action, reward, total, reason)
        update = rounds.update().where(rounds.c.id == str(rid), rounds.c.step == body.step)
        result = conn.execute(update.values(step=env.steps, total=total, reason=reason, state=snapshot(env)))
        if result.rowcount != 1:
            raise HTTPException(409, "Another move was already recorded.")
        conn.execute(frames.insert().values(round_id=str(rid), step=env.steps, data=data))
    return data


@app.get("/api/rounds/{rid}/csv")
def export(rid: UUID, owner: Owner):
    out = io.StringIO()
    fields = ("step", "action", "position", "reward", "total", "score", "lives", "remaining", "hint", "reason")
    writer = csv.writer(out)
    writer.writerow(("round_id", "level", "mode", *fields))
    with database().connect() as conn:
        row = owned(conn, rid, owner)
        query = select(frames.c.data).where(frames.c.round_id == str(rid)).order_by(frames.c.step)
        for data in conn.scalars(query):
            writer.writerow((rid, row["level"], row["mode"], *(data[k] for k in fields)))
    return Response(out.getvalue(), media_type="text/csv", headers={
        "Content-Disposition": f'attachment; filename="round-{rid}.csv"'})
