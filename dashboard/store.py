import os
from functools import lru_cache

from fastapi import HTTPException
from sqlalchemy import (
    JSON, Column, Float, ForeignKey, Index, Integer, MetaData, String, Table,
    create_engine, text,
)
from sqlalchemy.engine import make_url
from sqlalchemy.pool import NullPool

schema = MetaData()
rounds = Table(
    "hunt_rounds", schema,
    Column("id", String, primary_key=True), Column("owner", String, nullable=False),
    Column("created", String, nullable=False), Column("level", String, nullable=False),
    Column("mode", String, nullable=False), Column("step", Integer, nullable=False),
    Column("total", Float, nullable=False), Column("reason", String, nullable=False),
    Column("state", JSON, nullable=False),
)
Index("hunt_owner_created", rounds.c.owner, rounds.c.created)
frames = Table(
    "hunt_frames", schema,
    Column("round_id", ForeignKey("hunt_rounds.id"), primary_key=True),
    Column("step", Integer, primary_key=True), Column("data", JSON, nullable=False),
)


@lru_cache(maxsize=1)
def database():
    url = os.getenv("DATABASE_URL")
    if os.getenv("VERCEL") and not url:
        raise HTTPException(503, "Connect Postgres and set DATABASE_URL to record rounds.")
    url = make_url(url or "sqlite:///treasure-rounds.sqlite3")
    postgres = url.drivername.split("+")[0] in ("postgres", "postgresql")
    if os.getenv("VERCEL") and not postgres:
        raise HTTPException(503, "Vercel round storage requires PostgreSQL.")
    if postgres:
        url = url.set(drivername="postgresql+psycopg")
    engine = create_engine(url, poolclass=NullPool)
    with engine.begin() as conn:
        if postgres:
            conn.execute(text("SELECT pg_advisory_xact_lock(70245913)"))
        elif url.drivername == "sqlite":
            conn.exec_driver_sql("BEGIN IMMEDIATE")
        schema.create_all(conn)
    return engine
