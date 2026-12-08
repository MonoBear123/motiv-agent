"""Read-only LangGraph checkpoint reader implementing CheckpointerReaderPort."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph.state import CompiledStateGraph


def _parse_ts(raw: str | datetime | None) -> datetime | None:
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw
    try:
        return datetime.fromisoformat(str(raw))
    except ValueError:
        return None


class SqliteCheckpointerReader:
    """Read-only inspector over LangGraph AsyncSqliteSaver checkpoints."""

    def __init__(
        self,
        *,
        conn: aiosqlite.Connection,
        checkpointer: AsyncSqliteSaver,
        graph: CompiledStateGraph[Any, Any, Any, Any] | None = None,
    ) -> None:
        self._conn = conn
        self._checkpointer = checkpointer
        self._graph = graph

    def attach_graph(self, graph: CompiledStateGraph[Any, Any, Any, Any]) -> None:
        """Bind compiled graph so snapshots resolve merged checkpoint + pending writes."""
        self._graph = graph

    async def list_thread_ids(self) -> list[str]:
        """Return distinct thread_ids stored in the LangGraph checkpoints table."""
        try:
            async with self._checkpointer.lock:
                cursor = await self._conn.execute(
                    """
                    SELECT thread_id, MAX(checkpoint_id) AS latest_cp
                    FROM checkpoints
                    GROUP BY thread_id
                    ORDER BY latest_cp DESC
                    """
                )
                rows = await cursor.fetchall()
            return [str(row[0]) for row in rows]
        except aiosqlite.OperationalError:
            return []

    async def get_thread_snapshot(
        self,
        thread_id: str,
    ) -> tuple[dict[str, Any], datetime | None] | None:
        """Return (state_values, updated_at) for a thread_id or None if never checkpointed."""
        cfg: dict[str, Any] = {"configurable": {"thread_id": thread_id}}
        if self._graph is not None:
            snapshot = await self._graph.aget_state(cfg)  # type: ignore[arg-type]
            if not snapshot.values and snapshot.created_at is None:
                return None
            return dict(snapshot.values), _parse_ts(snapshot.created_at)

        tup = await self._checkpointer.aget_tuple(cfg)  # type: ignore[arg-type]
        if tup is None:
            return None
        channel_values = dict(tup.checkpoint.get("channel_values", {}))
        return channel_values, _parse_ts(tup.checkpoint.get("ts"))
