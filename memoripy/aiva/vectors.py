"""Exact dense-vector retrieval behind a small index interface.

``ExactVectorPartition`` scores every eligible vector (O(N) per query) with
batched NumPy when it is installed and a pure-Python loop otherwise. It is an
exact search and is never described as approximate nearest-neighbour search.

Eligibility (owner, scope, lifecycle state) is resolved by SQL *before*
scoring; the index only ranks vectors whose row IDs were allowed. There is
no global top-k followed by an access-control filter.

Partitions are keyed by ``(owner, generation, item kind)`` and kept in sync
with the store by replaying ``index_log`` entries after their watermark, so
an update to one memory touches one vector instead of reloading the store.
"""

from __future__ import annotations

import heapq
import math
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from typing import Any, Protocol

from ..repositories.sqlite import SQLiteReadView, unpack_vector

try:  # optional acceleration
    import numpy as _np
except ImportError:  # pragma: no cover - exercised when NumPy is absent
    _np = None


def numpy_available() -> bool:
    return _np is not None


class VectorIndex(Protocol):
    dimensions: int

    def upsert(self, rowid: int, vector: Sequence[float]) -> None:
        ...

    def remove(self, rowid: int) -> None:
        ...

    def ranked(self, query: Sequence[float], *, floor: float) -> tuple[Any, Any]:
        ...

    def search(self, query: Sequence[float], *, allowed: Iterable[int] | None, k: int) -> list[tuple[int, float]]:
        ...


class ExactVectorPartition:
    """Exact inner-product search over unit vectors (cosine similarity)."""

    def __init__(self, dimensions: int, *, use_numpy: bool | None = None):
        self.dimensions = int(dimensions)
        self.use_numpy = numpy_available() if use_numpy is None else (use_numpy and numpy_available())
        self._positions: dict[int, int] = {}
        self._rowids: list[int] = []
        self._valid: list[bool] = []
        self._vectors: list[tuple[float, ...]] = []
        self._matrix: Any = None
        self._rowid_array: Any = None
        self._valid_array: Any = None
        self._size = 0
        self.seq = 0

    def __len__(self) -> int:
        if self.use_numpy:
            return int(self._valid_array[: self._size].sum()) if self._valid_array is not None else 0
        return sum(1 for flag in self._valid if flag)

    def nbytes(self) -> int:
        if self.use_numpy and self._matrix is not None:
            return int(self._matrix.nbytes + self._rowid_array.nbytes + self._valid_array.nbytes)
        return self._size * self.dimensions * 8

    def load_packed(self, rows: Sequence[tuple[int, bytes]]) -> None:
        """Fill an empty partition from stored little-endian float32 blobs.

        With numpy the whole partition is decoded in one step instead of one
        Python list per vector (seconds at a few hundred thousand vectors).
        Blobs of the wrong size are skipped, as ``upsert`` would refuse them."""

        width = self.dimensions * 4
        latest: dict[int, bytes] = {}
        for rowid, blob in rows:
            if blob is not None and len(blob) == width:
                latest[int(rowid)] = bytes(blob)
        if not self.use_numpy or self._size:
            for rowid, blob in latest.items():
                self.upsert(rowid, unpack_vector(blob))
            return
        if not latest:
            return
        rowids = list(latest)
        matrix = _np.frombuffer(b"".join(latest[rowid] for rowid in rowids), dtype="<f4").reshape(len(rowids), self.dimensions)
        self._ensure_capacity(len(rowids))
        self._matrix[: len(rowids)] = matrix
        self._rowid_array[: len(rowids)] = _np.asarray(rowids, dtype=_np.int64)
        self._valid_array[: len(rowids)] = True
        self._positions = {rowid: position for position, rowid in enumerate(rowids)}
        self._size = len(rowids)

    def upsert(self, rowid: int, vector: Sequence[float]) -> None:
        if len(vector) != self.dimensions:
            raise ValueError("vector dimensions do not match the partition")
        position = self._positions.get(rowid)
        if self.use_numpy:
            self._ensure_capacity(self._size + (0 if position is not None else 1))
            if position is None:
                position = self._size
                self._size += 1
                self._positions[rowid] = position
                self._rowid_array[position] = rowid
            self._matrix[position, :] = _np.asarray(vector, dtype=_np.float32)
            self._valid_array[position] = True
            return
        values = tuple(float(value) for value in vector)
        if position is None:
            self._positions[rowid] = len(self._rowids)
            self._rowids.append(rowid)
            self._valid.append(True)
            self._vectors.append(values)
            self._size += 1
        else:
            self._vectors[position] = values
            self._valid[position] = True

    def remove(self, rowid: int) -> None:
        position = self._positions.get(rowid)
        if position is None:
            return
        if self.use_numpy:
            self._valid_array[position] = False
            self._matrix[position, :] = 0.0
        else:
            self._valid[position] = False
            self._vectors[position] = tuple(0.0 for _ in range(self.dimensions))

    def _ensure_capacity(self, needed: int) -> None:
        if self._matrix is None:
            capacity = max(64, needed)
            self._matrix = _np.zeros((capacity, self.dimensions), dtype=_np.float32)
            self._rowid_array = _np.zeros(capacity, dtype=_np.int64)
            self._valid_array = _np.zeros(capacity, dtype=bool)
            return
        capacity = self._matrix.shape[0]
        if needed <= capacity:
            return
        new_capacity = max(needed, capacity * 2)
        matrix = _np.zeros((new_capacity, self.dimensions), dtype=_np.float32)
        matrix[:capacity] = self._matrix
        rowids = _np.zeros(new_capacity, dtype=_np.int64)
        rowids[:capacity] = self._rowid_array
        valid = _np.zeros(new_capacity, dtype=bool)
        valid[:capacity] = self._valid_array
        self._matrix, self._rowid_array, self._valid_array = matrix, rowids, valid

    def ranked(self, query: Sequence[float], *, floor: float) -> tuple[Any, Any]:
        """Every valid vector scoring at least ``floor``, best first, as
        parallel (rowids, scores) sequences. Conversion to Python objects is
        left to the caller, chunk by chunk."""

        if self._size == 0:
            return [], []
        norm = math.sqrt(sum(float(value) * float(value) for value in query)) or 1.0
        unit = [float(value) / norm for value in query]
        if self.use_numpy:
            size = self._size
            scores = self._matrix[:size] @ _np.asarray(unit, dtype=_np.float32)
            keep = _np.nonzero(self._valid_array[:size] & (scores >= floor))[0]
            order = keep[_np.argsort(-scores[keep], kind="stable")]
            return self._rowid_array[order], scores[order]
        # Ties keep insertion order, as numpy's stable argsort does.
        scored = sorted(
            (
                (-sum(a * b for a, b in zip(self._vectors[position], unit, strict=True)), position, rowid)
                for position, rowid in enumerate(self._rowids)
                if self._valid[position]
            ),
        )
        kept = [(-negative, rowid) for negative, _, rowid in scored if -negative >= floor]
        return [rowid for _, rowid in kept], [score for score, _ in kept]

    def search(self, query: Sequence[float], *, allowed: Iterable[int] | None, k: int) -> list[tuple[int, float]]:
        if self._size == 0 or k <= 0:
            return []
        norm = math.sqrt(sum(float(value) * float(value) for value in query)) or 1.0
        unit = [float(value) / norm for value in query]
        if self.use_numpy:
            size = self._size
            mask = self._valid_array[:size].copy()
            if allowed is not None:
                allowed_array = _np.fromiter(allowed, dtype=_np.int64)
                if allowed_array.size == 0:
                    return []
                mask &= _np.isin(self._rowid_array[:size], allowed_array)
            indices = _np.nonzero(mask)[0]
            if indices.size == 0:
                return []
            scores = self._matrix[indices] @ _np.asarray(unit, dtype=_np.float32)
            take = min(k, indices.size)
            if take < indices.size:
                top = _np.argpartition(-scores, take - 1)[:take]
            else:
                top = _np.arange(indices.size)
            ordered = top[_np.argsort(-scores[top], kind="stable")]
            return [(int(self._rowid_array[indices[i]]), float(scores[i])) for i in ordered]
        allowed_set = set(allowed) if allowed is not None else None
        scored = []
        for position, rowid in enumerate(self._rowids):
            if not self._valid[position]:
                continue
            if allowed_set is not None and rowid not in allowed_set:
                continue
            vector = self._vectors[position]
            scored.append((sum(a * b for a, b in zip(vector, unit, strict=True)), rowid))
        best = heapq.nlargest(k, scored)
        return [(rowid, score) for score, rowid in best]


class VectorCache:
    """Bounded set of partitions synchronised through the index log."""

    def __init__(self, *, max_partitions: int = 16, use_numpy: bool | None = None):
        self.max_partitions = max_partitions
        self.use_numpy = use_numpy
        self._partitions: OrderedDict[tuple[str, str, str], ExactVectorPartition] = OrderedDict()
        self._lock = threading.Lock()
        self.full_loads = 0
        self.delta_updates = 0

    def invalidate(self, owner_id: str | None = None) -> None:
        with self._lock:
            if owner_id is None:
                self._partitions.clear()
                return
            for key in [key for key in self._partitions if key[0] == owner_id]:
                self._partitions.pop(key, None)

    def search(
        self,
        view: SQLiteReadView,
        *,
        owner_id: str,
        generation_id: str,
        dimensions: int,
        item_kind: str,
        query: Sequence[float],
        allowed: Iterable[int] | None,
        k: int,
    ) -> list[tuple[int, float]]:
        key = (owner_id, generation_id, item_kind)
        with self._lock:
            partition = self._sync(view, key, dimensions)
            return partition.search(query, allowed=allowed, k=k)

    def search_eligible(
        self,
        view: SQLiteReadView,
        *,
        owner_id: str,
        generation_id: str,
        dimensions: int,
        item_kind: str,
        query: Sequence[float],
        k: int,
        floor: float,
        eligible: Callable[[list[int]], dict[int, Any]],
        chunk: int = 256,
    ) -> list[tuple[int, float, Any]]:
        """Top ``k`` vectors that pass ``eligible``, best first.

        The owner's partition is scored in memory; candidates at or above
        ``floor`` are then checked for eligibility in ranked chunks, so the SQL
        cost follows the number of candidates rather than the store size.
        Ineligible items are scored but never returned; a lane crowded by
        ineligible items keeps walking down the ranking until ``k`` eligible
        items or the floor is reached. ``eligible`` maps the allowed rowids of
        a chunk to a payload (for example the item id)."""

        key = (owner_id, generation_id, item_kind)
        with self._lock:
            partition = self._sync(view, key, dimensions)
            rowids, scores = partition.ranked(query, floor=floor)
        output: list[tuple[int, float, Any]] = []
        step = max(chunk, k)
        for start in range(0, len(rowids), step):
            batch = [(int(rowid), float(score)) for rowid, score in zip(rowids[start : start + step], scores[start : start + step], strict=True)]
            allowed = eligible([rowid for rowid, _ in batch])
            for rowid, score in batch:
                if rowid in allowed:
                    output.append((rowid, score, allowed[rowid]))
                    if len(output) >= k:
                        return output
        return output

    def preload(self, view: SQLiteReadView, *, owner_id: str, generation_id: str, dimensions: int, item_kind: str) -> int:
        """Load (or bring up to date) one partition ahead of the first query."""

        with self._lock:
            return len(self._sync(view, (owner_id, generation_id, item_kind), dimensions))

    def _sync(self, view: SQLiteReadView, key: tuple[str, str, str], dimensions: int) -> ExactVectorPartition:
        owner_id, generation_id, item_kind = key
        head = view.index_log_head(owner_id)
        partition = self._partitions.get(key)
        if partition is not None and partition.seq < head:
            oldest = view.scalar("SELECT min(seq) FROM index_log WHERE owner_id = ?", (owner_id,))
            deltas = [] if oldest is not None and partition.seq < int(oldest) - 1 else view.index_log_since(owner_id, partition.seq, limit=5000)
            if not deltas or len(deltas) >= 5000:
                # The log was pruned past this partition's watermark, or the
                # backlog is large: rebuild from the embeddings table.
                partition = None
            else:
                for delta in deltas:
                    if delta["item_kind"] != item_kind:
                        continue
                    if delta["generation_id"] not in (None, generation_id):
                        continue
                    rowid = int(delta["item_rowid"])
                    if delta["op"] == "delete":
                        partition.remove(rowid)
                    else:
                        row = view.row(
                            "SELECT vector FROM embeddings WHERE generation_id = ? AND item_kind = ? AND item_rowid = ? AND owner_id = ?",
                            (generation_id, item_kind, rowid, owner_id),
                        )
                        if row is None:
                            partition.remove(rowid)
                        else:
                            partition.upsert(rowid, unpack_vector(row["vector"]))
                    self.delta_updates += 1
                partition.seq = head
        if partition is None:
            partition = ExactVectorPartition(dimensions, use_numpy=self.use_numpy)
            partition.load_packed([(row["item_rowid"], row["vector"]) for row in view.embedding_rows(owner_id, generation_id, item_kind)])
            partition.seq = head
            self.full_loads += 1
        self._partitions[key] = partition
        self._partitions.move_to_end(key)
        while len(self._partitions) > self.max_partitions:
            self._partitions.popitem(last=False)
        return partition

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "partitions": len(self._partitions),
                "vectors": sum(partition._size for partition in self._partitions.values()),
                "bytes": sum(partition.nbytes() for partition in self._partitions.values()),
                "full_loads": self.full_loads,
                "delta_updates": self.delta_updates,
                "numpy": numpy_available() if self.use_numpy is None else bool(self.use_numpy and numpy_available()),
            }
