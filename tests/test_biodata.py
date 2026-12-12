from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import sys
import types
import warnings
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, cast

import pytest

from CBBIO import IndexKey, Neighbor
import CBBIO.BioData as bd
from CBBIO.search import engines as search_engines
from CBBIO.search import service as search_service
from CBBIO.search import utils as search_utils


@dataclass
class _Response:
    one: Optional[Any] = None
    all: Optional[List[Any]] = None
    description: Optional[Sequence[Tuple[str, ...]]] = None


class _FakeCursor:
    def __init__(self, conn: "_FakeConn", *, binary: bool) -> None:
        self._conn = conn
        self.binary = binary
        self._response = _Response()
        self._row_offset = 0
        self.description = None

    def execute(self, sql: str, params: Any = (), *, binary: bool | None = None) -> None:
        self._conn.executed.append((sql, params))
        if self._conn.responses:
            self._response = self._conn.responses.pop(0)
        else:
            self._response = _Response()
        self._row_offset = 0
        self.description = self._response.description

    def __enter__(self) -> "_FakeCursor":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def fetchone(self) -> Any:
        return self._response.one

    def fetchall(self) -> List[Any]:
        return self._response.all or []

    def fetchmany(self, size: int) -> List[Any]:
        rows = self._response.all or []
        batch = rows[self._row_offset : self._row_offset + size]
        self._row_offset += len(batch)
        return batch

    def close(self) -> None:
        return None


class _FakeConn:
    def __init__(self, responses: List[_Response]) -> None:
        self.responses = list(responses)
        self.executed: List[Tuple[str, Any]] = []
        self.committed = False
        self.rolled_back = False
        self.closed = False
        self.cursor_options: List[Tuple[str, bool]] = []

    def cursor(self, name: str = "", *, binary: bool = False) -> _FakeCursor:
        self.cursor_options.append((name, binary))
        return _FakeCursor(self, binary=binary)

    def transaction(self) -> Any:
        return nullcontext()

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.rolled_back = True

    def close(self) -> None:
        self.closed = True


class _PersistentIndexManager:
    def __init__(self) -> None:
        self.load_calls: List[Tuple[Any, str | None]] = []
        self.search_calls: List[Dict[str, Any]] = []
        self.inspection_state = "current"

    def inspect(self, key: Any, *, source_revision: str | None = None) -> Any:
        return types.SimpleNamespace(state=self.inspection_state)

    def load(self, key: Any, *, source_revision: str | None = None) -> object:
        self.load_calls.append((key, source_revision))
        return object()

    def search(self, index: object, query_vector: Any, **kwargs: Any) -> List[Any]:
        self.search_calls.append({"index": index, "query_vector": query_vector, **kwargs})
        return [
            types.SimpleNamespace(sequence_id=12, score=0.1),
            types.SimpleNamespace(sequence_id=11, score=0.2),
            types.SimpleNamespace(sequence_id=12, score=0.3),
        ]


def _client_with_fake_conn(
    responses: List[_Response],
    *,
    autocommit: bool = True,
) -> Tuple[bd.BioDataClient, _FakeConn]:
    client = bd.BioDataClient(autocommit=autocommit)
    conn = _FakeConn(responses)
    client._conn = conn
    return client, conn


def test_load_config_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BIODATA_DB_HOST", "db.example")
    monkeypatch.setenv("BIODATA_DB_PORT", "6543")
    monkeypatch.setenv("BIODATA_DB_NAME", "BioDataProd")
    monkeypatch.setenv("BIODATA_DB_USER", "alice")
    monkeypatch.setenv("BIODATA_DB_PASSWORD", "secret")
    monkeypatch.setenv("BIODATA_AUTOCOMMIT", "false")
    monkeypatch.setenv("BIODATA_REGISTER_HALFVEC", "true")
    monkeypatch.setenv("BIODATA_DEFAULT_METRIC", "cosine")
    monkeypatch.setenv("BIODATA_DEFAULT_K", "25")

    cfg = bd.load_config(config_path="/definitely/missing.yaml")
    assert cfg["database"]["host"] == "db.example"
    assert cfg["database"]["port"] == 6543
    assert cfg["database"]["name"] == "BioDataProd"
    assert cfg["database"]["user"] == "alice"
    assert cfg["database"]["password"] == "secret"
    assert cfg["client"]["autocommit"] is False
    assert cfg["client"]["register_halfvec"] is True
    assert cfg["search"]["default_metric"] == "cosine"
    assert cfg["search"]["default_k"] == 25


def test_build_dsn_uses_explicit_values() -> None:
    dsn = bd.build_dsn(
        user="alice",
        password="secret",
        host="db.example",
        port=6543,
        database="BioDataProd",
    )
    assert dsn == "postgresql://alice:secret@db.example:6543/BioDataProd"


def test_is_connected_property() -> None:
    client = bd.BioDataClient()
    assert client.is_connected is False
    client._conn = _FakeConn([])
    assert client.is_connected is True


def test_query_helpers_return_expected_shapes() -> None:
    responses = [
        _Response(all=[("P1", "AAAA"), ("P2", "BBBB")], description=[("id",), ("sequence",)]),
        _Response(one=("P3",), description=[("id",)]),
        _Response(one=(7,), description=[("count",)]),
    ]
    client, conn = _client_with_fake_conn(responses)

    rows = client.query_all("SELECT id, sequence FROM x;")
    one = client.query_one("SELECT id FROM y;")
    value = client.scalar("SELECT count(*) FROM z;")

    assert rows == [{"id": "P1", "sequence": "AAAA"}, {"id": "P2", "sequence": "BBBB"}]
    assert one == {"id": "P3"}
    assert value == 7
    assert len(conn.executed) == 3


def test_count_sequence_embeddings_and_list_embedding_types() -> None:
    responses = [
        _Response(one={"count": 12}),
        _Response(
            all=[
                {"id": 1, "name": "esm2_layer0", "model_name": "esm2", "task_name": "protein", "description": "d1"},
                {"id": 2, "name": "prot_t5", "model_name": None, "task_name": None, "description": None},
            ]
        ),
    ]
    client, _ = _client_with_fake_conn(responses)

    assert client.count_sequence_embeddings() == 12
    emb_types = client.list_embedding_types()
    assert [e.id for e in emb_types] == [1, 2]
    assert emb_types[0].name == "esm2_layer0"
    assert emb_types[1].model_name is None


def test_getters_for_protein_accession_go_and_structure_tables() -> None:
    responses = [
        _Response(one={"id": "P1", "description": "protein"}),
        _Response(all=[{"code": "Q1", "is_primary": True, "tag": "SwissProt"}]),
        _Response(all=[{"go_id": "GO:0001", "category": "mf", "description": "d", "evidence_code": "EXP"}]),
        _Response(all=[{"id": "AF-P1-F1", "method": "AF2"}]),
        _Response(all=[{"id": 10, "name": "A", "sequence_id": 1, "accession_code": "Q1"}]),
        _Response(all=[{"id": 100, "model_id": "1", "file_path": "/tmp/s.cif", "structure_id": "AF-P1-F1"}]),
        _Response(all=[{"id": 900, "state_id": 100, "embedding": "xyz"}]),
    ]
    client, conn = _client_with_fake_conn(responses)

    assert client.get_protein("P1") == {"id": "P1", "description": "protein"}
    assert client.list_accessions_for_protein("P1")[0]["code"] == "Q1"
    assert client.get_protein_go_annotations("P1")[0]["go_id"] == "GO:0001"
    assert client.get_protein_structures("P1")[0]["id"] == "AF-P1-F1"
    assert client.get_structure_chains("AF-P1-F1")[0]["id"] == 10
    assert client.get_chain_states(10)[0]["id"] == 100
    assert client.get_state_3di_embeddings(100)[0]["id"] == 900
    assert len(conn.executed) == 7


def test_get_embedding_type_by_name_and_list_available_layers() -> None:
    responses = [
        _Response(one={"id": 5, "name": "esm2_layer0", "model_name": "esm2", "task_name": "protein", "description": None}),
        _Response(all=[{"layer_index": 0}, {"layer_index": 12}]),
    ]
    client, conn = _client_with_fake_conn(responses)

    emb_type = client.get_embedding_type_by_name("esm2_layer0")
    layers = client.list_available_layers(5)

    assert emb_type is not None
    assert emb_type.id == 5
    assert layers == [0, 12]
    assert conn.executed[0][1] == ("esm2_layer0",)
    assert conn.executed[1][1] == (5,)


def test_get_protein_embedding_variants() -> None:
    responses = [
        _Response(one=([0.1, 0.2],)),
        _Response(one=([0.3, 0.4],)),
        _Response(one=None),
    ]
    client, _ = _client_with_fake_conn(responses)

    raw = client.get_protein_embedding("P1", embedding_type_id=1, layer_index=0)
    assert raw == [0.1, 0.2]

    np_vec = client.get_protein_embedding("P1", embedding_type_id=1, layer_index=0, as_numpy=True)
    assert np_vec.shape == (2,)
    assert str(np_vec.dtype) == "float32"

    missing = client.get_protein_embedding("P1", embedding_type_id=1, layer_index=0)
    assert missing is None


def test_get_protein_embeddings_variants() -> None:
    responses = [
        _Response(all=[("P1", [0.1, 0.2]), ("P2", [0.3, 0.4])]),
        _Response(all=[("P1", [0.5, 0.6])]),
    ]
    client, conn = _client_with_fake_conn(responses)

    raw = client.get_protein_embeddings(["P1", "P2"], embedding_type_id=9, layer_index=1)
    as_np = client.get_protein_embeddings(["P1"], embedding_type_id=9, layer_index=1, as_numpy=True)
    empty = client.get_protein_embeddings([], embedding_type_id=9, layer_index=1)

    assert raw["P1"] == [0.1, 0.2]
    assert as_np["P1"].shape == (2,)
    assert str(as_np["P1"].dtype) == "float32"
    assert empty == {}
    assert len(conn.executed) == 2


def test_embedding_index_revision_and_candidate_reranking_use_only_selected_sequences() -> None:
    responses = [
        _Response(one={"vector_count": 12, "max_sequence_id": 99}),
        _Response(all=[{"protein_id": "P2", "layer_index": 0, "distance": 0.1}]),
    ]
    client, conn = _client_with_fake_conn(responses)

    revision = client.embedding_index_revision(embedding_type_id=3, layer_index=0)
    neighbors = client.rerank_embedding_candidates(
        [0.1, 0.2],
        [12, 11, 12],
        embedding_type_id=3,
        layer_index=0,
        k=10,
        metric="cosine",
        exclude_protein_ids=["P1"],
    )

    assert revision == "count=12;max_sequence_id=99"
    assert [neighbor.protein_id for neighbor in neighbors] == ["P2"]
    sql, params = conn.executed[1]
    assert "unnest(%s::bigint[])" in sql
    assert "<=>" in sql
    assert "p.id <> ALL(%s)" in sql
    assert params == ([11, 12], [0.1, 0.2], 3, 0, ["P1"], 10)


def test_embedding_index_dimension_reads_a_stored_embedding() -> None:
    client, conn = _client_with_fake_conn(
        [
            _Response(
                one={
                    "embedding_type_exists": True,
                    "layer_exists": True,
                    "available_layers": [0],
                    "embedding": [0.1, 0.2, 0.3],
                }
            )
        ]
    )

    dimension = client.embedding_index_dimension(embedding_type_id=3, layer_index=0)

    assert dimension == 3
    sql, params = conn.executed[0]
    assert "embedding_type_exists" in sql
    assert params == (3, 0)


def test_embedding_index_dimension_raises_when_embedding_type_is_missing() -> None:
    client, _ = _client_with_fake_conn(
        [_Response(one={"embedding_type_exists": False, "layer_exists": False, "available_layers": [], "embedding": None})]
    )

    with pytest.raises(bd.NotFoundError, match="Embedding type not found: id=3"):
        client.embedding_index_dimension(embedding_type_id=3, layer_index=0)


def test_embedding_index_dimension_raises_when_layer_is_missing() -> None:
    client, _ = _client_with_fake_conn(
        [_Response(one={"embedding_type_exists": True, "layer_exists": False, "available_layers": [0, 5], "embedding": None})]
    )

    with pytest.raises(bd.NotFoundError, match="layer_index=3.*Available layers: 0, 5"):
        client.embedding_index_dimension(embedding_type_id=3, layer_index=3)


def test_index_key_from_biodata_reads_the_stored_dimension() -> None:
    client, _ = _client_with_fake_conn(
        [
            _Response(
                one={
                    "embedding_type_exists": True,
                    "layer_exists": True,
                    "available_layers": [0],
                    "embedding": [0.1, 0.2, 0.3],
                }
            )
        ]
    )

    key = IndexKey.from_biodata(
        client,
        database_label="test-database",
        embedding_type_id=3,
        layer_index=0,
        metric="cosine",
    )

    assert key.dimension == 3


def test_rerank_embedding_candidates_for_embeddings_uses_candidate_ids_per_query() -> None:
    responses = [
        _Response(
            all=[
                {"query_id": "q1", "protein_id": "P2", "layer_index": 0, "distance": 0.1},
                {"query_id": "q2", "protein_id": None, "layer_index": None, "distance": None},
            ]
        )
    ]
    client, conn = _client_with_fake_conn(responses)

    grouped = client.rerank_embedding_candidates_for_embeddings(
        {"q1": [0.1, 0.2], "q2": [0.3, 0.4]},
        {"q1": [12, 11, 12], "q2": []},
        embedding_type_id=3,
        layer_index=0,
        k=10,
        metric="cosine",
        exclude_protein_ids={"q1": ["P1"], "q2": ["P3"]},
    )

    assert [neighbor.protein_id for neighbor in grouped["q1"]] == ["P2"]
    assert grouped["q2"] == []
    sql, params = conn.executed[0]
    assert "unnest(q.candidate_sequence_ids)" in sql
    assert "ANY(q.excluded_protein_ids)" in sql
    assert "<=>" in sql
    assert params == ("q1", [0.1, 0.2], [11, 12], ["P1"], "q2", [0.3, 0.4], [], ["P3"], 3, 0, 10)


def test_faiss_persistent_search_retrieves_local_candidates_and_reranks_once() -> None:
    responses = [
        _Response(one={"vector_count": 12, "max_sequence_id": 99}),
        _Response(all=[{"query_id": "query", "protein_id": "P2", "layer_index": 0, "distance": 0.1}]),
    ]
    client, conn = _client_with_fake_conn(responses)
    manager = _PersistentIndexManager()
    client.configure_persistent_index(cast(Any, manager), database_label="test-database")

    neighbors = client.find_nearest_neighbors(
        [0.1, 0.2],
        embedding_type_id=3,
        layer_index=0,
        k=1,
        metric="cosine",
        backend="faiss_persistent",
        ann_candidate_pool=2,
        exclude_protein_ids=["P1"],
    )

    assert [neighbor.protein_id for neighbor in neighbors] == ["P2"]
    assert manager.load_calls[0][1] == "count=12;max_sequence_id=99"
    assert manager.search_calls[0]["candidate_count"] == 2
    assert manager.search_calls[0]["key"].dimension == 2
    assert client.last_search_diagnostics["resolved_backend"] == "faiss_persistent"
    assert client.last_search_diagnostics["ann_used"]
    rerank_sql, rerank_params = conn.executed[1]
    assert "unnest(q.candidate_sequence_ids)" in rerank_sql
    assert rerank_params == ("query", [0.1, 0.2], [11, 12], ["P1"], 3, 0, 1)


def test_clear_search_cache_releases_only_in_process_search_state() -> None:
    client, _ = _client_with_fake_conn([])
    client._search_state_cache["faiss_cpu"] = cast(Any, object())
    client._persistent_index_cache[(object(), "revision")] = object()

    client.clear_search_cache()

    assert client._search_state_cache == {}
    assert client._persistent_index_cache == {}


def test_search_diagnostics_include_effective_cuvs_streaming_block_size() -> None:
    client, _ = _client_with_fake_conn([])
    resolved = bd.ResolvedBackend(
        backend="cuvs_streaming",
        device="cuda:0",
        ann_requested=False,
        ann_used=False,
        degraded=False,
        reason="explicit_cuvs_streaming",
        batch_size=2,
        resident=False,
        hardware_class="cuda",
    )

    client._record_search_diagnostics(
        resolved,
        requested_backend="cuvs_streaming",
        embedding_type_id=3,
        layer_index=0,
        metric="cosine",
        k=100,
        query_count=2,
        cuvs_streaming_block_size=250_000,
        cuvs_streaming_profile={"search_seconds": 1.25, "block_count": 3},
    )

    assert client.last_search_diagnostics["cuvs_streaming_block_size"] == 250_000
    assert client.last_search_diagnostics["cuvs_streaming_profile"] == {"search_seconds": 1.25, "block_count": 3}


def test_cuvs_streaming_stored_queries_fetch_embeddings_once(monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = _client_with_fake_conn([])
    resolved = bd.ResolvedBackend(
        backend="cuvs_streaming",
        device="cuda:0",
        ann_requested=False,
        ann_used=False,
        degraded=False,
        reason="explicit_cuvs_streaming",
        batch_size=1,
        resident=False,
        hardware_class="cuda",
    )
    monkeypatch.setattr(client, "_resolve_search_backend", lambda **_: resolved)
    monkeypatch.setattr(client._search, "_apply_auto_gpu_heuristics", lambda value, **_: value)
    monkeypatch.setattr(client, "_stored_query_exclusions", lambda _: ({"Q1": {"Q1"}}, {"Q1": {1}}))

    fetch_count = 0
    query_embeddings = {"Q1": [0.1, 0.2]}

    def _get_protein_embeddings(*_: Any, **__: Any) -> Dict[str, List[float]]:
        nonlocal fetch_count
        fetch_count += 1
        return query_embeddings

    monkeypatch.setattr(client, "get_protein_embeddings", _get_protein_embeddings)

    def _streaming_search(*_: Any, **__: Any) -> Tuple[Dict[str, List[Neighbor]], int, int, Dict[str, float]]:
        return {"Q1": [Neighbor("P2", 0, 0.1)]}, 2_500_000, 1, {"search_seconds": 0.1}

    monkeypatch.setattr(client._search, "find_nearest_neighbors_for_queries_cuvs_streaming", _streaming_search)
    canonicalization_queries: Dict[str, List[float]] = {}

    def _canonicalize(
        grouped: Dict[str, List[Neighbor]],
        query_map: Dict[str, List[float]],
        **_: Any,
    ) -> Dict[str, List[Neighbor]]:
        canonicalization_queries.update(query_map)
        return grouped

    monkeypatch.setattr(client._search, "_canonicalize_exact_neighbor_groups", _canonicalize)

    grouped = client.find_nearest_neighbors_for_proteins(
        ["Q1"],
        embedding_type_id=3,
        k=1,
        backend="cuvs_streaming",
        profile_cuvs_streaming=True,
    )

    assert grouped["Q1"] == [Neighbor("P2", 0, 0.1)]
    assert fetch_count == 1
    assert canonicalization_queries == query_embeddings
    profile = client.last_search_diagnostics["cuvs_streaming_profile"]
    assert profile["query_embedding_local_read_seconds"] >= 0.0


def test_cuvs_streaming_stored_queries_use_a_portable_exact_store_without_database_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = _client_with_fake_conn([])
    resolved = bd.ResolvedBackend(
        backend="cuvs_streaming",
        device="cuda:0",
        ann_requested=False,
        ann_used=False,
        degraded=False,
        reason="explicit_cuvs_streaming",
        batch_size=1,
        resident=False,
        hardware_class="cuda",
    )
    monkeypatch.setattr(client, "_resolve_search_backend", lambda **_: resolved)
    monkeypatch.setattr(client._search, "_apply_auto_gpu_heuristics", lambda value, **_: value)
    local_context = ({"Q1": [0.1, 0.2]}, {"Q1": {"Q1"}}, {"Q1": {1}})
    monkeypatch.setattr(client._search, "_local_exact_store_query_context", lambda *_, **__: local_context)

    def _database_read(*_: Any, **__: Any) -> None:
        raise AssertionError("cuvs_streaming should not read query data from PostgreSQL")

    monkeypatch.setattr(client, "get_protein_embeddings", _database_read)
    monkeypatch.setattr(client, "_stored_query_exclusions", _database_read)

    captured_vectors: list[list[float]] = []

    def _streaming_search(
        _query_ids: list[str],
        query_vectors: list[list[float]],
        **_: Any,
    ) -> Tuple[Dict[str, List[Neighbor]], int, int, Dict[str, float]]:
        captured_vectors.extend(query_vectors)
        return {"Q1": [Neighbor("P2", 0, 0.1)]}, 2_500_000, 1, {"search_seconds": 0.1}

    monkeypatch.setattr(client._search, "find_nearest_neighbors_for_queries_cuvs_streaming", _streaming_search)
    monkeypatch.setattr(
        client._search,
        "_canonicalize_exact_neighbor_groups",
        lambda grouped, *_args, **_kwargs: grouped,
    )

    grouped = client.find_nearest_neighbors_for_proteins(
        ["Q1"],
        embedding_type_id=3,
        k=1,
        backend="cuvs_streaming",
        profile_cuvs_streaming=True,
    )

    assert grouped["Q1"] == [Neighbor("P2", 0, 0.1)]
    assert captured_vectors == [[0.1, 0.2]]


def test_faiss_persistent_search_requires_a_configured_manager() -> None:
    client, _ = _client_with_fake_conn([])

    with pytest.raises(bd.BioDataError, match="configured IndexManager"):
        client.find_nearest_neighbors([0.1, 0.2], embedding_type_id=3, backend="faiss_persistent")


def test_auto_search_prefers_a_current_persistent_index() -> None:
    responses = [
        _Response(one={"vector_count": 12, "max_sequence_id": 99}),
        _Response(all=[{"query_id": "query", "protein_id": "P2", "layer_index": 0, "distance": 0.1}]),
    ]
    client, _ = _client_with_fake_conn(responses)
    manager = _PersistentIndexManager()
    client.configure_persistent_index(cast(Any, manager), database_label="test-database")

    neighbors = client.find_nearest_neighbors(
        [0.1, 0.2],
        embedding_type_id=3,
        k=1,
        metric="cosine",
        backend="auto",
    )

    assert [neighbor.protein_id for neighbor in neighbors] == ["P2"]
    assert len(manager.load_calls) == 1
    assert client.last_search_diagnostics["requested_backend"] == "auto"
    assert client.last_search_diagnostics["resolved_backend"] == "faiss_persistent"
    assert client.last_search_diagnostics["reason"] == "auto_persistent_index"


def test_auto_search_falls_back_when_persistent_index_is_stale(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = [
        _Response(one={"vector_count": 12, "max_sequence_id": 99}),
        _Response(),
        _Response(all=[("P2", 0, 0.1)]),
    ]
    client, _ = _client_with_fake_conn(responses)
    manager = _PersistentIndexManager()
    manager.inspection_state = "stale"
    client.configure_persistent_index(cast(Any, manager), database_label="test-database")

    def _detect(*, device: str | None) -> bd.BackendAvailability:
        return bd.BackendAvailability(
            faiss_gpu=False,
            torch_gpu=False,
            preferred_device=None,
            torch_device=None,
            faiss_device=None,
            hardware_class="cpu",
            faiss_cpu=False,
        )

    monkeypatch.setattr(client, "_detect_backend_availability", _detect)

    neighbors = client.find_nearest_neighbors(
        [0.1, 0.2],
        embedding_type_id=3,
        k=1,
        metric="cosine",
        backend="auto",
    )

    assert [neighbor.protein_id for neighbor in neighbors] == ["P2"]
    assert manager.load_calls == []
    assert client.last_search_diagnostics["resolved_backend"] == "pgvector"


def test_find_nearest_neighbors_for_embeddings_batches_external_queries_through_faiss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = _client_with_fake_conn([])
    captured: Dict[str, Any] = {}

    def _detect(*, device: str | None) -> bd.BackendAvailability:
        return bd.BackendAvailability(
            faiss_gpu=False,
            torch_gpu=False,
            preferred_device=None,
            torch_device=None,
            faiss_device=None,
            hardware_class="cpu",
            faiss_cpu=True,
        )

    def _search_state(state: Any, **kwargs: Any) -> Dict[str, List[bd.Neighbor]]:
        captured["state"] = state
        captured.update(kwargs)
        return {
            "new_1": [bd.Neighbor(protein_id="P1", layer_index=33, distance=0.1)],
            "new_2": [bd.Neighbor(protein_id="P2", layer_index=33, distance=0.2)],
        }

    state = object()
    monkeypatch.setattr(client, "_detect_backend_availability", _detect)
    monkeypatch.setattr(client, "_get_or_load_gpu_search_state", lambda **kwargs: state)
    monkeypatch.setattr(search_service, "search_state", _search_state)

    grouped = client.find_nearest_neighbors_for_embeddings(
        {"new_1": [0.1, 0.2], "new_2": [0.3, 0.4]},
        embedding_type_id=1,
        layer_index=33,
        k=1,
        exclude_protein_ids=["P0"],
        backend="faiss_cpu",
    )

    assert [neighbor.protein_id for neighbor in grouped["new_1"]] == ["P1"]
    assert captured["state"] is state
    assert captured["query_ids"] == ["new_1", "new_2"]
    query_vectors = captured["query_vectors"].tolist()
    assert query_vectors[0] == pytest.approx([0.1, 0.2])
    assert query_vectors[1] == pytest.approx([0.3, 0.4])
    assert captured["per_query_excluded"] == {"new_1": {"P0"}, "new_2": {"P0"}}
    assert client.last_search_diagnostics["query_count"] == 2


def test_find_nearest_neighbors_for_embeddings_batches_external_queries_through_pgvector() -> None:
    responses = [
        _Response(),
        _Response(all=[("new_1", "P1", 33, 0.1), ("new_2", "P2", 33, 0.2)]),
    ]
    client, conn = _client_with_fake_conn(responses)

    grouped = client.find_nearest_neighbors_for_embeddings(
        {"new_1": [0.1, 0.2], "new_2": [0.3, 0.4]},
        embedding_type_id=1,
        layer_index=33,
        k=1,
        metric="cosine",
        exclude_protein_ids=["P0"],
        backend="pgvector",
    )

    assert [neighbor.protein_id for neighbor in grouped["new_1"]] == ["P1"]
    assert [neighbor.protein_id for neighbor in grouped["new_2"]] == ["P2"]
    sql, params = conn.executed[1]
    assert "VALUES (%s, %s::halfvec), (%s, %s::halfvec)" in sql
    assert "LEFT JOIN LATERAL" in sql
    assert "p.id <> ALL(%s)" in sql
    assert "<=>" in sql
    assert params == ("new_1", [0.1, 0.2], "new_2", [0.3, 0.4], 1, 33, ["P0"], 65)


def test_external_exact_search_uses_exact_store_distances_for_canonical_ranking() -> None:
    responses = [
        _Response(),
        _Response(all=[("external", "Z", 0, 0.1), ("external", "A", 0, 0.1)]),
        _Response(one={"vector_count": 2, "max_sequence_id": 2}),
    ]
    client, _ = _client_with_fake_conn(responses)
    inspection = types.SimpleNamespace(state="current", manifest=types.SimpleNamespace(vector_count=2, dimension=2))

    class _ExactStoreManager:
        def load_exact_store(self, **kwargs: Any) -> Any:
            return inspection

        def _exact_store_candidate_distances(self, *args: Any, **kwargs: Any) -> Dict[str, float]:
            return {"Z": 0.100004, "A": 0.100003}

    client.configure_persistent_index(cast(Any, _ExactStoreManager()), database_label="test-database")

    grouped = client.find_nearest_neighbors_for_embeddings(
        {"external": [0.1, 0.2]},
        embedding_type_id=3,
        layer_index=0,
        k=1,
        metric="cosine",
        backend="pgvector",
    )

    assert [neighbor.protein_id for neighbor in grouped["external"]] == ["A"]
    assert grouped["external"][0].distance == pytest.approx(0.100003)


def test_external_exact_search_batches_canonical_distance_scoring() -> None:
    responses = [
        _Response(),
        _Response(all=[("external_1", "Z", 0, 0.1), ("external_2", "A", 0, 0.1)]),
        _Response(one={"vector_count": 2, "max_sequence_id": 2}),
    ]
    client, _ = _client_with_fake_conn(responses)
    inspection = types.SimpleNamespace(state="current", manifest=types.SimpleNamespace(vector_count=2, dimension=2))

    class _ExactStoreManager:
        def load_exact_store(self, **kwargs: Any) -> Any:
            return inspection

        def _exact_store_grouped_candidate_distances(
            self,
            _inspection: Any,
            query_vectors: Dict[str, List[float]],
            candidate_ids_by_query: Dict[str, List[str]],
            **kwargs: Any,
        ) -> Dict[str, Dict[str, float]]:
            assert query_vectors == {"external_1": [0.1, 0.2], "external_2": [0.3, 0.4]}
            assert candidate_ids_by_query == {"external_1": ["Z"], "external_2": ["A"]}
            return {"external_1": {"Z": 0.2}, "external_2": {"A": 0.3}}

    client.configure_persistent_index(cast(Any, _ExactStoreManager()), database_label="test-database")

    grouped = client.find_nearest_neighbors_for_embeddings(
        {"external_1": [0.1, 0.2], "external_2": [0.3, 0.4]},
        embedding_type_id=3,
        layer_index=0,
        k=1,
        metric="cosine",
        backend="pgvector",
    )

    assert grouped["external_1"][0].distance == pytest.approx(0.2)
    assert grouped["external_2"][0].distance == pytest.approx(0.3)


def test_find_nearest_neighbors_for_embeddings_rejects_invalid_k() -> None:
    client, _ = _client_with_fake_conn([])

    with pytest.raises(bd.BioDataError, match="k must be >= 1"):
        client.find_nearest_neighbors_for_embeddings({"new_1": [0.1]}, embedding_type_id=1, k=0)


def test_find_nearest_neighbors_for_embeddings_empty_input_short_circuits() -> None:
    client, conn = _client_with_fake_conn([])

    assert client.find_nearest_neighbors_for_embeddings({}, embedding_type_id=1) == {}
    assert conn.executed == []


def test_find_nearest_neighbors_for_proteins_groups_rows_and_respects_include_query_flag() -> None:
    responses = [
        _Response(one={"embedding": [0.1, 0.2, 0.3]}),
        _Response(),
        _Response(
            all=[
                ("Q1", "N1", 0, 0.1),
                ("Q1", "N2", 0, 0.2),
                ("Q2", "N3", 0, 0.3),
                ("Q2", "N4", 0, 0.4),
            ]
        )
    ]
    client, conn = _client_with_fake_conn(responses)

    grouped = client.find_nearest_neighbors_for_proteins(
        ["Q1", "Q2"],
        embedding_type_id=3,
        layer_index=0,
        k=2,
        metric="cosine",
        include_query=False,
    )

    assert [n.protein_id for n in grouped["Q1"]] == ["N1", "N2"]
    assert [n.protein_id for n in grouped["Q2"]] == ["N3", "N4"]
    assert conn.executed[1] == ("SET LOCAL enable_indexscan = off;", ())
    sql, params = conn.executed[2]
    assert "<=>" in sql
    assert "halfvec(3)" in sql
    assert "query_sequence_id" in sql
    assert "ORDER BY (se2.embedding::halfvec(3)) <=> (q.query_embedding::halfvec(3))" in sql
    assert "ORDER BY c.distance, p2.id" in sql
    assert "DISTINCT ON (p2.id)" not in sql
    assert params == (["Q1", "Q2"], 3, 0, 3, 0, 66, 66)


def test_find_nearest_neighbors_for_proteins_rejects_incomplete_results() -> None:
    responses = [
        _Response(one={"embedding": [0.1, 0.2, 0.3]}),
        _Response(),
        _Response(all=[("Q1", "N1", 0, 0.1)]),
    ]
    client, _ = _client_with_fake_conn(responses)

    with pytest.raises(bd.BioDataError, match="fewer than k=2 distinct neighbors"):
        client.find_nearest_neighbors_for_proteins(
            ["Q1"],
            embedding_type_id=3,
            k=2,
        )


def test_stored_query_exclusions_include_all_protein_aliases() -> None:
    responses = [
        _Response(
            all=[
                {"query_id": "Q1", "query_sequence_id": 11, "alias_protein_id": "Q1"},
                {"query_id": "Q1", "query_sequence_id": 11, "alias_protein_id": "Q1_ALIAS"},
            ]
        )
    ]
    client, conn = _client_with_fake_conn(responses)

    protein_ids, sequence_ids = client._stored_query_exclusions(["Q1", "MISSING"])

    assert protein_ids == {"Q1": {"Q1", "Q1_ALIAS"}, "MISSING": {"MISSING"}}
    assert sequence_ids == {"Q1": {11}, "MISSING": set()}
    assert "JOIN protein AS alias_protein" in conn.executed[0][0]
    assert conn.executed[0][1] == (["Q1", "MISSING"],)


def test_stored_faiss_search_excludes_query_sequence_aliases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = _client_with_fake_conn([])
    seen_exclusions: Dict[str, Set[str]] = {}

    def _detect(*, device: str | None) -> bd.BackendAvailability:
        return bd.BackendAvailability(
            faiss_gpu=False,
            torch_gpu=False,
            preferred_device=None,
            torch_device=None,
            faiss_device=None,
            hardware_class="cpu",
            faiss_cpu=True,
        )

    def _search(
        query_ids: Sequence[str],
        query_vectors: Sequence[Any],
        **kwargs: Any,
    ) -> Dict[str, List[bd.Neighbor]]:
        seen_exclusions.update(kwargs["excluded_protein_ids_by_query"])
        return {str(query_id): [bd.Neighbor(protein_id="P2", layer_index=0, distance=0.2)] for query_id in query_ids}

    monkeypatch.setattr(client, "_detect_backend_availability", _detect)
    monkeypatch.setattr(
        client,
        "get_protein_embeddings",
        lambda *args, **kwargs: {"Q1": [0.1, 0.2]},
    )
    monkeypatch.setattr(
        client,
        "_stored_query_exclusions",
        lambda *args, **kwargs: ({"Q1": {"Q1", "Q1_ALIAS"}}, {"Q1": {11}}),
    )
    monkeypatch.setattr(client, "_find_nearest_neighbors_for_queries_faiss_cpu", _search)

    assert client.find_nearest_neighbors_for_proteins(
        ["Q1"],
        embedding_type_id=3,
        k=1,
        backend="faiss_cpu",
    ) == {"Q1": [bd.Neighbor(protein_id="P2", layer_index=0, distance=0.2)]}
    assert seen_exclusions == {"Q1": {"Q1", "Q1_ALIAS"}}


def test_stored_faiss_search_overfetches_for_canonical_tie_breaking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = _client_with_fake_conn([])
    seen_k: List[int] = []

    def _detect(*, device: str | None) -> bd.BackendAvailability:
        return bd.BackendAvailability(
            faiss_gpu=False,
            torch_gpu=False,
            preferred_device=None,
            torch_device=None,
            faiss_device=None,
            hardware_class="cpu",
            faiss_cpu=True,
        )

    def _search(
        query_ids: Sequence[str],
        query_vectors: Sequence[Any],
        **kwargs: Any,
    ) -> Dict[str, List[bd.Neighbor]]:
        seen_k.append(int(kwargs["k"]))
        return {
            str(query_id): [
                bd.Neighbor(protein_id="Z", layer_index=0, distance=0.1000003),
                bd.Neighbor(protein_id="A", layer_index=0, distance=0.1),
            ]
            for query_id in query_ids
        }

    monkeypatch.setattr(client, "_detect_backend_availability", _detect)
    monkeypatch.setattr(
        client,
        "get_protein_embeddings",
        lambda *args, **kwargs: {"Q1": [0.1, 0.2]},
    )
    monkeypatch.setattr(
        client,
        "_stored_query_exclusions",
        lambda *args, **kwargs: ({"Q1": {"Q1"}}, {"Q1": {1}}),
    )
    monkeypatch.setattr(client, "_find_nearest_neighbors_for_queries_faiss_cpu", _search)

    grouped = client.find_nearest_neighbors_for_proteins(
        ["Q1"],
        embedding_type_id=3,
        k=1,
        backend="faiss_cpu",
    )

    assert seen_k == [65]
    assert [neighbor.protein_id for neighbor in grouped["Q1"]] == ["A"]


def test_find_nearest_neighbors_for_proteins_ann_reranks_candidate_pool() -> None:
    responses = [
        _Response(one={"embedding": [0.1, 0.2, 0.3]}),
        _Response(one={"exists": True}),
        _Response(),
        _Response(
            all=[
                ("Q1", "N1", 0, 0.1),
                ("Q1", "N2", 0, 0.2),
                ("Q1", "N3", 0, 0.3),
                ("Q1", "N4", 0, 0.4),
                ("Q1", "N5", 0, 0.5),
                ("Q1", "N6", 0, 0.6),
                ("Q1", "N7", 0, 0.7),
                ("Q1", "N8", 0, 0.8),
                ("Q1", "N9", 0, 0.9),
                ("Q1", "N10", 0, 1.0),
            ]
        ),
    ]
    client, conn = _client_with_fake_conn(responses)

    grouped = client.find_nearest_neighbors_for_proteins(
        ["Q1"],
        embedding_type_id=3,
        layer_index=0,
        k=10,
        metric="cosine",
        use_ann=True,
        ann_ef_search=300,
        ann_candidate_pool=500,
    )

    assert len(grouped["Q1"]) == 10
    assert "SET LOCAL hnsw.ef_search = 501;" in conn.executed[2][0]
    sql, params = conn.executed[3]
    assert "LIMIT %s" in sql
    assert params == (["Q1"], 3, 0, 3, 0, 500, 10)


def test_warn_if_missing_ann_index_no_warning_when_index_exists() -> None:
    responses = [_Response(one={"exists": True})]
    client, _ = _client_with_fake_conn(responses)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        client._warn_if_missing_ann_index(embedding_type_id=3, layer_index=0, metric="cosine")

    assert len(caught) == 0


def test_warn_if_missing_ann_index_warns_once_when_index_missing() -> None:
    responses = [_Response(one={"exists": False})]
    client, _ = _client_with_fake_conn(responses)

    with pytest.warns(RuntimeWarning, match="No matching HNSW index detected"):
        client._warn_if_missing_ann_index(embedding_type_id=3, layer_index=0, metric="cosine")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        client._warn_if_missing_ann_index(embedding_type_id=3, layer_index=0, metric="cosine")
    assert len(caught) == 0


def test_find_nearest_neighbors_for_proteins_rejects_invalid_k() -> None:
    client, _ = _client_with_fake_conn([])
    with pytest.raises(bd.BioDataError):
        client.find_nearest_neighbors_for_proteins(["Q1"], embedding_type_id=1, k=0)


def test_find_nearest_neighbors_for_proteins_empty_input_short_circuit() -> None:
    client, conn = _client_with_fake_conn([])
    assert client.find_nearest_neighbors_for_proteins([], embedding_type_id=1) == {}
    assert conn.executed == []


def test_find_nearest_neighbors_uses_metric_and_params() -> None:
    responses = [_Response(), _Response(all=[("P1", 0, 0.1), ("P2", 0, 0.2)])]
    client, conn = _client_with_fake_conn(responses)

    neighbors = client.find_nearest_neighbors(
        [0.1, 0.2],
        embedding_type_id=1,
        layer_index=0,
        k=2,
        metric="cosine",
    )

    assert [n.protein_id for n in neighbors] == ["P1", "P2"]
    sql, params = conn.executed[1]
    assert "<=>" in sql
    assert "LIMIT %s" in sql
    assert params[0] == [0.1, 0.2]
    assert params[-1] == 66


def test_find_nearest_neighbors_adds_exclusion_clause() -> None:
    responses = [_Response(), _Response(all=[("P2", 0, 0.2)])]
    client, conn = _client_with_fake_conn(responses)

    client.find_nearest_neighbors(
        [0.1, 0.2],
        embedding_type_id=1,
        layer_index=0,
        k=1,
        exclude_protein_ids=["P1", "P3"],
    )

    sql, params = conn.executed[1]
    assert "p.id <> ALL(%s)" in sql
    assert ["P1", "P3"] in params


def test_find_nearest_neighbors_rejects_invalid_k() -> None:
    client, _ = _client_with_fake_conn([])
    with pytest.raises(bd.BioDataError):
        client.find_nearest_neighbors([0.1], embedding_type_id=1, k=0)


def test_find_nearest_neighbors_use_ann_query_shape() -> None:
    responses = [_Response(), _Response(all=[("P2", 0, 0.2)])]
    client, conn = _client_with_fake_conn(responses)

    client.find_nearest_neighbors(
        [0.1, 0.2, 0.3],
        embedding_type_id=3,
        layer_index=0,
        k=1,
        metric="cosine",
        exclude_protein_ids=["P1"],
        use_ann=True,
    )

    assert "SET LOCAL hnsw.ef_search = 200;" in conn.executed[0][0]

    sql, params = conn.executed[1]
    assert "WITH ann_candidates AS" in sql
    assert "ORDER BY (se.embedding::halfvec(3)) <=> %s::halfvec" in sql
    assert "JOIN protein p ON p.sequence_id = c.sequence_id" in sql
    assert "GROUP BY protein_id" in sql
    assert "LIMIT %s;" in sql
    assert params[2] == [0.1, 0.2, 0.3]
    assert ["P1"] in params
    assert params[-1] == 1


def test_fetch_go_annotations_groups_rows() -> None:
    responses = [
        _Response(
            all=[
                ("P1", "GO:0001", "mf", "desc1", "EXP"),
                ("P1", "GO:0002", "bp", "desc2", "IDA"),
                ("P2", "GO:0003", "cc", "desc3", "IEA"),
            ]
        )
    ]
    client, _ = _client_with_fake_conn(responses)
    grouped = client.fetch_go_annotations(["P1", "P2"])

    assert sorted(grouped.keys()) == ["P1", "P2"]
    assert len(grouped["P1"]) == 2
    assert grouped["P1"][0].go_id == "GO:0001"
    assert grouped["P2"][0].evidence_code == "IEA"


def test_fetch_protein_go_ids_groups_rows() -> None:
    responses = [
        _Response(
            all=[
                ("P1", "GO:0001"),
                ("P1", "GO:0002"),
                ("P2", "GO:0003"),
            ]
        )
    ]
    client, conn = _client_with_fake_conn(responses)
    grouped = client.fetch_protein_go_ids(["P1", "P2"])

    assert grouped["P1"] == {"GO:0001", "GO:0002"}
    assert grouped["P2"] == {"GO:0003"}
    sql, params = conn.executed[0]
    assert "WHERE protein_id = ANY(%s)" in sql
    assert params == (["P1", "P2"],)


def test_fetch_protein_go_ids_all_when_none() -> None:
    responses = [_Response(all=[("P1", "GO:0001")])]
    client, conn = _client_with_fake_conn(responses)
    grouped = client.fetch_protein_go_ids()

    assert grouped == {"P1": {"GO:0001"}}
    sql, params = conn.executed[0]
    assert "WHERE protein_id = ANY(%s)" not in sql
    assert params == ()


def test_get_protein_by_accession_returns_joined_row() -> None:
    responses = [
        _Response(
            one={
                "id": "P12345",
                "sequence_id": 7,
                "description": "Example protein",
                "accession_code": "Q99999",
                "is_primary_accession": True,
            }
        )
    ]
    client, _ = _client_with_fake_conn(responses)
    row = client.get_protein_by_accession("Q99999")

    assert row is not None
    assert row["id"] == "P12345"
    assert row["accession_code"] == "Q99999"


def test_get_protein_sequence_returns_string() -> None:
    responses = [_Response(one={"sequence": "MPEPTIDE"})]
    client, _ = _client_with_fake_conn(responses)
    value = client.get_protein_sequence("P12345")
    assert value == "MPEPTIDE"


def test_get_protein_sequence_returns_none_if_missing() -> None:
    responses = [_Response(one=None)]
    client, _ = _client_with_fake_conn(responses)
    assert client.get_protein_sequence("P00000") is None


def test_get_protein_sequences_batch() -> None:
    responses = [
        _Response(
            all=[
                {"id": "P1", "sequence": "AAAA"},
                {"id": "P2", "sequence": "BBBB"},
            ]
        )
    ]
    client, conn = _client_with_fake_conn(responses)
    values = client.get_protein_sequences(["P1", "P2"])

    assert values == {"P1": "AAAA", "P2": "BBBB"}
    sql, params = conn.executed[0]
    assert "WHERE p.id = ANY(%s)" in sql
    assert params == (["P1", "P2"],)


def test_get_protein_sequences_empty_input() -> None:
    client, conn = _client_with_fake_conn([])
    values = client.get_protein_sequences([])
    assert values == {}
    assert conn.executed == []


def test_get_protein_species_returns_value() -> None:
    responses = [_Response(one={"organism": "Drosophila melanogaster"})]
    client, _ = _client_with_fake_conn(responses)
    value = client.get_protein_species("P12345")
    assert value == "Drosophila melanogaster"


def test_get_protein_taxonomy_id_returns_value() -> None:
    responses = [_Response(one={"taxonomy_id": "7227"})]
    client, _ = _client_with_fake_conn(responses)
    value = client.get_protein_taxonomy_id("P12345")
    assert value == "7227"


def test_get_protein_species_taxonomy_batch() -> None:
    responses = [
        _Response(
            all=[
                {"id": "P1", "organism": "Mus musculus", "taxonomy_id": "10090"},
                {"id": "P2", "organism": "Homo sapiens", "taxonomy_id": "9606"},
            ]
        )
    ]
    client, conn = _client_with_fake_conn(responses)
    values = client.get_protein_species_taxonomy(["P1", "P2"])

    assert values == {
        "P1": {"species": "Mus musculus", "taxonomy_id": "10090"},
        "P2": {"species": "Homo sapiens", "taxonomy_id": "9606"},
    }
    sql, params = conn.executed[0]
    assert "WHERE id = ANY(%s)" in sql
    assert params == (["P1", "P2"],)


def test_get_protein_context_returns_none_if_protein_missing() -> None:
    responses = [_Response(one=None)]
    client, _ = _client_with_fake_conn(responses)

    assert client.get_protein_context("P00000") is None


def test_get_protein_context_aggregates_related_tables() -> None:
    responses = [
        _Response(one={"id": "P12345", "sequence_id": 1}),
        _Response(all=[{"code": "Q99999", "is_primary": True}]),
        _Response(all=[{"go_id": "GO:0001", "category": "mf", "evidence_code": "EXP"}]),
        _Response(all=[{"id": "AF-P12345-F1", "method": "AF2"}]),
        _Response(all=[{"id": 10, "name": "A", "sequence_id": 1, "accession_code": "Q99999"}]),
        _Response(all=[{"id": 100, "model_id": "1", "file_path": "/tmp/state1.cif"}]),
    ]
    client, _ = _client_with_fake_conn(responses)
    context = client.get_protein_context("P12345")

    assert context is not None
    assert context["protein"]["id"] == "P12345"
    assert context["accessions"][0]["code"] == "Q99999"
    assert context["go_annotations"][0]["go_id"] == "GO:0001"
    assert context["structures"][0]["id"] == "AF-P12345-F1"
    assert context["chains_by_structure"]["AF-P12345-F1"][0]["id"] == 10
    assert context["states_by_chain"][10][0]["id"] == 100
    assert "structure_3di_by_state" not in context


def test_get_protein_context_includes_3di_when_enabled() -> None:
    responses = [
        _Response(one={"id": "P12345", "sequence_id": 1}),
        _Response(all=[]),
        _Response(all=[]),
        _Response(all=[{"id": "AF-P12345-F1", "method": "AF2"}]),
        _Response(all=[{"id": 10, "name": "A", "sequence_id": 1, "accession_code": None}]),
        _Response(all=[{"id": 100, "model_id": "1", "file_path": "/tmp/state1.cif"}]),
        _Response(all=[{"id": 900, "state_id": 100, "embedding": "ABCDEF"}]),
    ]
    client, _ = _client_with_fake_conn(responses)
    context = client.get_protein_context("P12345", include_3di=True)

    assert context is not None
    assert context["structure_3di_by_state"][100][0]["id"] == 900


def test_distance_to_protein_with_model_name_and_metric() -> None:
    responses = [
        _Response(one={"id": 1, "name": "esm2_layer0"}),
        _Response(one={"distance": 0.123}),
    ]
    client, conn = _client_with_fake_conn(responses)

    distance = client.distance_to_protein(
        [0.1, 0.2],
        protein_id="P12345",
        model="esm2_layer0",
        layer_index=0,
        metric="cosine",
    )

    assert distance == pytest.approx(0.123)
    sql, params = conn.executed[1]
    assert "<=>" in sql
    assert params == ([0.1, 0.2], "P12345", 1, 0)


def test_distance_between_proteins_with_model_id_and_metric() -> None:
    responses = [_Response(one={"distance": 0.55})]
    client, conn = _client_with_fake_conn(responses)

    distance = client.distance_between_proteins(
        protein_a_id="P11111",
        protein_b_id="P22222",
        model=3,
        layer_index=2,
        metric="inner_product",
    )

    assert distance == pytest.approx(0.55)
    sql, params = conn.executed[0]
    assert "<#>" in sql
    assert params == (3, 2, "P22222", 3, 2, "P11111")


def test_connect_register_vector_accepts_single_argument(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Conn:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    conn = _Conn()
    calls: List[Any] = []

    psycopg_module = types.ModuleType("psycopg")
    psycopg_module.connect = lambda *args, **kwargs: conn  # type: ignore[attr-defined]

    pgvector_psycopg_module = types.ModuleType("pgvector.psycopg")

    def _register_vector_single(context: Any) -> None:
        calls.append(context)

    pgvector_psycopg_module.register_vector = _register_vector_single  # type: ignore[attr-defined]

    pgvector_module = types.ModuleType("pgvector")
    pgvector_module.psycopg = pgvector_psycopg_module  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "psycopg", psycopg_module)
    monkeypatch.setitem(sys.modules, "pgvector", pgvector_module)
    monkeypatch.setitem(sys.modules, "pgvector.psycopg", pgvector_psycopg_module)

    client = bd.BioDataClient(dsn="postgresql://user:pass@localhost:5432/db")
    client.connect()
    client.close()

    assert calls == [conn]
    assert conn.closed is True


def test_distance_to_protein_raises_not_found_when_missing_embedding() -> None:
    responses = [
        _Response(one={"id": 1, "name": "esm2_layer0"}),
        _Response(one=None),
    ]
    client, _ = _client_with_fake_conn(responses)

    with pytest.raises(bd.NotFoundError):
        client.distance_to_protein(
            [0.1, 0.2],
            protein_id="P12345",
            model="esm2_layer0",
            layer_index=0,
        )


def test_distance_between_proteins_raises_when_model_name_missing() -> None:
    responses = [_Response(one=None)]
    client, _ = _client_with_fake_conn(responses)

    with pytest.raises(bd.NotFoundError):
        client.distance_between_proteins(
            protein_a_id="P11111",
            protein_b_id="P22222",
            model="missing_model",
            layer_index=0,
        )


def test_neighbors_with_go_raises_when_query_embedding_missing() -> None:
    responses = [_Response(one=None)]
    client, _ = _client_with_fake_conn(responses)

    with pytest.raises(bd.NotFoundError):
        client.neighbors_with_go(
            query_uniprot_id="P12345",
            embedding_type_id=1,
        )


def test_find_nearest_neighbors_auto_pgvector_records_diagnostics(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = [_Response(), _Response(all=[("P1", 0, 0.1)])]
    client, _ = _client_with_fake_conn(responses)

    def _detect(*, device: str | None) -> bd.BackendAvailability:
        return bd.BackendAvailability(
            faiss_gpu=False,
            torch_gpu=False,
            preferred_device=None,
            torch_device=None,
            faiss_device=None,
            hardware_class="cpu",
        )

    monkeypatch.setattr(client, "_detect_backend_availability", _detect)

    neighbors = client.find_nearest_neighbors(
        [0.1, 0.2],
        embedding_type_id=1,
        k=1,
        backend="auto",
    )

    assert [neighbor.protein_id for neighbor in neighbors] == ["P1"]
    assert client.last_search_diagnostics["requested_backend"] == "auto"
    assert client.last_search_diagnostics["resolved_backend"] == "pgvector"
    assert client.last_search_diagnostics["reason"] == "auto_pgvector_threshold"


def test_find_nearest_neighbors_prefers_resident_torch_state(monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = _client_with_fake_conn([])
    client._search_state_cache["mps"] = bd.GpuSearchState(
        backend="torch_gpu",
        embedding_type_id=3,
        layer_index=0,
        metric="cosine",
        device="mps",
        ann_enabled=False,
        protein_ids=["Q1"],
        protein_rows={"Q1": [0]},
        vectors=None,
    )

    def _detect(*, device: str | None) -> bd.BackendAvailability:
        return bd.BackendAvailability(
            faiss_gpu=False,
            torch_gpu=True,
            preferred_device="mps",
            torch_device="mps",
            faiss_device=None,
            hardware_class="mps",
        )

    monkeypatch.setattr(client, "_detect_backend_availability", _detect)
    monkeypatch.setattr(
        client,
        "_find_nearest_neighbors_torch",
        lambda *args, **kwargs: [bd.Neighbor(protein_id="P2", layer_index=0, distance=0.2)],
    )

    neighbors = client.find_nearest_neighbors(
        [0.1, 0.2],
        embedding_type_id=3,
        layer_index=0,
        k=1,
        metric="cosine",
        backend="auto",
    )

    assert [neighbor.protein_id for neighbor in neighbors] == ["P2"]
    assert client.last_search_diagnostics["resolved_backend"] == "torch_gpu"
    assert client.last_search_diagnostics["reason"] == "resident_torch"
    assert client.last_search_diagnostics["resident"] is True


def test_search_state_cache_keeps_cpu_and_gpu_states_without_retaining_two_gpu_indexes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = _client_with_fake_conn([])
    loaded_backends: List[str] = []

    def _load_state(**kwargs: Any) -> bd.GpuSearchState:
        loaded_backends.append(str(kwargs["backend"]))
        return bd.GpuSearchState(
            backend=kwargs["backend"],
            embedding_type_id=kwargs["embedding_type_id"],
            layer_index=kwargs["layer_index"],
            metric=kwargs["metric"],
            device=kwargs["device"],
            ann_enabled=kwargs["ann_requested"],
            protein_ids=[],
            protein_rows={},
            vectors=None,
        )

    monkeypatch.setattr(client, "_load_gpu_search_state", _load_state)

    faiss_cpu = client._get_or_load_gpu_search_state(
        backend="faiss_cpu",
        embedding_type_id=3,
        layer_index=0,
        metric="cosine",
        device="cpu",
        ann_requested=False,
    )
    cuvs_gpu = client._get_or_load_gpu_search_state(
        backend="cuvs_gpu",
        embedding_type_id=3,
        layer_index=0,
        metric="cosine",
        device="cuda:0",
        ann_requested=False,
    )

    assert client._get_or_load_gpu_search_state(
        backend="faiss_cpu",
        embedding_type_id=3,
        layer_index=0,
        metric="cosine",
        device="cpu",
        ann_requested=False,
    ) is faiss_cpu
    assert client._get_or_load_gpu_search_state(
        backend="cuvs_gpu",
        embedding_type_id=3,
        layer_index=0,
        metric="cosine",
        device="cuda:0",
        ann_requested=False,
    ) is cuvs_gpu
    assert loaded_backends == ["faiss_cpu", "cuvs_gpu"]

    client._get_or_load_gpu_search_state(
        backend="faiss_gpu",
        embedding_type_id=3,
        layer_index=0,
        metric="cosine",
        device="cuda:0",
        ann_requested=False,
    )
    assert client._get_or_load_gpu_search_state(
        backend="cuvs_gpu",
        embedding_type_id=3,
        layer_index=0,
        metric="cosine",
        device="cuda:0",
        ann_requested=False,
    ) is not cuvs_gpu
    assert loaded_backends == ["faiss_cpu", "cuvs_gpu", "faiss_gpu", "cuvs_gpu"]


def test_find_nearest_neighbors_gpu_request_degrades_ann_to_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = _client_with_fake_conn([])

    def _detect(*, device: str | None) -> bd.BackendAvailability:
        return bd.BackendAvailability(
            faiss_gpu=False,
            torch_gpu=True,
            preferred_device="mps",
            torch_device="mps",
            faiss_device=None,
            hardware_class="mps",
        )

    monkeypatch.setattr(client, "_detect_backend_availability", _detect)
    monkeypatch.setattr(
        client,
        "_find_nearest_neighbors_torch",
        lambda *args, **kwargs: [bd.Neighbor(protein_id="P2", layer_index=0, distance=0.2)],
    )

    neighbors = client.find_nearest_neighbors(
        [0.1, 0.2],
        embedding_type_id=1,
        k=1,
        backend="gpu",
        use_ann=True,
    )

    assert [neighbor.protein_id for neighbor in neighbors] == ["P2"]
    assert client.last_search_diagnostics["resolved_backend"] == "torch_gpu"
    assert client.last_search_diagnostics["degraded"] is True
    assert client.last_search_diagnostics["ann_requested"] is True
    assert client.last_search_diagnostics["ann_used"] is False


def test_find_nearest_neighbors_gpu_request_warns_when_faiss_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = _client_with_fake_conn([])

    def _detect(*, device: str | None) -> bd.BackendAvailability:
        return bd.BackendAvailability(
            faiss_gpu=False,
            torch_gpu=True,
            preferred_device="mps",
            torch_device="mps",
            faiss_device=None,
            hardware_class="mps",
        )

    monkeypatch.setattr(client, "_detect_backend_availability", _detect)
    monkeypatch.setattr(
        client,
        "_find_nearest_neighbors_torch",
        lambda *args, **kwargs: [bd.Neighbor(protein_id="P2", layer_index=0, distance=0.2)],
    )

    with pytest.warns(RuntimeWarning, match="torch_gpu because faiss_gpu and cuvs_gpu are not available"):
        client.find_nearest_neighbors(
            [0.1, 0.2],
            embedding_type_id=1,
            k=1,
            backend="gpu",
        )


def test_find_nearest_neighbors_gpu_request_warns_when_no_accelerator_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    responses = [_Response(), _Response(all=[("P1", 0, 0.1)])]
    client, _ = _client_with_fake_conn(responses)

    def _detect(*, device: str | None) -> bd.BackendAvailability:
        return bd.BackendAvailability(
            faiss_gpu=False,
            torch_gpu=False,
            preferred_device=None,
            torch_device=None,
            faiss_device=None,
            hardware_class="cpu",
        )

    monkeypatch.setattr(client, "_detect_backend_availability", _detect)

    with pytest.warns(RuntimeWarning, match="Falling back to pgvector"):
        client.find_nearest_neighbors(
            [0.1, 0.2],
            embedding_type_id=1,
            k=1,
            backend="gpu",
        )


def test_find_nearest_neighbors_for_proteins_auto_routes_to_torch_by_batch_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = _client_with_fake_conn([])
    query_ids = [f"Q{i}" for i in range(8)]

    def _detect(*, device: str | None) -> bd.BackendAvailability:
        return bd.BackendAvailability(
            faiss_gpu=False,
            torch_gpu=True,
            preferred_device="mps",
            torch_device="mps",
            faiss_device=None,
            hardware_class="mps",
        )

    monkeypatch.setattr(client, "_detect_backend_availability", _detect)
    monkeypatch.setattr(
        client,
        "get_protein_embeddings",
        lambda protein_ids, **kwargs: {str(protein_id): [0.1, 0.2] for protein_id in protein_ids},
    )
    monkeypatch.setattr(
        client,
        "_find_nearest_neighbors_for_queries_torch",
        lambda query_ids, query_vectors, **kwargs: {
            str(query_id): [bd.Neighbor(protein_id="N1", layer_index=0, distance=0.1)]
            for query_id in query_ids
        },
    )

    grouped = client.find_nearest_neighbors_for_proteins(
        query_ids,
        embedding_type_id=1,
        k=1,
        backend="auto",
    )

    assert set(grouped.keys()) == set(query_ids)
    assert client.last_search_diagnostics["resolved_backend"] == "torch_gpu"
    assert client.last_search_diagnostics["reason"] == "auto_torch_threshold"
    assert client.last_search_diagnostics["query_count"] == len(query_ids)


def test_find_nearest_neighbors_for_proteins_auto_warns_when_faiss_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = _client_with_fake_conn([])
    query_ids = [f"Q{i}" for i in range(1000)]

    def _detect(*, device: str | None) -> bd.BackendAvailability:
        return bd.BackendAvailability(
            faiss_gpu=False,
            torch_gpu=True,
            preferred_device="mps",
            torch_device="mps",
            faiss_device=None,
            hardware_class="mps",
        )

    monkeypatch.setattr(client, "_detect_backend_availability", _detect)
    monkeypatch.setattr(
        client,
        "get_protein_embeddings",
        lambda protein_ids, **kwargs: {str(protein_id): [0.1, 0.2] for protein_id in protein_ids},
    )
    monkeypatch.setattr(
        client,
        "_find_nearest_neighbors_for_queries_torch",
        lambda query_ids, query_vectors, **kwargs: {
            str(query_id): [bd.Neighbor(protein_id="N1", layer_index=0, distance=0.1)]
            for query_id in query_ids
        },
    )

    with pytest.warns(RuntimeWarning, match="torch_gpu because faiss_gpu and cuvs_gpu are not available"):
        client.find_nearest_neighbors_for_proteins(
            query_ids,
            embedding_type_id=1,
            k=1,
            backend="auto",
        )


def test_find_nearest_neighbors_auto_ann_warns_when_degraded_to_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = _client_with_fake_conn([])
    client.backend_thresholds["mps"]["torch_gpu_min_batch"] = 1

    def _detect(*, device: str | None) -> bd.BackendAvailability:
        return bd.BackendAvailability(
            faiss_gpu=False,
            torch_gpu=True,
            preferred_device="mps",
            torch_device="mps",
            faiss_device=None,
            hardware_class="mps",
        )

    monkeypatch.setattr(client, "_detect_backend_availability", _detect)
    monkeypatch.setattr(
        client,
        "_find_nearest_neighbors_torch",
        lambda *args, **kwargs: [bd.Neighbor(protein_id="P2", layer_index=0, distance=0.2)],
    )

    with pytest.warns(RuntimeWarning, match="requested ANN-capable GPU search"):
        client.find_nearest_neighbors(
            [0.1, 0.2],
            embedding_type_id=1,
            k=1,
            backend="auto",
            use_ann=True,
        )


def test_find_nearest_neighbors_explicit_faiss_unavailable_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = _client_with_fake_conn([])

    def _detect(*, device: str | None) -> bd.BackendAvailability:
        return bd.BackendAvailability(
            faiss_gpu=False,
            torch_gpu=False,
            preferred_device=None,
            torch_device=None,
            faiss_device=None,
            hardware_class="cpu",
        )

    monkeypatch.setattr(client, "_detect_backend_availability", _detect)

    with pytest.raises(bd.BioDataError, match="faiss_gpu"):
        client.find_nearest_neighbors(
            [0.1, 0.2],
            embedding_type_id=1,
            k=1,
            backend="faiss_gpu",
        )


def test_find_nearest_neighbors_explicit_faiss_cpu_uses_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = _client_with_fake_conn([])

    def _detect(*, device: str | None) -> bd.BackendAvailability:
        return bd.BackendAvailability(
            faiss_gpu=False,
            torch_gpu=False,
            preferred_device=None,
            torch_device=None,
            faiss_device=None,
            hardware_class="cpu",
            faiss_cpu=True,
            cuvs_gpu=False,
            cuvs_device=None,
        )

    monkeypatch.setattr(client, "_detect_backend_availability", _detect)
    monkeypatch.setattr(
        client,
        "_find_nearest_neighbors_faiss_cpu",
        lambda *args, **kwargs: [bd.Neighbor(protein_id="P4", layer_index=0, distance=0.4)],
    )

    neighbors = client.find_nearest_neighbors(
        [0.1, 0.2],
        embedding_type_id=1,
        k=1,
        backend="faiss_cpu",
    )

    assert [neighbor.protein_id for neighbor in neighbors] == ["P4"]
    assert client.last_search_diagnostics["resolved_backend"] == "faiss_cpu"
    assert client.last_search_diagnostics["reason"] == "explicit_faiss_cpu"


def test_find_nearest_neighbors_explicit_faiss_cpu_unavailable_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = _client_with_fake_conn([])

    def _detect(*, device: str | None) -> bd.BackendAvailability:
        return bd.BackendAvailability(
            faiss_gpu=False,
            torch_gpu=False,
            preferred_device=None,
            torch_device=None,
            faiss_device=None,
            hardware_class="cpu",
            faiss_cpu=False,
            cuvs_gpu=False,
            cuvs_device=None,
        )

    monkeypatch.setattr(client, "_detect_backend_availability", _detect)

    with pytest.raises(bd.BioDataError, match="faiss_cpu"):
        client.find_nearest_neighbors(
            [0.1, 0.2],
            embedding_type_id=1,
            k=1,
            backend="faiss_cpu",
        )


def test_find_nearest_neighbors_explicit_cuvs_unavailable_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = _client_with_fake_conn([])

    def _detect(*, device: str | None) -> bd.BackendAvailability:
        return bd.BackendAvailability(
            faiss_gpu=False,
            torch_gpu=False,
            preferred_device=None,
            torch_device=None,
            faiss_device=None,
            hardware_class="cpu",
            cuvs_gpu=False,
            cuvs_device=None,
        )

    monkeypatch.setattr(client, "_detect_backend_availability", _detect)

    with pytest.raises(bd.BioDataError, match="cuvs_gpu"):
        client.find_nearest_neighbors(
            [0.1, 0.2],
            embedding_type_id=1,
            k=1,
            backend="cuvs_gpu",
        )


def test_find_nearest_neighbors_gpu_request_uses_cuvs_when_faiss_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = _client_with_fake_conn([])

    def _detect(*, device: str | None) -> bd.BackendAvailability:
        return bd.BackendAvailability(
            faiss_gpu=False,
            torch_gpu=True,
            preferred_device="cuda:0",
            torch_device="cuda:0",
            faiss_device=None,
            hardware_class="cuda",
            cuvs_gpu=True,
            cuvs_device="cuda:0",
        )

    monkeypatch.setattr(client, "_detect_backend_availability", _detect)
    monkeypatch.setattr(
        client,
        "_find_nearest_neighbors_cuvs",
        lambda *args, **kwargs: [bd.Neighbor(protein_id="P3", layer_index=0, distance=0.3)],
    )

    neighbors = client.find_nearest_neighbors(
        [0.1, 0.2],
        embedding_type_id=1,
        k=1,
        backend="gpu",
        use_ann=True,
    )

    assert [neighbor.protein_id for neighbor in neighbors] == ["P3"]
    assert client.last_search_diagnostics["resolved_backend"] == "cuvs_gpu"
    assert client.last_search_diagnostics["ann_used"] is True
    assert client.last_search_diagnostics["reason"] == "gpu_fallback_cuvs"


def test_find_nearest_neighbors_for_proteins_auto_routes_to_cuvs_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = _client_with_fake_conn([])
    query_ids = [f"Q{i}" for i in range(1000)]

    def _detect(*, device: str | None) -> bd.BackendAvailability:
        return bd.BackendAvailability(
            faiss_gpu=False,
            torch_gpu=True,
            preferred_device="cuda:0",
            torch_device="cuda:0",
            faiss_device=None,
            hardware_class="cuda",
            cuvs_gpu=True,
            cuvs_device="cuda:0",
        )

    monkeypatch.setattr(client, "_detect_backend_availability", _detect)
    monkeypatch.setattr(client._search, "_probe_cuda_memory", lambda **kwargs: None)
    monkeypatch.setattr(
        client,
        "get_protein_embeddings",
        lambda protein_ids, **kwargs: {str(protein_id): [0.1, 0.2] for protein_id in protein_ids},
    )
    monkeypatch.setattr(
        client,
        "_find_nearest_neighbors_for_queries_cuvs",
        lambda query_ids, query_vectors, **kwargs: {
            str(query_id): [bd.Neighbor(protein_id="N2", layer_index=0, distance=0.1)]
            for query_id in query_ids
        },
    )

    grouped = client.find_nearest_neighbors_for_proteins(
        query_ids,
        embedding_type_id=1,
        k=1,
        backend="auto",
    )

    assert set(grouped.keys()) == set(query_ids)
    assert client.last_search_diagnostics["resolved_backend"] == "cuvs_gpu"
    assert client.last_search_diagnostics["reason"] == "auto_cuvs_threshold"


def test_find_nearest_neighbors_for_proteins_auto_falls_back_to_faiss_cpu_when_gpu_memory_too_low(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = _client_with_fake_conn([])
    query_ids = [f"Q{i}" for i in range(1000)]

    def _detect(*, device: str | None) -> bd.BackendAvailability:
        return bd.BackendAvailability(
            faiss_gpu=False,
            torch_gpu=True,
            preferred_device="cuda:0",
            torch_device="cuda:0",
            faiss_device=None,
            hardware_class="cuda",
            faiss_cpu=True,
            cuvs_gpu=True,
            cuvs_device="cuda:0",
        )

    monkeypatch.setattr(client, "_detect_backend_availability", _detect)
    monkeypatch.setattr(
        client,
        "get_protein_embeddings",
        lambda protein_ids, **kwargs: {str(protein_id): [0.1, 0.2] for protein_id in protein_ids},
    )
    monkeypatch.setattr(client._search, "_probe_cuda_memory", lambda **kwargs: (1_000_000_000, 2_000_000_000))
    monkeypatch.setattr(client._search, "_estimate_gpu_bytes", lambda **kwargs: 9_000_000_000)
    monkeypatch.setattr(client._search, "_estimate_safe_gpu_batch_size", lambda **kwargs: 0)
    monkeypatch.setattr(
        client,
        "_find_nearest_neighbors_for_queries_faiss_cpu",
        lambda query_ids, query_vectors, **kwargs: {
            str(query_id): [bd.Neighbor(protein_id="CPU1", layer_index=0, distance=0.1)]
            for query_id in query_ids
        },
    )

    grouped = client.find_nearest_neighbors_for_proteins(
        query_ids,
        embedding_type_id=1,
        k=1,
        metric="l2",
        backend="auto",
        device="cuda:0",
    )

    assert set(grouped.keys()) == set(query_ids)
    assert client.last_search_diagnostics["resolved_backend"] == "faiss_cpu"
    assert client.last_search_diagnostics["reason"] == "auto_gpu_memory_fallback_cpu"
    assert client.last_search_diagnostics["estimated_bytes"] == 9_000_000_000
    assert client.last_search_diagnostics["free_bytes"] == 1_000_000_000


def test_find_nearest_neighbors_for_proteins_auto_chunks_gpu_queries_by_safe_batch_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _ = _client_with_fake_conn([])
    query_ids = [f"Q{i}" for i in range(8)]
    seen_chunks: List[int] = []
    client._search_state_cache["cuda:0"] = bd.GpuSearchState(
        backend="cuvs_gpu",
        embedding_type_id=1,
        layer_index=0,
        metric="l2",
        device="cuda:0",
        ann_enabled=False,
        protein_ids=["Q0"],
        protein_rows={"Q0": [0]},
        vectors=None,
    )

    def _detect(*, device: str | None) -> bd.BackendAvailability:
        return bd.BackendAvailability(
            faiss_gpu=False,
            torch_gpu=True,
            preferred_device="cuda:0",
            torch_device="cuda:0",
            faiss_device=None,
            hardware_class="cuda",
            faiss_cpu=True,
            cuvs_gpu=True,
            cuvs_device="cuda:0",
        )

    monkeypatch.setattr(client, "_detect_backend_availability", _detect)
    monkeypatch.setattr(
        client,
        "get_protein_embeddings",
        lambda protein_ids, **kwargs: {str(protein_id): [0.1, 0.2] for protein_id in protein_ids},
    )
    monkeypatch.setattr(client._search, "_probe_cuda_memory", lambda **kwargs: (12_000_000_000, 24_000_000_000))
    monkeypatch.setattr(client._search, "_estimate_gpu_bytes", lambda **kwargs: 2_000_000_000)
    monkeypatch.setattr(client._search, "_estimate_safe_gpu_batch_size", lambda **kwargs: 2)

    def _search_cuvs(query_ids: Sequence[str], query_vectors: Sequence[Sequence[float]], **kwargs: object) -> Dict[str, List[bd.Neighbor]]:
        seen_chunks.append(len(query_ids))
        return {
            str(query_id): [bd.Neighbor(protein_id="GPU1", layer_index=0, distance=0.1)]
            for query_id in query_ids
        }

    monkeypatch.setattr(client, "_find_nearest_neighbors_for_queries_cuvs", _search_cuvs)

    grouped = client.find_nearest_neighbors_for_proteins(
        query_ids,
        embedding_type_id=1,
        k=1,
        metric="l2",
        backend="auto",
        device="cuda:0",
    )

    assert sorted(grouped.keys()) == query_ids
    assert seen_chunks == [2, 2, 2, 2]
    assert client.last_search_diagnostics["resolved_backend"] == "cuvs_gpu"
    assert client.last_search_diagnostics["chunk_size"] == 2


def test_search_torch_state_returns_exact_neighbors_and_respects_exclusions() -> None:
    torch = pytest.importorskip("torch")
    client = bd.BioDataClient()
    normalized = search_utils.prepare_index_vectors(
        [[1.0, 0.0], [0.8, 0.2], [0.0, 1.0]],
        metric="cosine",
    )
    state = bd.GpuSearchState(
        backend="torch_gpu",
        embedding_type_id=1,
        layer_index=0,
        metric="cosine",
        device="cpu",
        ann_enabled=False,
        protein_ids=["A", "B", "C"],
        protein_rows={"A": [0], "B": [1], "C": [2]},
        vectors=torch.as_tensor(normalized, dtype=torch.float32, device="cpu"),
    )

    grouped = client._search_torch_state(
        state,
        query_ids=["Q1"],
        query_vectors=search_utils.as_numpy_matrix([[1.0, 0.0]]),
        k=2,
        per_query_excluded={"Q1": {"A"}},
    )

    assert [neighbor.protein_id for neighbor in grouped["Q1"]] == ["B", "C"]
    assert grouped["Q1"][0].distance < grouped["Q1"][1].distance


def test_search_cuvs_state_preserves_cosine_distances(monkeypatch: pytest.MonkeyPatch) -> None:
    np = pytest.importorskip("numpy")

    class _FakeDevice:
        def __init__(self, device_indices: List[int], index: int) -> None:
            self._device_indices = device_indices
            self._index = index

        def __enter__(self) -> "_FakeDevice":
            self._device_indices.append(self._index)
            return self

        def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
            return None

    class _FakeCuda:
        def __init__(self, device_indices: List[int]) -> None:
            self._device_indices = device_indices

        def Device(self, index: int) -> _FakeDevice:
            return _FakeDevice(self._device_indices, index)

    class _FakeCupy:
        float32 = np.float32

        def __init__(self) -> None:
            self.device_indices: List[int] = []
            self.cuda = _FakeCuda(self.device_indices)

        def asarray(self, values: Any, dtype: Any = None) -> Any:
            return np.asarray(values, dtype=dtype)

        def asnumpy(self, values: Any) -> Any:
            return np.asarray(values)

    def _search(index: object, query_matrix: Any, requested: int) -> tuple[Any, Any]:
        return (
            np.asarray([[0.0, 0.25]], dtype=np.float32),
            np.asarray([[0, 1]], dtype=np.int64),
        )

    fake_cupy = _FakeCupy()
    brute_force_module = types.SimpleNamespace(search=_search)
    cagra_module = types.SimpleNamespace()
    neighbors_module = types.ModuleType("cuvs.neighbors")
    setattr(neighbors_module, "brute_force", brute_force_module)
    setattr(neighbors_module, "cagra", cagra_module)
    cuvs_module = types.ModuleType("cuvs")
    setattr(cuvs_module, "neighbors", neighbors_module)

    monkeypatch.setattr(search_engines, "import_cupy", lambda: fake_cupy)
    monkeypatch.setattr(search_engines, "import_cuvs", lambda: cuvs_module)
    monkeypatch.setitem(sys.modules, "cuvs", cuvs_module)
    monkeypatch.setitem(sys.modules, "cuvs.neighbors", neighbors_module)

    state = bd.GpuSearchState(
        backend="cuvs_gpu",
        embedding_type_id=1,
        layer_index=0,
        metric="cosine",
        device="cuda:3",
        ann_enabled=False,
        protein_ids=["A", "B"],
        protein_rows={"A": [0], "B": [1]},
        vectors=np.asarray([[1.0, 0.0], [0.75, 0.25]], dtype=np.float32),
        cuvs_index=object(),
    )

    grouped = search_engines.search_cuvs_state(
        state,
        query_ids=["Q1"],
        query_vectors=search_utils.as_numpy_matrix([[1.0, 0.0]]),
        k=2,
        per_query_excluded={"Q1": set()},
    )

    assert [neighbor.protein_id for neighbor in grouped["Q1"]] == ["A", "B"]
    assert grouped["Q1"][0].distance == pytest.approx(0.0)
    assert grouped["Q1"][1].distance == pytest.approx(0.25)
    assert fake_cupy.device_indices == [3]


def test_streaming_candidate_pool_retains_exact_distance_ties() -> None:
    retained = search_engines._retain_streaming_candidates(
        {"C": 0.100003, "A": 0.100001, "B": 0.100003, "D": 0.100011},
        candidate_count=2,
    )

    assert list(retained) == ["A", "B", "C"]
    assert search_engines._streaming_boundary_has_tie(
        list(retained.items()),
        candidate_count=2,
    )


def test_search_cuvs_streaming_exact_merges_blocks_without_resident_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    np = pytest.importorskip("numpy")

    class _FakeDevice:
        def __init__(self, device_indices: List[int], index: int) -> None:
            self._device_indices = device_indices
            self._index = index

        def __enter__(self) -> "_FakeDevice":
            self._device_indices.append(self._index)
            return self

        def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
            return None

    class _FakeCuda:
        def __init__(self, device_indices: List[int]) -> None:
            self._device_indices = device_indices

        def Device(self, index: int) -> _FakeDevice:
            return _FakeDevice(self._device_indices, index)

    class _FakeCupy:
        float32 = np.float32

        def __init__(self) -> None:
            self.device_indices: List[int] = []
            self.cuda = _FakeCuda(self.device_indices)

        def asarray(self, values: Any, dtype: Any = None) -> Any:
            return np.asarray(values, dtype=dtype)

        def asnumpy(self, values: Any) -> Any:
            return np.asarray(values)

    def _build(dataset: Any, *, metric: str) -> Any:
        assert metric == "cosine"
        return dataset

    def _search(index: Any, query_matrix: Any, requested: int) -> tuple[Any, Any]:
        distances = 1.0 - np.matmul(query_matrix, index.transpose())
        indices = np.argsort(distances, axis=1)[:, :requested]
        return np.take_along_axis(distances, indices, axis=1), indices

    fake_cupy = _FakeCupy()
    brute_force_module = types.SimpleNamespace(build=_build, search=_search)
    neighbors_module = types.ModuleType("cuvs.neighbors")
    setattr(neighbors_module, "brute_force", brute_force_module)
    cuvs_module = types.ModuleType("cuvs")
    setattr(cuvs_module, "neighbors", neighbors_module)
    monkeypatch.setattr(search_engines, "import_cupy", lambda: fake_cupy)
    monkeypatch.setattr(search_engines, "import_cuvs", lambda: cuvs_module)
    monkeypatch.setitem(sys.modules, "cuvs", cuvs_module)
    monkeypatch.setitem(sys.modules, "cuvs.neighbors", neighbors_module)

    batches = [
        (["A", "B", "C"], np.asarray([[1.0, 0.0], [0.0, 1.0], [0.6, 0.4]], dtype=np.float32)),
        (["D", "E"], np.asarray([[0.8, 0.2], [0.7, 0.3]], dtype=np.float32)),
    ]
    profile = search_engines.CuvsStreamingProfile()
    grouped = search_engines.search_cuvs_streaming_exact(
        batch_source=lambda: iter(batches),
        query_ids=["Q1"],
        query_vectors=[[1.0, 0.0]],
        k=3,
        metric="cosine",
        device="cuda:2",
        layer_index=0,
        per_query_excluded={"Q1": set()},
        profile=profile,
    )

    assert [neighbor.protein_id for neighbor in grouped["Q1"]] == ["A", "D", "E"]
    assert profile.block_count == 2
    assert profile.scanned_vector_count == 5
    assert profile.cuvs_search_call_count == 2
    assert profile.tie_expansion_count == 0
    assert grouped["Q1"][0].distance == pytest.approx(0.0)
    assert fake_cupy.device_indices == [2]


def test_search_cuvs_streaming_exact_batches_query_vectors(monkeypatch: pytest.MonkeyPatch) -> None:
    np = pytest.importorskip("numpy")

    class _FakeDevice:
        def __enter__(self) -> "_FakeDevice":
            return self

        def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
            return None

    class _FakeCuda:
        def Device(self, index: int) -> _FakeDevice:
            assert index == 0
            return _FakeDevice()

    class _FakeCupy:
        float32 = np.float32
        cuda = _FakeCuda()

        def asarray(self, values: Any, dtype: Any = None) -> Any:
            return np.asarray(values, dtype=dtype)

        def asnumpy(self, values: Any) -> Any:
            return np.asarray(values)

    query_batch_sizes: List[int] = []

    def _build(dataset: Any, *, metric: str) -> Any:
        assert metric == "sqeuclidean"
        return dataset

    def _search(index: Any, query_matrix: Any, requested: int) -> tuple[Any, Any]:
        query_batch_sizes.append(int(query_matrix.shape[0]))
        distances = (query_matrix - index.transpose()) ** 2
        indices = np.argsort(distances, axis=1)[:, :requested]
        return np.take_along_axis(distances, indices, axis=1), indices

    fake_cupy = _FakeCupy()
    brute_force_module = types.SimpleNamespace(build=_build, search=_search)
    neighbors_module = types.ModuleType("cuvs.neighbors")
    setattr(neighbors_module, "brute_force", brute_force_module)
    cuvs_module = types.ModuleType("cuvs")
    setattr(cuvs_module, "neighbors", neighbors_module)
    monkeypatch.setattr(search_engines, "import_cupy", lambda: fake_cupy)
    monkeypatch.setattr(search_engines, "import_cuvs", lambda: cuvs_module)
    monkeypatch.setitem(sys.modules, "cuvs", cuvs_module)
    monkeypatch.setitem(sys.modules, "cuvs.neighbors", neighbors_module)

    profile = search_engines.CuvsStreamingProfile()
    grouped = search_engines.search_cuvs_streaming_exact(
        batch_source=lambda: iter([(
            [f"P{index:03d}" for index in range(70)],
            np.arange(70, dtype=np.float32).reshape(-1, 1),
        )]),
        query_ids=["Q1", "Q2", "Q3"],
        query_vectors=[[0.1], [30.1], [60.1]],
        k=1,
        metric="l2",
        device="cuda:0",
        layer_index=0,
        per_query_excluded={"Q1": set(), "Q2": set(), "Q3": set()},
        query_batch_size=2,
        profile=profile,
    )

    assert [grouped[query_id][0].protein_id for query_id in ("Q1", "Q2", "Q3")] == [
        "P000",
        "P030",
        "P060",
    ]
    assert query_batch_sizes == [2, 1]
    assert profile.query_batch_count == 2
    assert profile.max_query_batch_size == 2
    assert profile.cuvs_search_call_count == 2


def test_search_cuvs_streaming_exact_expands_blocks_at_canonical_distance_ties(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    np = pytest.importorskip("numpy")

    class _FakeDevice:
        def __enter__(self) -> "_FakeDevice":
            return self

        def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
            return None

    class _FakeCuda:
        def Device(self, index: int) -> _FakeDevice:
            assert index == 0
            return _FakeDevice()

    class _FakeCupy:
        float32 = np.float32
        cuda = _FakeCuda()

        def asarray(self, values: Any, dtype: Any = None) -> Any:
            return np.asarray(values, dtype=dtype)

        def asnumpy(self, values: Any) -> Any:
            return np.asarray(values)

    requested_counts: List[int] = []

    def _build(dataset: Any, *, metric: str) -> Any:
        assert metric == "cosine"
        return dataset

    def _search(index: Any, query_matrix: Any, requested: int) -> tuple[Any, Any]:
        requested_counts.append(requested)
        distances = 1.0 - np.matmul(query_matrix, index.transpose())
        indices = np.argsort(distances, axis=1)[:, :requested]
        return np.take_along_axis(distances, indices, axis=1), indices

    fake_cupy = _FakeCupy()
    brute_force_module = types.SimpleNamespace(build=_build, search=_search)
    neighbors_module = types.ModuleType("cuvs.neighbors")
    setattr(neighbors_module, "brute_force", brute_force_module)
    cuvs_module = types.ModuleType("cuvs")
    setattr(cuvs_module, "neighbors", neighbors_module)
    monkeypatch.setattr(search_engines, "import_cupy", lambda: fake_cupy)
    monkeypatch.setattr(search_engines, "import_cuvs", lambda: cuvs_module)
    monkeypatch.setitem(sys.modules, "cuvs", cuvs_module)
    monkeypatch.setitem(sys.modules, "cuvs.neighbors", neighbors_module)

    protein_ids = [f"P{row_index:03d}" for row_index in range(69)]
    grouped = search_engines.search_cuvs_streaming_exact(
        batch_source=lambda: iter([(protein_ids, np.tile([[1.0, 0.0]], (69, 1)))]),
        query_ids=["Q1"],
        query_vectors=[[1.0, 0.0]],
        k=3,
        metric="cosine",
        device="cuda:0",
        layer_index=0,
        per_query_excluded={"Q1": set()},
    )

    assert requested_counts == [68, 69]
    assert [neighbor.protein_id for neighbor in grouped["Q1"]] == ["P000", "P001", "P002"]



def test_search_cuvs_streaming_retries_only_queries_with_boundary_ties(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    np = pytest.importorskip("numpy")

    class _FakeDevice:
        def __enter__(self) -> "_FakeDevice":
            return self

        def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
            return None

    class _FakeCuda:
        def Device(self, index: int) -> _FakeDevice:
            assert index == 0
            return _FakeDevice()

    class _FakeCupy:
        float32 = np.float32
        cuda = _FakeCuda()

        def asarray(self, values: Any, dtype: Any = None) -> Any:
            return np.asarray(values, dtype=dtype)

        def asnumpy(self, values: Any) -> Any:
            return np.asarray(values)

    query_batch_sizes: List[int] = []

    def _build(dataset: Any, *, metric: str) -> Any:
        assert metric == "cosine"
        return dataset

    def _search(index: Any, query_matrix: Any, requested: int) -> tuple[Any, Any]:
        query_batch_sizes.append(int(query_matrix.shape[0]))
        distances = 1.0 - np.matmul(query_matrix, index.transpose())
        indices = np.argsort(distances, axis=1)[:, :requested]
        return np.take_along_axis(distances, indices, axis=1), indices

    fake_cupy = _FakeCupy()
    brute_force_module = types.SimpleNamespace(build=_build, search=_search)
    neighbors_module = types.ModuleType("cuvs.neighbors")
    setattr(neighbors_module, "brute_force", brute_force_module)
    cuvs_module = types.ModuleType("cuvs")
    setattr(cuvs_module, "neighbors", neighbors_module)
    monkeypatch.setattr(search_engines, "import_cupy", lambda: fake_cupy)
    monkeypatch.setattr(search_engines, "import_cuvs", lambda: cuvs_module)
    monkeypatch.setitem(sys.modules, "cuvs", cuvs_module)
    monkeypatch.setitem(sys.modules, "cuvs.neighbors", neighbors_module)
    tie_results = iter([True, False, False])
    monkeypatch.setattr(
        search_engines,
        "_streaming_boundary_has_tie",
        lambda candidates, *, candidate_count: next(tie_results),
    )

    profile = search_engines.CuvsStreamingProfile()
    grouped = search_engines.search_cuvs_streaming_exact(
        batch_source=lambda: iter([([f"P{index:03d}" for index in range(69)], np.tile([[1.0, 0.0]], (69, 1)))]),
        query_ids=["Q1", "Q2"],
        query_vectors=[[1.0, 0.0], [1.0, 0.0]],
        k=3,
        metric="cosine",
        device="cuda:0",
        layer_index=0,
        per_query_excluded={"Q1": set(), "Q2": set()},
        profile=profile,
    )

    assert sorted(grouped) == ["Q1", "Q2"]
    assert query_batch_sizes == [2, 1]
    assert profile.cuvs_search_call_count == 2
    assert profile.tie_expansion_count == 1

def test_build_cuvs_states_use_the_requested_cuda_device(monkeypatch: pytest.MonkeyPatch) -> None:
    np = pytest.importorskip("numpy")

    class _FakeDevice:
        def __init__(self, device_indices: List[int], index: int) -> None:
            self._device_indices = device_indices
            self._index = index

        def __enter__(self) -> "_FakeDevice":
            self._device_indices.append(self._index)
            return self

        def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
            return None

    class _FakeCuda:
        def __init__(self, device_indices: List[int]) -> None:
            self._device_indices = device_indices

        def Device(self, index: int) -> _FakeDevice:
            return _FakeDevice(self._device_indices, index)

    class _FakeCupy:
        float32 = np.float32

        def __init__(self) -> None:
            self.device_indices: List[int] = []
            self.cuda = _FakeCuda(self.device_indices)

        def asarray(self, values: Any, dtype: Any = None) -> Any:
            return np.asarray(values, dtype=dtype)

        def empty(self, shape: tuple[int, int], dtype: Any) -> Any:
            return np.empty(shape, dtype=dtype)

    built_metrics: List[str] = []
    built_indexes: List[object] = []

    def _build(dataset: Any, *, metric: str) -> object:
        built_metrics.append(metric)
        built_index = object()
        built_indexes.append(built_index)
        return built_index

    fake_cupy = _FakeCupy()
    brute_force_module = types.SimpleNamespace(build=_build)
    cagra_module = types.SimpleNamespace()
    neighbors_module = types.ModuleType("cuvs.neighbors")
    setattr(neighbors_module, "brute_force", brute_force_module)
    setattr(neighbors_module, "cagra", cagra_module)
    cuvs_module = types.ModuleType("cuvs")
    setattr(cuvs_module, "neighbors", neighbors_module)

    monkeypatch.setattr(search_engines, "import_cupy", lambda: fake_cupy)
    monkeypatch.setattr(search_engines, "import_cuvs", lambda: cuvs_module)
    monkeypatch.setitem(sys.modules, "cuvs", cuvs_module)
    monkeypatch.setitem(sys.modules, "cuvs.neighbors", neighbors_module)

    search_engines.build_search_state(
        backend="cuvs_gpu",
        item_ids=["A"],
        vectors=np.asarray([[1.0, 0.0]], dtype=np.float32),
        metric="cosine",
        device="cuda:2",
        ann_requested=False,
    )
    streamed = search_engines.build_cuvs_streaming_search_state(
        batches=iter([(["B"], np.asarray([[0.0, 1.0]], dtype=np.float32))]),
        vector_count=1,
        dimension=2,
        metric="cosine",
        device="cuda:3",
        ann_requested=False,
        embedding_type_id=1,
        layer_index=0,
    )

    assert fake_cupy.device_indices == [2, 3]
    assert built_metrics == ["cosine", "cosine"]
    assert streamed.protein_ids == ["B"]
    assert streamed.cuvs_index is built_indexes[1]


def test_search_faiss_state_normalizes_cosine_queries() -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("faiss")
    state = search_engines.build_search_state(
        backend="faiss_cpu",
        item_ids=["A", "B"],
        vectors=np.asarray([[1.0, 0.0], [0.8, 0.6]], dtype=np.float32),
        metric="cosine",
        device="cpu",
        ann_requested=False,
    )

    grouped = search_engines.search_faiss_state(
        state,
        query_ids=["Q1"],
        query_vectors=np.asarray([[3.0, 0.0]], dtype=np.float32),
        k=2,
        per_query_excluded={"Q1": set()},
    )

    assert [neighbor.protein_id for neighbor in grouped["Q1"]] == ["A", "B"]
    assert [neighbor.distance for neighbor in grouped["Q1"]] == pytest.approx([0.0, 0.2])



def test_search_faiss_state_returns_distinct_proteins_when_embeddings_repeat() -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("faiss")
    state = search_engines.build_search_state(
        backend="faiss_cpu",
        item_ids=["A", "A", "B", "C"],
        vectors=np.asarray(
            [[1.0, 0.0], [0.99, 0.01], [0.8, 0.2], [0.6, 0.4]],
            dtype=np.float32,
        ),
        metric="cosine",
        device="cpu",
        ann_requested=False,
    )

    grouped = search_engines.search_faiss_state(
        state,
        query_ids=["Q1"],
        query_vectors=np.asarray([[1.0, 0.0]], dtype=np.float32),
        k=3,
        per_query_excluded={"Q1": set()},
    )

    assert [neighbor.protein_id for neighbor in grouped["Q1"]] == ["A", "B", "C"]

def test_normalize_distance_bounds_cosine_and_l2_distances() -> None:
    assert search_utils.normalize_distance(
        metric="cosine",
        value=1.000001,
        l2_squared=False,
    ) == pytest.approx(0.0)
    assert search_utils.normalize_distance(
        metric="cosine",
        value=-1.000001,
        l2_squared=False,
    ) == pytest.approx(2.0)
    assert search_utils.normalize_distance(
        metric="cosine",
        value=-0.000001,
        l2_squared=False,
        cosine_value_is_distance=True,
    ) == pytest.approx(0.0)
    assert search_utils.normalize_distance(
        metric="cosine",
        value=2.000001,
        l2_squared=False,
        cosine_value_is_distance=True,
    ) == pytest.approx(2.0)
    assert search_utils.normalize_distance(
        metric="l2",
        value=-0.000001,
        l2_squared=False,
    ) == pytest.approx(0.0)


def test_as_numpy_matrix_accepts_vector_like_rows() -> None:
    np = pytest.importorskip("numpy")

    class _VectorLike:
        def __init__(self, values: Sequence[float]) -> None:
            self._values = list(values)

        def to_list(self) -> List[float]:
            return list(self._values)

    matrix = search_utils.as_numpy_matrix([_VectorLike([1.0, 2.0]), _VectorLike([3.0, 4.0])])

    assert matrix.shape == (2, 2)
    assert matrix.dtype == np.float32
    assert matrix.tolist() == [[1.0, 2.0], [3.0, 4.0]]


def test_as_numpy_matrix_prefers_vector_numpy_representation() -> None:
    np = pytest.importorskip("numpy")

    class _BinaryVectorLike:
        def __init__(self, values: Sequence[float]) -> None:
            self._values = np.asarray(values, dtype=">f2")

        def to_numpy(self) -> Any:
            return self._values

        def to_list(self) -> List[float]:
            raise AssertionError("to_list() should not be called when to_numpy() is available")

    matrix = search_utils.as_numpy_matrix([
        _BinaryVectorLike([1.0, 2.0]),
        _BinaryVectorLike([3.0, 4.0]),
    ])

    assert matrix.dtype == np.float32
    assert matrix.tolist() == [[1.0, 2.0], [3.0, 4.0]]


def test_as_numpy_matrix_reuses_float32_numpy_matrix_without_row_conversion() -> None:
    np = pytest.importorskip("numpy")

    values = np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    matrix = search_utils.as_numpy_matrix(values)

    assert matrix is values


def test_build_torch_streaming_search_state_loads_exact_store_batches_without_gpu() -> None:
    torch = pytest.importorskip("torch")

    state = search_engines.build_torch_streaming_search_state(
        batches=iter([
            (["P1"], [[1.0, 0.0]]),
            (["P2"], [[0.0, 1.0]]),
        ]),
        vector_count=2,
        dimension=2,
        metric="l2",
        device="cpu",
        embedding_type_id=3,
        layer_index=0,
    )

    assert state.backend == "torch_gpu"
    assert state.protein_ids == ["P1", "P2"]
    assert state.protein_rows == {"P1": [0], "P2": [1]}
    tensor = torch.as_tensor(state.vectors)
    assert tensor[0].tolist() == pytest.approx([1.0, 0.0])
    assert tensor[1].tolist() == pytest.approx([0.0, 1.0])




def test_iter_embedding_index_batches_requests_binary_vector_decoding() -> None:
    client, conn = _client_with_fake_conn([
        _Response(all=[(11, [1.0, 2.0]), (12, [3.0, 4.0])]),
    ])

    batches = list(client.iter_embedding_index_batches(embedding_type_id=3, layer_index=0, batch_size=1))

    assert [batch.sequence_ids for batch in batches] == [[11], [12]]
    assert [batch.vectors.tolist() for batch in batches] == [[[1.0, 2.0]], [[3.0, 4.0]]]
    assert conn.cursor_options[-1][1]


def test_iter_protein_embedding_index_batches_merges_identifier_and_vector_streams_locally() -> None:
    client, conn = _client_with_fake_conn([
        _Response(all=[(10, "UNUSED"), (11, "P2"), (12, "P1")]),
        _Response(all=[(11, [1.0, 2.0]), (12, [3.0, 4.0])]),
    ])

    batches = list(client.iter_protein_embedding_index_batches(embedding_type_id=3, layer_index=0, batch_size=1))

    assert [batch.protein_ids for batch in batches] == [["P2"], ["P1"]]
    assert [batch.sequence_ids for batch in batches] == [[11], [12]]
    assert [batch.vectors.tolist() for batch in batches] == [[[1.0, 2.0]], [[3.0, 4.0]]]
    sql_statements = [sql for sql, _ in conn.executed]
    assert all("JOIN protein" not in sql for sql in sql_statements)
    assert all("ORDER BY sequence_id" in sql for sql in sql_statements)
    assert all(binary for _, binary in conn.cursor_options)


def test_exact_cuvs_state_loads_protein_vectors_in_streaming_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    client, _ = _client_with_fake_conn([])
    expected_state = object()
    seen: Dict[str, Any] = {}

    monkeypatch.setattr(client, "embedding_index_dimension", lambda embedding_type_id, layer_index: 2)
    monkeypatch.setattr(
        client._search,
        "_protein_search_vector_count",
        lambda **kwargs: 2,
    )
    monkeypatch.setattr(
        client._search,
        "_iter_protein_search_vector_batches",
        lambda **kwargs: iter([(["P1", "P2"], [[1.0, 0.0], [0.0, 1.0]])]),
    )
    monkeypatch.setattr(
        client,
        "_load_search_vectors",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("full matrix loading should not run")),
    )

    def _build_streaming_state(**kwargs: Any) -> object:
        seen.update(kwargs)
        seen["batches"] = list(kwargs["batches"])
        return expected_state

    monkeypatch.setattr(search_service, "build_cuvs_streaming_search_state", _build_streaming_state)

    state = client._search.load_gpu_search_state(
        backend="cuvs_gpu",
        embedding_type_id=3,
        layer_index=0,
        metric="cosine",
        device="cuda:0",
        ann_requested=False,
    )

    assert state is expected_state
    assert seen["vector_count"] == 2
    assert seen["dimension"] == 2
    assert seen["batches"] == [(["P1", "P2"], [[1.0, 0.0], [0.0, 1.0]])]


def test_exact_faiss_state_uses_a_configured_portable_exact_store(monkeypatch: pytest.MonkeyPatch) -> None:
    client = bd.BioDataClient()
    expected_state = object()
    seen: Dict[str, Any] = {}
    inspection = types.SimpleNamespace(
        state="current",
        manifest=types.SimpleNamespace(vector_count=2, dimension=2),
    )

    class _ExactStoreManager:
        def load_exact_store(self, **kwargs: Any) -> Any:
            seen["load"] = kwargs
            return inspection

        def iter_exact_store_batches(self, received_inspection: Any, *, batch_size: int) -> Any:
            seen["inspection"] = received_inspection
            seen["batch_size"] = batch_size
            return iter([(["P1", "P2"], [[1.0, 0.0], [0.0, 1.0]])])

    client._index_manager = _ExactStoreManager()
    client._index_database_label = "test-database"

    def _build_streaming_state(**kwargs: Any) -> object:
        seen["build"] = kwargs
        seen["batches"] = list(kwargs["batches"])
        return expected_state

    monkeypatch.setattr(search_service, "build_faiss_streaming_search_state", _build_streaming_state)

    state = client._search.load_gpu_search_state(
        backend="faiss_cpu",
        embedding_type_id=3,
        layer_index=0,
        metric="cosine",
        device="cpu",
        ann_requested=False,
    )

    assert state is expected_state
    assert seen["load"] == {
        "database_label": "test-database",
        "embedding_type_id": 3,
        "layer_index": 0,
        "source_revision": None,
    }
    assert seen["inspection"] is inspection
    assert seen["batches"] == [(["P1", "P2"], [[1.0, 0.0], [0.0, 1.0]])]


def test_exact_cuvs_state_uses_a_configured_portable_exact_store(monkeypatch: pytest.MonkeyPatch) -> None:
    client = bd.BioDataClient()
    expected_state = object()
    seen: Dict[str, Any] = {}
    inspection = types.SimpleNamespace(
        state="current",
        manifest=types.SimpleNamespace(vector_count=2, dimension=2),
    )

    class _ExactStoreManager:
        def load_exact_store(self, **kwargs: Any) -> Any:
            seen["load"] = kwargs
            return inspection

        def iter_exact_store_batches(self, received_inspection: Any, *, batch_size: int) -> Any:
            seen["inspection"] = received_inspection
            seen["batch_size"] = batch_size
            return iter([(["P1", "P2"], [[1.0, 0.0], [0.0, 1.0]])])

    client._index_manager = _ExactStoreManager()
    client._index_database_label = "test-database"

    def _build_streaming_state(**kwargs: Any) -> object:
        seen["build"] = kwargs
        seen["batches"] = list(kwargs["batches"])
        return expected_state

    monkeypatch.setattr(search_service, "build_cuvs_streaming_search_state", _build_streaming_state)

    state = client._search.load_gpu_search_state(
        backend="cuvs_gpu",
        embedding_type_id=3,
        layer_index=0,
        metric="cosine",
        device="cuda:0",
        ann_requested=False,
    )

    assert state is expected_state
    assert seen["load"] == {
        "database_label": "test-database",
        "embedding_type_id": 3,
        "layer_index": 0,
        "source_revision": None,
    }
    assert seen["inspection"] is inspection
    assert seen["build"]["device"] == "cuda:0"
    assert seen["batches"] == [(["P1", "P2"], [[1.0, 0.0], [0.0, 1.0]])]


def test_exact_torch_state_uses_a_configured_portable_exact_store(monkeypatch: pytest.MonkeyPatch) -> None:
    client = bd.BioDataClient()
    expected_state = object()
    seen: Dict[str, Any] = {}
    inspection = types.SimpleNamespace(
        state="current",
        manifest=types.SimpleNamespace(vector_count=2, dimension=2),
    )

    class _ExactStoreManager:
        def load_exact_store(self, **kwargs: Any) -> Any:
            seen["load"] = kwargs
            return inspection

        def iter_exact_store_batches(self, received_inspection: Any, *, batch_size: int) -> Any:
            seen["inspection"] = received_inspection
            seen["batch_size"] = batch_size
            return iter([(["P1", "P2"], [[1.0, 0.0], [0.0, 1.0]])])

    client._index_manager = _ExactStoreManager()
    client._index_database_label = "test-database"

    def _build_streaming_state(**kwargs: Any) -> object:
        seen["build"] = kwargs
        seen["batches"] = list(kwargs["batches"])
        return expected_state

    monkeypatch.setattr(search_service, "build_torch_streaming_search_state", _build_streaming_state)

    state = client._search.load_gpu_search_state(
        backend="torch_gpu",
        embedding_type_id=3,
        layer_index=0,
        metric="cosine",
        device="cuda:0",
        ann_requested=False,
    )

    assert state is expected_state
    assert seen["load"] == {
        "database_label": "test-database",
        "embedding_type_id": 3,
        "layer_index": 0,
        "source_revision": None,
    }
    assert seen["inspection"] is inspection
    assert seen["build"]["device"] == "cuda:0"
    assert seen["batches"] == [(["P1", "P2"], [[1.0, 0.0], [0.0, 1.0]])]


def test_health_check_reports_missing_tables() -> None:
    responses = [
        _Response(one=("BioData",), description=[("current_database",)]),
        _Response(one=("16.3",), description=[("server_version",)]),
        _Response(one=(True,), description=[("exists",)]),
        _Response(all=[{"table_name": "protein"}, {"table_name": "sequence"}]),
    ]
    client, _ = _client_with_fake_conn(responses)

    status = client.health_check()

    assert status["database"] == "BioData"
    assert status["pgvector_installed"] is True
    assert "sequence_embeddings" in status["missing_tables"]


def test_transaction_commits_when_autocommit_disabled() -> None:
    client, conn = _client_with_fake_conn([], autocommit=False)
    with client.transaction():
        pass
    assert conn.committed is True
    assert conn.rolled_back is False


def test_transaction_rolls_back_on_error() -> None:
    client, conn = _client_with_fake_conn([], autocommit=False)
    with pytest.raises(RuntimeError):
        with client.transaction():
            raise RuntimeError("boom")
    assert conn.rolled_back is True
