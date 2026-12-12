from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest

from CBBIO import (
    ExactStoreReadProfile,
    ExactVectorBatch,
    IndexBuildSpec,
    IndexKey,
    IndexManager,
    IndexVectorBatch,
    SearchIndexError,
    SearchIndexStaleError,
)


def test_index_manager_builds_persists_and_updates_an_ivf_pq_index(tmp_path: Path) -> None:
    numpy = pytest.importorskip("numpy")
    pytest.importorskip("faiss")
    key = IndexKey(
        database_label="test-database",
        embedding_type_id=3,
        layer_index=0,
        metric="cosine",
        dimension=4,
    )
    manager = IndexManager(tmp_path)
    vectors = numpy.asarray(
        [[1.0, 0.1 * index, 0.2, 0.3] for index in range(16)],
        dtype=numpy.float32,
    )
    sequence_ids = numpy.arange(100, 116, dtype=numpy.int64)

    def _source() -> Iterable[ExactVectorBatch]:
        return [
            ExactVectorBatch(
                sequence_ids=sequence_ids[:8],
                protein_ids=[f"P{index}" for index in range(8)],
                vectors=vectors[:8],
            ),
            ExactVectorBatch(
                sequence_ids=sequence_ids[8:],
                protein_ids=[f"P{index}" for index in range(8, 16)],
                vectors=vectors[8:],
            ),
        ]

    manifest = manager.build_ivf_pq(
        key,
        _source,
        source_revision="16",
        spec=IndexBuildSpec(nlist=2, subquantizers=2, bits_per_code=1, training_sample_size=16, nprobe=1),
    )

    assert manifest.vector_count == 16
    assert manifest.index_parameters["training_sample_seed"] == 0
    assert manifest.index_parameters["training_sample_strategy"] == "smallest_splitmix64_sequence_id"
    assert manager.artifact_for(key).index_path.is_file()
    assert manager.inspect(key, source_revision="16").state == "current"
    assert manager.inspect(key, source_revision="17").state == "stale"
    first_inspection = manager.inspect(key, source_revision="16")
    assert first_inspection.artifact.index_path.is_file()
    assert first_inspection.artifact.manifest_path.is_file()
    assert (manager.artifact_for(key).directory / "current").is_symlink()

    class _VectorLike:
        def __init__(self, values: list[float]) -> None:
            self._values = values

        def to_list(self) -> list[float]:
            return self._values

    search_manager = IndexManager(tmp_path, search_nprobe=2)
    index = search_manager.load(key)
    assert int(index.nprobe) == 2

    candidates = search_manager.search(
        index,
        _VectorLike(vectors[0].tolist()),
        key=key,
        candidate_count=16,
    )

    assert {candidate.sequence_id for candidate in candidates} == set(sequence_ids.tolist())

    appended = manager.append_ivf_pq(
        key,
        [
            IndexVectorBatch(
                sequence_ids=numpy.asarray([200], dtype=numpy.int64),
                vectors=numpy.asarray([[1.0, 1.8, 0.2, 0.3]], dtype=numpy.float32),
            )
        ],
        source_revision="17",
    )

    assert appended.vector_count == 17
    assert manager.inspect(key, source_revision="17").state == "current"
    current_inspection = manager.inspect(key, source_revision="17")
    assert current_inspection.artifact.index_path != first_inspection.artifact.index_path
    assert current_inspection.artifact.manifest_path != first_inspection.artifact.manifest_path
    assert first_inspection.artifact.index_path.is_file()
    assert first_inspection.artifact.manifest_path.is_file()
    assert manager.artifact_for(key).index_path.resolve() == current_inspection.artifact.index_path


def test_index_manager_keeps_the_current_generation_when_a_rebuild_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    numpy = pytest.importorskip("numpy")
    pytest.importorskip("faiss")
    key = IndexKey(
        database_label="test-database",
        embedding_type_id=3,
        layer_index=0,
        metric="cosine",
        dimension=4,
    )
    manager = IndexManager(tmp_path)
    vectors = numpy.asarray(
        [[1.0, 0.1 * index, 0.2, 0.3] for index in range(16)],
        dtype=numpy.float32,
    )
    sequence_ids = numpy.arange(100, 116, dtype=numpy.int64)

    def _source() -> Iterable[ExactVectorBatch]:
        return [
            ExactVectorBatch(
                sequence_ids=sequence_ids,
                protein_ids=[f"P{index}" for index in range(16)],
                vectors=vectors,
            )
        ]

    spec = IndexBuildSpec(nlist=2, subquantizers=2, bits_per_code=1, training_sample_size=16, nprobe=1)
    manager.build_ivf_pq(key, _source, source_revision="16", spec=spec)
    before = manager.inspect(key, source_revision="16")

    def _fail_to_write_manifest(*args: object, **kwargs: object) -> None:
        raise OSError("simulated manifest write failure")

    monkeypatch.setattr(manager, "_write_manifest", _fail_to_write_manifest)

    with pytest.raises(OSError, match="simulated manifest write failure"):
        manager.build_ivf_pq(key, _source, source_revision="17", spec=spec, overwrite=True)

    after = manager.inspect(key, source_revision="16")
    assert after.state == "current"
    assert after.artifact.index_path == before.artifact.index_path
    assert after.artifact.manifest_path == before.artifact.manifest_path


def test_index_manager_uses_a_deterministic_training_sample_from_the_full_stream(tmp_path: Path) -> None:
    numpy = pytest.importorskip("numpy")
    key = IndexKey(
        database_label="test-database",
        embedding_type_id=3,
        layer_index=0,
        metric="l2",
        dimension=2,
    )
    manager = IndexManager(tmp_path)
    sequence_ids = numpy.arange(1, 101, dtype=numpy.int64)
    vectors = numpy.column_stack((sequence_ids, sequence_ids * 10)).astype(numpy.float32)

    def _source(batch_size: int) -> Iterable[IndexVectorBatch]:
        return [
            IndexVectorBatch(sequence_ids=sequence_ids[start : start + batch_size], vectors=vectors[start : start + batch_size])
            for start in range(0, len(sequence_ids), batch_size)
        ]

    sample_by_sevens = manager._collect_training_sample(_source(7), key=key, sample_size=10, seed=20260919)
    sample_by_thirteens = manager._collect_training_sample(_source(13), key=key, sample_size=10, seed=20260919)

    assert sample_by_sevens.tolist() == sample_by_thirteens.tolist()
    assert int(sample_by_sevens[:, 0].max()) > 10


def test_index_manager_builds_and_streams_a_portable_exact_store(tmp_path: Path) -> None:
    numpy = pytest.importorskip("numpy")
    key = IndexKey(
        database_label="test-database",
        embedding_type_id=3,
        layer_index=0,
        metric="cosine",
        dimension=2,
    )
    manager = IndexManager(tmp_path)
    vectors = numpy.asarray([[1.0, 0.5], [0.25, 2.0], [1.5, 1.25]], dtype=numpy.float32)

    def _source() -> Iterable[ExactVectorBatch]:
        return [
            ExactVectorBatch(
                sequence_ids=[11, 12],
                protein_ids=["P1", "P2"],
                vectors=vectors[:2],
            ),
            ExactVectorBatch(
                sequence_ids=[13],
                protein_ids=["P3"],
                vectors=vectors[2:],
            ),
        ]

    manifest = manager.build_exact_store(key, _source, source_revision="3")
    inspection = manager.load_exact_store(
        database_label="test-database",
        embedding_type_id=3,
        layer_index=0,
        source_revision="3",
    )
    read_profile = ExactStoreReadProfile()
    batches = list(manager.iter_exact_store_batches(inspection, batch_size=2, profile=read_profile))
    float16_batches = list(
        manager.iter_exact_store_batches(
            inspection,
            batch_size=2,
            vector_dtype="float16",
        ),
    )
    query_vectors, aliases_by_query, sequence_ids_by_query = manager.get_exact_store_query_context(
        inspection,
        ["P2", "missing"],
    )
    protein_ids_by_sequence_id = manager.get_exact_store_protein_ids_by_sequence_id(
        inspection,
        [11, 13, 99],
    )
    distances = manager._exact_store_candidate_distances(
        inspection,
        vectors[0],
        ["P2", "P1"],
        metric="cosine",
    )

    assert manifest.vector_count == 3
    assert manifest.source_read_seconds is not None
    assert manifest.source_read_seconds >= 0.0
    assert manifest.vector_write_seconds is not None
    assert manifest.vector_write_seconds >= 0.0
    assert manifest.metadata_write_seconds is not None
    assert manifest.metadata_write_seconds >= 0.0
    assert inspection.manifest is not None
    assert inspection.manifest.vector_write_seconds == pytest.approx(manifest.vector_write_seconds)
    assert distances["P1"] == pytest.approx(0.0)
    assert distances["P2"] > distances["P1"]
    assert inspection.artifact.vectors_path.stat().st_size == 3 * 2 * 2
    assert float16_batches[0][1].dtype == numpy.float16
    assert query_vectors["P2"].tolist() == pytest.approx(vectors[1].tolist())
    assert aliases_by_query["P2"] == {"P2"}
    assert aliases_by_query["missing"] == {"missing"}
    assert sequence_ids_by_query["P2"] == {12}
    assert sequence_ids_by_query["missing"] == set()
    assert protein_ids_by_sequence_id == {11: ["P1"], 13: ["P3"], 99: []}
    assert read_profile.batch_count == 2
    assert read_profile.vector_count == 3
    assert read_profile.sqlite_fetch_seconds >= 0.0
    assert read_profile.vector_read_cast_seconds >= 0.0
    assert [protein_ids for protein_ids, _ in batches] == [["P1", "P2"], ["P3"]]
    assert numpy.vstack([batch_vectors for _, batch_vectors in batches]) == pytest.approx(vectors, abs=0.001)

    reused_manifest = manager.build_exact_store(key, source_revision="3")

    assert reused_manifest == manifest


def test_index_manager_builds_ivf_pq_from_a_shared_portable_exact_store(tmp_path: Path) -> None:
    numpy = pytest.importorskip("numpy")
    pytest.importorskip("faiss")
    key = IndexKey(
        database_label="test-database",
        embedding_type_id=3,
        layer_index=0,
        metric="cosine",
        dimension=4,
    )
    manager = IndexManager(tmp_path)
    vectors = numpy.asarray(
        [[1.0, 0.1 * index, 0.2, 0.3] for index in range(16)],
        dtype=numpy.float32,
    )
    source_calls = 0

    def _source() -> Iterable[ExactVectorBatch]:
        nonlocal source_calls
        source_calls += 1
        return [
            ExactVectorBatch(
                sequence_ids=numpy.arange(100, 116, dtype=numpy.int64),
                protein_ids=[f"P{index}" for index in range(16)],
                vectors=vectors,
            )
        ]

    manifest = manager.build_ivf_pq(
        key,
        _source,
        source_revision="16",
        spec=IndexBuildSpec(nlist=2, subquantizers=2, bits_per_code=1, training_sample_size=16, nprobe=1),
        batch_size=4,
    )
    l2_key = IndexKey(
        database_label="test-database",
        embedding_type_id=3,
        layer_index=0,
        metric="l2",
        dimension=4,
    )
    manager.build_ivf_pq(
        l2_key,
        _source,
        source_revision="16",
        spec=IndexBuildSpec(nlist=2, subquantizers=2, bits_per_code=1, training_sample_size=16, nprobe=1),
        batch_size=4,
    )

    inspection = manager.load_exact_store(
        database_label="test-database",
        embedding_type_id=3,
        layer_index=0,
        source_revision="16",
    )

    assert manifest.vector_count == 16
    assert inspection.manifest is not None
    assert source_calls == 1


def test_index_manager_raises_stale_error_when_exact_store_revision_differs(tmp_path: Path) -> None:
    numpy = pytest.importorskip("numpy")
    key = IndexKey(
        database_label="test-database",
        embedding_type_id=3,
        layer_index=0,
        metric="cosine",
        dimension=2,
    )
    manager = IndexManager(tmp_path)

    def _source() -> Iterable[ExactVectorBatch]:
        return [
            ExactVectorBatch(
                sequence_ids=numpy.asarray([1], dtype=numpy.int64),
                protein_ids=["P1"],
                vectors=numpy.asarray([[1.0, 0.5]], dtype=numpy.float32),
            )
        ]

    manager.build_exact_store(key, _source, source_revision="1")

    with pytest.raises(SearchIndexStaleError, match="revision"):
        manager.build_ivf_pq(
            key,
            source_revision="2",
            spec=IndexBuildSpec(nlist=1, subquantizers=1, bits_per_code=1, training_sample_size=1, nprobe=1),
        )


def test_index_manager_removes_staging_generation_when_exact_store_build_fails(tmp_path: Path) -> None:
    numpy = pytest.importorskip("numpy")
    key = IndexKey(
        database_label="test-database",
        embedding_type_id=3,
        layer_index=0,
        metric="cosine",
        dimension=2,
    )
    manager = IndexManager(tmp_path)

    def _source() -> Iterable[ExactVectorBatch]:
        yield ExactVectorBatch(
            sequence_ids=numpy.asarray([1], dtype=numpy.int64),
            protein_ids=["P1"],
            vectors=numpy.asarray([[1.0, 0.5]], dtype=numpy.float32),
        )
        raise RuntimeError("source failed")

    with pytest.raises(RuntimeError, match="source failed"):
        manager.build_exact_store(key, _source, source_revision="1")

    generations = manager.exact_store_artifact_for(
        database_label="test-database",
        embedding_type_id=3,
        layer_index=0,
    ).directory / "generations"
    assert list(generations.glob(".*.tmp")) == []




def test_index_manager_raises_value_error_when_search_nprobe_is_not_positive(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="search_nprobe"):
        IndexManager(tmp_path, search_nprobe=0)
    with pytest.raises(ValueError, match="training_sample_seed"):
        IndexBuildSpec(nlist=1, training_sample_seed=-1)


def test_exact_store_candidate_distances_uses_the_nearest_copy_per_protein(tmp_path: Path) -> None:
    numpy = pytest.importorskip("numpy")
    key = IndexKey(
        database_label="test-database",
        embedding_type_id=3,
        layer_index=0,
        metric="cosine",
        dimension=2,
    )
    manager = IndexManager(tmp_path)
    vectors = numpy.asarray(
        [[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]],
        dtype=numpy.float32,
    )

    def _source() -> Iterable[ExactVectorBatch]:
        return [
            ExactVectorBatch(
                sequence_ids=[11, 12, 13],
                protein_ids=["P1", "P1", "P2"],
                vectors=vectors,
            )
        ]

    manager.build_exact_store(key, _source, source_revision="3")
    inspection = manager.load_exact_store(
        database_label="test-database",
        embedding_type_id=3,
        layer_index=0,
        source_revision="3",
    )

    distances = manager._exact_store_candidate_distances(
        inspection,
        vectors[0],
        ["P1", "P2"],
        metric="cosine",
    )

    assert distances["P1"] == pytest.approx(0.0)
    assert distances["P2"] > distances["P1"]


def test_exact_store_grouped_candidate_distances_match_individual_scores(tmp_path: Path) -> None:
    numpy = pytest.importorskip("numpy")
    key = IndexKey(
        database_label="test-database",
        embedding_type_id=3,
        layer_index=0,
        metric="cosine",
        dimension=2,
    )
    manager = IndexManager(tmp_path)
    vectors = numpy.asarray(
        [[1.0, 0.0], [0.8, 0.2], [0.0, 1.0], [0.5, 0.5]],
        dtype=numpy.float32,
    )

    def _source() -> Iterable[ExactVectorBatch]:
        return [
            ExactVectorBatch(
                sequence_ids=[11, 12, 13, 14],
                protein_ids=["P1", "P1", "P2", "P3"],
                vectors=vectors,
            )
        ]

    manager.build_exact_store(key, _source, source_revision="4")
    inspection = manager.load_exact_store(
        database_label="test-database",
        embedding_type_id=3,
        layer_index=0,
        source_revision="4",
    )
    query_vectors = {"Q1": vectors[0], "Q2": vectors[2]}
    candidate_ids_by_query = {"Q1": ["P3", "P1", "P2"], "Q2": ["P1", "P2"]}

    grouped_distances = manager._exact_store_grouped_candidate_distances(
        inspection,
        query_vectors,
        candidate_ids_by_query,
        metric="cosine",
    )

    for query_id, candidate_ids in candidate_ids_by_query.items():
        individual_distances = manager._exact_store_candidate_distances(
            inspection,
            query_vectors[query_id],
            candidate_ids,
            metric="cosine",
        )
        assert grouped_distances[query_id] == pytest.approx(individual_distances)


def _build_two_dimensional_exact_store(tmp_path: Path) -> tuple[IndexManager, Any]:
    numpy = pytest.importorskip("numpy")
    key = IndexKey(
        database_label="test-database",
        embedding_type_id=3,
        layer_index=0,
        metric="cosine",
        dimension=2,
    )
    manager = IndexManager(tmp_path)
    vectors = numpy.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=numpy.float32)

    def _source() -> Iterable[ExactVectorBatch]:
        return [ExactVectorBatch(sequence_ids=[11, 12], protein_ids=["P1", "P2"], vectors=vectors)]

    manager.build_exact_store(key, _source, source_revision="1")
    inspection = manager.load_exact_store(
        database_label="test-database",
        embedding_type_id=3,
        layer_index=0,
        source_revision="1",
    )
    return manager, inspection


def test_exact_store_grouped_candidate_distances_rejects_wrong_query_dimension_without_stored_candidates(
    tmp_path: Path,
) -> None:
    manager, inspection = _build_two_dimensional_exact_store(tmp_path)

    with pytest.raises(SearchIndexError, match="query dimension must be 2, got 3"):
        manager._exact_store_grouped_candidate_distances(
            inspection,
            {"Q1": [1.0, 0.0, 0.0]},
            {"Q1": ["MISSING"]},
            metric="cosine",
        )


def test_exact_store_grouped_candidate_distances_returns_empty_scores_for_queries_without_candidates(
    tmp_path: Path,
) -> None:
    manager, inspection = _build_two_dimensional_exact_store(tmp_path)

    distances = manager._exact_store_grouped_candidate_distances(
        inspection,
        {"Q1": [1.0, 0.0, 0.0], "Q2": [1.0, 0.0]},
        {"Q1": [], "Q2": ["P1"]},
        metric="cosine",
    )

    assert distances["Q1"] == {}
    assert distances["Q2"]["P1"] == pytest.approx(0.0)
