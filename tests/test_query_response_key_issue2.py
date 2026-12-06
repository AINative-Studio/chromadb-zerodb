"""Regression tests: query() must read the key ZeroDB actually returns — Refs #2.

`Collection.query()` always returned zero matches. It read

    results.get("results", results.get("matches", []))

but ZeroDB's `/v1/projects/{id}/database/vectors/search` responds with the
`VectorSearchResult` schema:

    {"vectors": [...], "total_count": N, "search_time_ms": F}

Neither `results` nor `matches` exists in that response, so the chain fell
through to `[]` on every call — no exception, no warning. A user swaps
`chromadb` for `chromadb-zerodb`, writes succeed, and every query comes back
empty.

Confirmed in the published wheel (`chromadb_zerodb-0.1.0-py3-none-any.whl`), so
this affected installed users, not just the repo. `get()` in the same file read
`"vectors"` correctly — the author knew the shape; `query()` was never updated.

These tests pin the real response shape so the two code paths cannot drift apart
again.
"""

from unittest.mock import MagicMock, patch

import pytest

from chromadb_zerodb import Client

FAKE_KEY = "zdb_test_key_123"
FAKE_PROJECT = "proj_test_456"

# Exactly what ZeroDB returns from /database/vectors/search.
VECTOR_SEARCH_RESPONSE = {
    "vectors": [
        {
            "vector_id": "test_docs::doc1",
            "document": "unique marker alpha7",
            "vector_metadata": {"topic": "testing"},
            "similarity": 0.98,
            "distance": 0.02,
            "namespace": "test_docs",
        }
    ],
    "total_count": 1,
    "search_time_ms": 12.3,
}


@pytest.fixture
def collection():
    client = Client(
        api_key=FAKE_KEY, project_id=FAKE_PROJECT, base_url="https://fake.zerodb.test"
    )
    return client.create_collection("test_docs")


def _mock_response(payload):
    resp = MagicMock()
    resp.json.return_value = payload
    resp.status_code = 200
    return resp


class TestQueryReadsVectorsKey:
    def test_query_returns_the_match_from_a_vectors_envelope(self, collection):
        """The core defect: a real match must not be silently dropped."""
        with patch.object(
            collection, "_request", return_value=_mock_response(VECTOR_SEARCH_RESPONSE)
        ):
            out = collection.query(query_embeddings=[[0.1] * 384], n_results=5)

        assert out["ids"][0] == ["doc1"], (
            f"query() dropped the match — got {out['ids'][0]!r}. This is the #2 "
            "defect: reading 'results'/'matches' from a 'vectors' envelope."
        )
        assert out["documents"][0] == ["unique marker alpha7"]
        assert out["metadatas"][0] == [{"topic": "testing"}]

    def test_query_returns_empty_for_a_genuinely_empty_result(self, collection):
        """Empty must still mean empty — the fix must not invent rows."""
        with patch.object(
            collection,
            "_request",
            return_value=_mock_response({"vectors": [], "total_count": 0}),
        ):
            out = collection.query(query_embeddings=[[0.1] * 384], n_results=5)
        assert out["ids"][0] == []
        assert out["documents"][0] == []


class TestQueryToleratesOtherShapes:
    """Fallbacks are kept so a server-side shape change cannot break this again."""

    def test_still_reads_a_results_envelope(self, collection):
        payload = {"results": [{"vector_id": "test_docs::r1", "document": "from results"}]}
        with patch.object(collection, "_request", return_value=_mock_response(payload)):
            out = collection.query(query_embeddings=[[0.1] * 384], n_results=5)
        assert out["ids"][0] == ["r1"]

    def test_still_reads_a_bare_list(self, collection):
        payload = [{"vector_id": "test_docs::l1", "document": "from list"}]
        with patch.object(collection, "_request", return_value=_mock_response(payload)):
            out = collection.query(query_embeddings=[[0.1] * 384], n_results=5)
        assert out["ids"][0] == ["l1"]


class TestQueryPrefersCanonicalResultsKey:
    """core#11495 (2026-12-05) standardized the server's search endpoints on
    a canonical `results` key, keeping `vectors` fully populated as a
    deprecated alias for backward compat. core#11508 asks every SDK client
    to prefer that new canonical key. These tests pin that order so a
    regression (reverting to `vectors`-first, as this file's own history
    briefly did) is caught."""

    def test_prefers_results_when_server_sends_both_keys(self, collection):
        """This is the real current server shape post-#11495: both keys are
        present with identical data. `results` must win."""
        payload = {
            "results": [{"vector_id": "test_docs::canonical", "document": "via results"}],
            "vectors": [{"vector_id": "test_docs::canonical", "document": "via results"}],
            "total_count": 1,
            "total_results": 1,
            "search_time_ms": 1.0,
            "processing_time_ms": 1.0,
        }
        with patch.object(collection, "_request", return_value=_mock_response(payload)):
            out = collection.query(query_embeddings=[[0.1] * 384], n_results=5)
        assert out["ids"][0] == ["canonical"]

    def test_prefers_results_even_when_vectors_differs(self, collection):
        """If the two keys ever disagreed, `results` -- the canonical key --
        must be the one read, never the deprecated `vectors` alias."""
        payload = {
            "results": [{"vector_id": "test_docs::new", "document": "canonical"}],
            "vectors": [{"vector_id": "test_docs::old", "document": "deprecated alias"}],
        }
        with patch.object(collection, "_request", return_value=_mock_response(payload)):
            out = collection.query(query_embeddings=[[0.1] * 384], n_results=5)
        assert out["ids"][0] == ["new"]
        assert out["documents"][0] == ["canonical"]


class TestQueryAndGetAgreeOnTheKey:
    """
    `get()` already read 'vectors' correctly while `query()` did not. Asserting
    both read it keeps the two paths from drifting apart again.
    """

    def test_get_also_reads_vectors(self, collection):
        payload = {"vectors": [{"vector_id": "test_docs::g1", "document": "via get"}]}
        with patch.object(collection, "_request", return_value=_mock_response(payload)):
            out = collection.get(ids=["g1"])
        assert "g1" in out["ids"]
