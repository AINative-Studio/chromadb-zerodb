"""Tests for chromadb-zerodb Client and Collection."""

import json
from unittest.mock import MagicMock, patch

import pytest

from chromadb_zerodb import Client, Collection
from chromadb_zerodb.client import Client as ClientClass
from chromadb_zerodb.provision import _load_cached_credentials, _save_credentials


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

FAKE_KEY = "zdb_test_key_123"
FAKE_PROJECT = "proj_test_456"


@pytest.fixture
def client():
    """Create a client with fake credentials (no auto-provision)."""
    return Client(api_key=FAKE_KEY, project_id=FAKE_PROJECT, base_url="https://fake.zerodb.test")


@pytest.fixture
def collection(client):
    """Create a test collection."""
    return client.create_collection("test_docs")


# ---------------------------------------------------------------------------
# Client tests
# ---------------------------------------------------------------------------

class TestClient:
    def test_create_collection(self, client):
        col = client.create_collection("my_col")
        assert isinstance(col, Collection)
        assert col.name == "my_col"

    def test_create_collection_threads_project_id(self, client):
        """core#10221: Collection must carry the Client's project_id so a
        later call site (core#10222) can switch its request paths to the
        project-scoped /v1/projects/{project_id}/database/vectors/* routes
        -- the generic /api/v1/zerodb/vectors/* path this SDK currently
        calls has no project-scoping concept at all (resolves only via the
        API key's owning user), so project_id must come from the Collection
        itself, not be inferred backend-side."""
        col = client.create_collection("my_col")
        assert col._project_id == FAKE_PROJECT

    def test_get_collection(self, client):
        client.create_collection("existing")
        col = client.get_collection("existing")
        assert col.name == "existing"

    def test_get_collection_threads_project_id(self, client):
        client.create_collection("existing")
        col = client.get_collection("existing")
        assert col._project_id == FAKE_PROJECT

    def test_get_or_create_collection_new(self, client):
        col = client.get_or_create_collection("new_col")
        assert col.name == "new_col"
        assert "new_col" in client.list_collections()

    def test_get_or_create_collection_existing(self, client):
        client.create_collection("existing")
        col = client.get_or_create_collection("existing")
        assert col.name == "existing"

    def test_list_collections(self, client):
        client.create_collection("a")
        client.create_collection("b")
        names = client.list_collections()
        assert "a" in names
        assert "b" in names

    def test_delete_collection(self, client):
        client.create_collection("to_delete")
        with patch.object(Collection, "_delete_all"):
            client.delete_collection("to_delete")
        assert "to_delete" not in client.list_collections()

    def test_headers_set(self, client):
        headers = client._session.headers
        assert headers["Authorization"] == f"Bearer {FAKE_KEY}"
        assert headers["X-Project-ID"] == FAKE_PROJECT

    def test_heartbeat_success(self, client):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.raise_for_status = MagicMock()
        with patch.object(client._session, "request", return_value=mock_resp):
            ts = client.heartbeat()
            assert ts > 0

    def test_heartbeat_failure(self, client):
        with patch.object(client._session, "request", side_effect=Exception("down")):
            ts = client.heartbeat()
            assert ts == 0


# ---------------------------------------------------------------------------
# Collection tests
# ---------------------------------------------------------------------------

class TestCollection:
    def test_prefixed_id(self, collection):
        assert collection._prefixed_id("doc1") == "test_docs::doc1"

    def test_strip_prefix(self, collection):
        assert collection._strip_prefix("test_docs::doc1") == "doc1"
        assert collection._strip_prefix("other::doc1") == "other::doc1"

    def test_add_requires_docs_or_embeddings(self, collection):
        with pytest.raises(ValueError, match="documents.*embeddings"):
            collection.add(ids=["id1"])

    def test_add_with_documents(self, collection):
        mock_embed_resp = MagicMock()
        mock_embed_resp.status_code = 200
        mock_embed_resp.json.return_value = {
            "data": [{"embedding": [0.1, 0.2, 0.3]}]
        }
        mock_embed_resp.raise_for_status = MagicMock()

        mock_upsert_resp = MagicMock()
        mock_upsert_resp.status_code = 200
        mock_upsert_resp.json.return_value = {"ok": True}
        mock_upsert_resp.raise_for_status = MagicMock()

        call_count = 0

        def side_effect(method, url, **kwargs):
            nonlocal call_count
            call_count += 1
            if "/embeddings" in url:
                return mock_embed_resp
            return mock_upsert_resp

        with patch.object(collection._session, "request", side_effect=side_effect):
            collection.add(documents=["hello world"], ids=["id1"])

        # Should have called embeddings + upsert
        assert call_count == 2

    def test_add_calls_project_scoped_url(self, collection):
        """core#10222: upsert must hit the project-scoped
        /v1/projects/{project_id}/database/vectors/upsert path, not the
        old unscoped /api/v1/zerodb/vectors/upsert path."""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"ok": True}
        mock_resp.raise_for_status = MagicMock()

        with patch.object(collection._session, "request", return_value=mock_resp) as mock_req:
            collection.add(embeddings=[[0.1, 0.2]], ids=["id1"], documents=["hello"])

        called_url = mock_req.call_args.args[1]
        assert called_url.endswith(f"/v1/projects/{FAKE_PROJECT}/database/vectors/upsert")

        called_body = mock_req.call_args.kwargs["json"]
        assert called_body["vector_id"] == "test_docs::id1"
        assert called_body["vector_embedding"] == [0.1, 0.2]
        assert called_body["document"] == "hello"
        assert called_body["namespace"] == "test_docs"

    def test_add_with_embeddings_directly(self, collection):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"ok": True}
        mock_resp.raise_for_status = MagicMock()

        with patch.object(collection._session, "request", return_value=mock_resp):
            collection.add(
                embeddings=[[0.1, 0.2, 0.3]],
                ids=["id1"],
                documents=["hello"],
            )

    def test_add_auto_generates_ids(self, collection):
        mock_embed_resp = MagicMock()
        mock_embed_resp.status_code = 200
        mock_embed_resp.json.return_value = {"data": [{"embedding": [0.1, 0.2]}]}
        mock_embed_resp.raise_for_status = MagicMock()

        mock_upsert_resp = MagicMock()
        mock_upsert_resp.status_code = 200
        mock_upsert_resp.json.return_value = {"ok": True}
        mock_upsert_resp.raise_for_status = MagicMock()

        def side_effect(method, url, **kwargs):
            if "/embeddings" in url:
                return mock_embed_resp
            return mock_upsert_resp

        with patch.object(collection._session, "request", side_effect=side_effect):
            # Should not raise — IDs auto-generated
            collection.add(documents=["doc1"])

    def test_query_requires_input(self, collection):
        with pytest.raises(ValueError, match="query_texts or query_embeddings"):
            collection.query()

    def test_query_with_texts(self, collection):
        mock_embed_resp = MagicMock()
        mock_embed_resp.status_code = 200
        mock_embed_resp.json.return_value = {"data": [{"embedding": [0.1, 0.2]}]}
        mock_embed_resp.raise_for_status = MagicMock()

        mock_search_resp = MagicMock()
        mock_search_resp.status_code = 200
        mock_search_resp.json.return_value = {
            "results": [
                {
                    "vector_id": "test_docs::id1",
                    "document": "hello world",
                    "vector_metadata": {"topic": "greetings"},
                    "distance": 0.05,
                },
                {
                    "vector_id": "test_docs::id2",
                    "document": "goodbye world",
                    "vector_metadata": {},
                    "distance": 0.15,
                },
            ]
        }
        mock_search_resp.raise_for_status = MagicMock()

        def side_effect(method, url, **kwargs):
            if "/embeddings" in url:
                return mock_embed_resp
            return mock_search_resp

        with patch.object(collection._session, "request", side_effect=side_effect):
            results = collection.query(query_texts=["hello"], n_results=2)

        assert results["ids"] == [["id1", "id2"]]
        assert results["documents"] == [["hello world", "goodbye world"]]
        assert results["distances"] == [[0.05, 0.15]]
        assert results["metadatas"][0][0].get("topic") == "greetings"

    def test_query_with_embeddings(self, collection):
        mock_search_resp = MagicMock()
        mock_search_resp.status_code = 200
        mock_search_resp.json.return_value = {"results": []}
        mock_search_resp.raise_for_status = MagicMock()

        with patch.object(collection._session, "request", return_value=mock_search_resp):
            results = collection.query(query_embeddings=[[0.1, 0.2]], n_results=5)

        assert results["ids"] == [[]]

    def test_query_falls_back_to_vectors_key_on_old_server(self, collection):
        """core#11508: the server standardized search responses on the
        canonical `results` key (core#11495), with `vectors` kept as a
        deprecated-but-populated alias on /database/vectors/search. This
        client must prefer `results` but still work against an OLD server
        that only ever returns `vectors` (pre-#11495), so results must not
        silently become empty for a customer still on an older deploy."""
        mock_search_resp = MagicMock()
        mock_search_resp.status_code = 200
        mock_search_resp.json.return_value = {
            # No "results" key at all -- simulates a pre-#11495 server.
            "vectors": [
                {
                    "vector_id": "test_docs::id1",
                    "document": "hello world",
                    "vector_metadata": {"topic": "greetings"},
                    "distance": 0.05,
                },
            ],
            "total_count": 1,
            "search_time_ms": 1.2,
        }
        mock_search_resp.raise_for_status = MagicMock()

        with patch.object(collection._session, "request", return_value=mock_search_resp):
            results = collection.query(query_embeddings=[[0.1, 0.2]], n_results=1)

        assert results["ids"] == [["id1"]]
        assert results["documents"] == [["hello world"]]
        assert results["distances"] == [[0.05]]

    def test_query_prefers_results_over_vectors_key(self, collection):
        """core#11508: when a (hypothetical, defensively-handled) response
        carries both keys, `results` must win -- it's the canonical key
        going forward, `vectors` is the deprecated alias."""
        mock_search_resp = MagicMock()
        mock_search_resp.status_code = 200
        mock_search_resp.json.return_value = {
            "results": [
                {
                    "vector_id": "test_docs::canonical",
                    "document": "from results",
                    "vector_metadata": {},
                    "distance": 0.01,
                },
            ],
            "vectors": [
                {
                    "vector_id": "test_docs::deprecated",
                    "document": "from vectors alias",
                    "vector_metadata": {},
                    "distance": 0.99,
                },
            ],
        }
        mock_search_resp.raise_for_status = MagicMock()

        with patch.object(collection._session, "request", return_value=mock_search_resp):
            results = collection.query(query_embeddings=[[0.1, 0.2]], n_results=1)

        assert results["ids"] == [["canonical"]]
        assert results["documents"] == [["from results"]]

    def test_query_calls_project_scoped_url(self, collection):
        """core#10224: search must hit the project-scoped vectors/search
        path with the real VectorSearchRequest field names (query_vector,
        namespace, metadata_filter) -- not the old vector/filter shape."""
        mock_search_resp = MagicMock()
        mock_search_resp.status_code = 200
        mock_search_resp.json.return_value = {"results": []}
        mock_search_resp.raise_for_status = MagicMock()

        with patch.object(collection._session, "request", return_value=mock_search_resp) as mock_req:
            collection.query(query_embeddings=[[0.1, 0.2]], n_results=5, where={"topic": "x"})

        called_url = mock_req.call_args.args[1]
        assert called_url.endswith(f"/v1/projects/{FAKE_PROJECT}/database/vectors/search")

        called_body = mock_req.call_args.kwargs["json"]
        assert called_body["query_vector"] == [0.1, 0.2]
        assert called_body["limit"] == 5
        assert called_body["namespace"] == "test_docs"
        assert called_body["metadata_filter"] == {"topic": "x"}

    def test_get_by_ids(self, collection):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "vector_id": "test_docs::id1",
            "document": "hello",
            "vector_metadata": {"key": "val"},
        }
        mock_resp.raise_for_status = MagicMock()

        with patch.object(collection._session, "request", return_value=mock_resp):
            result = collection.get(ids=["id1"])

        assert result["ids"] == ["id1"]
        assert result["documents"] == ["hello"]
        assert result["metadatas"][0]["key"] == "val"

    def test_get_missing_id_skipped(self, collection):
        error_resp = MagicMock()
        error_resp.status_code = 404
        http_error = MagicMock(spec=Exception)
        exc = Exception("404")
        exc.response = error_resp
        from requests.exceptions import HTTPError
        exc = HTTPError(response=error_resp)

        with patch.object(collection._session, "request", side_effect=exc):
            result = collection.get(ids=["nonexistent"])

        assert result["ids"] == []

    def test_delete_by_ids(self, collection):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.raise_for_status = MagicMock()

        with patch.object(collection._session, "request", return_value=mock_resp) as mock_req:
            collection.delete(ids=["id1", "id2"])

        assert mock_req.call_count == 2

    def test_delete_missing_id_ignored(self, collection):
        from requests.exceptions import HTTPError
        error_resp = MagicMock()
        error_resp.status_code = 404
        exc = HTTPError(response=error_resp)

        with patch.object(collection._session, "request", side_effect=exc):
            # Should not raise
            collection.delete(ids=["nonexistent"])

    def test_get_calls_project_scoped_url(self, collection):
        """core#10222: get-by-id must hit the project-scoped vectors
        path, with vector_id as a path segment and namespace as a query
        param."""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"vector_id": "test_docs::id1", "document": "hello", "vector_metadata": {}}
        mock_resp.raise_for_status = MagicMock()

        with patch.object(collection._session, "request", return_value=mock_resp) as mock_req:
            collection.get(ids=["id1"])

        called_url = mock_req.call_args.args[1]
        assert called_url.endswith(f"/v1/projects/{FAKE_PROJECT}/database/vectors/test_docs::id1")
        assert mock_req.call_args.kwargs["params"] == {"namespace": "test_docs"}

    def test_delete_calls_project_scoped_url(self, collection):
        """core#10224: delete must hit the project-scoped vectors path,
        with vector_id as a path segment and namespace as a query param --
        same shape as get."""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.raise_for_status = MagicMock()

        with patch.object(collection._session, "request", return_value=mock_resp) as mock_req:
            collection.delete(ids=["id1"])

        called_url = mock_req.call_args.args[1]
        assert called_url.endswith(f"/v1/projects/{FAKE_PROJECT}/database/vectors/test_docs::id1")
        assert mock_req.call_args.kwargs["params"] == {"namespace": "test_docs"}

    def test_count(self, collection):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"total_count": 42}
        mock_resp.raise_for_status = MagicMock()

        with patch.object(collection._session, "request", return_value=mock_resp):
            assert collection.count() == 42

    def test_count_calls_project_scoped_url(self, collection):
        """core#10224: stats must hit the project-scoped vectors/stats
        path with namespace as a query param, and read the real
        VectorStatsResponse field name (total_count, not total_vectors)."""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"total_count": 7}
        mock_resp.raise_for_status = MagicMock()

        with patch.object(collection._session, "request", return_value=mock_resp) as mock_req:
            collection.count()

        called_url = mock_req.call_args.args[1]
        assert called_url.endswith(f"/v1/projects/{FAKE_PROJECT}/database/vectors/stats")
        assert mock_req.call_args.kwargs["params"] == {"namespace": "test_docs"}

    def test_count_on_error(self, collection):
        from requests.exceptions import HTTPError
        error_resp = MagicMock()
        error_resp.status_code = 500
        exc = HTTPError(response=error_resp)

        with patch.object(collection._session, "request", side_effect=exc):
            assert collection.count() == 0

    def test_delete_all_calls_project_scoped_urls(self, collection):
        """core#10224: _delete_all (used by Client.delete_collection) must
        list via the project-scoped vectors path with namespace filtering
        server-side, then delete each returned vector_id via the same
        project-scoped per-vector path -- not the old client-side
        ID-prefix filtering."""
        list_resp = MagicMock()
        list_resp.status_code = 200
        list_resp.json.return_value = {
            "vectors": [{"vector_id": "test_docs::a"}, {"vector_id": "test_docs::b"}]
        }
        list_resp.raise_for_status = MagicMock()

        delete_resp = MagicMock()
        delete_resp.status_code = 200
        delete_resp.raise_for_status = MagicMock()

        calls = []

        def side_effect(method, url, **kwargs):
            calls.append((method, url, kwargs.get("params")))
            if method == "GET":
                return list_resp
            return delete_resp

        with patch.object(collection._session, "request", side_effect=side_effect):
            collection._delete_all()

        list_calls = [c for c in calls if c[0] == "GET"]
        assert len(list_calls) == 1
        assert list_calls[0][1].endswith(f"/v1/projects/{FAKE_PROJECT}/database/vectors")
        assert list_calls[0][2] == {"namespace": "test_docs", "limit": 1000}

        delete_calls = [c for c in calls if c[0] == "DELETE"]
        assert len(delete_calls) == 2
        assert delete_calls[0][1].endswith(f"/v1/projects/{FAKE_PROJECT}/database/vectors/test_docs::a")
        assert delete_calls[1][1].endswith(f"/v1/projects/{FAKE_PROJECT}/database/vectors/test_docs::b")

    def test_upsert_delegates_to_add(self, collection):
        with patch.object(collection, "add") as mock_add:
            collection.upsert(ids=["id1"], documents=["doc1"])
            mock_add.assert_called_once_with(
                ids=["id1"], documents=["doc1"], embeddings=None, metadatas=None
            )

    def test_update_delegates_to_add(self, collection):
        with patch.object(collection, "add") as mock_add:
            collection.update(ids=["id1"], documents=["doc1"])
            mock_add.assert_called_once_with(
                ids=["id1"], documents=["doc1"], embeddings=None, metadatas=None
            )


# ---------------------------------------------------------------------------
# Provision tests
# ---------------------------------------------------------------------------

class TestProvision:
    def test_load_cached_credentials_missing(self, tmp_path):
        with patch("chromadb_zerodb.provision.CREDENTIALS_PATH", tmp_path / "creds.json"):
            key, pid = _load_cached_credentials()
            assert key is None
            assert pid is None

    def test_save_and_load_credentials(self, tmp_path):
        creds_path = tmp_path / "creds.json"
        with patch("chromadb_zerodb.provision.CREDENTIALS_PATH", creds_path):
            _save_credentials("key123", "proj456")
            key, pid = _load_cached_credentials()
            assert key == "key123"
            assert pid == "proj456"

    def test_auto_provision_from_env(self):
        with patch.dict("os.environ", {"ZERODB_API_KEY": "envkey", "ZERODB_PROJECT_ID": "envproj"}):
            from chromadb_zerodb.provision import auto_provision
            key, pid = auto_provision()
            assert key == "envkey"
            assert pid == "envproj"


# ---------------------------------------------------------------------------
# Integration-style test (full flow with mocks)
# ---------------------------------------------------------------------------

class TestIntegrationFlow:
    def test_full_add_query_flow(self):
        """Simulate: create client -> create collection -> add -> query."""
        client = Client(api_key=FAKE_KEY, project_id=FAKE_PROJECT, base_url="https://fake.test")
        col = client.create_collection("knowledge")

        mock_upsert_resp = MagicMock()
        mock_upsert_resp.status_code = 200
        mock_upsert_resp.json.return_value = {"ok": True}
        mock_upsert_resp.raise_for_status = MagicMock()

        mock_search_resp = MagicMock()
        mock_search_resp.status_code = 200
        mock_search_resp.json.return_value = {
            "results": [
                {
                    "vector_id": "knowledge::d1",
                    "document": "Python is great",
                    "vector_metadata": {},
                    "distance": 0.02,
                },
            ]
        }
        mock_search_resp.raise_for_status = MagicMock()

        call_log = []

        def side_effect(method, url, **kwargs):
            call_log.append((method, url))
            if "/embeddings" in url:
                # Return correct number of embeddings based on input
                body = kwargs.get("json", {})
                inputs = body.get("input", [])
                n = len(inputs) if isinstance(inputs, list) else 1
                embed_resp = MagicMock()
                embed_resp.status_code = 200
                embed_resp.json.return_value = {
                    "data": [{"embedding": [0.1 * (i + 1), 0.2, 0.3]} for i in range(n)]
                }
                embed_resp.raise_for_status = MagicMock()
                return embed_resp
            if "/search" in url:
                return mock_search_resp
            return mock_upsert_resp

        with patch.object(col._session, "request", side_effect=side_effect):
            col.add(
                documents=["Python is great", "JavaScript too"],
                ids=["d1", "d2"],
            )
            results = col.query(query_texts=["best language"], n_results=1)

        assert results["ids"] == [["d1"]]
        assert results["documents"] == [["Python is great"]]
        assert len(call_log) >= 4  # embed + 2 upserts + embed + search


# ---------------------------------------------------------------------------
# Old-path non-regression (core#10224, bullet 2 / core#10223's decision)
# ---------------------------------------------------------------------------
#
# core#10223 decided the OLD /api/v1/zerodb/vectors/* path stays
# permanently supported server-side (no deprecation warnings, no sunset)
# -- but that is a decision about what the SERVER keeps accepting from
# OTHER, older callers. It says nothing about THIS SDK, which should
# never construct a request to that old path again now that #10221/#10222
# landed. These tests pin that: every live vectors operation goes through
# the single _vectors_path() chokepoint, and nothing in the module
# references the old unscoped path as a literal URL.

import inspect
import re

import chromadb_zerodb.collection as collection_module


class TestOldVectorsPathNotCalled:
    OLD_PATH_LITERAL = "/api/v1/zerodb/vectors"

    def test_vectors_path_is_the_single_url_builder_for_vector_ops(self, collection):
        """Every public Collection method that talks to the vectors API
        (add/query/get/delete/count/_delete_all) must route through
        _vectors_path() -- not construct a vectors URL by any other
        means. Proven by patching _vectors_path itself and confirming
        every one of these methods calls through it at least once."""
        with patch.object(
            collection, "_vectors_path", wraps=collection._vectors_path
        ) as spy, patch.object(collection._session, "request") as mock_req:
            mock_resp = MagicMock()
            mock_resp.status_code = 200
            mock_resp.json.return_value = {"vectors": [], "total_count": 0}
            mock_resp.raise_for_status = MagicMock()
            mock_req.return_value = mock_resp

            collection.add(embeddings=[[0.1]], ids=["x"], documents=["d"])
            collection.query(query_embeddings=[[0.1]])
            collection.get(ids=["x"])
            collection.delete(ids=["x"])
            collection.count()
            collection._delete_all()

        assert spy.call_count >= 6, (
            "expected every vectors operation (add/query/get/delete/count/"
            "_delete_all) to route through _vectors_path(); if a new call "
            "site bypasses it, this count drops and the test catches the "
            "same class of bug core#10213 originally found"
        )

    def test_no_live_code_references_the_old_unscoped_vectors_path(self):
        """The OLD /api/v1/zerodb/vectors/* literal must not appear as an
        actual string CONSTANT used by live code (an f-string, a literal
        passed to a function, etc.) -- only inside docstrings/comments
        explaining the history (core#10213/#10222). Uses the real AST
        rather than a line-text scan so a docstring mentioning the old
        path (as collection.py's own module already does, deliberately,
        to document WHY _vectors_path looks the way it does) is correctly
        excluded, while a real live reference anywhere -- even reformatted
        across lines -- would still be caught."""
        import ast

        source = inspect.getsource(collection_module)
        tree = ast.parse(source)

        docstring_nodes = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                doc = ast.get_docstring(node, clean=False)
                if doc is not None:
                    # The docstring is the first statement's Constant node.
                    body = getattr(node, "body", [])
                    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                        docstring_nodes.add(id(body[0].value))

        offending = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and self.OLD_PATH_LITERAL in node.value
            and id(node) not in docstring_nodes
        ]
        assert offending == [], (
            f"found the deprecated path in a non-docstring string constant "
            f"at line(s) {[n.lineno for n in offending]} -- this is live "
            f"code, not doc text"
        )

    def test_vectors_path_output_never_matches_the_old_unscoped_shape(self, collection):
        """Defends the actual URL _vectors_path() produces, not just the
        source text -- a future refactor could remove the docstring
        comment above but still regress the real returned path. Checks
        every suffix shape exercised by the real call sites."""
        for suffix in ("", "/upsert", "/search", "/stats", f"/{collection.name}::id1"):
            built = collection._vectors_path(suffix)
            assert not re.match(r"^/api/v1/zerodb/vectors", built), (
                f"_vectors_path({suffix!r}) returned {built!r}, which matches "
                "the old deprecated shape"
            )
            assert built.startswith(f"/v1/projects/{collection._project_id}/database/vectors")
