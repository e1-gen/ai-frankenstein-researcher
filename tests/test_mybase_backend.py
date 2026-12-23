import unittest
from unittest import mock

from retrieval.backends import MyBaseBackend, create_backend


class Response:
    def raise_for_status(self):
        return None

    def json(self):
        return {
            "schema": "mybase-search-v1", "collection": "unified", "result_count": 1,
            "results": [{
                "document_id": "arxiv:1", "paper_id": "1", "source": "arxiv",
                "title": "Grounded", "abstract": "Evidence", "score": 0.8,
                "published": "2026-01-01", "url": "https://example.test/1",
            }],
        }


class HTTP:
    def post(self, url, json, timeout, headers=None):
        self.call = (url, json, timeout)
        self.headers = headers
        return Response()


class MyBaseBackendTest(unittest.TestCase):
    def test_remote_module_maps_hydrated_evidence(self):
        http = HTTP()
        backend = MyBaseBackend(url="http://mybase/search", http=http)
        result = backend.search("question", 5)
        self.assertEqual(result.backend, "mybase")
        self.assertEqual(result.collection, "unified")
        self.assertEqual(result.papers[0]["abstract"], "Evidence")
        self.assertEqual(http.call[1], {"query": "question", "limit": 5})

    def test_factory_exposes_mybase(self):
        self.assertIsInstance(create_backend("mybase", http=HTTP()), MyBaseBackend)


class PicoBackendTest(unittest.TestCase):
    def test_preserves_full_evidence_and_passport(self):
        class PicoResponse(Response):
            def json(self):
                value = super().json()
                value["schema"] = "pico-search-v1"
                value["results"][0].update(abstract="evidence " * 400,
                    passport={"canonical_id": "OPENALEX::W1"}, graph_hooks={"mentions": []})
                return value
        class PicoHTTP(HTTP):
            def post(self, url, json, timeout, headers=None):
                self.call = (url, json, timeout)
                self.headers = headers
                return PicoResponse()
        http = PicoHTTP()
        result = create_backend("pico", url="http://pico/search", http=http, api_key="x" * 32).search("economics", 3)
        self.assertEqual(result.backend, "pico")
        self.assertEqual(len(result.papers[0]["abstract"]), 3600)
        self.assertEqual(result.papers[0]["payload"]["passport"]["canonical_id"], "OPENALEX::W1")
        self.assertEqual(http.call[1], {"query": "economics", "limit": 3})
        self.assertEqual(http.headers, {"Authorization": "Bearer " + "x" * 32})

    def test_rejects_wrong_tool_schema(self):
        with self.assertRaisesRegex(RuntimeError, "unexpected PICO"):
            create_backend("pico", http=HTTP(), api_key="x" * 32).search("economics", 3)

    def test_requires_separate_pico_key(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "PICO_API_KEY"):
                create_backend("pico", http=HTTP())


if __name__ == "__main__":
    unittest.main()
