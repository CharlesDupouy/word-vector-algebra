"""Tests for the GloVe whole-word arithmetic engine and FastAPI endpoints."""

import unittest

from fastapi.testclient import TestClient

from app import app
from embeddings import Term, WordEmbeddingEngine


class TestWordEmbeddingApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = WordEmbeddingEngine()
        cls.engine.load()

    def test_engine_arithmetic_and_knn_vs_raw_nn(self) -> None:
        self.assertGreater(len(self.engine.words), 300_000)
        self.assertNotIn(",", self.engine.word_to_idx)

        # Classic analogy with input exclusion -> queen
        res_excl = self.engine.arithmetic(
            [Term("king", 1), Term("man", -1), Term("woman", 1)],
            k=5,
            exclude_inputs=True,
        )
        self.assertTrue(res_excl["ok"])
        self.assertEqual(res_excl["top_result"]["word"], "queen")
        self.assertEqual(len(res_excl["neighbors"]), 5)
        self.assertEqual(res_excl["raw_nn_without_exclusion"]["word"], "king")
        self.assertTrue(res_excl["raw_nn_without_exclusion"]["is_input"])

        # Without exclusion -> raw 1-NN snaps back to input operand 'king'
        res_raw = self.engine.arithmetic(
            [Term("king", 1), Term("man", -1), Term("woman", 1)],
            k=5,
            exclude_inputs=False,
        )
        self.assertTrue(res_raw["ok"])
        self.assertEqual(res_raw["top_result"]["word"], "king")

        # Geographical & syntactic analogies
        cap = self.engine.arithmetic(
            [Term("paris", 1), Term("france", -1), Term("italy", 1)], k=3
        )
        self.assertEqual(cap["top_result"]["word"], "rome")

        tense = self.engine.arithmetic(
            [Term("walking", 1), Term("walk", -1), Term("swim", 1)], k=3
        )
        self.assertEqual(tense["top_result"]["word"], "swimming")

    def test_engine_edge_cases(self) -> None:
        cancelled = self.engine.arithmetic(
            [Term("king", 1), Term("king", -1)], k=5
        )
        self.assertFalse(cancelled["ok"])
        self.assertIn("cancelled", cancelled["error"].lower())

        unknown = self.engine.arithmetic([Term("quueen", 1)], k=5)
        self.assertFalse(unknown["ok"])
        self.assertEqual(unknown["unknown_words"][0]["word"], "quueen")
        self.assertGreater(len(unknown["unknown_words"][0]["suggestions"]), 0)

        res = self.engine.arithmetic(
            [Term("paris", 1), Term("france", -1), Term("italy", 1)], k=4
        )
        pts = res["projection_2d"]["points"]
        roles = {p["role"] for p in pts}
        self.assertTrue({"add", "sub", "resultant", "neighbor"}.issubset(roles))
        self.assertGreater(sum(res["projection_2d"]["explained_variance_pct"]), 0)

    def test_api_endpoints(self) -> None:
        with TestClient(app) as client:
            root = client.get("/")
            self.assertEqual(root.status_code, 200)
            self.assertIn("Word Vector Algebra", root.text)

            health = client.get("/api/health")
            self.assertEqual(health.status_code, 200)
            hdata = health.json()
            self.assertTrue(hdata["ready"])
            self.assertEqual(hdata["dimensions"], 100)

            sug = client.get("/api/suggest?q=que&limit=5")
            self.assertEqual(sug.status_code, 200)
            self.assertIn("queen", sug.json()["suggestions"])

            arith = client.post(
                "/api/arithmetic",
                json={
                    "terms": [
                        {"word": "king", "sign": 1, "weight": 1},
                        {"word": "man", "sign": -1, "weight": 1},
                        {"word": "woman", "sign": 1, "weight": 1},
                    ],
                    "k": 6,
                    "exclude_inputs": True,
                },
            )
            self.assertEqual(arith.status_code, 200)
            adata = arith.json()
            self.assertTrue(adata["ok"])
            self.assertEqual(adata["top_result"]["word"], "queen")
            self.assertEqual(len(adata["neighbors"]), 6)

            nb = client.get("/api/neighbors/coffee?k=5")
            self.assertEqual(nb.status_code, 200)
            self.assertTrue(nb.json()["ok"])
            self.assertEqual(len(nb.json()["neighbors"]), 5)


if __name__ == "__main__":
    unittest.main()
