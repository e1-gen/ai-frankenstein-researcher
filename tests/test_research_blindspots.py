import unittest

import research_only as ro


class BlindSpotQueryTests(unittest.TestCase):
    def setUp(self):
        self.old_budget = ro.SEARCH_QUERIES_PER_SUBMISSION
        ro.SEARCH_QUERIES_PER_SUBMISSION = 6

    def tearDown(self):
        ro.SEARCH_QUERIES_PER_SUBMISSION = self.old_budget

    def test_frontier_query_budget_reserves_two_blind_spots(self):
        submission = {
            "submission": "PR#999",
            "name": "Depth recurrence + QK-Gain + GPTQ",
            "description": "A recurrent transformer with test-time training",
        }
        queries = ro.build_search_queries(submission)

        self.assertEqual(6, len(queries))
        self.assertGreaterEqual(
            sum(query in ro.BLIND_SPOT_QUERIES for query in queries),
            2,
        )

    def test_blind_spot_rotation_is_deterministic_and_varied(self):
        first = ro.build_search_queries({"submission": "PR#100", "name": "Baseline"})
        repeat = ro.build_search_queries({"submission": "PR#100", "name": "Baseline"})
        other = ro.build_search_queries({"submission": "PR#101", "name": "Baseline"})

        self.assertEqual(first, repeat)
        self.assertNotEqual(
            [q for q in first if q in ro.BLIND_SPOT_QUERIES],
            [q for q in other if q in ro.BLIND_SPOT_QUERIES],
        )

    def test_hypothesis_prompt_requires_new_mechanism_and_six_axis_audit(self):
        prompt = ro.build_hypothesis_prompt(
            {"submission": "PR#1", "name": "Baseline", "description": "", "bpb": 1.2},
            ["baseline query"],
            [],
            [],
        )

        self.assertIn("proposed_new_mechanism", prompt)
        self.assertIn("inherited_mechanisms", prompt)
        self.assertIn("DATA REPRESENTATION", prompt)
        self.assertIn("OUTPUT GEOMETRY", prompt)
        self.assertIn("CORRECTNESS EDGES", prompt)
        self.assertIn("ADAPTATION SCOPE", prompt)
        self.assertIn("SYSTEMS BUDGET", prompt)
        self.assertIn("COMPRESSION ERROR", prompt)


if __name__ == "__main__":
    unittest.main()
