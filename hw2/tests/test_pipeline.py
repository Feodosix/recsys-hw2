import unittest

from models.data import ItemMeta, split_train_history
from models.recommender import (
    ItemKNNIndex,
    filter_i2i,
    fit_attractiveness_model,
    fit_relevance_model,
    ndcg_at_k,
    recall_at_k,
    recommend_for_user,
)


class PipelineTest(unittest.TestCase):
    def test_small_end_to_end_pipeline(self):
        items = {
            "a": ItemMeta("a", "cats and dogs", "pets at home"),
            "b": ItemMeta("b", "cats and kittens", "pets at home"),
            "c": ItemMeta("c", "football match", "sports news"),
            "d": ItemMeta("d", "football team", "sports results"),
        }
        popularity = {"a": 10, "b": 8, "c": 4, "d": 3}
        index = ItemKNNIndex.fit(items, max_features=100)
        raw = index.build_i2i(k=2)
        self.assertEqual(len(raw), 4)
        self.assertTrue(all(len(v) <= 2 for v in raw.values()))

        relevance = fit_relevance_model(raw, items, popularity)
        filtered = filter_i2i(raw, items, relevance, popularity)
        history, validation = split_train_history({"a": 1, "b": 1, "c": 0})
        self.assertEqual(set(history) | set(validation), {"a", "b", "c"})

        attractiveness = fit_attractiveness_model({"u": {"a": 1, "b": 1, "c": 0}}, filtered, popularity)
        recommendations = recommend_for_user({"a": 1}, filtered, popularity, attractiveness, 2)
        self.assertNotIn("a", recommendations)
        self.assertGreaterEqual(recall_at_k(recommendations, ["b"], 2), 0.0)
        self.assertLessEqual(recall_at_k(recommendations, ["b"], 2), 1.0)
        self.assertGreaterEqual(ndcg_at_k(recommendations, ["b"], 2), 0.0)
        self.assertLessEqual(ndcg_at_k(recommendations, ["b"], 2), 1.0)


if __name__ == "__main__":
    unittest.main()
