from models.data import ItemMeta, split_train_history
from models.recommender import ItemKNNIndex, filter_i2i, fit_attractiveness_model, fit_relevance_model, ndcg_at_k, recall_at_k, recommend_by_relevance, recommend_for_user


def main():
    items = {
        'a': ItemMeta('a', 'cats and dogs', 'pets at home'),
        'b': ItemMeta('b', 'cats and kittens', 'pets at home'),
        'c': ItemMeta('c', 'football match', 'sports news'),
        'd': ItemMeta('d', 'football team', 'sports results'),
    }
    idx = ItemKNNIndex.fit(items, max_features=100)
    raw = idx.build_i2i(k=2)
    assert len(raw) == 4 and all(len(v) <= 2 for v in raw.values())
    rel = fit_relevance_model(raw, items, {'a': 10, 'b': 8, 'c': 4, 'd': 3})
    filt = filter_i2i(raw, items, rel, {'a': 10, 'b': 8, 'c': 4, 'd': 3})
    history, val = split_train_history({'a': 1, 'b': 1, 'c': 0})
    assert set(history) | set(val) == {'a', 'b', 'c'}
    attr = fit_attractiveness_model({'u': {'a': 1, 'b': 1, 'c': 0}}, filt, {'a': 10, 'b': 8, 'c': 4, 'd': 3})
    recs = recommend_for_user({'a': 1}, filt, {'a': 10, 'b': 8, 'c': 4, 'd': 3}, attr, 2)
    assert 'a' not in recs
    assert 0.0 <= recall_at_k(recs, ['b'], 2) <= 1.0
    assert 0.0 <= ndcg_at_k(recs, ['b'], 2) <= 1.0
    print('UNIT_SMOKE_OK')


if __name__ == '__main__':
    main()
