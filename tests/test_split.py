from fraud_screening.split import grouped_folds, grouped_split


def test_no_poster_in_both_train_and_test(postings):
    train, test = grouped_split(postings, seed=1)
    assert set(train.poster).isdisjoint(test.poster)
    assert len(train) + len(test) == len(postings)
    assert test.fraudulent.sum() > 0 and train.fraudulent.sum() > 0


def test_split_is_deterministic_for_a_seed(postings):
    a, _ = grouped_split(postings, seed=7)
    b, _ = grouped_split(postings, seed=7)
    assert list(a.job_id) == list(b.job_id)


def test_cv_folds_never_share_posters(postings):
    for tr, va in grouped_folds(postings, n_splits=4):
        assert set(postings.poster.iloc[tr]).isdisjoint(postings.poster.iloc[va])
