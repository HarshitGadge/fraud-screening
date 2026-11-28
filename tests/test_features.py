import pandas as pd

from fraud_screening.features import FLAGS, MISS, Featurizer


def test_transform_shape_matches_names_and_handles_unseen_categories(postings):
    fz = Featurizer(min_df=1, min_frequency=1).fit(postings)
    X = fz.transform(postings)
    assert X.shape == (len(postings), len(fz.feature_names()))
    odd = postings.head(3).copy()
    odd["industry"] = "Never Seen Industry"
    assert fz.transform(odd).shape[1] == X.shape[1]


def test_missing_flags_are_the_last_columns(postings):
    fz = Featurizer(min_df=1, min_frequency=1).fit(postings)
    row = postings.head(1).copy()
    row["company_profile"] = None
    x = fz.transform(row).toarray()[0]
    tail = dict(zip(FLAGS + [f"missing_{c}" for c in MISS], x[-(len(FLAGS) + len(MISS)) :], strict=True))
    assert tail["missing_company_profile"] == 1
    assert list(fz.feature_names()[-len(MISS) :]) == [f"missing_{c}" for c in MISS]


def test_text_vocabulary_comes_from_training_rows_only(postings):
    train = postings[postings.fraudulent == 0]
    fz = Featurizer(min_df=1, min_frequency=1).fit(train)
    vocab = set(fz.tfidf_.get_feature_names_out())
    assert "earn" not in vocab  # scam words only appear in fraud rows
    assert isinstance(fz.transform(pd.concat([train.head(2), postings[postings.fraudulent == 1].head(2)])).nnz, int)
