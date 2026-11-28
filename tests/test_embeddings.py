import numpy as np

from fraud_screening.embeddings import EMBED_FIELDS, MetadataFeaturizer, load_embeddings


def test_load_embeddings_aligns_rows_by_job_id(tmp_path):
    job_ids = np.array([10, 20, 30])
    fields = {f: np.arange(3 * 2, dtype=np.float32).reshape(3, 2) + i * 100 for i, f in enumerate(EMBED_FIELDS)}
    p = tmp_path / "e.npz"
    np.savez(p, job_id=job_ids, **fields)
    out = load_embeddings(str(p), [30, 10])
    assert out.shape == (2, 2 * len(EMBED_FIELDS))
    assert list(out[0, :2]) == [4.0, 5.0]  # job 30 is the third row
    assert list(out[1, 2:4]) == [100.0, 101.0]  # job 10, second field


def test_metadata_featurizer_has_no_text_columns(postings):
    mz = MetadataFeaturizer(min_frequency=1).fit(postings)
    X = mz.transform(postings)
    assert X.shape[0] == len(postings)
    assert X.shape[1] < 60  # one-hot metadata and flags only
