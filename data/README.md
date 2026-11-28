# Data

This project uses the **EMSCAD / "Real or Fake Job Posting"** dataset (17,880 postings, 866 labelled fraudulent),
originally published by the University of the Aegean and mirrored on Kaggle:
https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction

Download `fake_job_postings.csv` and place it here as `data/fake_job_postings.csv`.
The file is not committed to this repository.

Expected shape: 17,880 rows × 18 columns; `fraudulent` sums to 866.

Expected SHA-256 of `fake_job_postings.csv` (50,061,601 bytes):
`59253295129d8b6a27607f9904f7d4ddf4dbb0ee35e079c7eb51b58b5e62bf60`.
`fraud-screening train` refuses to run on a file with a different checksum unless you pass `--no-verify`.
