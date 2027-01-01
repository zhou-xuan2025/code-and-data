MSD-I training feature cache

ref_msdi.pt is a derived input for the public MSD-I replication. It was prepared
with Records/refinement/prepare_msdi.py. It contains the 14,750 aligned track
IDs, indices of the 10,295 training rows and input tensors for audio (2,048),
lyrics (5,000) and cover images (2,048). Alignment and split flags are in
Records/refinement/msdi/alignment.csv. Source metadata and checksums are in
Records/refinement/msdi.json and Records/refinement/sources.csv.

This cache supplies the features for the Round 2 encoders and the Round 4
projection checks. It does not recover the 191,473-track manuscript cohort.
It contains no raw audio or cover images.

From the extracted Records directory, with the environment in README.txt at
the archive root, verify the five saved encoders and the projected features.

python -B refinement/fusion.py msdi --verify
python -B round4/package/prepare.py --verify

Keep the file under Records/work/. For retraining use a separate working copy
because running fusion.py without --verify overwrites model outputs.
