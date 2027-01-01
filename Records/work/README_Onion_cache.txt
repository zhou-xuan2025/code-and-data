Music4All-Onion feature caches for the separate public-data evaluation

These files apply to the 40,537-track public cohort, including 4,245 test queries.
They do not recover the original model for the submitted 10,691-query rankings
or the historical identifier mapping.

Records/work/ref_onion.pt contains track IDs, the filtered Round 2 training
indices (32,253 rows), the audio channel sizes and three normalized feature
matrices. The matrices contain 1,204 audio features, 1,000 lyric TF-IDF features
and 4,096 video-frame features per track. See Records/refinement/prepare_onion.py
and Records/refinement/onion/training_filter.csv. These are derived descriptors.
No raw recordings, lyric text or video frames are included in the caches.

Records/round3/cache/content.pt contains the validation and test views,
their ridge projections and the hidden representations for five saved encoders.
See Records/round3/package/content_features.py and the corresponding ridge.pt
in Records/round3/package/onion/. The Round 3 pair training partitions are
listed separately in Records/round3/package/onion/pair_partitions.csv.

Use the Python environment in the archive README. From the extracted Records
directory, run the following checks without retraining or downloading sources.

python -B refinement/fusion.py onion --verify
python -B round3/package/content_features.py --verify

The first command checks all five Round 2 test embeddings and metrics.
The second checks the track order, feature views, projections and hidden
representations. For the separate Round 3 ranking replay, follow the root
README on a working copy. Source information is in Records/refinement/onion.json
and Records/verification/sources.csv. See SHA256SUMS.txt for the cache hashes.
