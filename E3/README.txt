E.3  Music4All-Onion identifiers and tags

Retrieval manifest
Records/work/Music4All_DMFF/manifests/tracks.csv lists 106,914 tracks and 42,518 artists. Use track_id and artist_id to compare alignment.csv and artist_splits.csv. The public ID key for these aliases is unavailable. legacy_unresolved.csv.gz records the status of each link. new_crosswalk.csv.gz covers only the separate R4T/R4A/R4L aliases.

Tag processing
From the archive root run python -B E3/check_tags.py with Python 3.11. The script checks artist links and splits and calls top_tags from Records/work/Music4All_DMFF/code/prepare.py for each stored list. All 106,914 lists contain five distinct labels and retain their order. This function normalizes tag text and selects labels within a track. Upstream tag provenance and processing are undocumented.

Public records
public_tags.tsv.bz2 is a byte-identical copy of Records/verification/provenance/id_tags_dict.tsv.bz2. SHA-256 is recorded in checks.json. The public file contains tab-separated IDs and dictionary strings. Records/verification/provenance.py parses them with ast.literal_eval and builds the public join in Records/verification/provenance/onion_aa.csv. It checks repeated dictionaries within each ID. There are 109,269 rows and 108,286 unique IDs. coverage.json and identity.json provide counts. The input archives are identified in Records/verification/sources.csv.

Mapping fields in E3/new_crosswalk.csv.gz
Music4All-Onion supplies the public track IDs and weighted tag dictionaries (manuscript section 1.1.2 and reference 22). Music4All A+A supplies the artist and album MusicBrainz IDs (reference 23). Records/verification/sources.csv lists the source files, URLs and checksums.

Records/verification/provenance.py joins the public data by track ID. The mapping includes 40,537 tracks with five tags and unique artist and album matches, covering 3,964 artists and 12,241 albums. Records/round4/package/replacement.py assigns local codes by sorting each type of public ID and numbering from one.
new_track_id (R4T) maps to public_track_id.
new_artist_id (R4A) maps to artist_mbid.
new_album_id (R4L) maps to album_mbid.
top5_with_weights holds normalized labels and their source weights. We checked all 40,537 rows against id_tags_dict.tsv.bz2, artists_json.zip and album_json.zip.

Legacy tag checks
The weighted-dictionary comparison uses Unicode NFC, case folding, collapsed whitespace, the maximum colliding weight, descending weights and lexical ties. The separate TF-IDF comparison ranks nonzero weights by absolute magnitude. See tfidf_check.json, Records/round3/package/old_set_support.csv, identity.py and tfidf_audit.py in that same package directory. The TF-IDF source is identified by URL and hash and is required only to rerun that additional sensitivity analysis. No match was established for the submitted aliases.

Data credits
Music4All-Onion, Moscati et al. https://zenodo.org/records/6609677
Music4All A+A, Geiger et al. https://zenodo.org/records/17400116
Use the source attribution and licensing records in Records/verification/provenance.
