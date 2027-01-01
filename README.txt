Response to the Editor
Hierarchical Cross-Modal Attention with Dynamic Weighting for Multimodal Music Information Retrieval

Read Response_to_Editor.docx for the three questions and the file locations.

Submission files
Submitted/Tables/ and Submitted/PNG/ contain Tables 2 to 6 and Figures 2 to 7 copied from XZ_Manuscript(2).zip.
Submitted_files.csv lists all 48 files from Code and Data.rar under Records/work/Music4All_DMFF/. It maps each original filename to its current path and SHA-256 checksum.
Code and Data.rar SHA-256 c690b3a415c8a65d824762767e8ebf505686f7ab36e0201aaa5432839a7f5004

File guides
E1/README.txt   MSD-I alignment, splits, per-seed runs, statistics, figures and CPU timings.
E2/README.txt   Ranking arithmetic for the 10,691 submitted queries and training records for the separate 4,245-query evaluation.
E3/README.txt   Submitted identifiers, public tags, preprocessing and identifier matching.
Verification.csv lists completed checks. SHA256SUMS.txt covers the files before any replay.

Offline verification
Use Python 3.11 with Records/refinement/requirements.txt and threadpoolctl. Extract to a short path. Run commands separately from Records/ on a working copy because some write derived files.

python -B verification/audit.py
python -B verification/check.py
python -B refinement/replay.py
python -B round3/package/replay_round3.py
python -B round4/package/recall.py --verify
python -B round4/package/summarize.py
python -B round4/package/replacement.py
python -B round5/check_table.py
python -B round5/evaluate.py --verify
python -B round5/top_order.py --verify

The first command recalculates the submitted Music4All-Onion metrics. Commands 2 to 4 replay public-data model outputs. Commands 5 and 6 check recall. Command 7 verifies the public identifiers and labels. Commands 8 to 10 check the MSD-I fusion results. The eighth command requires only NumPy. Numerical ties may depend on software and CPU versions.

Retraining needs the external inputs listed in Records/verification/sources.csv, Records/refinement/sources.csv and the source JSON files in Records/round4/package/. Raw media and individual listening histories are excluded.

For confidential editorial and noncommercial research review. Source terms govern any further distribution.
