E.1  Data, splits and results

Submitted/Tables/ and Submitted/PNG/ hold the published-format tables and figures as submitted. The 191,473-track manifest, complete underlying runs and GPU logs are unavailable.

MSD-I replication
The files in E1 cover the 14,750-track MSD-I and musiXmatch alignment. Use the MSD-I artist ID for splits. The name-based ID column is a diagnostic.

1. alignment.csv gives each linked track and its original split. Use in_fit for training, in_validation for validation, and split=test for the test partition. The flags exclude 51 overlapping rows. artists.csv and partition_counts.csv support the partition check. Artist counts for excluded rows can overlap those of retained rows.
2. training_index.csv locates 65 MSD-family encoder runs. The 10 lyrics-only runs in verification/new_msd and refinement/msd use a different cohort and are included as diagnostics. The remaining 55 runs comprise 20 in refinement/msdi and 35 in round3/package/msdi_missing. Read all those paths under Records.
3. The Round 2 three-input model and its independent controls are under Records/refinement/msdi. The mix subfolder reuses the model embeddings with a weighted feature component. The controls.csv file gives deterministic feature baselines. The retrained folder contains concat, equal_gate and no_cross. comparison.csv and paired_tests.csv retain dataset labels. The latter uses a 28-contrast Bonferroni adjustment.
4. The Round 3 model uses a different training objective. Its reference, four loss controls and two reduced-modality fits are under Records/round3/package/msdi_missing. ablation_means.csv and ablation_tests.csv apply to this family only. The differences are variant minus reference. The two-sided paired t tests have four degrees of freedom and Holm adjustment across six comparisons. Removing reconstruction loss increases mean MAP@10 from 0.2430 to 0.3713 in this analysis, in the opposite direction to the manuscript.
5. retrieval.png and ndcg_by_seed.csv cover the Round 2 comparisons. tsne.png and tsne.csv show the MSD-I projection. See Records/refinement/figures.py and projection.py. For the submitted figures, use Submitted/PNG/.
6. cpu_raw.csv and cpu_summary.csv contain timing for four Round 2 models, five seeds and 100 measured batches per seed with 128 items per batch. See Records/refinement/timing.py. These are CPU feature-level measurements.
7. recall.csv and recall_by_seed.csv report Round 4 only. The catalog rows correspond to the final auxiliary models. fixed uses CD2 labels. supplementary uses up to three public genre tags, with CD2 fallback for 34 test tracks. All 203 empty queries in this latter evaluation score zero. The rules require a matching primary genre and Jaccard of at least one half. See Records/round4/package/annotations.py, context.py, recall.py and the two result folders. Do not merge these recall values with precision from another ranking.

8. The table fusion_summary.csv reports all four metrics under each definition. Use the same row for all four metrics. Round 5 reuses frozen inputs. See Records/round5/README.txt for selection, testing, uncertainty and replay instructions. The CSV includes two linear controls.

Data credits
MSD-I, Oramas et al. https://zenodo.org/records/1240485
Million Song Dataset and musiXmatch http://millionsongdataset.com/musixmatch/
Tagtraum CD2 https://www.tagtraum.com/msd_genre_datasets.html
Last.fm http://millionsongdataset.com/lastfm/
Taste Profile http://millionsongdataset.com/tasteprofile/
