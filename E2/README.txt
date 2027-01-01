E.2  Music4All-Onion

Submitted rankings, 10,691 queries
Records/work/Music4All_DMFF/ contains code/, manifests/, reports/ and runs/. The five sets of evaluation logs and rankings yield the per-seed results in legacy_metrics.csv and the mean and standard deviation in legacy_summary.csv. Run Records/verification/audit.py from Records/ to reproduce them. The archive has no training configuration, history, embedding or checkpoint tied to MAP@10 of 0.6180.

Separate evaluation, 4,245 queries
training_index.csv covers 20 Onion encoder runs. Ten earlier diagnostics belong to verification/new_onion and refinement/onion. The remaining ten are the two five-seed methods discussed in the letter. Both use 4,245 queries. All method directories below are under Records/round3/package/onion.

descriptors/     Content encoder and reranker. See content_seeds.csv.
side/            Expanded encoder and reranker. See expanded_seeds.csv and subgroups.csv.

For each method, config.json is shared by five seed directories. Each seed has history.csv, last.pt, test_embeddings.npz, ranking.npz, metrics.json, queries.csv and ndcg.csv. Training was fixed to nine epochs. The final checkpoint was retained. expanded_history_42.csv is a direct copy of side/seed_42/history.csv. It contains epochs 1 to 9, with batch mean loss and learning rate.

Each method has one shared histogram gradient boosting ranker. pair_config.json lists model parameters and features, trees.npz stores the tree nodes, validation.csv records validation scores, and selection.json records the raw score coefficient. The encoder was fitted on 24,048 tracks. Two disjoint training galleries of 3,957 and 4,248 tracks supplied the pair examples, using seeds 42 and 123. The tree model was shared across the five evaluation seeds. The validation objective was the equal mean of MAP@10, NDCG@10 and P@10. Validation selected a coefficient of 2 for content and 0.5 for the expanded model. No per-iteration tree loss curve was recorded.

The replay script uses pair_inputs.pt and listener_gram.npz with the checkpoints, saved feature blocks and trees. The 20 neighbor indices per query are zero-based offsets in the ordered test IDs. Final reranking scores are not cosines. See Records/round3/package/aux_model.py, rerank.py and replay_round3.py. new_methods.csv also lists earlier comparison methods.
