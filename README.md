# Hierarchical Cross-Modal Attention with Dynamic Weighting for Multimodal Music Information Retrieval

Code, verification records, and submission artifacts. See [README.txt](README.txt) and `Response_to_Editor.docx` for full documentation and offline verification instructions.

## Large Files (>100 MB) in GitHub Release `v1.0`

Due to GitHub's 100 MB per-file repository limit, the following 5 PyTorch tensor files (2.09 GB total) are hosted in [Release `v1.0`](https://github.com/zhou-xuan2025/code-and-data/releases/tag/v1.0) rather than directly in the Git tree:

| Release Asset | Target Path | Size |
|---|---|---|
| `ref_onion.pt` | `Records/work/ref_onion.pt` | 975.31 MB |
| `ref_msdi.pt` | `Records/work/ref_msdi.pt` | 512.23 MB |
| `content.pt` | `Records/round3/cache/content.pt` | 321.69 MB |
| `blocks.pt` | `Records/round4/package/blocks.pt` | 195.46 MB |
| `pair_inputs.pt` | `Records/round3/package/onion/pair_inputs.pt` | 135.98 MB |

After cloning this repository, restore and SHA-256 verify all 5 files automatically with:

```bash
python download_large_files.py
```

Or download them manually from [Release `v1.0`](https://github.com/zhou-xuan2025/code-and-data/releases/tag/v1.0) and place each file at the target path above.

## Offline Verification

See [README.txt](README.txt) for environment requirements (`Records/refinement/requirements.txt`) and all verification commands.
