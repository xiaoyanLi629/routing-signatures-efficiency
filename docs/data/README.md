# Data behind the interactive page

Every file here is group-level or model-level. **No participant-level HCP data are in this folder.**
`tools/make_page_data.py` (in the repository root) rebuilds all of it from files already published in the repository.

| file | what it is | source |
|---|---|---|
| `task_maps.png` | The seven group-mean task activation maps (N = 100, z-scored across 360 parcels) as one atlas of seven 256 x 322 tiles. Channels: R = activation (0..255 maps to -1.4..+1.4), G = outline and sulcal lines, B = brain mask. | Decoded from `assets/fig_task_maps.png` (the paper's Fig. 1) by matching each pixel to the figure's colour bar. For looking at, not for re-measuring: values are quantised and come from a rendered image. |
| `fig_task_maps.jpg` | The original Fig. 1, shown only when WebGL is unavailable. | `assets/fig_task_maps.png` |
| `task_facts.json` | Per task: most engaged network (7 and 12 networks), canonical expectation, match, selectivity, composite sparsity by group. | `results/summary/routing_analysis.json`, `results/summary/camera_ready_analyses.json` (`E_H2.cole12`, `C_H1_subject_level`) |
| `numbers.json` | The statistics quoted on the page. | `results/summary/*.json`, except the block `task_dependence`, which is typed from the camera-ready paper (Sec. III-C): `scripts/s10_h3_task_dependence.py` computes it, but its output file is not among the published summaries. |
| `moe_layers.json` | Expert-use counts per layer of Switch-base-8 (encoder layers), Qwen1.5-MoE-A2.7B and DeepSeek-MoE-16B, summed over the 318 text sequences, plus the all-router pooled counts. | `results/moe_corrected/moe_analysis/moe_analysis_*.json` and `layerwise_routing.json` |

Pooling all layers of `moe_layers.json` reproduces the paper's pooled Gini values (Switch 0.1218, Qwen 0.0379, DeepSeek 0.2466).

## What is simulated

The "Why a pairwise p-value lies" explorer runs a **toy cohort** generated in the browser (`stats.js`): each participant is
a routing profile of 25 independent features, `sqrt(rho) * template + sqrt(1 - rho) * noise`, with `rho` set by the sliders.
It is an illustration of the statistics, not a reanalysis. Defaults are the paper's mean within-group pairwise correlations
(0.472 and 0.404) with 50 participants per group; 25 features reproduce the paper's permutation-null SD (0.029) and the
4.9-fold width ratio between permutation and naive null. The default cohort (seed 710) was chosen by a seed search so that
it lands close to the paper's observed numbers.
