#!/usr/bin/env python3
"""
Build the compact data files used by the interactive page in docs/.

Reads only files that are already published in this repository:
  assets/fig_task_maps.png                                  group-mean task maps (paper Fig. 1)
  results/summary/*.json                                    group-level statistics
  results/moe_corrected/moe_analysis/*.json                 MoE router counts (model outputs)

Writes docs/data/ (no participant-level HCP data is read or written):
  task_maps.png    atlas of the seven group-mean maps, 7 tiles of TILE_W x TILE_H, RGB = (value, lines, mask)
  task_facts.json  per-task group-level facts
  numbers.json     the statistics quoted on the page, with their source
  moe_layers.json  per-layer expert counts of the three MoE models in the paper
  fig_task_maps.jpg  the original figure, used only as a no-WebGL fallback

Usage:  python tools/make_page_data.py
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "data"
OUT.mkdir(parents=True, exist_ok=True)

TASKS = ["WM", "MOTOR", "LANGUAGE", "SOCIAL", "RELATIONAL", "EMOTION", "GAMBLING"]
PANELS_X = [(24, 469), (514, 958), (1004, 1448), (1493, 1938), (1983, 2428), (2473, 2917), (2963, 3407)]
PANEL_Y = (185, 756)
# colour bar of the source figure: ticks at rows 132.5 (+1.0), 274.5, 417.5 (0), 560.5, 702.5 (-1.0)
BAR_X = 3462
BAR_Y = (20, 815)
ZERO_ROW, ROWS_PER_UNIT = 417.5, 285.0
VMAX = 1.4
TILE_W, TILE_H = 256, 322


def build_maps():
    im = Image.open(ROOT / "assets" / "fig_task_maps.png").convert("RGB")
    a = np.asarray(im).astype(np.int32)
    # colour look-up table from the colour bar
    ys = np.arange(BAR_Y[0], BAR_Y[1] + 1)
    lut_rgb = a[ys, BAR_X, :].astype(float)
    lut_val = (ZERO_ROW - ys) / ROWS_PER_UNIT
    tree = cKDTree(lut_rgb)

    tiles, bboxes = [], []
    for (x0, x1) in PANELS_X:
        sub = a[PANEL_Y[0]:PANEL_Y[1], x0:x1 + 1, :]
        bg = sub.min(axis=2) >= 251
        lab, n = ndi.label(bg)
        border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
        exterior = np.isin(lab, list(border))
        mask = ~exterior
        lab2, n2 = ndi.label(mask)
        sizes = ndi.sum(mask, lab2, range(1, n2 + 1))
        mask = lab2 == (1 + int(np.argmax(sizes)))          # drops the "L"/"R" letters
        mask = ndi.binary_fill_holes(mask)
        sat = sub.max(axis=2) - sub.min(axis=2)
        lum = sub.mean(axis=2)
        line = (sat < 30) & (lum < 215) & mask               # outline and sulcal contours
        line_d = ndi.binary_dilation(line, iterations=1)
        _, idx = cKDTree(lut_rgb).query(sub.reshape(-1, 3).astype(float))
        val = lut_val[idx].reshape(sub.shape[:2])
        val[~mask] = 0
        # replace line pixels by the nearest non-line value
        valid = mask & ~line_d
        _, (iy, ix) = ndi.distance_transform_edt(~valid, return_indices=True)
        val = val[iy, ix]
        val[~mask] = 0
        edge = mask & ~ndi.binary_erosion(mask, iterations=3)
        lines = np.clip(line.astype(float) * 0.55 + edge.astype(float), 0, 1)
        tiles.append((val, lines, mask.astype(float)))
        ys_, xs_ = np.where(mask)
        bboxes.append((ys_.min(), ys_.max(), xs_.min(), xs_.max()))

    y0 = min(b[0] for b in bboxes); y1 = max(b[1] for b in bboxes)
    x0 = min(b[2] for b in bboxes); x1 = max(b[3] for b in bboxes)
    atlas = np.zeros((TILE_H, TILE_W * len(tiles), 3), np.uint8)
    for k, (val, lines, mask) in enumerate(tiles):
        v = val[y0:y1 + 1, x0:x1 + 1]; l = lines[y0:y1 + 1, x0:x1 + 1]; m = mask[y0:y1 + 1, x0:x1 + 1]
        h, w = v.shape
        s = min((TILE_W - 8) / w, (TILE_H - 8) / h)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))

        def rs(arr):
            return np.asarray(Image.fromarray(arr.astype(np.float32), mode="F").resize((nw, nh), Image.BOX))

        # value is resampled where the mask is on, so edges do not darken
        mm = rs(m)
        vv = rs(v * m) / np.maximum(mm, 1e-3)
        ll = rs(l)
        oy, ox = (TILE_H - nh) // 2, k * TILE_W + (TILE_W - nw) // 2
        vq = np.clip(np.round((vv / VMAX * 0.5 + 0.5) * 255), 0, 255)
        atlas[oy:oy + nh, ox:ox + nw, 0] = vq
        atlas[oy:oy + nh, ox:ox + nw, 1] = np.clip(ll * 255, 0, 255)
        atlas[oy:oy + nh, ox:ox + nw, 2] = np.clip(mm * 255, 0, 255)
    Image.fromarray(atlas, "RGB").save(OUT / "task_maps.png", optimize=True)
    im.convert("RGB").resize((1800, round(1800 * im.height / im.width)), Image.LANCZOS).save(
        OUT / "fig_task_maps.jpg", quality=84, optimize=True)


def build_facts():
    S = ROOT / "results" / "summary"
    routing = json.load(open(S / "routing_analysis.json"))
    cr = json.load(open(S / "camera_ready_analyses.json"))
    cole = cr["E_H2"]["cole12"]["per_task"]
    comp = cr["C_H1_subject_level"]["per_task_composite"]
    facts = {}
    for t in TASKS:
        em = routing["expected_match"][t]
        facts[t] = {
            "yeo7_observed": routing["dominant_networks"][t],
            "yeo7_expected": em["expected"],
            "yeo7_match": bool(em["match"]),
            "yeo7_selectivity": routing["selectivity"][t],
            "cole12_observed": cole[t]["argmax"],
            "cole12_expected": cole[t]["expected"],
            "cole12_match": bool(cole[t]["match"]),
            "cole12_top3": cole[t]["top3"],
            "sparsity_composite_high": comp[t]["mean_high"],
            "sparsity_composite_low": comp[t]["mean_low"],
            "sparsity_d": comp[t]["d"],
            "sparsity_p": comp[t]["p"],
            "sparsity_p_fdr": comp[t]["p_fdr"],
        }
    json.dump(facts, open(OUT / "task_facts.json", "w"), indent=1)


def build_numbers():
    """Numbers shown on the page, with their source. Values from results/summary/*.json are read, not retyped;
    the few that exist only in the camera-ready PDF are typed in and marked source = "paper"."""
    S = ROOT / "results" / "summary"
    cr = json.load(open(S / "camera_ready_analyses.json"))
    h3 = json.load(open(S / "h3_robust.json"))
    routing = json.load(open(S / "routing_analysis.json"))
    fdr = cr["FDR"]
    f = cr["F_precision"]
    cont = cr["D_continuous"]
    H = {
        "H1": {"stat": f["H1_composite"], "r": cont["composite_sparsity"], "p_fdr": fdr["primary_H1_H3_H4"]["H1"]},
        "H2": {"stat": cr["E_H2"]["yeo7_group_test_selectivity"], "r": cont["H2_selectivity_yeo7"],
               "p_fdr": fdr["sensitivity_H1_H2_H3_H4"]["H2"]},
        "H3": {"stat": f["H3_LOO"], "r": cont["H3_LOO_r_whole_sample"], "p_fdr": fdr["primary_H1_H3_H4"]["H3"]},
        "H4": {"stat": f["H4"]["modularity_Q"], "r": cont["H4_modularity_Q"], "p_fdr": fdr["primary_H1_H3_H4"]["H4"]},
    }
    rows = {}
    for k, v in H.items():
        st = v["stat"]
        rows[k] = {"d": st["d"], "ci": st["d_ci95"], "p": st["p"], "p_fdr": v["p_fdr"], "bf10": st["bf10"],
                   "tost_p": st["tost_d0.5"]["p_tost"], "r_E": v["r"]["pearson_r"], "r_E_ci": v["r"]["r_ci95"],
                   "r_E_p": v["r"]["p"], "r_E_p_fdr": v["r"]["p_fdr"]}
    G = cr["G_null"]
    nums = {
        "sources": {
            "hypotheses": "results/summary/camera_ready_analyses.json (F_precision, FDR, D_continuous, E_H2)",
            "pairwise": "results/summary/h3_robust.json and camera_ready_analyses.json (G_null); paper Fig. 2",
            "task_dependence": "paper Sec. III-C only; scripts/s10_h3_task_dependence.py computes it but its output is not published",
            "cortex_gini": "results/summary/camera_ready_analyses.json (I_matched_gini)",
            "mantel": "results/summary/camera_ready_analyses.json (K_mantel)",
        },
        "hypotheses": rows,
        "h3_groups": {"loo_high": h3["loo_r_test"]["high_mean_r"], "loo_low": h3["loo_r_test"]["low_mean_r"],
                      "loo_diff": h3["loo_r_test"]["mean_diff"], "mannwhitney_p": h3["loo_r_test"]["mannwhitney_p"],
                      "boot_ci": h3["loo_r_test"]["ci95_bootstrap"]},
        "pairwise": {
            "naive_t": h3["naive_reference"]["t"], "naive_p": h3["naive_reference"]["p"],
            "naive_pairs": h3["naive_reference"]["n_pairs_high"], "naive_d": h3["naive_reference"]["cohens_d"],
            "naive_se": G["se_naive"], "pair_delta": h3["label_permutation_test"]["observed_diff"],
            "perm_p": h3["label_permutation_test"]["p_value"], "perm_sd": h3["label_permutation_test"]["null_std"],
            "perm_n": h3["label_permutation_test"]["n_perm"], "loo_p": h3["loo_r_test"]["welch_p"],
            "loo_diff": h3["loo_r_test"]["mean_diff"], "loo_se": G["se_loo"],
            "mean_pair_r_high": routing["consistency"]["high"],
            "mean_pair_r_low": routing["consistency"]["low"],
            "width_ratio_perm_over_naive": G["se_ratio_perm_over_naive"],
            "flawed_model": {"naive_p": 1e-17, "subject_p": 0.049, "perm_p": 0.055, "source": "paper Sec. III-C (no results file)"},
        },
        "task_dependence": {
            "source": "paper",
            "all": {"d": 0.52, "p": 0.011, "perm_p": 0.018, "r": 0.36, "r_ci": [0.18, 0.52], "r_p": 0.0002},
            "without_wm": {"d": 0.19, "p": 0.34, "perm_p": 0.38, "r": 0.15, "r_ci": [-0.05, 0.34], "r_p": 0.13},
            "without_other_range": {"d_min": 0.44, "d_max": 0.66, "welch_p_max": 0.032, "perm_p_max": 0.046},
            "wm_only": {"d": 0.74, "p": 0.0004},
        },
        "cortex_gini": {"full_360": cr["I_matched_gini"]["full_360"]["mean"],
                        "k": {k: cr["I_matched_gini"]["subsampled"][k] for k in ("8", "60", "64")}},
        "mantel": cr["K_mantel"]["models"],
        "moe_pooled": {k: v["aggregate_gini"] for k, v in cr["J_moe"]["models"].items()},
        "brain_over_moe_ratio": cr["J_moe"]["brain_over_moe_ratio"],
    }
    json.dump(nums, open(OUT / "numbers.json", "w"), indent=1)


def build_moe():
    base = ROOT / "results" / "moe_corrected" / "moe_analysis"
    files = {"Switch-8": "moe_analysis_switch_8.json", "Qwen-MoE": "moe_analysis_qwen_moe.json",
             "DeepSeek-16B": "moe_analysis_deepseek_16b.json"}
    layerwise = json.load(open(base / "layerwise_routing.json"))["models"]
    out = {}
    for name, fn in files.items():
        d = json.load(open(base / fn))
        E = d["n_experts"]
        kept = [l["hook_index"] for l in layerwise[name]["per_layer"]]
        counts, pooled_all = {}, [0] * E
        for cat, layers in d["per_category_layer_expert_counts"].items():
            for L, ex in layers.items():
                for e, c in ex.items():
                    pooled_all[int(e)] += int(c)          # every router, as in the paper's pooled Gini
                if int(L) not in kept:
                    continue
                row = counts.setdefault(int(L), [0] * E)
                for e, c in ex.items():
                    row[int(e)] += int(c)
        out[name] = {
            "n_experts": E, "top_k": d["top_k"],
            "aggregate_gini": layerwise[name]["aggregate_gini"],
            "pooled_all": pooled_all,
            "layers": [{"hook": h, "depth": i, "counts": counts[h], "gini": layerwise[name]["per_layer"][i]["gini"]}
                       for i, h in enumerate(kept)],
        }
    json.dump(out, open(OUT / "moe_layers.json", "w"), separators=(",", ":"))


if __name__ == "__main__":
    build_maps()
    build_facts()
    build_numbers()
    build_moe()
    print("written to", OUT)
