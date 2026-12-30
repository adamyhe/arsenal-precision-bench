#!/usr/bin/env python3
"""Collect all ARSENAL precision ablation results from /scratch and build
the self-contained editorial dashboard at docs/index.html (plus results/benchmark_data.json).

Re-running this script automatically picks up newly completed Task 1, Task 2,
and multi-cell TF-MoDISco runs without manual edits.
"""
import argparse
import datetime as dt
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ABLATION_ROOT = Path("/scratch/users/ayhe/arsenal_bf16_ablation")
DART_ROOT = Path("/oak/stanford/groups/akundaje/arpitas/dart-eval")
REPO_ROOT = Path(__file__).resolve().parent.parent

ARMS = [
    {
        "id": "pure_bf16",
        "label": "Pure BF16 (bug)",
        "short": "Pure BF16",
        "compute": "bfloat16",
        "weights": "bfloat16",
        "matmul": "bf16 (no AMP)",
        "wall_h": 23.85,
        "wall_str": "23h 51m",
        "notes": "Original script bug: model & AdamW moments cast to 7-bit bf16 without autocast.",
    },
    {
        "id": "amp_bf16",
        "label": "AMP BF16 (const)",
        "short": "AMP BF16",
        "compute": "bfloat16",
        "weights": "float32",
        "matmul": "autocast bf16",
        "wall_h": 25.68,
        "wall_str": "25h 41m",
        "notes": "FP32 master weights & AdamW with bf16 autocast; 7-bit forward mantissa drifts after ep ~40.",
    },
    {
        "id": "amp_bf16_cosine",
        "label": "AMP BF16 + Cosine",
        "short": "BF16+Cos",
        "compute": "bfloat16 (cos)",
        "weights": "float32",
        "matmul": "autocast bf16 + 5ep warmup/cos",
        "wall_h": 24.92,
        "wall_str": "24h 55m",
        "notes": "AMP bf16 with 5-epoch warmup + cosine LR (1e-4→1e-6); eliminates VEP deficit & oscillation, minor loss/Task2 gap remains.",
    },
    {
        "id": "amp_fp16",
        "label": "AMP FP16 (const)",
        "short": "AMP FP16",
        "compute": "float16",
        "weights": "float32",
        "matmul": "autocast fp16 + GradScaler",
        "wall_h": 25.45,
        "wall_str": "25h 27m",
        "notes": "FP32 master weights + 10-bit fp16 autocast + GradScaler; 3.2x faster than FP32, matches FP32 plateau.",
    },
    {
        "id": "amp_fp16_cosine",
        "label": "AMP FP16 + Cosine",
        "short": "FP16+Cos",
        "compute": "float16 (cos)",
        "weights": "float32",
        "matmul": "autocast fp16 + 5ep warmup/cos",
        "wall_h": 17.73,
        "wall_str": "17h 44m*",
        "notes": "AMP fp16 with 5-epoch warmup + cosine LR (1e-4→1e-6, *4× A100-80G); #1 overall on Task 2 & stabilized top VEP.",
    },
    {
        "id": "tf32",
        "label": "TF32",
        "short": "TF32",
        "compute": "float32 (TF32 GEMM)",
        "weights": "float32",
        "matmul": "high (TF32)",
        "wall_h": 48.35,
        "wall_str": "48h 21m",
        "notes": "10-bit GEMM inputs with full FP32 activations, residuals, attention, and backward gradients.",
    },
    {
        "id": "fp32",
        "label": "Strict FP32",
        "short": "Strict FP32",
        "compute": "float32",
        "weights": "float32",
        "matmul": "highest (IEEE FP32)",
        "wall_h": 81.58,
        "wall_str": "81h 35m",
        "notes": "Strict IEEE float32 throughout (reference baseline; inadvertent precision of preprint's Fourier arm).",
    },
]

ARM_IDS = [a["id"] for a in ARMS]
CELL_TYPES = ["K562", "GM12878", "H1ESC", "HEPG2", "IMR90"]

GC_ZNF_PREFIXES = (
    "ZN", "SP", "KLF", "VEZF", "MAZ", "WT1", "EGR", "PATZ", "ZBTB",
    "ZBT", "KMT2", "PRDM", "RREB", "ZIC", "GLIS", "HINFP", "CTCFL",
)


def is_gc_znf(tf: str) -> bool:
    return any(tf.startswith(p) for p in GC_ZNF_PREFIXES)


def load_training_curves():
    curves = {}
    for aid in ARM_IDS:
        p = ABLATION_ROOT / "runs" / aid / "train_log.tsv"
        df = pd.read_csv(p, sep="\t")
        best_idx = int(df["valid_loss"].idxmin())
        curves[aid] = {
            "epochs": df["epoch"].astype(int).tolist(),
            "train": [round(float(x), 6) for x in df["train_loss"]],
            "valid": [round(float(x), 6) for x in df["valid_loss"]],
            "best_epoch": int(df.loc[best_idx, "epoch"]),
            "best_valid": round(float(df.loc[best_idx, "valid_loss"]), 6),
            "final_train": round(float(df["train_loss"].iloc[-1]), 6),
            "final_valid": round(float(df["valid_loss"].iloc[-1]), 6),
        }
    return curves


def compute_task5_paired_bootstrap():
    """Paired bootstrap (5,000 resamples) of delta Pearson r vs strict fp32 at ep 149."""
    t5_dir = ABLATION_ROOT / "dart_eval_task5"
    afr = pd.read_csv(DART_ROOT / "task_5_variant_effect_prediction/input_data/Afr.CaQTLS.tsv", sep="\t")
    afr_f = afr[(afr["IsUsed"] == True) & (afr["in_peaks"] == True)].reset_index(drop=True)  # noqa: E712
    afr_sig = (afr_f["label"] == True).values  # noqa: E712
    afr_y = afr_f.loc[afr_sig, "beta"].values

    yor = pd.read_csv(DART_ROOT / "task_5_variant_effect_prediction/input_data/yoruban.dsqtls.benchmarking.tsv", sep="\t")
    yor_f = yor[yor["var.isused"] == True].reset_index(drop=True)  # noqa: E712
    yor_sig = (yor_f["var.label"] == 1).values
    yor_y = yor_f.loc[yor_sig, "obs.estimate"].values

    yor_preds, afr_preds = {}, {}
    for aid in ARM_IDS:
        z = np.load(t5_dir / f"{aid}_ep149_scores.npz")
        yor_preds[aid] = (z["yor_ll1"] - z["yor_ll2"])[yor_sig]
        afr_preds[aid] = (z["afr_ll2"] - z["afr_ll1"])[afr_sig]

    def boot_vs_ref(y, preds, ref_id="fp32", n_boot=5000):
        rng = np.random.default_rng(0)
        n = len(y)
        idx = rng.integers(0, n, size=(n_boot, n))
        yb = y[idx]
        yb_c = yb - yb.mean(axis=1, keepdims=True)
        yb_n = np.linalg.norm(yb_c, axis=1)

        def batch_corr(p):
            pb = p[idx]
            pb_c = pb - pb.mean(axis=1, keepdims=True)
            return (yb_c * pb_c).sum(axis=1) / (yb_n * np.linalg.norm(pb_c, axis=1))

        ref_b = batch_corr(preds[ref_id])
        ref_obs = float(np.corrcoef(y, preds[ref_id])[0, 1])
        out = {}
        for aid in ARM_IDS:
            obs = float(np.corrcoef(y, preds[aid])[0, 1])
            if aid == ref_id:
                out[aid] = {"r": round(obs, 4), "delta": 0.0, "lo": 0.0, "hi": 0.0, "p": 1.0}
                continue
            diff = batch_corr(preds[aid]) - ref_b
            lo, hi = np.percentile(diff, [2.5, 97.5])
            p2s = float(2 * min((diff <= 0).mean(), (diff >= 0).mean()))
            out[aid] = {
                "r": round(obs, 4),
                "delta": round(obs - ref_obs, 4),
                "lo": round(float(lo), 4),
                "hi": round(float(hi), 4),
                "p": round(p2s, 4),
            }
        return out

    # Pairwise LLR prediction correlation matrix
    yor_corr = {
        a: {b: round(float(np.corrcoef(yor_preds[a], yor_preds[b])[0, 1]), 4) for b in ARM_IDS}
        for a in ARM_IDS
    }
    afr_corr = {
        a: {b: round(float(np.corrcoef(afr_preds[a], afr_preds[b])[0, 1]), 4) for b in ARM_IDS}
        for a in ARM_IDS
    }

    return {
        "yoruba": boot_vs_ref(yor_y, yor_preds),
        "african": boot_vs_ref(afr_y, afr_preds),
        "pred_corr_yoruba": yor_corr,
        "pred_corr_african": afr_corr,
    }


def load_task5():
    t5_dir = ABLATION_ROOT / "dart_eval_task5"
    summary = json.loads((t5_dir / "task5_summary.json").read_text())

    epochs = {}
    plateau = {}
    for aid in ARM_IDS:
        df = pd.read_csv(t5_dir / "epochs" / f"{aid}_epochs.tsv", sep="\t")
        ep_df = df[df["checkpoint"].str.startswith("checkpoint_")].sort_values("epoch")
        best_row = df[df["checkpoint"] == "best.pt"].iloc[0]
        plat_df = ep_df[ep_df["epoch"] >= 99]

        epochs[aid] = {
            "epoch": ep_df["epoch"].astype(int).tolist(),
            "yor_r": [round(float(x), 4) for x in ep_df["yor_pearson_r"]],
            "yor_rho": [round(float(x), 4) for x in ep_df["yor_spearman_r"]],
            "yor_auroc": [round(float(x), 4) for x in ep_df["yor_auroc"]],
            "yor_auprc": [round(float(x), 4) for x in ep_df["yor_auprc"]],
            "afr_r": [round(float(x), 4) for x in ep_df["afr_pearson_r"]],
            "afr_rho": [round(float(x), 4) for x in ep_df["afr_spearman_r"]],
            "afr_auroc": [round(float(x), 4) for x in ep_df["afr_auroc"]],
            "afr_auprc": [round(float(x), 4) for x in ep_df["afr_auprc"]],
            "best": {
                "epoch": int(best_row["epoch"]),
                "yor_r": round(float(best_row["yor_pearson_r"]), 4),
                "yor_rho": round(float(best_row["yor_spearman_r"]), 4),
                "yor_auroc": round(float(best_row["yor_auroc"]), 4),
                "yor_auprc": round(float(best_row["yor_auprc"]), 4),
                "afr_r": round(float(best_row["afr_pearson_r"]), 4),
                "afr_rho": round(float(best_row["afr_spearman_r"]), 4),
                "afr_auroc": round(float(best_row["afr_auroc"]), 4),
                "afr_auprc": round(float(best_row["afr_auprc"]), 4),
            },
        }
        plateau[aid] = {
            "yor_r_mean": round(float(plat_df["yor_pearson_r"].mean()), 4),
            "yor_r_min": round(float(plat_df["yor_pearson_r"].min()), 4),
            "yor_r_max": round(float(plat_df["yor_pearson_r"].max()), 4),
            "yor_rho_mean": round(float(plat_df["yor_spearman_r"].mean()), 4),
            "yor_auroc_mean": round(float(plat_df["yor_auroc"].mean()), 4),
            "afr_r_mean": round(float(plat_df["afr_pearson_r"].mean()), 4),
            "afr_r_min": round(float(plat_df["afr_pearson_r"].min()), 4),
            "afr_r_max": round(float(plat_df["afr_pearson_r"].max()), 4),
            "afr_rho_mean": round(float(plat_df["afr_spearman_r"].mean()), 4),
            "afr_auroc_mean": round(float(plat_df["afr_auroc"].mean()), 4),
        }

    boot = compute_task5_paired_bootstrap()
    return {
        "ep149": summary,
        "epochs": epochs,
        "plateau_99_149": plateau,
        "bootstrap_vs_fp32": boot,
        "preprint_v1_ref": {
            "yoruba": {
                "ARSENAL (Fourier, FP32)": 0.390,
                "ARSENAL (No Prior, pure BF16)": 0.041,
                "Caduceus": 0.065,
                "HyenaDNA": 0.038,
                "Nucleotide Transformer": -0.055,
            },
            "african": {
                "ARSENAL (Fourier, FP32)": 0.150,
                "ARSENAL (No Prior, pure BF16)": 0.043,
                "Caduceus": -0.0293,
                "HyenaDNA": -0.0385,
                "Nucleotide Transformer": -0.0218,
            },
        },
    }


def parse_modisco_report(html_path: Path):
    if not html_path.exists():
        return None
    html = html_path.read_text()
    m = re.search(r'<table class="summary-table">(.*?)</table>', html, re.S)
    if not m:
        return None
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", m.group(1), re.S)[1:]
    pats = []
    for r in rows:
        cols = [re.sub(r"\s+", " ", re.sub(r"<.*?>", " ", c)).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", r, re.S)]
        if cols and "pos_patterns." in cols[0]:
            pid = re.search(r"pos_patterns\.pattern_\d+", cols[0]).group(0)
            q = float(cols[7]) if cols[7] and cols[7] != "N/A" else 1.0
            tf = cols[6].split(".")[0] if cols[6] else ""
            pats.append((pid, int(cols[1].replace(",", "")), tf, q))
    sig = [x for x in pats if x[3] < 0.05]
    tfs = sorted({x[2] for x in sig if x[2]})
    big = [x for x in sig if x[1] >= 40]
    big_tfs = sorted({x[2] for x in big if x[2]})
    non_gc = [t for t in tfs if not is_gc_znf(t)]
    return {
        "n_patterns": len(pats),
        "n_seqlets": sum(x[1] for x in pats),
        "n_uniq_tfs": len(tfs),
        "n_big_patterns": len(big),
        "n_big_uniq_tfs": len(big_tfs),
        "n_non_gc_tfs": len(non_gc),
        "non_gc_tfs": non_gc,
    }


def load_modisco():
    cells = {}
    for cell in CELL_TYPES:
        cdir = ABLATION_ROOT / f"modisco_{cell.lower()}"
        cell_res = {}
        for aid in ARM_IDS:
            r = parse_modisco_report(cdir / f"{aid}_ep149" / "report" / "report.html")
            if r is not None:
                cell_res[aid] = r
        if cell_res:
            cells[cell] = cell_res

    # Also compute K562 attribution pairwise Pearson r (first 2,000 peaks)
    k562_dir = ABLATION_ROOT / "modisco_k562"
    arrs = {}
    mag = {}
    for aid in ARM_IDS:
        p = k562_dir / f"{aid}_ep149" / "norm_probs.npz"
        if p.exists():
            d = np.load(p)["arr_0"][:2000].astype(np.float32).ravel()
            arrs[aid] = d
            mag[aid] = {
                "mean_abs": round(float(np.abs(d).mean()), 5),
                "p99_abs": round(float(np.percentile(np.abs(d), 99)), 5),
            }
    corr = {}
    for a in arrs:
        corr[a] = {b: round(float(np.corrcoef(arrs[a], arrs[b])[0, 1]), 4) for b in arrs}

    return {"cells": cells, "k562_attr_corr": corr, "k562_attr_mag": mag}


def load_task1():
    t1_dir = ABLATION_ROOT / "dart_eval_task1"
    out = {}
    for aid in ARM_IDS:
        p = t1_dir / f"{aid}_task1.json"
        if p.exists():
            out[aid] = json.loads(p.read_text())
    return out


def load_task2():
    t2_dir = ABLATION_ROOT / "dart_eval_task2"
    motif_meta = pd.read_csv(DART_ROOT / "task_2_footprinting/input_data/H12CORE_motifs.tsv", sep="\t", index_col=0)
    out = {}
    families = {}
    for aid in ARM_IDS:
        p = t2_dir / aid / "task2_summary.json"
        if p.exists():
            out[aid] = json.loads(p.read_text())
            tsv = t2_dir / aid / "regulatory_lm.tsv"
            if tsv.exists():
                df = pd.read_csv(tsv, sep="\t", index_col=0)
                df["Family"] = motif_meta["TF family"]
                fam_means = df.groupby("Family")["Accuracy"].agg(["mean", "count"])
                fam_means = fam_means[fam_means["count"] >= 10]
                families[aid] = {
                    k.split(" {")[0]: {"mean": round(float(r["mean"]), 4), "n": int(r["count"])}
                    for k, r in fam_means.iterrows()
                }
    return {"summary": out, "families": families}


def render_html(data: dict) -> str:
    data_json = json.dumps(data, separators=(",", ":"))
    build_date = data["meta"]["built_date_display"]

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>ARSENAL Precision Ablation Benchmark</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans+Condensed:wght@500;600&family=IBM+Plex+Sans:ital,wght@0,400;0,500;0,600;1,400&display=swap">
<style>
:root{{
  --bg:#f6f7f9; --surface:#ffffff; --fg:#17202b; --muted:#5b6675; --rule:#d9dee5; --zero:#9aa3af;
  --c-pure:#c0392b; --c-abf16:#b45a1e; --c-abf16c:#8e44ad; --c-afp16:#0e7c66; --c-afp16c:#15803d; --c-tf32:#1f5fa8; --c-fp32:#4b5563;
  --badge-bg:#eef1f5;
  --display:"IBM Plex Sans Condensed","Arial Narrow",system-ui,sans-serif;
  --body:"IBM Plex Sans",system-ui,-apple-system,"Segoe UI",sans-serif;
  --mono:"IBM Plex Mono",ui-monospace,SFMono-Regular,Menlo,monospace;
}}
@media (prefers-color-scheme: dark){{:root:not([data-theme="light"]){{
  --bg:#11161d; --surface:#18202a; --fg:#e4e9ef; --muted:#9aa5b3; --rule:#2c3643; --zero:#5d6876;
  --c-pure:#e87a70; --c-abf16:#e79a5f; --c-abf16c:#c084fc; --c-afp16:#4cc3a8; --c-afp16c:#4ade80; --c-tf32:#6ea8ec; --c-fp32:#aeb8c4;
  --badge-bg:#222c38; color-scheme:dark}}}}
:root[data-theme="dark"]{{
  --bg:#11161d; --surface:#18202a; --fg:#e4e9ef; --muted:#9aa5b3; --rule:#2c3643; --zero:#5d6876;
  --c-pure:#e87a70; --c-abf16:#e79a5f; --c-abf16c:#c084fc; --c-afp16:#4cc3a8; --c-afp16c:#4ade80; --c-tf32:#6ea8ec; --c-fp32:#aeb8c4;
  --badge-bg:#222c38; color-scheme:dark}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.6 var(--body);
  padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}}
.wrap{{max-width:68ch;margin:0 auto;padding-block:40px 24px}}
.wrap.tail{{padding-block:16px 64px}}
.wide{{max-width:980px;margin:0 auto 24px}}
h1,h2,h3{{font-family:var(--display);text-wrap:balance;line-height:1.2;margin:0}}
h1{{font-size:2.15rem;font-weight:600;letter-spacing:-.01em}}
h2{{font-size:1.35rem;font-weight:600;margin-top:44px;margin-bottom:12px}}
h3{{font-size:1.05rem;font-weight:600}}
p{{margin:0 0 12px}}
a{{color:var(--c-tf32);text-decoration-thickness:1px;text-underline-offset:2px}}
.topbar{{display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:12px}}
.eyebrow{{font:500 .74rem/1.2 var(--mono);letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}}
.theme-btn{{font:500 .74rem/1 var(--mono);background:var(--surface);color:var(--muted);border:1px solid var(--rule);
  border-radius:4px;padding:6px 9px;cursor:pointer}}
.theme-btn:hover{{color:var(--fg)}}
.lede{{font-size:1.06rem;margin-top:16px}}
.meta{{color:var(--muted);font-size:.86rem;margin-top:12px}}
.t-pure{{color:var(--c-pure);font-weight:600}}
.t-abf16{{color:var(--c-abf16);font-weight:600}}
.t-afp16{{color:var(--c-afp16);font-weight:600}}
.t-tf32{{color:var(--c-tf32);font-weight:600}}
.t-fp32{{color:var(--c-fp32);font-weight:600}}
code,.num{{font-family:var(--mono);font-size:.87em;font-variant-numeric:tabular-nums}}
pre{{background:var(--surface);border:1px solid var(--rule);border-radius:6px;padding:14px 16px;overflow-x:auto;
  font:12.5px/1.55 var(--mono);margin:12px 0 16px}}
ol.findings{{list-style:none;padding:0;margin:0;border-top:1px solid var(--rule)}}
ol.findings li{{display:grid;grid-template-columns:8.5rem 1fr;gap:16px;padding:15px 0;border-bottom:1px solid var(--rule)}}
ol.findings li>div{{min-width:0}}
.verdict{{font:600 .74rem/1.35 var(--mono);text-transform:uppercase;letter-spacing:.05em;padding-top:3px}}
.verdict.pure{{color:var(--c-pure)}}.verdict.abf16{{color:var(--c-abf16)}}.verdict.afp16{{color:var(--c-afp16)}}
.verdict.tf32{{color:var(--c-tf32)}}.verdict.muted{{color:var(--muted)}}
ol.findings h3{{margin-bottom:4px}}
ol.findings p{{margin:0}}
@media (max-width:580px){{ol.findings li{{grid-template-columns:1fr;gap:4px}}}}
.plot{{background:var(--surface);border:1px solid var(--rule);border-radius:6px;padding:20px;margin-top:16px}}
.controls{{display:flex;flex-wrap:wrap;gap:12px 20px;margin-bottom:12px;align-items:flex-end}}
.ctl{{display:flex;flex-direction:column;gap:5px;min-width:0}}
.ctl>span{{font:500 .7rem/1 var(--mono);letter-spacing:.07em;text-transform:uppercase;color:var(--muted)}}
.seg{{display:flex;flex-wrap:wrap;border:1px solid var(--rule);border-radius:5px;overflow:hidden}}
.seg button{{font:500 .82rem/1 var(--body);background:transparent;color:var(--fg);border:0;border-right:1px solid var(--rule);padding:7px 10px;cursor:pointer}}
.seg button:last-child{{border-right:0}}
.seg button[aria-pressed="true"]{{background:var(--fg);color:var(--bg)}}
.seg button:disabled{{opacity:.38;cursor:not-allowed}}
.setdesc{{font-size:.88rem;color:var(--muted);margin:4px 0 12px;max-width:85ch}}
.scroll{{overflow-x:auto}}
svg text{{font-family:var(--body);fill:var(--fg)}}
svg .mono{{font-family:var(--mono);font-variant-numeric:tabular-nums}}
svg .muted{{fill:var(--muted)}}
.legend{{display:flex;flex-wrap:wrap;gap:8px 16px;font-size:.82rem;color:var(--muted);margin-top:10px;align-items:center}}
.leg-item{{display:inline-flex;align-items:center;gap:6px;cursor:pointer;user-select:none}}
.leg-item.off{{opacity:.35;text-decoration:line-through}}
.leg-swatch{{display:inline-block;width:12px;height:3px;border-radius:2px}}
.leg-dot{{display:inline-block;width:9px;height:9px;border-radius:50%}}
table{{border-collapse:collapse;width:100%;font-size:.84rem}}
th,td{{text-align:left;padding:7px 10px 7px 0;border-bottom:1px solid var(--rule);vertical-align:top}}
th{{font:500 .7rem/1.3 var(--mono);letter-spacing:.06em;text-transform:uppercase;color:var(--muted);white-space:nowrap}}
td.n,th.n{{font-family:var(--mono);font-variant-numeric:tabular-nums;text-align:right;white-space:nowrap;padding-right:14px}}
tr.hl td{{font-weight:500}}
.pill{{display:inline-block;font:500 .7rem/1 var(--mono);padding:3px 6px;border-radius:3px;background:var(--badge-bg);color:var(--muted);letter-spacing:.04em;text-transform:uppercase}}
.pill.done{{color:var(--c-afp16)}}
.pill.wip{{color:var(--c-abf16)}}
.grid2{{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:12px}}
@media (max-width:740px){{.grid2{{grid-template-columns:1fr}}}}
.stat-box{{border:1px solid var(--rule);border-radius:5px;padding:12px 14px;background:var(--bg)}}
.stat-box .k{{font:500 .7rem/1.2 var(--mono);text-transform:uppercase;letter-spacing:.06em;color:var(--muted)}}
.stat-box .v{{font:600 1.25rem/1.25 var(--mono);margin-top:4px}}
.stat-box .s{{font-size:.82rem;color:var(--muted);margin-top:3px}}
.tf-list{{font:11.5px/1.45 var(--mono);color:var(--muted)}}
.foot{{color:var(--muted);font-size:.83rem;margin-top:40px;border-top:1px solid var(--rule);padding-top:16px}}
.tooltip{{position:fixed;pointer-events:none;background:var(--surface);border:1px solid var(--rule);border-radius:5px;
  padding:7px 10px;font:12px/1.45 var(--mono);box-shadow:0 4px 14px rgba(0,0,0,.14);z-index:20;display:none;max-width:300px}}
</style>
</head>
<body>
<div class="tooltip" id="tip"></div>

<div class="wrap">
  <div class="topbar">
    <div class="eyebrow">ARSENAL · Precision Ablation &amp; Engineering Audit · {build_date}</div>
    <button class="theme-btn" id="themeBtn" type="button">Theme</button>
  </div>
  <h1>Floating-Point Precision in ARSENAL MLM</h1>
  <p class="lede">The ARSENAL preprint reported that standard masked language modeling performed poorly in <code>bfloat16</code> compared to <code>float32</code>. Controlled 150-epoch ablations confirm the collapse was caused by an implementation bug—casting model weights and <code>AdamW</code> states directly to <span class="t-pure">pure bfloat16</span> without AMP—plus a secondary 7-bit mantissa penalty under <span class="t-abf16">AMP bfloat16</span>. Using 10-bit <span class="t-afp16">AMP float16</span> (3.2× faster than FP32) or <span class="t-tf32">TF32</span> matches strict <span class="t-fp32">FP32</span> across loss, motif discovery, and zero-shot variant effect prediction.</p>
  <p class="meta">7 training arms (5 constant-LR precision arms + 2 warmup/cosine-LR arms) · 150 epochs each on 4× GPUs · 1.69M train / 167.7k valid ENCODE cCREs (350 bp, seed 0, <code>AdamW lr=1e-4, wd=1e-6</code>, <code>fourier_loss_weight=0</code>)</p>

  <h2>Findings</h2>
  <ol class="findings">
    <li><div class="verdict pure">Root-cause bug</div><div>
      <h3>Pure <code>bfloat16</code> collapses due to weight &amp; optimizer underflow</h3>
      <p>The original training script called <code>model.to(device, dtype=torch.bfloat16)</code> before constructing <code>AdamW</code> with no <code>torch.amp.autocast</code>. At <code>lr=1e-4</code>, 7-bit mantissa weights stall (valid loss <code>0.12048</code> at ep 133—worse than other arms at ep 0), K562 TF-MoDISco loses all non-GC/ZNF motifs (0 vs 6–9), and DART-EVAL Task 5 VEP collapses to preprint-v1 levels (Yoruba <code>r=+0.048</code> vs paper <code>0.041</code>; African <code>r=+0.042</code> vs paper <code>0.043</code>). The preprint's Fourier-loss script accidentally avoided this bug because cuFFT rejects <code>bfloat16</code>, leaving weights in <code>float32</code>.</p>
    </div></li>
    <li><div class="verdict abf16">7-bit penalty</div><div>
      <h3>Proper <code>AMP bfloat16</code> fixes ~88% of the gap, but still drifts late</h3>
      <p>Keeping FP32 master weights and optimizer states with <code>autocast(bfloat16)</code> restores Yoruba VEP from <code>+0.048</code> to <code>+0.344</code> and recovers core TFs (<code>CTCF</code>, <code>NFY</code>, <code>CREM</code>, <code>MAF</code>). However, 7-bit forward/backward activations cause validation loss to bottom out at epoch 37 (<code>0.11820</code>) and rebound to <code>0.11889</code> by epoch 149, leaving plateau VEP (<code>0.351 / 0.135</code>) and K562 attribution correlation (<code>r=0.911</code> vs FP32) noticeably below 10-bit and 23-bit arms.</p>
    </div></li>
    <li><div class="verdict afp16">10-bit parity</div><div>
      <h3><code>AMP float16</code>, <code>TF32</code>, and strict <code>FP32</code> converge identically across every benchmark</h3>
      <p>Moving to a 10-bit forward mantissa eliminates late drift completely. Across the <code>ep 99–149</code> plateau, <code>AMP FP16</code>, <code>TF32</code>, and <code>FP32</code> tie on Task 5 VEP (Yoruba <code>r = 0.373 / 0.376 / 0.376</code>; African <code>0.147 / 0.147 / 0.150</code>), Task 1 cCRE AUROC (<code>0.822 / 0.823 / 0.824</code> vs <code>0.757</code> pure BF16), Task 2 TF footprinting (<code>60.7% / 60.5% / 60.2%</code> of 1,443 motifs &gt;70% acc vs <code>50.1%</code> pure BF16 and <code>58.8%</code> AMP BF16), K562 attributions (pairwise <code>r = 0.957–0.960</code>), and 5-cell TF-MoDISco (<code>181 / 167 / 165</code> summed unique TFs vs <code>89</code> pure BF16 and <code>148</code> AMP BF16).</p>
    </div></li>
    <li><div class="verdict afp16">Cosine LR win</div><div>
      <h3>Warmup + cosine LR decay eliminates ±0.025 VEP oscillation and beats constant-LR FP32</h3>
      <p>ARSENAL's default flat <code>lr=1e-4</code> causes ±0.025 epoch-to-epoch VEP swings in every arm (<code>FP32</code> swung from <code>0.412</code> at ep 133 down to <code>0.363</code> at ep 139). Adding 5-epoch linear warmup + cosine decay (<code>1e-4 → 1e-6</code>) cuts plateau VEP spread by 4–10× and pushes both <code>AMP FP16 + Cosine</code> (Yoruba <code>0.384</code> mean / <code>0.385</code> ep149; African <code>0.155 / 0.156</code>; Task 2 <b>60.8%</b> &gt;70% motifs, #1 overall) and <code>AMP BF16 + Cosine</code> (Yoruba <code>0.387</code>, spread <code>0.005</code>; African <code>0.158</code>) above constant-LR <code>TF32</code> and strict <code>FP32</code> on zero-shot VEP. <code>AMP BF16 + Cosine</code> still retains a residual 7-bit gap in valid loss (<code>0.11854</code> vs <code>0.11776</code>) and Task 2 (<code>59.6%</code> vs <code>60.8%</code>), making <code>AMP FP16 + Cosine</code> the overall winner.</p>
    </div></li>
    <li><div class="verdict tf32">3.2× faster</div><div>
      <h3><code>AMP FP16</code> wins on L40S; <code>TF32</code> is a strong A100/H100 alternative</h3>
      <p>On 4× L40S, <code>AMP FP16</code> finishes 150 epochs in <code>25h 27m</code> vs <code>48h 21m</code> for <code>TF32</code> and <code>81h 35m</code> for strict <code>FP32</code> (3.2× speedup, identical plateau accuracy). On A100/H100—where TF32 tensor throughput is 50% of FP16 instead of 25%—<code>TF32</code> offers full FP32 activations and gradients with no <code>GradScaler</code> at ~1.6× wall-time cost.</p>
    </div></li>
  </ol>
</div>

<div class="wide">
  <div class="plot">
    <h3>Overview across all 7 training arms</h3>
    <p class="setdesc">Controlled 150-epoch runs from identical seed, data split, batch size (256 × 4 GPUs = 1024), and architecture (8-layer RoPE Transformer). Wall times on 4× L40S except <code>AMP FP16 + Cosine</code> (*4× A100-80GB).</p>
    <div class="scroll"><table id="overviewTable"></table></div>
  </div>
</div>

<div class="wide">
  <div class="plot">
    <h3>1 · Training &amp; validation loss trajectories (150 epochs)</h3>
    <p class="setdesc">Click legend entries to toggle arms. Switch to plateau zoom to inspect <code>AMP BF16</code>'s post-epoch-40 rebound versus the tight overlap of <code>AMP FP16</code>, <code>TF32</code>, and <code>FP32</code>.</p>
    <div class="controls">
      <div class="ctl"><span>Loss split</span><div class="seg" id="lossSplit"></div></div>
      <div class="ctl"><span>View</span><div class="seg" id="lossZoom"></div></div>
    </div>
    <div class="scroll"><svg id="lossChart" role="img" aria-label="Training and validation loss curves"></svg></div>
    <div class="legend" id="lossLegend"></div>
  </div>
</div>

<div class="wide">
  <div class="plot">
    <h3>2 · DART-EVAL Task 5: Zero-Shot Variant Effect Prediction</h3>
    <p class="setdesc" id="t5desc">Exact <code>RegulatoryLMVariantSingleTokenEvaluator</code> on Yoruban LCL dsQTLs (n=27,373; 560 sig / 26,813 ctrl) and African caQTLs (n=84,820; 6,821 sig / 77,999 ctrl). Diamonds mark <code>best.pt</code> (lowest validation loss). Dashed lines show hardcoded preprint-v1 baselines from <code>DART-Eval</code>.</p>
    <div class="controls">
      <div class="ctl"><span>Dataset</span><div class="seg" id="t5Dataset"></div></div>
      <div class="ctl"><span>Metric</span><div class="seg" id="t5Metric"></div></div>
      <div class="ctl"><span>View</span><div class="seg" id="t5View"></div></div>
    </div>
    <div class="scroll"><svg id="t5Chart" role="img" aria-label="DART-EVAL Task 5 zero-shot VEP"></svg></div>
    <div class="legend" id="t5Legend"></div>
  </div>
</div>

<div class="wide">
  <div class="plot">
    <h3>3 · Multi-Cell TF-MoDISco Motif Recovery &amp; Attribution Fidelity</h3>
    <p class="setdesc">Repeat-filtered DART-EVAL cell-type-specific peaks across all 5 cell types (<code>K562</code>, <code>GM12878</code>, <code>H1ESC</code>, <code>HEPG2</code>, <code>IMR90</code>; <code>modisco motifs -n 1000000 -w 350</code>, H12CORE TOMTOM <code>q &lt; 0.05</code>), plus the 5×5 K562 nucleotide-attribution correlation matrix.</p>
    <div class="controls">
      <div class="ctl"><span>View</span><div class="seg" id="modView"></div></div>
      <div class="ctl" id="modCellWrap"><span>Cell type</span><div class="seg" id="modCell"></div></div>
    </div>
    <div class="scroll"><svg id="modChart" role="img" aria-label="TF-MoDISco motif counts and attribution correlations"></svg></div>
    <div class="scroll" style="margin-top:14px"><table id="modTable"></table></div>
  </div>
</div>

<div class="wide">
  <div class="plot">
    <h3>4 · DART-EVAL Task 1 (cCRE vs Shuffled) &amp; Task 2 (TF Footprinting)</h3>
    <p class="setdesc">Full 350-position masked pseudo-log-likelihood benchmarks: Task 1 evaluates 20,000 held-out test cCRE vs dinucleotide-shuffled pairs; Task 2 evaluates all 577,400 motif-insertion sequences across 1,443 H12CORE motifs.</p>
    <div class="grid2" id="t12Grid"></div>
    <div class="controls" style="margin-top:16px">
      <div class="ctl"><span>Chart view</span><div class="seg" id="t12View"></div></div>
    </div>
    <div class="scroll"><svg id="t12Chart" role="img" aria-label="DART-EVAL Task 1 and Task 2 results"></svg></div>
    <div class="legend" id="t12Legend"></div>
  </div>
</div>

<div class="wrap tail">
  <h2>Root-cause code audit</h2>
  <p>In upstream <code>train_peaks_with_repeat_suppression.py</code>, mixed precision was never enabled. Instead, the script cast the entire model to <code>bfloat16</code> before constructing the optimizer:</p>
<pre># Upstream bug (pure bfloat16 weights + optimizer moments, no autocast)
model = model.to(device, dtype=float_dtype)
optimizer = optimizer_cls(model.parameters(), **optimizer_params)

# Fixed AMP path (FP32 master weights + optimizer, autocast forward, GradScaler for fp16)
model = model.to(device, dtype=torch.float32)
optimizer = optimizer_cls(model.parameters(), **optimizer_params)
with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
    logits = model(seqs_input, None)
    loss = ...
scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()</pre>
  <p>With 7 mantissa bits (<code>eps ≈ 7.8×10⁻³</code>), weight updates of magnitude <code>lr = 10⁻⁴</code> round to zero whenever <code>|w| ≳ 0.025</code>, and <code>AdamW</code>'s exponential moving average <code>β₂ = 0.999</code> suffers severe truncation. In the companion Fourier-loss script, <code>dtype=float_dtype</code> had been commented out because cuFFT <code>torch.fft.rfft</code> rejects <code>bfloat16</code>—inadvertently running that arm in <code>float32</code> and creating the confounded comparison documented in the preprint's addendum.</p>

  <h2>Engineering &amp; I/O upgrades</h2>
  <p>All changes live on branch <a href="https://github.com/adamyhe/regulatory_lm/tree/fix/amp-packed-ddp-wandb"><code>adamyhe/regulatory_lm@fix/amp-packed-ddp-wandb</code></a>:</p>
  <div class="grid2">
    <div class="stat-box">
      <div class="k">4-bit soft-mask nibble packing</div>
      <div class="v">&gt;24 min → 12.1 s</div>
      <div class="s">Single-pass sequential per-chromosome FASTA read packing <code>[is_repeat:1 | base:3]</code> (2 bp/byte) into a shared <code>mmap</code> cache across DDP ranks, replacing random Lustre <code>pyfaidx</code> seeks.</div>
    </div>
    <div class="stat-box">
      <div class="k">Distributed &amp; cluster stack</div>
      <div class="v">4× L40S DDP · Apptainer</div>
      <div class="s"><code>torchrun</code> DDP, <code>torch.compile</code>, W&amp;B step/epoch logging with run-ID continuity, atomic <code>last.pt</code> auto-resume for preemptible SLURM, and PyTorch 2.14.1+cu126 / Triton 3.8.0 Apptainer image for CentOS 7.</div>
    </div>
  </div>

  <div class="foot">
    <p>Generated reproducibly by <code>scripts/build_dashboard.py</code> from raw Sherlock evaluation artifacts ({data["meta"]["built_utc"]}).
    Code &amp; fork: <a href="https://github.com/adamyhe/regulatory_lm/tree/fix/amp-packed-ddp-wandb">adamyhe/regulatory_lm</a> ·
    Upstream: <a href="https://github.com/kundajelab/regulatory_lm">kundajelab/regulatory_lm</a> ·
    Benchmarks: <a href="https://github.com/kundajelab/DART-Eval/tree/regulatory_lm">kundajelab/DART-Eval</a> ·
    Preprint: <a href="https://www.biorxiv.org/content/10.64898/2026.02.05.703637v3">bioRxiv 2026.02.05.703637</a>.</p>
  </div>
</div>

<script>
const DATA = {data_json};
const ARMS = DATA.arms;
const COLOR = {{
  pure_bf16:       "var(--c-pure)",
  amp_bf16:        "var(--c-abf16)",
  amp_bf16_cosine: "var(--c-abf16c)",
  amp_fp16:        "var(--c-afp16)",
  amp_fp16_cosine: "var(--c-afp16c)",
  tf32:            "var(--c-tf32)",
  fp32:            "var(--c-fp32)"
}};
const DASH = {{ fp32: "5,3" }};
const NS = "http://www.w3.org/2000/svg";
const $ = s => document.querySelector(s);
function el(tag, attrs, parent, text){{
  const e = document.createElementNS(NS, tag);
  for(const k in attrs) e.setAttribute(k, attrs[k]);
  if(text != null) e.textContent = text;
  parent.appendChild(e);
  return e;
}}

// Theme toggle
const root = document.documentElement;
try {{ const t = localStorage.getItem("apb-theme"); if(t) root.setAttribute("data-theme", t); }} catch(e){{}}
$("#themeBtn").onclick = () => {{
  const cur = root.getAttribute("data-theme") || (matchMedia("(prefers-color-scheme:dark)").matches ? "dark" : "light");
  const nxt = cur === "dark" ? "light" : "dark";
  root.setAttribute("data-theme", nxt);
  try {{ localStorage.setItem("apb-theme", nxt); }} catch(e){{}}
}};

// Tooltip helper
const tip = $("#tip");
function showTip(evt, html){{
  tip.innerHTML = html; tip.style.display = "block";
  const x = Math.min(window.innerWidth - 310, evt.clientX + 14);
  const y = Math.max(8, evt.clientY - 12);
  tip.style.left = x + "px"; tip.style.top = y + "px";
}}
function hideTip(){{ tip.style.display = "none"; }}

function mkSeg(id, opts, getVal, setVal){{
  const host = $(id); host.innerHTML = "";
  opts.forEach(([k, label, disabled]) => {{
    const b = document.createElement("button");
    b.type = "button"; b.textContent = label; b.dataset.k = k;
    if(disabled) b.disabled = true;
    b.setAttribute("aria-pressed", String(getVal() === k));
    b.onclick = () => {{ setVal(k); host.querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", String(x.dataset.k === k))); }};
    host.appendChild(b);
  }});
}}

// ---------- Overview table ----------
function renderOverview(){{
  const tbl = $("#overviewTable");
  const t1 = DATA.task1, t2 = DATA.task2.summary;
  const k562 = DATA.modisco.cells.K562 || {{}};
  const corr = DATA.modisco.k562_attr_corr || {{}};
  let h = `<thead><tr>
    <th>Arm</th><th>Compute / Weights</th><th class="n">4×L40S Time</th>
    <th class="n">Best Valid (ep)</th><th class="n">Ep 149 Valid</th>
    <th class="n">Yoruba r<br><span style="font-weight:400">ep99–149 / best</span></th>
    <th class="n">African r<br><span style="font-weight:400">ep99–149 / best</span></th>
    <th class="n">K562 MoDISco<br><span style="font-weight:400">pat / uniq TF</span></th>
    <th class="n">K562 Attr r<br><span style="font-weight:400">vs FP32</span></th>
    <th class="n">Task 1<br><span style="font-weight:400">AUROC</span></th>
    <th class="n">Task 2<br><span style="font-weight:400">&gt;70% motifs</span></th>
  </tr></thead><tbody>`;
  ARMS.forEach(a => {{
    const c = DATA.training[a.id];
    const p = DATA.task5.plateau_99_149[a.id];
    const b = DATA.task5.epochs[a.id].best;
    const m = k562[a.id];
    const cr = corr[a.id] && corr[a.id].fp32 != null ? corr[a.id].fp32.toFixed(4) : "—";
    const t1v = t1[a.id] ? t1[a.id].auroc.toFixed(4) : '<span class="pill wip">running</span>';
    const t2v = t2[a.id] ? (t2[a.id].frac_gt_70 * 100).toFixed(1) + "%" : '<span class="pill wip">running</span>';
    h += `<tr class="${{a.id==="amp_fp16_cosine"||a.id==="amp_fp16"||a.id==="tf32"?"hl":""}}">
      <td><span class="leg-dot" style="background:${{COLOR[a.id]}};margin-right:7px"></span>${{a.label}}</td>
      <td><code>${{a.compute}}</code> / <code>${{a.weights}}</code></td>
      <td class="n">${{a.wall_str}}</td>
      <td class="n">${{c.best_valid.toFixed(5)}} (${{c.best_epoch}})</td>
      <td class="n">${{c.final_valid.toFixed(5)}}</td>
      <td class="n">${{p.yor_r_mean.toFixed(3)}} / <b>${{b.yor_r.toFixed(3)}}</b></td>
      <td class="n">${{p.afr_r_mean.toFixed(3)}} / <b>${{b.afr_r.toFixed(3)}}</b></td>
      <td class="n">${{m ? m.n_patterns + " / " + m.n_uniq_tfs : "—"}}</td>
      <td class="n">${{cr}}</td>
      <td class="n">${{t1v}}</td>
      <td class="n">${{t2v}}</td>
    </tr>`;
  }});
  tbl.innerHTML = h + "</tbody>";
}}

// ---------- Plot 1: Training / Valid Loss ----------
const lossState = {{ split: "valid", zoom: "all", hidden: new Set() }};
function drawLoss(){{
  const svg = $("#lossChart"); svg.innerHTML = "";
  const W = 900, H = 310, L = 66, R = 28, T = 18, B = 42, PW = W - L - R, PH = H - T - B;
  svg.setAttribute("viewBox", `0 0 ${{W}} ${{H}}`); svg.setAttribute("width", W); svg.setAttribute("height", H);

  const minEp = lossState.zoom === "plateau" ? 25 : 0;
  const maxEp = 149;
  const visArms = ARMS.filter(a => !lossState.hidden.has(a.id));
  let yMin = Infinity, yMax = -Infinity;
  visArms.forEach(a => {{
    const vals = DATA.training[a.id][lossState.split];
    for(let i = minEp; i <= maxEp; i++){{
      if(lossState.zoom === "plateau" && a.id === "pure_bf16") continue;
      yMin = Math.min(yMin, vals[i]); yMax = Math.max(yMax, vals[i]);
    }}
  }});
  if(!isFinite(yMin)){{ yMin = 0.115; yMax = 0.122; }}
  const pad = (yMax - yMin) * 0.12 || 0.001;
  yMin -= pad; yMax += pad;

  const x = ep => L + (ep - minEp) / (maxEp - minEp) * PW;
  const y = v => T + (1 - (v - yMin) / (yMax - yMin)) * PH;

  // Grid Y
  for(let k = 0; k <= 5; k++){{
    const v = yMin + (yMax - yMin) * k / 5;
    const yy = y(v);
    el("line", {{x1:L, x2:W-R, y1:yy, y2:yy, stroke:"var(--rule)", "stroke-width":1}}, svg);
    el("text", {{x:L-8, y:yy+4, "text-anchor":"end", "font-size":11, class:"mono muted"}}, svg, v.toFixed(4));
  }}
  // Grid X
  const xTicks = lossState.zoom === "plateau" ? [25,40,60,80,100,120,140,149] : [0,25,50,75,100,125,149];
  xTicks.forEach(ep => {{
    const xx = x(ep);
    el("line", {{x1:xx, x2:xx, y1:T, y2:T+PH, stroke:"var(--rule)", "stroke-width":1}}, svg);
    el("text", {{x:xx, y:T+PH+16, "text-anchor":"middle", "font-size":11, class:"mono muted"}}, svg, String(ep));
  }});
  el("text", {{x:L+PW/2, y:H-6, "text-anchor":"middle", "font-size":11, class:"muted"}}, svg, "Epoch");

  // Lines
  visArms.forEach(a => {{
    const vals = DATA.training[a.id][lossState.split];
    const pts = [];
    for(let i = minEp; i <= maxEp; i++){{
      if(vals[i] > yMax + pad*3) continue;
      pts.push(`${{x(i).toFixed(1)}},${{Math.max(T-4, y(vals[i])).toFixed(1)}}`);
    }}
    if(!pts.length) return;
    const pAttrs = {{d:"M"+pts.join("L"), fill:"none", stroke:COLOR[a.id], "stroke-width":a.id==="fp32"?2:2.2}};
    if(DASH[a.id]) pAttrs["stroke-dasharray"] = DASH[a.id];
    el("path", pAttrs, svg);
    // Best epoch dot on valid
    if(lossState.split === "valid"){{
      const be = DATA.training[a.id].best_epoch;
      const bv = DATA.training[a.id].best_valid;
      if(be >= minEp && bv <= yMax + pad*2){{
        el("circle", {{cx:x(be), cy:y(bv), r:3.8, fill:COLOR[a.id], stroke:"var(--surface)", "stroke-width":1.2}}, svg);
      }}
    }}
  }});

  // Hover overlay
  const hoverLine = el("line", {{x1:L, x2:L, y1:T, y2:T+PH, stroke:"var(--zero)", "stroke-width":1, "stroke-dasharray":"3,3", style:"display:none"}}, svg);
  const rect = el("rect", {{x:L, y:T, width:PW, height:PH, fill:"transparent", style:"cursor:crosshair"}}, svg);
  rect.onmousemove = evt => {{
    const box = svg.getBoundingClientRect();
    const mx = (evt.clientX - box.left) * (W / box.width);
    const ep = Math.max(minEp, Math.min(maxEp, Math.round(minEp + (mx - L) / PW * (maxEp - minEp))));
    hoverLine.setAttribute("x1", x(ep)); hoverLine.setAttribute("x2", x(ep)); hoverLine.style.display = "";
    const lines = [`<b>Epoch ${{ep}} (${{lossState.split}})</b>`];
    visArms.forEach(a => {{
      const v = DATA.training[a.id][lossState.split][ep];
      lines.push(`<span style="color:${{COLOR[a.id]}}">●</span> ${{a.short}}: ${{v.toFixed(6)}}`);
    }});
    showTip(evt, lines.join("<br>"));
  }};
  rect.onmouseleave = () => {{ hoverLine.style.display = "none"; hideTip(); }};

  // Legend
  const leg = $("#lossLegend"); leg.innerHTML = "";
  ARMS.forEach(a => {{
    const s = document.createElement("span");
    s.className = "leg-item" + (lossState.hidden.has(a.id) ? " off" : "");
    s.innerHTML = `<i class="leg-swatch" style="background:${{COLOR[a.id]}}"></i>${{a.label}}`;
    s.onclick = () => {{ lossState.hidden.has(a.id) ? lossState.hidden.delete(a.id) : lossState.hidden.add(a.id); drawLoss(); }};
    leg.appendChild(s);
  }});
  if(lossState.zoom === "plateau"){{
    const note = document.createElement("span");
    note.style.marginLeft = "auto";
    note.textContent = "Note: pure BF16 sits above y-axis (~0.1205) in plateau zoom";
    leg.appendChild(note);
  }}
}}

// ---------- Plot 2: Task 5 Zero-Shot VEP ----------
const t5State = {{ dataset: "yor", metric: "r", view: "epochs", hidden: new Set() }};
function drawTask5(){{
  const svg = $("#t5Chart"); svg.innerHTML = "";
  const leg = $("#t5Legend"); leg.innerHTML = "";

  if(t5State.view === "forest"){{
    const dsKey = t5State.dataset === "yor" ? "yoruba" : "african";
    const boot = DATA.task5.bootstrap_vs_fp32[dsKey];
    const W = 940, L = 135, PW = 420, R = 385, RH = 38, T = 36, H = T + ARMS.length * RH + 24;
    svg.setAttribute("viewBox", `0 0 ${{W}} ${{H}}`); svg.setAttribute("width", W); svg.setAttribute("height", H);

    let lo = -0.05, hi = 0.04;
    ARMS.forEach(a => {{ lo = Math.min(lo, boot[a.id].lo - 0.02); hi = Math.max(hi, boot[a.id].hi + 0.02); }});
    const x = v => L + (v - lo) / (hi - lo) * PW;
    const step = (hi - lo) > 0.25 ? 0.1 : 0.02;
    for(let t = Math.ceil(lo/step)*step; t <= hi + 1e-9; t += step){{
      const tv = Math.round(t*1000)/1000;
      el("line", {{x1:x(tv), x2:x(tv), y1:T-8, y2:H-18, stroke:"var(--rule)", "stroke-width":1}}, svg);
      el("text", {{x:x(tv), y:T-14, "text-anchor":"middle", "font-size":11, class:"mono muted"}}, svg, tv===0?"0":(tv>0?"+":"")+tv.toFixed(2));
    }}
    el("line", {{x1:x(0), x2:x(0), y1:T-8, y2:H-18, stroke:"var(--zero)", "stroke-width":1.6}}, svg);
    el("text", {{x:L+PW+14, y:T-14, "font-size":11, class:"mono muted"}}, svg, "ep149 r  |  Δr vs FP32 [95% CI]  |  p");

    ARMS.forEach((a, i) => {{
      const d = boot[a.id], cy = T + i * RH + RH/2;
      el("text", {{x:0, y:cy+4, "font-size":13}}, svg, a.label);
      if(a.id !== "fp32"){{
        el("line", {{x1:x(d.lo), x2:x(d.hi), y1:cy, y2:cy, stroke:COLOR[a.id], "stroke-width":2.2, "stroke-linecap":"round"}}, svg);
      }}
      const sig = d.lo > 0 || d.hi < 0;
      el("circle", {{cx:x(d.delta), cy, r:5, fill:sig?COLOR[a.id]:"var(--surface)", stroke:COLOR[a.id], "stroke-width":1.8}}, svg);
      const txt = a.id === "fp32"
        ? `${{d.r.toFixed(4)}}  |  reference (0.0000)`
        : `${{d.r.toFixed(4)}}  |  ${{d.delta>=0?"+":""}}${{d.delta.toFixed(4)}} [${{d.lo>=0?"+":""}}${{d.lo.toFixed(3)}}, ${{d.hi>=0?"+":""}}${{d.hi.toFixed(3)}}]  |  p=${{d.p<0.0002?"<0.0002":d.p.toFixed(4)}}`;
      el("text", {{x:L+PW+14, y:cy+4, "font-size":11.5, class:"mono"}}, svg, txt);
    }});
    leg.innerHTML = `<span>Paired bootstrap (5,000 resamples) of single-checkpoint <b>ep 149</b> Δr vs strict FP32. Switch to "Epoch trajectory" to see constant-LR oscillation across ep 99–149.</span>`;
    return;
  }}

  // Epoch trajectory chart
  const key = t5State.dataset + "_" + t5State.metric;
  const W = 900, H = 330, L = 60, R = 175, T = 20, B = 42, PW = W - L - R, PH = H - T - B;
  svg.setAttribute("viewBox", `0 0 ${{W}} ${{H}}`); svg.setAttribute("width", W); svg.setAttribute("height", H);

  const visArms = ARMS.filter(a => !t5State.hidden.has(a.id));
  let yMin = Infinity, yMax = -Infinity;
  visArms.forEach(a => {{
    const ep = DATA.task5.epochs[a.id];
    ep[key].forEach(v => {{ yMin = Math.min(yMin, v); yMax = Math.max(yMax, v); }});
    yMin = Math.min(yMin, ep.best[key]); yMax = Math.max(yMax, ep.best[key]);
  }});
  const refObj = t5State.metric === "r" ? DATA.task5.preprint_v1_ref[t5State.dataset==="yor"?"yoruba":"african"] : null;
  if(refObj){{
    yMax = Math.max(yMax, refObj["ARSENAL (Fourier, FP32)"]);
    yMin = Math.min(yMin, refObj["ARSENAL (No Prior, pure BF16)"]);
  }}
  const pad = (yMax - yMin) * 0.1 || 0.02;
  yMin -= pad; yMax += pad;

  const x = ep => L + (ep - 9) / (149 - 9) * PW;
  const y = v => T + (1 - (v - yMin) / (yMax - yMin)) * PH;

  for(let k = 0; k <= 5; k++){{
    const v = yMin + (yMax - yMin) * k / 5;
    el("line", {{x1:L, x2:L+PW, y1:y(v), y2:y(v), stroke:"var(--rule)", "stroke-width":1}}, svg);
    el("text", {{x:L-8, y:y(v)+4, "text-anchor":"end", "font-size":11, class:"mono muted"}}, svg, v.toFixed(3));
  }}
  [9,29,49,69,89,109,129,149].forEach(ep => {{
    el("line", {{x1:x(ep), x2:x(ep), y1:T, y2:T+PH, stroke:"var(--rule)", "stroke-width":1}}, svg);
    el("text", {{x:x(ep), y:T+PH+16, "text-anchor":"middle", "font-size":11, class:"mono muted"}}, svg, String(ep));
  }});
  el("text", {{x:L+PW/2, y:H-6, "text-anchor":"middle", "font-size":11, class:"muted"}}, svg, "Training Epoch (saved checkpoints every 10 epochs + ◆ best.pt)");

  // Preprint v1 reference lines
  if(refObj){{
    [["ARSENAL (Fourier, FP32)", "Preprint v1 FP32"], ["ARSENAL (No Prior, pure BF16)", "Preprint v1 BF16"]].forEach(([rk, lbl]) => {{
      const rv = refObj[rk];
      if(rv >= yMin && rv <= yMax){{
        el("line", {{x1:L, x2:L+PW, y1:y(rv), y2:y(rv), stroke:"var(--zero)", "stroke-width":1.2, "stroke-dasharray":"4,4"}}, svg);
        el("text", {{x:L+PW+6, y:y(rv)+4, "font-size":10.5, class:"mono muted"}}, svg, `${{lbl}} (${{rv.toFixed(3)}})`);
      }}
    }});
  }}

  // Lines & points
  visArms.forEach(a => {{
    const ep = DATA.task5.epochs[a.id];
    const pts = ep.epoch.map((e, i) => `${{x(e).toFixed(1)}},${{y(ep[key][i]).toFixed(1)}}`);
    const pAttrs = {{d:"M"+pts.join("L"), fill:"none", stroke:COLOR[a.id], "stroke-width":a.id==="fp32"?2:2.2}};
    if(DASH[a.id]) pAttrs["stroke-dasharray"] = DASH[a.id];
    el("path", pAttrs, svg);

    ep.epoch.forEach((e, i) => {{
      const v = ep[key][i];
      const dot = el("circle", {{cx:x(e), cy:y(v), r:3.3, fill:COLOR[a.id]}}, svg);
      dot.onmousemove = evt => showTip(evt, `<b>${{a.label}} · ep ${{e}}</b><br>${{t5State.dataset==="yor"?"Yoruba":"African"}} ${{t5State.metric}}: <b>${{v.toFixed(4)}}</b>`);
      dot.onmouseleave = hideTip;
    }});

    // Diamond marker for best.pt
    const be = ep.best.epoch, bv = ep.best[key];
    const cx = x(be), cy = y(bv), r = 5.5;
    const dm = el("polygon", {{
      points:`${{cx}},${{cy-r}} ${{cx+r}},${{cy}} ${{cx}},${{cy+r}} ${{cx-r}},${{cy}}`,
      fill:COLOR[a.id], stroke:"var(--surface)", "stroke-width":1.4
    }}, svg);
    dm.onmousemove = evt => showTip(evt, `<b>${{a.label}} · best.pt (ep ${{be}})</b><br>${{t5State.dataset==="yor"?"Yoruba":"African"}} ${{t5State.metric}}: <b>${{bv.toFixed(4)}}</b>`);
    dm.onmouseleave = hideTip;
  }});

  ARMS.forEach(a => {{
    const s = document.createElement("span");
    s.className = "leg-item" + (t5State.hidden.has(a.id) ? " off" : "");
    s.innerHTML = `<i class="leg-swatch" style="background:${{COLOR[a.id]}}"></i>${{a.label}}`;
    s.onclick = () => {{ t5State.hidden.has(a.id) ? t5State.hidden.delete(a.id) : t5State.hidden.add(a.id); drawTask5(); }};
    leg.appendChild(s);
  }});
  const dmNote = document.createElement("span");
  dmNote.style.marginLeft = "auto";
  dmNote.innerHTML = "◆ = <code>best.pt</code> (min valid loss)";
  leg.appendChild(dmNote);
}}

// ---------- Plot 3: TF-MoDISco & Attribution Matrix ----------
const modState = {{ view: "motifs", cell: "K562" }};
function drawModisco(){{
  const svg = $("#modChart"); svg.innerHTML = "";
  const tbl = $("#modTable");
  $("#modCellWrap").style.display = modState.view === "motifs" ? "" : "none";

  if(modState.view === "corr"){{
    const corr = DATA.modisco.k562_attr_corr;
    const mag = DATA.modisco.k562_attr_mag;
    const cellSz = 56, L = 152, T = 60, W = L + ARMS.length * cellSz + 245, H = T + ARMS.length * cellSz + 16;
    svg.setAttribute("viewBox", `0 0 ${{W}} ${{H}}`); svg.setAttribute("width", W); svg.setAttribute("height", H);

    ARMS.forEach((a, i) => {{
      el("text", {{x:L + i*cellSz + cellSz/2, y:T-12, "text-anchor":"middle", "font-size":10, class:"mono"}}, svg, a.short);
      el("text", {{x:L-10, y:T + i*cellSz + cellSz/2 + 4, "text-anchor":"end", "font-size":11.5}}, svg, a.label);
      ARMS.forEach((b, j) => {{
        const v = corr[a.id][b.id];
        const alpha = Math.max(0.08, Math.min(0.88, (v - 0.65) / 0.35));
        const rect = el("rect", {{x:L+j*cellSz+2, y:T+i*cellSz+2, width:cellSz-4, height:cellSz-4, rx:4,
          fill: v >= 0.95 ? `rgba(14,124,102,${{alpha.toFixed(2)}})` : v >= 0.90 ? `rgba(180,90,30,${{alpha.toFixed(2)}})` : `rgba(192,57,43,${{alpha.toFixed(2)}})`}}, svg);
        el("text", {{x:L+j*cellSz+cellSz/2, y:T+i*cellSz+cellSz/2+4, "text-anchor":"middle", "font-size":11, class:"mono",
          style: alpha > 0.55 ? "fill:#fff;font-weight:600" : ""}}, svg, v.toFixed(4));
      }});
      const mg = mag[a.id];
      el("text", {{x:L + ARMS.length*cellSz + 14, y:T + i*cellSz + cellSz/2 + 4, "font-size":11, class:"mono muted"}}, svg,
        `mean|a|=${{mg.mean_abs.toFixed(4)}}  p99=${{mg.p99_abs.toFixed(3)}}`);
    }});
    tbl.innerHTML = "";
    return;
  }}

  const cdata = DATA.modisco.cells[modState.cell] || {{}};
  const W = 940, L = 140, R = 240, T = 28, RH = 44, H = T + ARMS.length * RH + 16, PW = W - L - R;
  svg.setAttribute("viewBox", `0 0 ${{W}} ${{H}}`); svg.setAttribute("width", W); svg.setAttribute("height", H);
  const maxVal = Math.max(55, ...ARMS.map(a => cdata[a.id] ? cdata[a.id].n_patterns : 0));
  const x = v => L + (v / maxVal) * PW;
  for(let t = 0; t <= maxVal; t += 10){{
    el("line", {{x1:x(t), x2:x(t), y1:T-4, y2:H-10, stroke:"var(--rule)", "stroke-width":1}}, svg);
    el("text", {{x:x(t), y:T-10, "text-anchor":"middle", "font-size":11, class:"mono muted"}}, svg, String(t));
  }}
  ARMS.forEach((a, i) => {{
    const m = cdata[a.id], y0 = T + i * RH;
    el("text", {{x:0, y:y0+22, "font-size":13}}, svg, a.label);
    if(!m){{
      el("text", {{x:L+8, y:y0+22, "font-size":11.5, class:"mono muted"}}, svg, "In progress on Sherlock...");
      return;
    }}
    // Total patterns bar (lighter) + unique TFs bar (solid)
    el("rect", {{x:L, y:y0+6, width:x(m.n_patterns)-L, height:13, rx:2, fill:COLOR[a.id], opacity:.35}}, svg);
    el("rect", {{x:L, y:y0+21, width:x(m.n_uniq_tfs)-L, height:13, rx:2, fill:COLOR[a.id]}}, svg);
    el("text", {{x:x(m.n_patterns)+6, y:y0+16, "font-size":11, class:"mono muted"}}, svg, `${{m.n_patterns}} pos patterns (${{m.n_big_patterns}} ≥40 seqlets)`);
    el("text", {{x:x(m.n_uniq_tfs)+6, y:y0+31, "font-size":11, class:"mono"}}, svg, `${{m.n_uniq_tfs}} uniq TFs (${{m.n_non_gc_tfs}} non-GC/ZNF)`);
  }});

  let h = `<thead><tr><th>Arm (${{modState.cell}})</th><th class="n">Pos Patterns</th><th class="n">Seqlets</th><th class="n">Uniq TFs</th><th class="n">≥40 Seqlets (Pat / TF)</th><th>Non-GC / Non-ZNF TFs (q &lt; 0.05)</th></tr></thead><tbody>`;
  ARMS.forEach(a => {{
    const m = cdata[a.id];
    if(!m){{
      h += `<tr><td>${{a.label}}</td><td colspan="5"><span class="pill wip">running</span></td></tr>`;
    }} else {{
      h += `<tr>
        <td><span class="leg-dot" style="background:${{COLOR[a.id]}};margin-right:7px"></span>${{a.label}}</td>
        <td class="n">${{m.n_patterns}}</td>
        <td class="n">${{m.n_seqlets.toLocaleString()}}</td>
        <td class="n"><b>${{m.n_uniq_tfs}}</b></td>
        <td class="n">${{m.n_big_patterns}} / ${{m.n_big_uniq_tfs}}</td>
        <td class="tf-list">${{m.non_gc_tfs.length ? m.non_gc_tfs.join(", ") : "—"}}</td>
      </tr>`;
    }}
  }});
  tbl.innerHTML = h + "</tbody>";
}}

// ---------- Plot 4: Task 1 & Task 2 ----------
const t12State = {{ view: "t2_fam" }};
function drawTask12(){{
  const grid = $("#t12Grid"); grid.innerHTML = "";
  const t1 = DATA.task1, t2 = DATA.task2.summary, fams = DATA.task2.families || {{}};
  const n1 = Object.keys(t1).length, n2 = Object.keys(t2).length;

  const b1 = document.createElement("div"); b1.className = "stat-box";
  b1.innerHTML = `<div class="k">DART-EVAL Task 1 · cCRE vs Shuffled (20k test pairs) <span class="pill ${{n1===ARMS.length?"done":"wip"}}">${{n1}}/${{ARMS.length}} done</span></div>` +
    (n1 ? `<table style="margin-top:8px"><thead><tr><th>Arm</th><th class="n">AUROC</th><th class="n">AUPRC</th><th class="n">Paired Acc</th><th class="n">ΔPLL</th></tr></thead><tbody>` +
      ARMS.map(a => t1[a.id] ? `<tr><td><span class="leg-dot" style="background:${{COLOR[a.id]}};margin-right:6px"></span>${{a.short}}</td><td class="n"><b>${{t1[a.id].auroc.toFixed(4)}}</b></td><td class="n">${{t1[a.id].auprc.toFixed(4)}}</td><td class="n">${{(t1[a.id].paired_acc*100).toFixed(2)}}%</td><td class="n">+${{t1[a.id].mean_delta_ll.toFixed(2)}}</td></tr>`
        : `<tr><td>${{a.short}}</td><td colspan="4"><span class="pill wip">running</span></td></tr>`).join("") + `</tbody></table>`
      : `<div class="s" style="margin-top:8px">Pending.</div>`);
  grid.appendChild(b1);

  const b2 = document.createElement("div"); b2.className = "stat-box";
  b2.innerHTML = `<div class="k">DART-EVAL Task 2 · TF Footprinting (1,443 H12CORE motifs) <span class="pill ${{n2===ARMS.length?"done":"wip"}}">${{n2}}/${{ARMS.length}} done</span></div>` +
    (n2 ? `<table style="margin-top:8px"><thead><tr><th>Arm</th><th class="n">&gt;70% Acc</th><th class="n">&gt;50% Acc</th><th class="n">Mean / Med</th></tr></thead><tbody>` +
      ARMS.map(a => t2[a.id] ? `<tr><td><span class="leg-dot" style="background:${{COLOR[a.id]}};margin-right:6px"></span>${{a.short}}</td><td class="n"><b>${{(t2[a.id].frac_gt_70*100).toFixed(1)}}%</b> (${{t2[a.id].n_gt_70}})</td><td class="n">${{(t2[a.id].frac_gt_50*100).toFixed(1)}}%</td><td class="n">${{(t2[a.id].mean_acc*100).toFixed(1)}}% / ${{(t2[a.id].median_acc*100).toFixed(1)}}%</td></tr>`
        : `<tr><td>${{a.short}}</td><td colspan="3"><span class="pill wip">running</span></td></tr>`).join("") + `</tbody></table>`
      : `<div class="s" style="margin-top:8px">Pending.</div>`);
  grid.appendChild(b2);

  const svg = $("#t12Chart"); svg.innerHTML = "";
  const leg = $("#t12Legend"); leg.innerHTML = "";
  if(!n1 && !n2){{ svg.style.display = "none"; return; }}
  svg.style.display = "";

  if(t12State.view === "t2_fam" && fams.fp32){{
    const famNames = Object.keys(fams.fp32).sort((a, b) => fams.fp32[b].mean - fams.fp32[a].mean);
    const W = 940, L = 275, R = 95, T = 32, RH = 24, H = T + famNames.length * RH + 26, PW = W - L - R;
    svg.setAttribute("viewBox", `0 0 ${{W}} ${{H}}`); svg.setAttribute("width", W); svg.setAttribute("height", H);
    const xMin = 0.25, xMax = 1.0;
    const x = v => L + (Math.max(xMin, Math.min(xMax, v)) - xMin) / (xMax - xMin) * PW;
    [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0].forEach(t => {{
      el("line", {{x1:x(t), x2:x(t), y1:T-6, y2:H-20, stroke:t===0.7?"var(--zero)":"var(--rule)", "stroke-width":t===0.7?1.3:1, "stroke-dasharray":t===0.7?"4,3":""}}, svg);
      el("text", {{x:x(t), y:T-12, "text-anchor":"middle", "font-size":11, class:"mono muted"}}, svg, (t*100).toFixed(0)+"%");
    }});
    famNames.forEach((fn, i) => {{
      const cy = T + i * RH + RH/2;
      const nMot = fams.fp32[fn].n;
      el("line", {{x1:L, x2:L+PW, y1:cy, y2:cy, stroke:"var(--rule)", "stroke-width":0.5, opacity:0.6}}, svg);
      el("text", {{x:L-10, y:cy+4, "text-anchor":"end", "font-size":11.5}}, svg, `${{fn}} (${{nMot}})`);
      // Range line from pure_bf16 to max
      const vals = ARMS.map(a => fams[a.id] && fams[a.id][fn] ? fams[a.id][fn].mean : null).filter(v => v != null);
      if(vals.length > 1){{
        el("line", {{x1:x(Math.min(...vals)), x2:x(Math.max(...vals)), y1:cy, y2:cy, stroke:"var(--rule)", "stroke-width":2}}, svg);
      }}
      ARMS.forEach(a => {{
        const v = fams[a.id] && fams[a.id][fn] ? fams[a.id][fn].mean : null;
        if(v == null) return;
        const dot = el("circle", {{cx:x(v), cy, r:a.id==="amp_fp16"?4.5:3.8, fill:COLOR[a.id], stroke:"var(--surface)", "stroke-width":0.9}}, svg);
        dot.onmousemove = evt => showTip(evt, `<b>${{fn}} (n=${{nMot}})</b><br>${{a.label}}: <b>${{(v*100).toFixed(1)}}%</b> mean acc`);
        dot.onmouseleave = hideTip;
      }});
      const dGain = fams.amp_fp16 && fams.pure_bf16 ? (fams.amp_fp16[fn].mean - fams.pure_bf16[fn].mean)*100 : 0;
      el("text", {{x:L+PW+10, y:cy+4, "font-size":11, class:"mono muted"}}, svg, `${{dGain>=0?"+":""}}${{dGain.toFixed(1)}}pp`);
    }});
    el("text", {{x:L+PW+10, y:T-12, "font-size":10.5, class:"mono muted"}}, svg, "FP16−pure");
    ARMS.forEach(a => {{
      const s = document.createElement("span"); s.className = "leg-item";
      s.innerHTML = `<i class="leg-dot" style="background:${{COLOR[a.id]}}"></i>${{a.label}}`;
      leg.appendChild(s);
    }});
    return;
  }}

  const W = 940, L = 145, R = 170, T = 28, RH = 42, H = T + ARMS.length * RH + 16, PW = W - L - R;
  svg.setAttribute("viewBox", `0 0 ${{W}} ${{H}}`); svg.setAttribute("width", W); svg.setAttribute("height", H);
  const isT1 = t12State.view === "t1_bars";
  el("text", {{x:L, y:14, "font-size":11, class:"mono muted"}}, svg, isT1 ? "Task 1: AUROC (solid) & Paired Accuracy (faded) on 20k held-out cCRE vs shuffled pairs" : "Task 2: Motifs >70% acc (solid) & Mean acc (faded) across 1,443 H12CORE motifs");
  const lo = isT1 ? 0.65 : 0.40, hi = 1.0;
  const x = v => L + (v - lo) / (hi - lo) * PW;
  for(let t = lo; t <= hi + 1e-9; t += 0.05){{
    el("line", {{x1:x(t), x2:x(t), y1:T-4, y2:H-10, stroke:"var(--rule)", "stroke-width":1}}, svg);
    el("text", {{x:x(t), y:H-2, "text-anchor":"middle", "font-size":10.5, class:"mono muted"}}, svg, isT1 ? t.toFixed(2) : (t*100).toFixed(0)+"%");
  }}
  ARMS.forEach((a, i) => {{
    const y0 = T + i * RH;
    el("text", {{x:0, y:y0+22, "font-size":13}}, svg, a.label);
    const v1 = isT1 ? (t1[a.id] ? t1[a.id].auroc : null) : (t2[a.id] ? t2[a.id].frac_gt_70 : null);
    const v2 = isT1 ? (t1[a.id] ? t1[a.id].paired_acc : null) : (t2[a.id] ? t2[a.id].mean_acc : null);
    if(v1 == null) return;
    el("rect", {{x:L, y:y0+5, width:x(v2)-L, height:13, rx:2, fill:COLOR[a.id], opacity:.35}}, svg);
    el("rect", {{x:L, y:y0+20, width:x(v1)-L, height:13, rx:2, fill:COLOR[a.id]}}, svg);
    el("text", {{x:x(v2)+6, y:y0+15, "font-size":11, class:"mono muted"}}, svg, isT1 ? `Paired ${{(v2*100).toFixed(2)}}%` : `Mean ${{(v2*100).toFixed(1)}}%`);
    el("text", {{x:x(v1)+6, y:y0+30, "font-size":11, class:"mono"}}, svg, isT1 ? `AUROC ${{v1.toFixed(4)}}` : `>70%: ${{(v1*100).toFixed(1)}}%`);
  }});
}}

// Initialize controls
renderOverview();
mkSeg("#lossSplit", [["valid","Validation loss"],["train","Training loss"]], () => lossState.split, v => {{ lossState.split = v; drawLoss(); }});
mkSeg("#lossZoom", [["all","All epochs (0–149)"],["plateau","Plateau zoom (25–149)"]], () => lossState.zoom, v => {{ lossState.zoom = v; drawLoss(); }});
drawLoss();

mkSeg("#t5Dataset", [["yor","Yoruba LCL dsQTLs"],["afr","African caQTLs"]], () => t5State.dataset, v => {{ t5State.dataset = v; drawTask5(); }});
mkSeg("#t5Metric", [["r","Pearson r"],["rho","Spearman ρ"],["auroc","AUROC"],["auprc","AUPRC"]], () => t5State.metric, v => {{ t5State.metric = v; drawTask5(); }});
mkSeg("#t5View", [["epochs","Epoch trajectory (9–149 + best.pt)"],["forest","Paired Δr vs FP32 (ep 149)"]], () => t5State.view, v => {{ t5State.view = v; drawTask5(); }});
drawTask5();

mkSeg("#modView", [["motifs","Motif recovery by cell type"],["corr","K562 attribution correlation matrix"]], () => modState.view, v => {{ modState.view = v; drawModisco(); }});
mkSeg("#modCell", ["K562","GM12878","H1ESC","HEPG2","IMR90"].map(c => [c, c + (DATA.modisco.cells[c] ? "" : " ·"), !DATA.modisco.cells[c]]), () => modState.cell, v => {{ modState.cell = v; drawModisco(); }});
drawModisco();
mkSeg("#t12View", [["t2_fam","Task 2 · By TF family"],["t2_bars","Task 2 · Overall summary"],["t1_bars","Task 1 · cCRE vs Shuffled"]], () => t12State.view, v => {{ t12State.view = v; drawTask12(); }});
drawTask12();
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="Rebuild HTML from existing results/benchmark_data.json")
    args = parser.parse_args()

    res_json = REPO_ROOT / "results" / "benchmark_data.json"
    docs_dir = REPO_ROOT / "docs"
    res_json.parent.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)

    if args.offline:
        data = json.loads(res_json.read_text())
    else:
        now = dt.datetime.now(dt.timezone.utc)
        data = {
            "meta": {
                "built_utc": now.strftime("%Y-%m-%d %H:%M UTC"),
                "built_date_display": now.strftime("%-d %b %Y"),
            },
            "arms": ARMS,
            "training": load_training_curves(),
            "task5": load_task5(),
            "modisco": load_modisco(),
            "task1": load_task1(),
            "task2": load_task2(),
        }
        res_json.write_text(json.dumps(data, indent=2) + "\n")
        print(f"Wrote {res_json}")

    html = render_html(data)
    (docs_dir / ".nojekyll").write_text("")
    (docs_dir / "index.html").write_text(html)
    print(f"Wrote {docs_dir / 'index.html'} ({len(html):,} bytes)")


if __name__ == "__main__":
    main()
