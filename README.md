# ARSENAL Precision Ablation Benchmark

Interactive dashboard and reproducible benchmark summary investigating floating-point precision in [ARSENAL](https://github.com/kundajelab/regulatory_lm) masked DNA language models ([bioRxiv 10.64898/2026.02.05.703637](https://www.biorxiv.org/content/10.64898/2026.02.05.703637v3)).

- **Live dashboard:** https://adamyhe.github.io/arsenal-precision-bench/
- **Patched ARSENAL fork:** https://github.com/adamyhe/regulatory_lm/tree/fix/amp-packed-ddp-wandb

## Summary

We trained five controlled 150-epoch ARSENAL models (`pure_bf16`, `amp_bf16`, `amp_fp16`, `tf32`, `fp32`) on 4× NVIDIA L40S GPUs from identical initialization, data split (1.69M train / 167.7k valid ENCODE cCREs), batch size (1024 global), and optimizer (`AdamW lr=1e-4, wd=1e-6`, `fourier_loss_weight=0`), and evaluated them across:

1. **Training & validation dynamics** (150 epochs)
2. **DART-EVAL Task 5** — Zero-shot Variant Effect Prediction (27,373 Yoruban LCL dsQTLs; 84,820 African caQTLs) across all 15 saved epoch checkpoints (`ep 9..149`) plus `best.pt`, with paired bootstrap CIs
3. **TF-MoDISco motif recovery & nucleotide attribution fidelity** across repeat-filtered DART-EVAL cell-type-specific peaks (`K562`, `GM12878`, `H1ESC`, `HEPG2`, `IMR90`)
4. **DART-EVAL Task 1** (cCRE vs dinucleotide-shuffled controls) and **Task 2** (TF footprinting across 1,443 H12CORE motifs)

## Rebuilding the Dashboard

```bash
python3 scripts/build_dashboard.py            # refresh from Sherlock /scratch outputs
python3 scripts/build_dashboard.py --offline  # rebuild docs/index.html from results/benchmark_data.json
```
