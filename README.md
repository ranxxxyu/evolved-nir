# Evolved NIR — 175 Lines of Math vs Deep Learning

Measure meat composition (fat, protein, moisture) and diesel properties (density, boiling point, viscosity) from near-infrared (NIR) spectra using **175 lines of pure NumPy/SciPy** evolved by an LLM for **~$1.62** — no PyTorch, no neural network, no GPU.

- **Interactive Live Demo**: https://ranxxxyu.github.io/evolved-nir/ *(runs live in your browser)*
- **Evolved Model Source**: [`model/best_candidate.py`](model/best_candidate.py)
- **Locked-Holdout Verdict Archive**: [`results/holdout_verdict.json`](results/holdout_verdict.json)

![Locked-holdout comparison against 1D-CNN and PLSR](media/poster_compare_en.png)

---

## Locked-Holdout Results (RMSEP, Lower is Better)

Evaluated once on unseen held-out samples (`n = 54` for Tecator meat, `n = 25` for Diesel fuel). Average RMSEP reduction vs. 1D-CNN across all 6 targets: **-54.9%**.

| Dataset | Target | 175-Line Code | 1D-CNN | PLSR | vs. 1D-CNN | vs. PLSR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Meat (Tecator, n=54)** | Protein (%) | **0.367** | 1.273 | 0.620 | **-71.1%** | -40.8% |
| | Fat (%) | **0.555** | 1.349 | 1.660 | **-58.9%** | -66.6% |
| | Moisture (%) | **0.763** | 1.417 | 1.639 | **-46.2%** | -53.5% |
| **Diesel (n=25)** | Density (g/mL) | **0.00255** | 0.00624 | 0.00361 | **-59.2%** | -29.5% |
| | Boiling Point (°C) | **4.556** | 9.098 | 4.955 | **-49.9%** | -8.0% |
| | Viscosity (cSt) | **0.187** | 0.334 | 0.210 | **-43.9%** | -10.5% |

*PLSR is close on Diesel boiling point (-8.0%).*

---

## Interpretability & Band Ablation Check

Because [`model/best_candidate.py`](model/best_candidate.py) explicitly exposes the wavelength bands it relies on (`explain_bands`), we tested whether those bands actually drive predictions by replacing the top-3 bands with the training-set mean:

- On Tecator sample `#69` (lab fat = `7.7%`), the clean prediction is `7.6%`; masking the top-3 bands shifts it to `43.6%`.
- Across all 6 targets, RMSEP increases by **+166% to +6,110%** when top-3 bands are masked.

![Code overview and top-3 band ablation](media/poster_code_en.png)

---

## Fine Print

- **175 lines** counts effective lines of code in [`model/best_candidate.py`](model/best_candidate.py). The fitted model state is an additional **~1.85 MB** (`1,852,561` bytes).
- **0.45 ms** is single-spectrum P95 inference latency on CPU in Python (`0.4455 ms`, 10 warmup + 200 timed runs).
- **$1.62** is the total offline LLM evolution cost estimated from API token pricing.

---

## Repository Layout

```text
evolved-nir/
├── model/best_candidate.py        # 175-LOC evolved NumPy/SciPy model
├── results/holdout_verdict.json   # Archived locked-holdout metrics & ablation results
├── app/                           # Interactive browser playground (React + Vite + JS port)
├── media/                         # 1:1 demo video (demo.mp4) and 4K EN/ZH posters
├── scripts/verify_js_parity.mjs   # Numerical parity check (JS engine vs Python holdout archive)
└── .github/workflows/             # Auto-deploy to GitHub Pages
```

---

## Run Locally & Verify Parity

Requires Node.js >= 20.

```bash
# 1. Verify JS browser engine matches archived Python holdout predictions
node scripts/verify_js_parity.mjs

# 2. Run the interactive browser playground locally
cd app
npm install
npm run dev
```

## License

[MIT](LICENSE)
