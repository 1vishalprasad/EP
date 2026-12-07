# EP Loop — NSE Daily Episodic Pivot Tracker (v2)

Automated static web dashboard on GitHub Pages powered by Python + GitHub Actions, implementing EP Loop Methodology (v2).

## Quick Setup on GitHub

1. Create a new **public** GitHub repository (e.g. `ep-loop`).
2. Extract this starter bundle and push all files to `main`.
3. Enable **GitHub Pages**:
   - Go to **Settings → Pages → Build and deployment**.
   - Set **Source** to `Deploy from a branch`, branch `main`, folder `/ (root)`, and save.
4. Enable **GitHub Actions write permissions**:
   - Go to **Settings → Actions → General → Workflow permissions**.
   - Select **Read and write permissions** and save.
5. Run your initial backfill:
   - Go to **Actions → Rebuild history (v2) → Run workflow**.
   - Enter your start date (e.g. `2026-03-01`) and run.
6. From the next trading day onward, `Daily EP Loop Update` runs automatically Mon–Fri at 6:30 PM IST.

## Running Locally (Windows / Mac / Linux)
```bash
pip install -r requirements.txt
python scripts/run_daily.py
```
To preview locally, run `python -m http.server 8000` and open `http://localhost:8000`.
