# Data handling rules

These apply to every team member, every machine, and every branch.

1. **Never commit real patient data.** That includes raw extracts, processed feature tables, model
   predictions, explanation outputs, screenshots of rows, and notebooks with printed rows.
   `.gitignore` blocks common data formats, `data/raw/`, `data/processed/` and `runs/`. Treat it as
   a safety net, not as permission.
2. **Real data stays where the data-use agreement says it can live.** Typically that means approved
   university storage or an encrypted local disk. Do not put it in OneDrive/Dropbox/Google Drive
   folders unless the agreement explicitly allows it. (This repo lives in a OneDrive folder, so put
   real data **outside** the repo and point `MA685_DATA_DIR` at it.)
3. **Never paste real records into AI tools, chat apps, or issue trackers.** That includes Claude,
   ChatGPT, Slack, and GitHub issues. Describe problems with synthetic examples instead. Some
   agreements, including PhysioNet's for full MIMIC-IV, explicitly forbid sending data to online
   LLM services.
4. **Small cells.** When sharing aggregate tables, such as subgroup metrics in the design doc,
   suppress any cell with fewer than 11 patients.
5. **Models trained on real data can leak data.** Random-forest leaves and EBM bins can memorize
   individuals. Do not publish trained model files without checking the data-use agreement.
6. **Synthetic data only in the repo.** `data/synthetic/generate.py` is committed. Its output is
   regenerated locally from a seed and is not committed.
7. If real data is ever committed by accident, tell the team right away. Rewriting git history is
   required, and deleting the file in a new commit is not enough.

The app is a **research prototype and not for clinical use**. The API says so in every response.
