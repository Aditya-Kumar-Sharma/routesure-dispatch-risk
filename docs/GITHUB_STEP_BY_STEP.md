# Step-by-step: publish this project on GitHub (beginner friendly)

Goal: a clean public (or private) repository named **`routesure-dispatch-risk`** that a reviewer can clone and run.

## 0. One-time setup (skip what you already have)
1. Create a free account at <https://github.com>.
2. Install **Git**: <https://git-scm.com/downloads> (check with `git --version`).
3. Tell Git who you are:
   ```bash
   git config --global user.name  "Your Name"
   git config --global user.email "you@example.com"
   ```
4. (Recommended) log in once with **GitHub CLI** `gh auth login`, or create a *Personal Access Token* (GitHub → Settings → Developer settings → Tokens) to use as the password when pushing over HTTPS.

## 1. Put the project folder in the right shape
Unzip the delivered folder so you have this (names matter, the notebooks look for `data/raw`):
```
routesure-dispatch-risk/
├── README.md  requirements.txt  Makefile  .gitignore
├── data/raw/ (14 csv)   data/processed/consignment_dispatch_training.csv
├── notebooks/ (00..03)  docs/  artifacts/  models/  reports/  presentation/  tools/
```
Quick check (should print 14):
```bash
cd routesure-dispatch-risk
ls data/raw/*.csv | wc -l
```

## 2. Create the empty repository on GitHub
1. GitHub → **+** (top right) → **New repository**.
2. Repository name: `routesure-dispatch-risk`. Description: *Leakage-safe dispatch-risk model for last-mile delivery promises*.
3. Choose Public or Private. **Do NOT** tick "Add README / .gitignore / licence" (we already have them).
4. Click **Create repository** and keep the page open (it shows your repo URL).

## 3. Initialise Git locally and make the first commit
```bash
cd routesure-dispatch-risk
git init -b main
git add .
git status                       # review: no files > 100 MB, no .venv, no .ipynb_checkpoints
git commit -m "Initial commit: RouteSure dispatch-risk project (notebooks, docs, models, deck)"
```
Tip: the `.gitignore` already skips the big regenerated files (`train_raw.csv`, `*_engineered_ALL_features.csv`, ...). They are re-created when notebooks 01–03 run, so the repo stays ~80 MB. Largest tracked file is `consignment_dispatch_training.csv` (~25 MB) — below GitHub's 100 MB hard limit.

## 4. Connect to GitHub and push
```bash
git remote add origin https://github.com/<your-username>/routesure-dispatch-risk.git
git push -u origin main
```
(SSH users: `git@github.com:<your-username>/routesure-dispatch-risk.git`.) Refresh the GitHub page: you should see the README rendered, with the layout from the "Repository layout" section.

## 5. Check how it looks on GitHub
- **README** shows the headline table and layout.
- Click `notebooks/00_…ipynb`: GitHub renders the notebook with outputs and figures (executed already).
- Click `docs/ER_DIAGRAM.md`: the Mermaid diagram renders; the PNG sits above it.
- Click `presentation/RouteSure_Dispatch_Risk.pptx` → **Download** (GitHub does not preview PowerPoint).

## 4b. If a notebook is too big to render
GitHub shows "Sorry, something went wrong" for very large notebooks. Fix: open on <https://nbviewer.org> using the repo URL, or in Jupyter use **Cell → All Output → Clear** on a *copy* and commit that copy as `*_clean.ipynb`.

## 6. Work with branches (good habit for team projects)
```bash
git checkout -b feature/improve-model         # new branch
# ... edit, run notebooks ...
git add -A && git commit -m "Add monotonic-constraint GBM experiment"
git push -u origin feature/improve-model      # then open a Pull Request on GitHub
```
Commit messages: present tense, one idea per commit (`Fix scan de-duplication`, `Add depot segment table`).

## 7. Tag a release for submission
```bash
git tag -a v1.0 -m "Assignment submission"
git push origin v1.0
```
On GitHub: **Releases → Draft a new release → choose v1.0** → attach the PPT and the final `consignment_dispatch_training.csv` if your teacher wants them as separate files.

## 8. Optional polish
- Add repo **Topics**: `data-science`, `logistics`, `logistic-regression`, `leakage`, `jupyter`.
- Add a short *About* line and pin the repo on your profile.
- Add a `LICENSE` (MIT is common for course work) via *Add file → Create new file → name it LICENSE → Choose a license template*.
- Add a badge to the README top: `![Python](https://img.shields.io/badge/python-3.10+-blue)`.
- Open in Colab: Colab → File → Open notebook → GitHub tab → paste your repo URL. Edit `DATA_DIR` if the data is not found.

## 9. Common problems
| Problem | Fix |
|---|---|
| `remote: File ... exceeds 100 MB` | Remove it (`git rm --cached <file>`), add it to `.gitignore`, `git commit --amend`; for data > 100 MB use Git LFS (`git lfs install; git lfs track "*.csv"`). |
| `Authentication failed` | Use a Personal Access Token as password, or `gh auth login`. |
| `fatal: remote origin already exists` | `git remote set-url origin <url>` |
| Notebook says `Run Notebook 00 first` | Run notebooks in order 00 → 01 → 02 → 03 (`data/processed/` must contain the output of the previous one). |
| Re-running changes numbers slightly | Random seeds are fixed (42); different library versions can move metrics in the 3rd decimal. |
| Accidentally committed `.venv/` | `git rm -r --cached .venv && echo ".venv/" >> .gitignore && git commit -am "Ignore venv"` |

## 10. Final submission checklist
- [ ] 4 notebooks executed top-to-bottom without errors (outputs saved)
- [ ] `data/processed/consignment_dispatch_training.csv` present (final modelling table)
- [ ] `docs/FEATURE_DICTIONARY.csv`, ER diagram, write-up, hypothesis, journey docs
- [ ] ≥ 4 EDA figures in `reports/figures/`
- [ ] `presentation/RouteSure_Dispatch_Risk.pptx` (≤ 10 slides)
- [ ] README renders correctly on GitHub; repo link shared with your teacher
