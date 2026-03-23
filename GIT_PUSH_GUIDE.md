# 🚀 GitHub Setup & Push Guide
## Collections Propensity Model

Follow these steps exactly — one time setup, then you're good to go.

---

## STEP 1: Install Git (if not installed)

### Windows:
Download from: https://git-scm.com/download/win
Install with all defaults.

### Mac:
```bash
brew install git
```

### Ubuntu/Linux:
```bash
sudo apt install git
```

---

## STEP 2: Configure Git (First time only)

Open terminal and run:
```bash
git config --global user.name "Your Full Name"
git config --global user.email "your@email.com"
```

Use the **same email** you'll use for GitHub.

---

## STEP 3: Create GitHub Account

1. Go to https://github.com
2. Sign up with your email
3. Choose username like: `yourname-ds` or `yourname-data`
   - Example: `rahul-collections-ds`

---

## STEP 4: Create a New Repository on GitHub

1. Click the **+** icon (top right) → **New repository**
2. Repository name: `collections-propensity-model`
3. Description: `End-to-end ML pipeline for NBFC collections optimization | FastAPI + MLflow + Docker`
4. Set to **Public** ✅ (recruiters need to see it)
5. Do NOT initialize with README (we already have one)
6. Click **Create repository**

---

## STEP 5: Push Your Project

Open terminal, navigate to your project folder:

```bash
cd collections-propensity-model

# Initialize git
git init

# Add all files
git add .

# First commit
git commit -m "feat: initial project structure and ML pipeline

- Simulate realistic NBFC collections data (5000 records)
- Feature engineering: call_connect_rate, ptp_reliability, emi_stress_ratio
- Train 3 models with MLflow tracking (best: Gradient Boosting, AUC ~0.84)
- FastAPI scoring endpoint with priority bucket assignment
- Docker containerization
- Pytest unit tests"

# Connect to GitHub (replace YOUR_USERNAME)
git remote add origin https://github.com/YOUR_USERNAME/collections-propensity-model.git

# Push
git branch -M main
git push -u origin main
```

---

## STEP 6: Meaningful Future Commits

Each time you add something, commit with a clear message:

```bash
# After adding EDA notebook
git add notebooks/
git commit -m "feat: add exploratory data analysis notebook with DPD distribution plots"

# After improving model
git commit -m "perf: tune GradientBoosting hyperparameters, AUC improved from 0.82 to 0.84"

# After fixing a bug
git commit -m "fix: handle division by zero in call_connect_rate calculation"

# After adding SHAP
git commit -m "feat: add SHAP feature importance explainability to scoring output"
```

### Commit Message Format (professional standard):
```
type: short description

- bullet point detail
- another detail
```
Types: `feat` (new feature), `fix` (bug fix), `perf` (performance), `docs` (documentation), `test` (tests), `refactor`

---

## STEP 7: Make Your GitHub Profile Look Great

1. Go to your GitHub profile
2. Pin the repository (click "Customize your pins")
3. Add a profile README (optional but powerful):
   - Create repo named exactly your username
   - Add `README.md` with your bio

---

## STEP 8: Add to Your Resume/LinkedIn

```
GitHub: github.com/YOUR_USERNAME/collections-propensity-model
```

In your resume under Projects:
> **Collections Propensity Model** | Python, scikit-learn, FastAPI, MLflow, Docker
> End-to-end ML pipeline predicting borrower repayment probability for NBFC collections.
> Reduced agent call effort by prioritizing high-propensity accounts using GradientBoosting
> (AUC: 0.84, KS: 0.57). Deployed as REST API with Docker containerization.

---

## 🆘 Common Issues

**Authentication error when pushing:**
- GitHub now requires Personal Access Token instead of password
- Go to: GitHub → Settings → Developer settings → Personal access tokens → Generate new token
- Use this token as your password when git asks

**"Permission denied" error:**
```bash
git remote set-url origin https://YOUR_USERNAME@github.com/YOUR_USERNAME/collections-propensity-model.git
```

---

✅ Once pushed, your project is live and visible to European recruiters!
