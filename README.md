# Visa Card Portfolio Analytics – MLOps on AWS ECS

This project is an **end-to-end MLOps / Analytics application** for a Visa-style card portfolio:

- **FastAPI backend (`visa-api`)** – exposes ML/analytics endpoints
- **Streamlit frontend (`visa-streamlit`)** – interactive dashboard for portfolio insights
- **Docker + AWS ECR + ECS Fargate** – containerised deployment
- **GitHub Actions CI/CD** – automatic build and deploy on every push to `main`

---

##  Architecture

**High level flow**

1. Developer pushes code to **GitHub** (`main` branch).
2. **GitHub Actions** builds Docker images for:
   - `visa-api`
   - `visa-streamlit`
3. Images are pushed to **Amazon ECR**.
4. Workflow renders a new **ECS task definition** (`ecs-task-def.json`) with the new image SHAs.
5. **ECS Fargate service** is updated and a new deployment is rolled out.
6. Logs are collected in **CloudWatch Logs**.

---

##  Project Structure

```text
VISA_CARD_PORTFOLIO_ANALYTICS/
├── .github/workflows/
│   └── deploy-ecs.yml          # CI/CD pipeline (GitHub Actions)
├── data/                       # Sample / synthetic data for analytics
├── images/                     # Screenshots used in README
├── mlruns/                     # MLflow tracking data (local)
├── models/                     # Trained model artifacts
├── monitoring/                 # Monitoring / evaluation utilities
├── notebooks/                  # Jupyter notebooks for EDA / experiments
├── scripts/                    # Helper scripts
├── src/                        # Core Python source code
├── streamlit_app/              # Streamlit UI code
├── tests/                      # Unit / integration tests
├── Dockerfile.api              # Dockerfile for FastAPI service
├── Dockerfile.streamlit        # Dockerfile for Streamlit dashboard
├── docker-compose.yml          # Local multi-container dev setup
├── ecs-task-def.json           # ECS task definition template (2 containers)
├── Makefile                    # Handy make commands
├── pyproject.toml              # Project dependencies & config (Poetry / PDM)
└── README.md                   



Tech Stack :

Languages: Python 3.11, SQL
Backend: FastAPI (visa-api)
Frontend: Streamlit (visa-streamlit)
Data / ML: Pandas, NumPy, (ML models via scikit-learn / statsmodels / etc.)
MLOps: MLflow, Docker
Cloud: AWS ECR, ECS Fargate, CloudWatch Logs
CI/CD: GitHub Actions