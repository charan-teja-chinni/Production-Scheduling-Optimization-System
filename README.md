# Production Scheduling Optimization System

**Problem Statement #80 • Team #90**  
Assigned Students: `24091A32K1`, `25095A3207`

An industrial SaaS application that predicts job completion times using Random Forest regression, generates shift- and maintenance-aware production schedules, detects scheduling conflicts, and surfaces real-time efficiency analytics.

---

## Problem Statement & Objectives

Factories frequently rely on manual production schedules that fail to optimize machine utilization and delivery deadlines. This system addresses that problem through five core objectives:

1. Capture production orders and machine capacity data with validation and CSV import/export.
2. Predict job completion times using a Scikit-learn Random Forest Regression pipeline.
3. Generate optimized production schedules across compatible machines and shift windows.
4. Alert planners of scheduling conflicts (deadline risks, missing capacity, overloads, maintenance overlaps).
5. Provide production efficiency analytics, utilization metrics, and downloadable daily/weekly reports.

---

## Technology Stack

- **Frontend**: React 19, TypeScript, Vite, Tailwind CSS, Recharts, Lucide React
- **Backend**: Python 3.13, FastAPI, Pydantic v2, Uvicorn
- **Database & Migrations**: PostgreSQL (SQLAlchemy 2.0 ORM + Alembic; optional local SQLite dev fallback)
- **Machine Learning**: Scikit-learn (`ColumnTransformer`, `OneHotEncoder`, `RandomForestRegressor`), Pandas, NumPy, Joblib
- **Scheduling Engine**: Modular Python scheduler supporting FIFO, SPT, EDD, Priority, and Hybrid Local-Search Optimization (minimizing weighted tardiness + makespan)
- **Testing**: Pytest + FastAPI `TestClient`, Vitest + React Testing Library

---

## Architecture & Directory Structure

```text
Production-Scheduling-Optimization-System/
├── legacy_streamlit/        # Untouched backup of original Streamlit prototype
├── backend/
│   ├── alembic/             # SQLAlchemy/PostgreSQL database migrations
│   ├── app/
│   │   ├── api/v1/          # REST endpoints (auth, users, orders, machines, predictions, schedules, analytics)
│   │   ├── core/            # Settings, salted PBKDF2 + JWT security, RBAC dependencies
│   │   ├── db/              # SQLAlchemy engine & session management
│   │   ├── models/          # ORM entities (User, Machine, Maintenance, Order, MLModelRun, PredictionLog, ScheduleRun, etc.)
│   │   ├── schemas/         # Pydantic v2 validation schemas
│   │   └── services/        # ml_service, scheduler_service, analytics_service, seed_service
│   ├── tests/               # Pytest unit & integration tests
│   └── requirements.txt
├── frontend/                # React + TypeScript + Tailwind + Recharts SPA
│   ├── src/
│   │   ├── api/             # Typed REST client with JWT auth
│   │   ├── components/      # Dark navy sidebar shell, KPI cards, GanttTimeline, StatusBadge
│   │   ├── context/         # AuthContext & role guards
│   │   └── pages/           # 9 industrial workspace views + AuthPage
│   └── package.json
└── render.yaml              # Free-tier Render deployment blueprint
```

---

## Mandatory Modules Implemented

1. **Authentication & Role Management**
   - First-launch administrator bootstrap, JWT login, optional self-registration (`Viewer`), salted PBKDF2-HMAC-SHA256 (`200,000` iterations) password hashing, server-side RBAC (`Admin`, `Planner`, `Viewer`), and full user CRUD with last-admin protection.
2. **Order & Capacity Management**
   - Production order lifecycle (`Pending`, `Scheduled`, `In Progress`, `Completed`, `Cancelled`), `product_id`, `arrival_time`, `due_date`, priority, search/filtering, delete safeguards, machine shift windows, scheduled maintenance blocks, and CSV import/export.
3. **Completion Time Prediction Engine**
   - Synthetic 800-record dataset generator with full domain columns (`order_ref`, `product_id`, `quantity`, `complexity`, `machine_type`, `machine_id`, `priority`, `setup_hours`, `arrival_time`, `due_date`, `actual_hours`).
   - Engineered interaction features (`quantity_x_complexity`, `setup_per_unit`), Random Forest training, held-out evaluation (`MAE`, `MSE`, `RMSE`, `R²`, 5-fold CV RMSE), feature importances, actual-vs-predicted scatter plot, prediction history persistence, and factory CSV upload/retrain.
   - **Transparency**: Dataset source (`synthetic`, `factory`, or `hybrid`) is explicitly labeled in the UI and API.
4. **Schedule Optimization Service**
   - Evaluates **FIFO**, **SPT**, **EDD**, **Priority**, and a **Hybrid Local-Search Optimizer** minimizing `10 * weighted_tardiness + makespan + 0.1 * total_flow`.
   - Respects job arrival times, machine compatibility, machine-specific shift windows, and maintenance blocks.
   - Generates shift-segmented Gantt intervals and structured conflict alerts (`NO_COMPATIBLE_MACHINE`, `DEADLINE_RISK`, `CAPACITY_OVERLOAD`, `MAINTENANCE_OVERLAP`).
5. **Analytics Dashboard**
   - Real-DB KPI cards (Total, Pending, Completed Orders; Active Machines; Utilization %; Avg Predicted Completion Time; Delayed Orders; Conflicts), Recharts machine workload & completion trend visualizations, and downloadable daily/weekly CSV reports.

---

## Local Setup & Execution

### 1. Backend (FastAPI)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# Optional: copy .env.example to .env and set DATABASE_URL for PostgreSQL
uvicorn app.main:app --reload --port 8000
```

### 2. Frontend (React + Vite)

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. On first launch, create the initial Administrator account.

---

## Environment Variables

### Backend (`backend/.env`)
| Variable | Description | Example / Default |
| :--- | :--- | :--- |
| `ENVIRONMENT` | `development` or `production` | `development` |
| `DATABASE_URL` | PostgreSQL connection string (`postgresql+psycopg://...`) | SQLite fallback (`production_dev.db`) if unset |
| `JWT_SECRET_KEY` | Secret key for signing JWT tokens | Strong random string in production |
| `JWT_EXPIRE_MINUTES` | JWT token lifetime in minutes | `720` |
| `CORS_ORIGINS` | Comma-separated allowed frontend origins | `http://localhost:5173` |
| `ALLOW_SELF_REGISTRATION` | Allow public `Viewer` registration | `true` |

### Frontend (`frontend/.env`)
| Variable | Description |
| :--- | :--- |
| `VITE_API_BASE_URL` | Base URL of deployed FastAPI backend (leave empty in local Vite dev proxy) |

---

## Running Tests

### Backend (`pytest`)
```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -v
```

### Frontend (`vitest` & TypeScript build)
```powershell
cd frontend
npm test
npm run build
```

---

## GitHub Repository & Free Deployment (Render + Neon PostgreSQL)

- **Repository**: `https://github.com/charan-teja-chinni/Production-Scheduling-Optimization-System.git`
- **Architecture for $0 Hosting**:
  1. **Database**: Create a free PostgreSQL database on **Neon** (`neon.tech`, 500 MB persistent storage; avoids Render Free Postgres's 30-day expiration). Copy the connection string.
  2. **Backend + Frontend**: Connect the GitHub repository to **Render** via Blueprint (`render.yaml`) or create two services manually:
     - **Render Web Service (`prodoptima-api`)**: Root `backend`, Build `pip install -r requirements.txt`, Start `uvicorn app.main:app --host 0.0.0.0 --port $PORT`, Health Check `/health`. Set `DATABASE_URL`, `JWT_SECRET_KEY`, `CORS_ORIGINS`, `ENVIRONMENT=production`.
     - **Render Static Site (`prodoptima-web`)**: Root `frontend`, Build `npm ci && npm run build`, Publish `dist`, Rewrite `/* -> /index.html`. Set `VITE_API_BASE_URL` to the Render API URL.

### Free-Tier Limitations
- **Cold starts**: Render Free Web Services sleep after 15 minutes of inactivity (~30–60s first request wakeup); Neon Free compute scales to zero after 5 minutes (~1–2s wakeup).
- **Ephemeral disk**: Render Free Web Service local filesystem resets on redeploy/restart; all orders, machines, schedules, prediction logs, and historical training data persist in PostgreSQL, and the Random Forest `.joblib` artifact automatically retrains deterministically from stored DB records if absent.
