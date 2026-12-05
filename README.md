# Production Scheduling Optimization System

A local academic prototype implementing the five modules in the assignment flowchart.

## Implemented modules
1. **Authentication & Role Management** — first-run administrator setup, sign-in/sign-out, salted PBKDF2 password hashes, and Admin/Planner/Viewer roles.
2. **Order & Capacity Management** — SQLite-backed production orders and machines, editing, CSV import with validation, machine activation and shift-hour settings.
3. **Completion Time Prediction Engine** — Random Forest regression pipeline with one-hot machine type encoding, held-out evaluation (MAE, RMSE, R²), and a prediction form.
4. **Schedule Optimization Service** — earliest-due-date/priority/duration ordering, compatible machine assignment, shift-aware processing across workdays, unassigned-job alerts, and deadline-risk detection. This is a transparent greedy heuristic, not a mathematical guarantee of global optimality.
5. **Analytics Dashboard** — overview metrics, schedule timeline, risk counts, model evaluation, and CSV downloads.

## Important limitations
- Training records are synthetic and the model metrics are illustrative. Replace with verified historical production data before relying on predictions.
- A machine's shift is modelled as a repeating daily window beginning at the selected scheduling start time; breaks, holidays, maintenance, changeover sequence constraints and multiple shifts are not modelled.
- Due dates are treated as end-of-day deadlines.
- Authentication is intended for a single local academic demo. Do not expose this app to the public internet without production-grade authentication, authorization, secrets management, and deployment hardening.
- A greedy scheduler creates a feasible heuristic schedule where possible; it does not prove the globally best schedule.

## Windows setup (beginner friendly)
1. Extract this ZIP into a folder, e.g. `C:\Projects\Production_Scheduling_Optimization_System_Fixed`.
2. Open the folder in VS Code. Select **Terminal → New Terminal**.
3. Create an environment: `py -m venv .venv`
4. Activate it in PowerShell: `.\.venv\Scripts\Activate.ps1`
   - If PowerShell blocks activation, use Command Prompt: `.venv\Scripts\activate.bat`
5. Install packages: `python -m pip install --upgrade pip` then `pip install -r requirements.txt`
6. Start the app: `python -m streamlit run app.py`
7. Open the local URL printed in the terminal (normally `http://localhost:8501`).
8. On first launch, create an administrator account. No default password is included.
9. From **User Management**, create Planner and Viewer accounts to test roles.

## Data and backup
The local SQLite database `production.db` is created beside `app.py` on first launch. Back up this file before replacing the project or deleting the database. Sample CSV files are included in `data/`.

## CSV formats
Orders: `job_id,quantity,complexity,machine_type,setup_hours,due_date,priority`
Machines: `machine_id,machine_type,available_from,shift_hours,active`
Machine types: `CNC`, `Assembly`, `Packaging`, `Laser`. Priority values: `High`, `Medium`, `Low`.
