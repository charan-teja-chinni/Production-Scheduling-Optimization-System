from datetime import datetime, date, time, timedelta
from pathlib import Path
import io
import sqlite3
import hashlib
import hmac
import secrets

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

APP_DIR = Path(__file__).parent
DATA_DIR = APP_DIR / "data"
DB_PATH = APP_DIR / "production.db"

st.set_page_config(page_title="Production Scheduling Optimizer", page_icon="🏭", layout="wide")

# -------------------------- Sample data and model --------------------------
def make_training_data(n=800, seed=42):
    """Create reproducible synthetic historical jobs for a demo model."""
    rng = np.random.default_rng(seed)
    machines = np.array(["CNC", "Assembly", "Packaging", "Laser"])
    complexity = rng.integers(1, 6, n)
    quantity = rng.integers(10, 301, n)
    machine = rng.choice(machines, n)
    setup = rng.uniform(0.15, 1.1, n)
    rates = {"CNC": 0.045, "Assembly": 0.025, "Packaging": 0.012, "Laser": 0.032}
    machine_rate = np.array([rates[m] for m in machine])
    noise = rng.normal(0, 0.35, n)
    duration = np.maximum(0.25, setup + quantity * machine_rate * (0.65 + complexity * 0.14) + noise)
    return pd.DataFrame({
        "quantity": quantity,
        "complexity": complexity,
        "machine_type": machine,
        "setup_hours": setup.round(2),
        "actual_hours": duration.round(2),
    })

@st.cache_resource
def train_model():
    data = make_training_data()
    X = data[["quantity", "complexity", "machine_type", "setup_hours"]]
    y = data["actual_hours"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    pre = ColumnTransformer([
        ("machine", OneHotEncoder(handle_unknown="ignore"), ["machine_type"]),
        ("numeric", "passthrough", ["quantity", "complexity", "setup_hours"]),
    ])
    model = Pipeline([
        ("preprocess", pre),
        ("regressor", RandomForestRegressor(n_estimators=120, random_state=42, min_samples_leaf=2)),
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "MAE (hours)": float(mean_absolute_error(y_test, predictions)),
        "RMSE (hours)": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "R²": float(r2_score(y_test, predictions)),
    }
    return model, metrics, data

MODEL, MODEL_METRICS, TRAINING_DATA = train_model()

DEFAULT_MACHINES = pd.DataFrame([
    {"machine_id": "M-01", "machine_type": "CNC", "available_from": f"{date.today()} 08:00", "shift_hours": 8, "active": True},
    {"machine_id": "M-02", "machine_type": "Assembly", "available_from": f"{date.today()} 08:00", "shift_hours": 8, "active": True},
    {"machine_id": "M-03", "machine_type": "Packaging", "available_from": f"{date.today()} 08:00", "shift_hours": 8, "active": True},
    {"machine_id": "M-04", "machine_type": "Laser", "available_from": f"{date.today()} 08:00", "shift_hours": 8, "active": True},
])

def sample_orders():
    today = date.today()
    return pd.DataFrame([
        {"job_id": "J-101", "quantity": 100, "complexity": 2, "machine_type": "CNC", "setup_hours": 0.5, "due_date": str(today + timedelta(days=1)), "priority": "High"},
        {"job_id": "J-102", "quantity": 70, "complexity": 3, "machine_type": "Assembly", "setup_hours": 0.3, "due_date": str(today), "priority": "Medium"},
        {"job_id": "J-103", "quantity": 180, "complexity": 4, "machine_type": "Packaging", "setup_hours": 0.4, "due_date": str(today + timedelta(days=2)), "priority": "Low"},
        {"job_id": "J-104", "quantity": 60, "complexity": 5, "machine_type": "Laser", "setup_hours": 0.6, "due_date": str(today), "priority": "High"},
        {"job_id": "J-105", "quantity": 130, "complexity": 2, "machine_type": "CNC", "setup_hours": 0.4, "due_date": str(today + timedelta(days=1)), "priority": "Medium"},
    ])

def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS production_orders (
            job_id TEXT PRIMARY KEY, quantity INTEGER, complexity INTEGER,
            machine_type TEXT, setup_hours REAL, due_date TEXT, priority TEXT
        )""")
        conn.execute("""CREATE TABLE IF NOT EXISTS machines (
            machine_id TEXT PRIMARY KEY, machine_type TEXT, available_from TEXT,
            shift_hours REAL, active INTEGER
        )""")
        conn.execute("""CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY, password_hash TEXT NOT NULL, salt TEXT NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('Admin','Planner','Viewer')), created_at TEXT NOT NULL
        )""")
        count = conn.execute("SELECT COUNT(*) FROM production_orders").fetchone()[0]
        if count == 0:
            sample_orders().to_sql("production_orders", conn, if_exists="append", index=False)
        count_m = conn.execute("SELECT COUNT(*) FROM machines").fetchone()[0]
        if count_m == 0:
            DEFAULT_MACHINES.to_sql("machines", conn, if_exists="append", index=False)

def load_table(table):
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(f"SELECT * FROM {table}", conn)

def save_orders(df):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM production_orders")
        df.to_sql("production_orders", conn, if_exists="append", index=False)

def save_machines(df):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM machines")
        df.to_sql("machines", conn, if_exists="append", index=False)

def predict_hours(row):
    x = pd.DataFrame([{
        "quantity": int(row["quantity"]),
        "complexity": int(row["complexity"]),
        "machine_type": str(row["machine_type"]),
        "setup_hours": float(row["setup_hours"]),
    }])
    return max(0.1, float(MODEL.predict(x)[0]))

def build_schedule(orders, machines, start_time):
    """EDD-based scheduling with earliest-available compatible machine assignment."""
    if orders.empty:
        return pd.DataFrame()
    active = machines[machines["active"].astype(bool)].copy()
    if active.empty:
        return pd.DataFrame()
    machine_free = {}
    machine_lookup = {}
    machine_shift = {}
    shift_anchor = start_time
    for _, m in active.iterrows():
        mid = str(m["machine_id"])
        raw = str(m["available_from"])
        try:
            available = pd.to_datetime(raw).to_pydatetime()
        except Exception:
            available = start_time
        machine_free[mid] = max(available, start_time)
        machine_lookup[mid] = str(m["machine_type"])
        machine_shift[mid] = float(m.get("shift_hours", 8))

    work = orders.copy()
    work["predicted_hours"] = work.apply(predict_hours, axis=1)
    work["due_sort"] = pd.to_datetime(work["due_date"], errors="coerce")
    work["priority_sort"] = work["priority"].map({"High": 0, "Medium": 1, "Low": 2}).fillna(1)
    work = work.sort_values(["due_sort", "priority_sort", "predicted_hours"], na_position="last")
    rows = []
    for _, job in work.iterrows():
        compatible = [mid for mid, mtype in machine_lookup.items() if mtype == str(job["machine_type"])]
        if not compatible:
            rows.append({
                **job.to_dict(), "machine_id": "NO COMPATIBLE MACHINE",
                "start_time": None, "finish_time": None, "status": "Unassigned", "late_hours": None
            })
            continue
        mid = min(compatible, key=lambda x: machine_free[x])
        start = machine_free[mid]
        finish = add_working_hours(start, float(job["predicted_hours"]), machine_shift[mid], shift_anchor)
        machine_free[mid] = finish
        due = pd.to_datetime(job["due_date"], errors="coerce")
        due_dt = datetime.combine(due.date(), time(23, 59)) if pd.notna(due) else None
        late = max(0.0, (finish - due_dt).total_seconds() / 3600) if due_dt else 0.0
        rows.append({
            **job.to_dict(),
            "machine_id": mid,
            "start_time": start.strftime("%Y-%m-%d %H:%M"),
            "finish_time": finish.strftime("%Y-%m-%d %H:%M"),
            "status": "At risk" if late > 0 else "On time",
            "late_hours": round(late, 2),
        })
    result = pd.DataFrame(rows)
    if "due_sort" in result:
        result = result.drop(columns=["due_sort", "priority_sort"], errors="ignore")
    return result

def password_record(password, salt=None):
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), 200_000).hex()
    return salt, digest

def verify_password(password, salt, expected):
    return hmac.compare_digest(password_record(password, salt)[1], expected)

def user_count():
    with sqlite3.connect(DB_PATH) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM users").fetchone()[0])

def create_user(username, password, role):
    username = username.strip()
    if len(username) < 3:
        raise ValueError("Username must contain at least 3 characters.")
    if len(password) < 8:
        raise ValueError("Password must contain at least 8 characters.")
    if role not in ("Admin", "Planner", "Viewer"):
        raise ValueError("Choose a valid role.")
    salt, digest = password_record(password)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("INSERT INTO users(username,password_hash,salt,role,created_at) VALUES(?,?,?,?,?)",
                     (username, digest, salt, role, datetime.now().isoformat(timespec="seconds")))

def authenticate(username, password):
    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute("SELECT username,password_hash,salt,role FROM users WHERE username=?", (username.strip(),)).fetchone()
    if not row or not verify_password(password, row[2], row[1]):
        return None
    return {"username": row[0], "role": row[3]}

def add_working_hours(start, duration_hours, shift_hours, shift_anchor):
    """Schedule processing only inside a repeating daily shift; no overnight processing."""
    current = max(start, shift_anchor)
    remaining = float(duration_hours)
    shift_hours = float(shift_hours)
    if shift_hours <= 0:
        raise ValueError("Machine shift hours must be greater than zero.")
    while remaining > 1e-9:
        day_start = datetime.combine(current.date(), shift_anchor.time())
        day_end = day_start + timedelta(hours=shift_hours)
        if current < day_start:
            current = day_start
        if current >= day_end:
            current = day_start + timedelta(days=1)
            continue
        available = (day_end - current).total_seconds() / 3600
        worked = min(remaining, available)
        current += timedelta(hours=worked)
        remaining -= worked
        if remaining > 1e-9 and current >= day_end:
            current = day_start + timedelta(days=1)
    return current

init_db()

# ----------------------------- Authentication ------------------------------
st.sidebar.title("Production Optimizer")
if "authenticated_user" not in st.session_state:
    st.session_state["authenticated_user"] = None

if user_count() == 0:
    st.title("Create the first administrator")
    st.info("First launch only: create an administrator account. Passwords are stored as salted PBKDF2 hashes, not plain text.")
    with st.form("bootstrap_admin"):
        new_username = st.text_input("Admin username")
        new_password = st.text_input("Admin password (minimum 8 characters)", type="password")
        confirm_password = st.text_input("Confirm password", type="password")
        create_admin = st.form_submit_button("Create administrator", type="primary")
    if create_admin:
        if new_password != confirm_password:
            st.error("Passwords do not match.")
        else:
            try:
                create_user(new_username, new_password, "Admin")
                st.success("Administrator created. Sign in below.")
                st.rerun()
            except Exception as e:
                st.error(str(e))
    st.stop()

if not st.session_state["authenticated_user"]:
    st.title("Production Scheduling Optimization System")
    st.subheader("Sign in")
    with st.form("login_form"):
        login_username = st.text_input("Username")
        login_password = st.text_input("Password", type="password")
        login_submit = st.form_submit_button("Sign in", type="primary")
    if login_submit:
        account = authenticate(login_username, login_password)
        if account:
            st.session_state["authenticated_user"] = account
            st.rerun()
        else:
            st.error("Invalid username or password.")
    st.stop()

current_user = st.session_state["authenticated_user"]
st.sidebar.caption(f"Signed in: {current_user['username']} ({current_user['role']})")
if st.sidebar.button("Sign out"):
    st.session_state["authenticated_user"] = None
    st.rerun()

# ------------------------------- Sidebar -----------------------------------
all_pages = ["Overview", "Production Orders", "Machines", "Optimized Schedule", "Model Evaluation"]
if current_user["role"] == "Admin":
    all_pages.append("User Management")
elif current_user["role"] == "Viewer":
    all_pages = ["Overview", "Optimized Schedule", "Model Evaluation"]
page = st.sidebar.radio("Navigate", all_pages)
st.sidebar.caption("Synthetic training data • Local SQLite database")

# -------------------------------- Overview ---------------------------------
if page == "Overview":
    st.title("Production Scheduling Optimization System")
    st.write("Predict job processing time, schedule work on compatible machines, and monitor delivery risks.")
    orders = load_table("production_orders")
    machines = load_table("machines")
    active_count = int(machines["active"].astype(bool).sum()) if not machines.empty else 0
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Production orders", len(orders))
    c2.metric("Active machines", active_count)
    c3.metric("Machine types", orders["machine_type"].nunique() if not orders.empty else 0)
    c4.metric("Model MAE", f'{MODEL_METRICS["MAE (hours)"]:.2f} h')
    st.subheader("Project workflow")
    st.markdown("**Orders & machines → ML duration prediction → deadline-first scheduling → alerts & analytics**")
    st.info("The app uses generated sample history for its regression model. Replace it with validated factory data for real deployment.")
    if not orders.empty:
        st.subheader("Current production orders")
        st.dataframe(orders, use_container_width=True, hide_index=True)
        fig = px.bar(orders, x="job_id", y="quantity", color="machine_type", title="Order quantities by job")
        st.plotly_chart(fig, use_container_width=True)
    previous_schedule = st.session_state.get("schedule")
    if previous_schedule is not None and not previous_schedule.empty:
        st.subheader("Latest schedule performance")
        assigned_jobs = previous_schedule[previous_schedule["status"] != "Unassigned"]
        late_jobs = previous_schedule[previous_schedule["status"] == "At risk"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Jobs assigned", len(assigned_jobs))
        m2.metric("Jobs at deadline risk", len(late_jobs))
        m3.metric("Total late hours", f"{pd.to_numeric(late_jobs["late_hours"], errors="coerce").fillna(0).sum():.2f}")
        if not assigned_jobs.empty:
            utilization = assigned_jobs.groupby("machine_id", as_index=False)["predicted_hours"].sum()
            utilization = utilization.rename(columns={"predicted_hours": "Scheduled processing hours"})
            st.plotly_chart(px.bar(utilization, x="machine_id", y="Scheduled processing hours", title="Scheduled workload by machine"), use_container_width=True)

# ----------------------------- Order management ----------------------------
elif page == "Production Orders":
    st.title("Order & Capacity Management")
    st.write("Add, edit, or remove production jobs. Changes are saved in the local SQLite database.")
    orders = load_table("production_orders")
    edited = st.data_editor(
        orders, num_rows="dynamic", use_container_width=True, key="orders_editor",
        column_config={
            "quantity": st.column_config.NumberColumn(min_value=1, step=1),
            "complexity": st.column_config.NumberColumn(min_value=1, max_value=5, step=1),
            "setup_hours": st.column_config.NumberColumn(min_value=0.0, step=0.1),
            "priority": st.column_config.SelectboxColumn(options=["High", "Medium", "Low"]),
            "due_date": st.column_config.TextColumn(help="Use YYYY-MM-DD"),
            "machine_type": st.column_config.SelectboxColumn(options=["CNC", "Assembly", "Packaging", "Laser"]),
        },
    )
    if st.button("Save production orders", type="primary"):
        try:
            edited = edited.dropna(subset=["job_id"])
            edited["job_id"] = edited["job_id"].astype(str)
            edited["quantity"] = pd.to_numeric(edited["quantity"], errors="raise").astype(int)
            edited["complexity"] = pd.to_numeric(edited["complexity"], errors="raise").astype(int)
            edited["setup_hours"] = pd.to_numeric(edited["setup_hours"], errors="raise").astype(float)
            if (edited["quantity"] <= 0).any() or not edited["complexity"].between(1, 5).all() or (edited["setup_hours"] < 0).any():
                raise ValueError("Quantity must be positive, complexity 1–5, and setup hours non-negative.")
            if not edited["machine_type"].isin(["CNC", "Assembly", "Packaging", "Laser"]).all():
                raise ValueError("Choose a supported machine type for every order.")
            if not edited["priority"].isin(["High", "Medium", "Low"]).all():
                raise ValueError("Priority must be High, Medium, or Low.")
            if edited["job_id"].duplicated().any():
                raise ValueError("Each Job ID must be unique.")
            pd.to_datetime(edited["due_date"], errors="raise")
            save_orders(edited)
            st.session_state.pop("schedule", None)
            st.success("Production orders saved.")
            st.rerun()
        except Exception as e:
            st.error(f"Could not save orders: {e}")
    upload = st.file_uploader("Or import orders from CSV", type=["csv"])
    if upload:
        st.caption("CSV must contain: job_id, quantity, complexity, machine_type, setup_hours, due_date, priority.")
        try:
            imported = pd.read_csv(upload)
            st.dataframe(imported.head(), use_container_width=True)
            if st.button("Replace orders with uploaded CSV"):
                required = {"job_id", "quantity", "complexity", "machine_type", "setup_hours", "due_date", "priority"}
                if not required.issubset(imported.columns):
                    st.error("CSV is missing one or more required columns.")
                else:
                    imported = imported[["job_id","quantity","complexity","machine_type","setup_hours","due_date","priority"]].copy()
                    imported = imported.dropna(subset=["job_id"])
                    imported["job_id"] = imported["job_id"].astype(str).str.strip()
                    imported["quantity"] = pd.to_numeric(imported["quantity"], errors="raise")
                    imported["complexity"] = pd.to_numeric(imported["complexity"], errors="raise")
                    imported["setup_hours"] = pd.to_numeric(imported["setup_hours"], errors="raise")
                    if imported.empty or (imported["job_id"] == "").any():
                        raise ValueError("CSV must contain at least one job and every job needs an ID.")
                    if imported["job_id"].duplicated().any():
                        raise ValueError("CSV contains duplicate job IDs.")
                    if (imported["quantity"] <= 0).any() or not imported["complexity"].between(1, 5).all() or (imported["setup_hours"] < 0).any():
                        raise ValueError("Check quantity (>0), complexity (1–5), and setup hours (>=0).")
                    if not imported["machine_type"].isin(["CNC", "Assembly", "Packaging", "Laser"]).all():
                        raise ValueError("CSV contains an unsupported machine type.")
                    if not imported["priority"].isin(["High", "Medium", "Low"]).all():
                        raise ValueError("Priority must be High, Medium, or Low.")
                    pd.to_datetime(imported["due_date"], errors="raise")
                    save_orders(imported)
                    st.session_state.pop("schedule", None)
                    st.success("Imported and validated production orders.")
                    st.rerun()
        except Exception as e:
            st.error(f"Could not read CSV: {e}")

# ------------------------------ Machine setup -------------------------------
elif page == "Machines":
    st.title("Machine Capacity Management")
    st.write("Configure machine type, initial availability, shift hours and active status.")
    machines = load_table("machines")
    machines["active"] = machines["active"].astype(bool)
    edited = st.data_editor(
        machines, num_rows="dynamic", use_container_width=True, key="machines_editor",
        column_config={
            "machine_type": st.column_config.SelectboxColumn(options=["CNC", "Assembly", "Packaging", "Laser"]),
            "shift_hours": st.column_config.NumberColumn(min_value=1, max_value=24, step=1),
            "active": st.column_config.CheckboxColumn(),
            "available_from": st.column_config.TextColumn(help="YYYY-MM-DD HH:MM"),
        },
    )
    if st.button("Save machine settings", type="primary"):
        try:
            edited = edited.dropna(subset=["machine_id"])
            edited["machine_id"] = edited["machine_id"].astype(str).str.strip()
            if edited.empty or (edited["machine_id"] == "").any():
                raise ValueError("Add at least one machine and provide every machine ID.")
            if edited["machine_id"].duplicated().any():
                raise ValueError("Machine IDs must be unique.")
            if not edited["machine_type"].isin(["CNC", "Assembly", "Packaging", "Laser"]).all():
                raise ValueError("Choose a supported machine type for every machine.")
            pd.to_datetime(edited["available_from"], errors="raise")
            if not pd.to_numeric(edited["shift_hours"], errors="raise").between(1, 24).all():
                raise ValueError("Shift hours must be between 1 and 24.")
            edited["active"] = edited["active"].astype(int)
            save_machines(edited)
            st.session_state.pop("schedule", None)
            st.success("Machine settings saved.")
            st.rerun()
        except Exception as e:
            st.error(f"Could not save machines: {e}")

# ----------------------------- Schedule page -------------------------------
elif page == "Optimized Schedule":
    st.title("Schedule Optimization Service")
    st.write("Jobs are prioritized by earliest due date, then priority and predicted duration. Compatible machines are assigned by earliest availability.")
    orders = load_table("production_orders")
    machines = load_table("machines")
    start_date = st.date_input("Scheduling start date", value=date.today())
    start_clock = st.time_input("Scheduling start time", value=time(8, 0))
    start_dt = datetime.combine(start_date, start_clock)
    if st.button("Generate optimized schedule", type="primary"):
        schedule = build_schedule(orders, machines, start_dt)
        st.session_state["schedule"] = schedule
    schedule = st.session_state.get("schedule")
    if schedule is not None and not schedule.empty:
        show_cols = ["job_id", "machine_type", "machine_id", "quantity", "predicted_hours", "due_date", "start_time", "finish_time", "status", "late_hours"]
        st.dataframe(schedule[[c for c in show_cols if c in schedule.columns]], use_container_width=True, hide_index=True)
        assigned = schedule[schedule["machine_id"] != "NO COMPATIBLE MACHINE"]
        late_count = int((schedule["status"] == "At risk").sum())
        total_hours = float(assigned["predicted_hours"].sum()) if not assigned.empty else 0.0
        a, b, c = st.columns(3)
        a.metric("Scheduled jobs", len(assigned))
        b.metric("Predicted processing hours", f"{total_hours:.1f}")
        c.metric("Jobs at deadline risk", late_count)
        if (schedule["status"] == "Unassigned").any():
            st.error("Some jobs have no active compatible machine. Add or activate a matching machine.")
        if late_count:
            st.warning(f"{late_count} job(s) are predicted to finish after their due date.")
        else:
            st.success("No deadline risks detected for this schedule.")
        if not assigned.empty:
            chart = assigned.copy()
            chart["start_time"] = pd.to_datetime(chart["start_time"])
            chart["finish_time"] = pd.to_datetime(chart["finish_time"])
            fig = px.timeline(chart, x_start="start_time", x_end="finish_time", y="machine_id", color="job_id", hover_data=["machine_type", "predicted_hours", "due_date"], title="Machine schedule timeline")
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(fig, use_container_width=True)
        csv = schedule.to_csv(index=False).encode("utf-8")
        st.download_button("Download schedule as CSV", data=csv, file_name="optimized_production_schedule.csv", mime="text/csv")
    else:
        st.info("Click **Generate optimized schedule** to calculate a schedule from the current orders and machines.")

# ------------------------------ Model metrics ------------------------------
elif page == "Model Evaluation":
    st.title("Completion Time Prediction Engine")
    st.write("A Random Forest regression model predicts processing hours from quantity, complexity, machine type and setup time.")
    c1, c2, c3 = st.columns(3)
    c1.metric("MAE", f'{MODEL_METRICS["MAE (hours)"]:.3f} hours')
    c2.metric("RMSE", f'{MODEL_METRICS["RMSE (hours)"]:.3f} hours')
    c3.metric("R²", f'{MODEL_METRICS["R²"]:.3f}')
    st.caption("Metrics are calculated on a held-out split of synthetic generated data; they are illustrative and not evidence of factory-level performance.")
    st.subheader("Try a processing-time prediction")
    with st.form("prediction_form"):
        a, b = st.columns(2)
        quantity = a.number_input("Quantity", min_value=1, max_value=100000, value=100, step=10)
        complexity = b.slider("Job complexity (1–5)", 1, 5, 3)
        machine_type = a.selectbox("Machine type", ["CNC", "Assembly", "Packaging", "Laser"])
        setup_hours = b.number_input("Setup time (hours)", min_value=0.0, max_value=24.0, value=0.5, step=0.1)
        submit = st.form_submit_button("Predict processing time", type="primary")
    if submit:
        hours = predict_hours({"quantity": quantity, "complexity": complexity, "machine_type": machine_type, "setup_hours": setup_hours})
        st.success(f"Estimated processing time: **{hours:.2f} hours**")
    st.subheader("Synthetic training data preview")
    st.dataframe(TRAINING_DATA.head(20), use_container_width=True, hide_index=True)
    st.download_button("Download synthetic training data", TRAINING_DATA.to_csv(index=False).encode("utf-8"), "synthetic_training_data.csv", "text/csv")

elif page == "User Management":
    st.title("Authentication & Role Management")
    st.write("Create local accounts and assign access levels. Admins can manage users; Planners manage orders and machines; Viewers can inspect outputs.")
    with st.form("create_user_form"):
        username = st.text_input("New username")
        password = st.text_input("Temporary password (minimum 8 characters)", type="password")
        role = st.selectbox("Role", ["Admin", "Planner", "Viewer"])
        submitted = st.form_submit_button("Create user", type="primary")
    if submitted:
        try:
            create_user(username, password, role)
            st.success(f"Created {role} account: {username.strip()}")
        except sqlite3.IntegrityError:
            st.error("That username already exists.")
        except Exception as e:
            st.error(str(e))
    with sqlite3.connect(DB_PATH) as conn:
        users = pd.read_sql_query("SELECT username, role, created_at FROM users ORDER BY created_at", conn)
    st.subheader("Existing users")
    st.dataframe(users, use_container_width=True, hide_index=True)

st.sidebar.divider()
st.sidebar.caption("Academic prototype • Validate with real production data before operational use.")
