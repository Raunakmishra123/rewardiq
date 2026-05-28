# RewardIQ Premium

RewardIQ is a SaaS-style HR analytics and compensation intelligence demo built with a FastAPI backend and a single-file React dashboard frontend.

## Quick Start

### Backend

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

API docs are available at `http://localhost:8000/docs`.

### Frontend

Open `frontend/index.html` in a browser, or serve the folder with any static file server.

The frontend calls `http://localhost:8000` by default. To override it in the browser console:

```js
localStorage.setItem("rewardiq_api_base", "http://localhost:8000")
```

## Local Demo Credentials

Defaults can be overridden through environment variables before starting the backend.

| Role | Identifier | Password | Environment variable |
| --- | --- | --- | --- |
| Admin | `admin` | `admin@lpu` | `REWARDIQ_ADMIN_UID`, `REWARDIQ_ADMIN_PASSWORD` |
| Employee | Employee dropdown name | `emp123` | `REWARDIQ_EMPLOYEE_PASSWORD` |

## Improved Architecture

```text
rewardiq/
  backend/
    main.py              FastAPI API, auth, analytics, CSV analysis, prediction
    clean_dataset.csv    Demo HR reward dataset
    reward_model.pkl     Decision tree reward model
    rf_model.pkl         Random forest reward model
    requirements.txt
  frontend/
    index.html           React + Recharts SaaS dashboard
  README.md
```

The backend now exposes filter-aware analytics payloads that are ready for visualization. The frontend separates API access, dashboard views, reusable cards, charts, tables, filters, loading states, and feedback components inside the static React app.

## Dashboard Structure

- Executive KPI row: total employees, average reward score, and total bonus.
- Optional active/attrition KPIs only when a real status or attrition column exists.
- Filter bar: department, reward category, and gender.
- Department distribution: donut chart with legend and tooltips.
- Salary distribution when a real salary column exists; otherwise bonus distribution from `Bonus_Amount`.
- Performance ratings: bar chart.
- Reward tier mix: pie chart.
- Department score comparison: grouped bar chart.
- Leaderboard: top performers table.

## Backend Notes

The bundled source CSV does not include true salary, hire date, role, status, or termination fields. The dashboard therefore does not fabricate those values.

- Hiring trends are removed because there is no date-of-joining column.
- Role and time-range filters are removed because there are no role or date columns.
- Salary metrics render only if an uploaded CSV contains a recognized salary column such as `Salary`, `Annual_Salary`, `Monthly_Salary`, `Base_Salary`, `Current_Salary`, `Compensation`, or `CTC`.
- Attrition and active metrics render only if an uploaded CSV contains a recognized status column such as `Status`, `Employment_Status`, `Employee_Status`, `Attrition`, `Is_Active`, or `Active`.
- The default dataset uses bonus, reward, score, gender, and department fields only.

For production, add real HRIS columns for salary, joining date, role, and employment status if those dashboard sections are required.

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| POST | `/api/auth/login` | Authenticate admin or employee and issue a signed token |
| GET | `/api/employees` | List employees with optional filters |
| GET | `/api/employees/{name}` | Get employee detail, rank, and department averages from CSV fields |
| GET | `/api/employees/{name}/leaderboard` | Get employee department leaderboard |
| GET | `/api/analytics/summary` | Admin dashboard analytics with `department`, `category`, and `gender` filters |
| POST | `/api/predict` | Predict reward tier |
| POST | `/api/csv/analyze` | Analyze uploaded CSV and optionally update active dataset |
| GET | `/api/health` | Service health and dataset metadata |

## Production Guidance

- Replace demo credentials with SSO or a real identity provider.
- Store employees, compensation, uploads, and audit logs in a database.
- Add real salary, joining date, role, and status fields before enabling salary, hiring trend, role, or attrition analytics.
- Move from browser Babel/CDN React to a Vite or Next.js build for production.
- Load model artifacts only from a trusted registry; pickle files should not come from untrusted sources.
- Configure `REWARDIQ_ALLOWED_ORIGINS`, `REWARDIQ_TOKEN_SECRET`, and credential environment variables per deployment environment.
- Add automated tests for auth, analytics filters, prediction, CSV upload, and dashboard rendering.
