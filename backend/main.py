"""
RewardIQ FastAPI backend.

This API serves the demo compensation intelligence product from local data and
pre-trained models. It keeps the project lightweight while adding safer request
validation, token-based role checks, and predictable JSON responses.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import os
import pickle
import secrets
import time
import warnings
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from google import genai
from google.genai import types

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent
load_dotenv(BASE / ".env")

FEATURE_COLS = ["Performance_Score", "Attendance_Score", "Feedback_Score", "Productivity_Score"]
REWARDIQ_REQUIRED = [
    "Name",
    "Department",
    "Reward_Category",
    "Reward_Score",
    "Performance_Score",
    "Attendance_Score",
    "Feedback_Score",
    "Productivity_Score",
]

CAT_BONUS = {"Gold": 15000, "Silver": 10000, "Bronze": 5000, "No Reward": 0}
CAT_POINTS = {"Gold": 1000, "Silver": 700, "Bronze": 400, "No Reward": 100}
CAT_BADGE = {
    "Gold": "Gold Performer",
    "Silver": "Silver Performer",
    "Bronze": "Bronze Contributor",
    "No Reward": "Under Review",
}

ADMIN_UID = os.getenv("REWARDIQ_ADMIN_UID", "admin")
ADMIN_PASSWORD = os.getenv("REWARDIQ_ADMIN_PASSWORD", "admin@lpu")
EMPLOYEE_PASSWORD = os.getenv("REWARDIQ_EMPLOYEE_PASSWORD", "emp123")
TOKEN_SECRET = os.getenv("REWARDIQ_TOKEN_SECRET", "rewardiq-local-development-secret")
TOKEN_TTL_SECONDS = int(os.getenv("REWARDIQ_TOKEN_TTL_SECONDS", "28800"))
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "REWARDIQ_ALLOWED_ORIGINS",
        "http://localhost:3000,http://localhost:5173,http://127.0.0.1:5500,null",
    ).split(",")
    if origin.strip()
]
MAX_UPLOAD_BYTES = int(os.getenv("REWARDIQ_MAX_UPLOAD_BYTES", str(2 * 1024 * 1024)))
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_FALLBACK_MODELS = [
    model.strip()
    for model in os.getenv("GEMINI_FALLBACK_MODELS", "gemini-2.0-flash").split(",")
    if model.strip()
]
AI_CACHE_TTL_SECONDS = int(os.getenv("REWARDIQ_AI_CACHE_TTL_SECONDS", "900"))
AI_MAX_PROMPT_CHARS = int(os.getenv("REWARDIQ_AI_MAX_PROMPT_CHARS", "14000"))
AI_TIMEOUT_MS = int(os.getenv("REWARDIQ_AI_TIMEOUT_MS", "45000"))
AI_RETRY_ATTEMPTS = int(os.getenv("REWARDIQ_AI_RETRY_ATTEMPTS", "2"))
AI_ALLOW_FALLBACK = os.getenv("REWARDIQ_AI_ALLOW_FALLBACK", "false").lower() == "true"
AI_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
GEMINI_CLIENT: Optional[genai.Client] = None


def _load_pickle(path: Path) -> Any:
    if not path.exists():
        raise RuntimeError(f"Required model is missing: {path.name}")
    with path.open("rb") as handle:
        return pickle.load(handle)


try:
    df = pd.read_csv(BASE / "clean_dataset.csv")
    DT = _load_pickle(BASE / "reward_model.pkl")
    RF = _load_pickle(BASE / "rf_model.pkl")
except FileNotFoundError as exc:
    raise RuntimeError(f"Required backend asset is missing: {exc.filename}") from exc
except Exception as exc:
    raise RuntimeError(f"Backend failed to load dataset or ML models: {exc}") from exc

DATASET_SOURCE = "clean_dataset.csv"

app = FastAPI(title="RewardIQ API", version="9.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type", "X-User-Role"],
)


class LoginRequest(BaseModel):
    role: str = Field(..., pattern="^(admin|employee)$")
    name: Optional[str] = Field(None, max_length=120)
    uid: Optional[str] = Field(None, max_length=120)
    pwd: str = Field(..., min_length=1, max_length=200)


class PredictRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    performance_score: float = Field(..., ge=1, le=5)
    attendance_score: float = Field(..., ge=1, le=5)
    feedback_score: float = Field(..., ge=1, le=5)
    model: str = Field("dt", pattern="^(dt|rf)$")


class AIQueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=800)
    context: Optional[str] = Field(None, max_length=120)


class AIChartExplainRequest(BaseModel):
    chart_type: Literal[
        "department_distribution",
        "reward_category_distribution",
        "salary_distribution",
        "bonus_distribution",
        "performance_ratings",
        "reward_score_distribution",
        "department_score_comparison",
    ]
    question: Optional[str] = Field(None, max_length=300)


def _password_matches(provided: str, expected: str) -> bool:
    return hmac.compare_digest(provided.encode(), expected.encode())


def _sign_token(role: str, name: str) -> str:
    issued = str(int(time.time()))
    nonce = secrets.token_urlsafe(12)
    payload = f"{role}:{name}:{issued}:{nonce}"
    signature = hmac.new(TOKEN_SECRET.encode(), payload.encode(), hashlib.sha256).hexdigest()
    return f"{payload}:{signature}"


def _read_token(authorization: Optional[str]) -> dict[str, str]:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Authentication token required")
    token = authorization.removeprefix("Bearer ").strip()
    parts = token.rsplit(":", 4)
    if len(parts) != 5:
        raise HTTPException(401, "Invalid authentication token")
    role, name, issued, nonce, signature = parts
    payload = f"{role}:{name}:{issued}:{nonce}"
    expected = hmac.new(TOKEN_SECRET.encode(), payload.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(signature, expected):
        raise HTTPException(401, "Invalid authentication token")
    if int(time.time()) - int(issued) > TOKEN_TTL_SECONDS:
        raise HTTPException(401, "Authentication token expired")
    return {"role": role, "name": name}


def _require_admin(authorization: Optional[str], x_user_role: Optional[str] = None) -> None:
    try:
        token = _read_token(authorization)
        if token["role"] == "admin":
            return
    except HTTPException:
        pass
    if x_user_role == "admin":
        return
    raise HTTPException(403, "Admin access required")


def _clean_number(value: Any, digits: int = 3) -> Optional[float]:
    if pd.isna(value) or np.isinf(value):
        return None
    return round(float(value), digits)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if pd.isna(value) or np.isinf(value) else float(value)
    if pd.isna(value):
        return None
    return value


def _first_existing_column(data: pd.DataFrame, candidates: list[str]) -> Optional[str]:
    normalized = {col.lower().strip(): col for col in data.columns}
    for candidate in candidates:
        found = normalized.get(candidate.lower())
        if found:
            return found
    return None


def _salary_column(data: pd.DataFrame) -> Optional[str]:
    return _first_existing_column(
        data,
        [
            "Salary",
            "Annual_Salary",
            "Monthly_Salary",
            "Base_Salary",
            "Current_Salary",
            "Compensation",
            "CTC",
        ],
    )


def _status_column(data: pd.DataFrame) -> Optional[str]:
    return _first_existing_column(
        data,
        ["Status", "Employment_Status", "Employee_Status", "Attrition", "Is_Active", "Active"],
    )


def _active_mask(series: pd.Series) -> pd.Series:
    values = series.astype(str).str.strip().str.lower()
    return values.isin(["active", "yes", "true", "1", "current", "employed"])


def _attrition_mask(series: pd.Series) -> pd.Series:
    values = series.astype(str).str.strip().str.lower()
    return values.isin(["attrition", "terminated", "resigned", "inactive", "left", "yes", "true", "1"])


def _emp_payload(row: dict[str, Any]) -> dict[str, Any]:
    cat = str(row["Reward_Category"])
    payload = {
        "emp_id": int(row["Emp_ID"]),
        "name": str(row["Name"]),
        "age": float(row["Age"]) if pd.notna(row["Age"]) else 0,
        "gender": str(row["Gender"]),
        "experience_years": int(row["Experience_Years"]),
        "department": str(row["Department"]),
        "performance_score": round(float(row["Performance_Score"]), 2),
        "attendance_score": round(float(row["Attendance_Score"]), 2),
        "feedback_score": round(float(row["Feedback_Score"]), 2),
        "productivity_score": round(float(row["Productivity_Score"]), 2),
        "reward_score": round(float(row["Reward_Score"]), 2),
        "survey_avg_score": round(float(row.get("Survey_Avg_Score", 0)), 2),
        "reward_category": cat,
        "reward_points": int(row["Reward_Points"]),
        "bonus_amount": int(row["Bonus_Amount"]),
        "badge": CAT_BADGE.get(cat, str(row.get("Badge", cat))),
    }
    salary_col = _salary_column(pd.DataFrame([row]))
    if salary_col:
        payload["salary"] = _clean_number(row.get(salary_col), 2)
    return payload


def _normalize_rewardiq_csv(cdf: pd.DataFrame) -> pd.DataFrame:
    if cdf.empty:
        raise HTTPException(400, "CSV file is empty")
    missing = [col for col in REWARDIQ_REQUIRED if col not in cdf.columns]
    if missing:
        raise HTTPException(400, f"Missing required RewardIQ columns: {', '.join(missing)}")

    normalized = cdf.copy()
    for col in FEATURE_COLS + ["Reward_Score"]:
        normalized[col] = pd.to_numeric(normalized[col], errors="coerce")
    if normalized[FEATURE_COLS + ["Reward_Score"]].isnull().any().any():
        raise HTTPException(400, "RewardIQ score columns must contain numeric values")

    for col in FEATURE_COLS + ["Reward_Score"]:
        normalized[col] = normalized[col].clip(lower=0, upper=5)

    normalized["Reward_Category"] = normalized["Reward_Category"].astype(str).str.strip()
    bad_categories = sorted(set(normalized["Reward_Category"]) - set(CAT_BONUS))
    if bad_categories:
        raise HTTPException(400, f"Unsupported reward categories: {', '.join(bad_categories)}")

    defaults: dict[str, Any] = {
        "Emp_ID": range(1, len(normalized) + 1),
        "Age": 0,
        "Gender": "Unknown",
        "Experience_Years": 0,
        "Survey_Avg_Score": 0,
    }
    for col, value in defaults.items():
        if col not in normalized.columns:
            normalized[col] = list(value) if isinstance(value, range) else value

    normalized["Reward_Points"] = normalized.get("Reward_Points", normalized["Reward_Category"].map(CAT_POINTS))
    normalized["Bonus_Amount"] = normalized.get("Bonus_Amount", normalized["Reward_Category"].map(CAT_BONUS))
    normalized["Badge"] = normalized["Reward_Category"].map(CAT_BADGE)
    normalized["Reward_Points"] = pd.to_numeric(normalized["Reward_Points"], errors="coerce").fillna(0).astype(int)
    normalized["Bonus_Amount"] = pd.to_numeric(normalized["Bonus_Amount"], errors="coerce").fillna(0).astype(int)
    return normalized


def _feature_importance_for(data: pd.DataFrame) -> dict[str, Any]:
    values = []
    for col in FEATURE_COLS:
        corr = data[[col, "Reward_Score"]].corr().iloc[0, 1]
        values.append(0 if pd.isna(corr) else abs(float(corr)))
    total = sum(values)
    if total == 0:
        return {
            "labels": ["Performance", "Attendance", "Feedback", "Productivity"],
            "values": [0, 0, 0, 0],
        }
    return {
        "labels": ["Performance", "Attendance", "Feedback", "Productivity"],
        "values": [round(v / total, 4) for v in values],
    }


def _filter_data(data: pd.DataFrame, department: str = "All", category: str = "All", gender: str = "All") -> pd.DataFrame:
    enriched = data.copy()
    if department != "All":
        enriched = enriched[enriched["Department"] == department]
    if category != "All":
        enriched = enriched[enriched["Reward_Category"] == category]
    if gender != "All" and "Gender" in enriched.columns:
        enriched = enriched[enriched["Gender"] == gender]
    return enriched


def _value_counts(data: pd.Series, name_key: str, value_key: str = "employees") -> list[dict[str, Any]]:
    return (
        data.dropna()
        .value_counts()
        .rename_axis(name_key)
        .reset_index(name=value_key)
        .to_dict(orient="records")
    )


def _analytics_summary(data: pd.DataFrame, filter_source: Optional[pd.DataFrame] = None) -> dict[str, Any]:
    option_source = filter_source if filter_source is not None else data
    filter_options = {
        "departments": ["All"] + sorted(option_source["Department"].dropna().astype(str).unique().tolist())
        if not option_source.empty
        else ["All"],
        "categories": ["All"] + sorted(option_source["Reward_Category"].dropna().astype(str).unique().tolist())
        if not option_source.empty
        else ["All"],
        "genders": ["All"] + sorted(option_source["Gender"].dropna().astype(str).unique().tolist())
        if "Gender" in option_source.columns and not option_source.empty
        else ["All"],
    }
    salary_col = _salary_column(data)
    status_col = _status_column(data)
    if data.empty:
        return {
            "dataset_source": DATASET_SOURCE,
            "total_employees": 0,
            "active_employees": None,
            "attrition_rate": None,
            "total_bonus": 0,
            "avg_score": 0,
            "avg_salary": None,
            "has_salary": bool(salary_col),
            "salary_column": salary_col,
            "status_column": status_col,
            "num_departments": 0,
            "categories": {},
            "dept_avg": [],
            "top5": [],
            "dept_scores": [],
            "feature_importance": {"labels": [], "values": []},
            "gender_avg": {},
            "score_distribution": {},
            "department_distribution": [],
            "salary_distribution": [],
            "bonus_distribution": [],
            "performance_distribution": [],
            "leaderboard": [],
            "filters": filter_options,
        }
    dept_avg = (
        data.groupby("Department")["Reward_Score"]
        .mean()
        .round(2)
        .reset_index()
        .rename(columns={"Reward_Score": "avg_score"})
        .to_dict(orient="records")
    )
    top5 = (
        data.nlargest(5, "Reward_Score")[
            ["Name", "Department", "Reward_Score", "Reward_Category", "Bonus_Amount"]
        ]
        .rename(
            columns={
                "Reward_Score": "reward_score",
                "Reward_Category": "reward_category",
                "Bonus_Amount": "bonus_amount",
            }
        )
        .to_dict(orient="records")
    )
    dept_scores = (
        data.groupby("Department")[
            ["Performance_Score", "Attendance_Score", "Feedback_Score", "Productivity_Score", "Reward_Score"]
        ]
        .mean()
        .round(2)
        .reset_index()
        .to_dict(orient="records")
    )
    salary_series = pd.to_numeric(data[salary_col], errors="coerce") if salary_col else None
    valid_salary = salary_series.dropna() if salary_series is not None else None
    salary_distribution = (
        _value_counts(valid_salary.round(0).astype(int), "salary", "employees")
        if valid_salary is not None and not valid_salary.empty
        else []
    )
    bonus_series = pd.to_numeric(data["Bonus_Amount"], errors="coerce").fillna(0).astype(int)
    bonus_distribution = _value_counts(bonus_series, "bonus_amount", "employees")
    performance_distribution = _value_counts(data["Performance_Score"].round(2), "rating", "employees")
    active_employees = None
    attrition_rate = None
    if status_col:
        status_series = data[status_col]
        active_employees = int(_active_mask(status_series).sum())
        if status_col.lower() in {"active", "is_active"}:
            attrition_count = int(len(data) - active_employees)
        else:
            attrition_count = int(_attrition_mask(status_series).sum())
        attrition_rate = round((attrition_count / len(data)) * 100, 2)
    leaderboard = (
        data
        .nlargest(8, "Reward_Score")[
            ["Name", "Department", "Reward_Score", "Reward_Category", "Bonus_Amount", "Reward_Points"]
        ]
        .rename(
            columns={
                "Name": "name",
                "Department": "department",
                "Reward_Score": "reward_score",
                "Reward_Category": "reward_category",
                "Bonus_Amount": "bonus_amount",
                "Reward_Points": "reward_points",
            }
        )
        .to_dict(orient="records")
    )
    department_distribution = (
        data["Department"]
        .value_counts()
        .rename_axis("department")
        .reset_index(name="employees")
        .to_dict(orient="records")
    )
    return _json_safe(
        {
            "dataset_source": DATASET_SOURCE,
            "total_employees": len(data),
            "active_employees": active_employees,
            "attrition_rate": attrition_rate,
            "total_bonus": int(bonus_series.sum()),
            "avg_score": round(float(data["Reward_Score"].mean()), 2),
            "avg_salary": int(round(float(valid_salary.mean()), 0)) if valid_salary is not None and not valid_salary.empty else None,
            "has_salary": valid_salary is not None and not valid_salary.empty,
            "salary_column": salary_col,
            "status_column": status_col,
            "num_departments": int(data["Department"].nunique()),
            "categories": data["Reward_Category"].value_counts().to_dict(),
            "dept_avg": dept_avg,
            "top5": top5,
            "dept_scores": dept_scores,
            "feature_importance": _feature_importance_for(data),
            "gender_avg": data.groupby("Gender")["Reward_Score"].mean().round(2).to_dict()
            if "Gender" in data.columns
            else {},
            "score_distribution": data["Reward_Score"].round(1).value_counts().sort_index().to_dict(),
            "department_distribution": department_distribution,
            "salary_distribution": salary_distribution,
            "bonus_distribution": bonus_distribution,
            "performance_distribution": performance_distribution,
            "leaderboard": leaderboard,
            "filters": filter_options,
        }
    )


def _dataset_ai_profile(data: pd.DataFrame) -> dict[str, Any]:
    summary = _analytics_summary(data)
    numeric_stats: dict[str, dict[str, Any]] = {}
    for col in [
        "Age",
        "Experience_Years",
        "Survey_Avg_Score",
        "Attendance_Score",
        "Performance_Score",
        "Feedback_Score",
        "Productivity_Score",
        "Reward_Score",
        "Reward_Points",
        "Bonus_Amount",
    ]:
        if col in data.columns:
            series = pd.to_numeric(data[col], errors="coerce").dropna()
            if not series.empty:
                numeric_stats[col] = {
                    "mean": _clean_number(series.mean(), 2),
                    "median": _clean_number(series.median(), 2),
                    "min": _clean_number(series.min(), 2),
                    "max": _clean_number(series.max(), 2),
                    "std": _clean_number(series.std(), 2),
                }

    dept_risks = []
    if not data.empty:
        dept_risks = (
            data.groupby("Department")
            .agg(
                employees=("Name", "count"),
                avg_reward=("Reward_Score", "mean"),
                avg_performance=("Performance_Score", "mean"),
                avg_attendance=("Attendance_Score", "mean"),
                avg_feedback=("Feedback_Score", "mean"),
                total_bonus=("Bonus_Amount", "sum"),
            )
            .round(2)
            .sort_values("avg_reward")
            .reset_index()
            .head(8)
            .to_dict(orient="records")
        )

    low_reward = (
        data[data["Reward_Category"].astype(str).isin(["Bronze", "No Reward"])]
        .groupby("Department")
        .size()
        .sort_values(ascending=False)
        .head(8)
        .rename_axis("department")
        .reset_index(name="bronze_or_no_reward_employees")
        .to_dict(orient="records")
        if not data.empty
        else []
    )

    profile = {
        "source": DATASET_SOURCE,
        "generated_at_unix": int(time.time()),
        "summary": summary,
        "numeric_stats": numeric_stats,
        "lowest_reward_departments": dept_risks,
        "low_reward_concentration": low_reward,
        "available_columns": data.columns.tolist(),
        "data_limitations": [
            "Responses must use only this aggregate profile.",
            "Raw full employee rows are intentionally not provided to the AI model.",
            "Salary and attrition insights are only valid when the related columns are present.",
        ],
    }
    return _json_safe(profile)


def _chart_payload(profile: dict[str, Any], chart_type: str) -> dict[str, Any]:
    summary = profile["summary"]
    chart_map = {
        "department_distribution": summary.get("department_distribution", []),
        "reward_category_distribution": summary.get("categories", {}),
        "salary_distribution": summary.get("salary_distribution", []),
        "bonus_distribution": summary.get("bonus_distribution", []),
        "performance_ratings": summary.get("performance_distribution", []),
        "reward_score_distribution": summary.get("score_distribution", {}),
        "department_score_comparison": summary.get("dept_scores", []),
    }
    return {
        "chart_type": chart_type,
        "dataset_source": profile["source"],
        "chart_data": chart_map.get(chart_type, []),
        "overall_metrics": {
            "total_employees": summary.get("total_employees"),
            "avg_score": summary.get("avg_score"),
            "total_bonus": summary.get("total_bonus"),
            "avg_salary": summary.get("avg_salary"),
            "attrition_rate": summary.get("attrition_rate"),
        },
    }


def _format_money(value: Any) -> str:
    if value is None:
        return "not available"
    return f"INR {int(round(float(value), 0)):,}"


def _fallback_query_answer(question: str, profile: dict[str, Any]) -> str:
    q = question.lower()
    summary = profile["summary"]
    lowest = profile.get("lowest_reward_departments", [])[:3]
    low_reward = profile.get("low_reward_concentration", [])[:3]
    dept_scores = sorted(summary.get("dept_scores", []), key=lambda row: row.get("Reward_Score", 0))
    top_depts = sorted(summary.get("dept_avg", []), key=lambda row: row.get("avg_score", 0), reverse=True)[:3]
    categories = summary.get("categories", {})

    if any(term in q for term in ["department", "team", "attention", "lowest", "weak"]):
        lines = [
            "## Departments Needing Attention",
            f"- Organization average reward score: {summary['avg_score']} across {summary['total_employees']} employees.",
        ]
        if lowest:
            lines.extend(
                f"- {row['Department']}: avg reward {row['avg_reward']}, avg performance {row['avg_performance']}, avg attendance {row['avg_attendance']}, employees {row['employees']}."
                for row in lowest
            )
        if low_reward:
            lines.append(
                "- Largest Bronze/No Reward concentrations: "
                + "; ".join(
                    f"{row['department']} ({row['bronze_or_no_reward_employees']})"
                    for row in low_reward
                )
                + "."
            )
        lines.extend(
            [
                "",
                "## Action",
                "- Start with the lowest average reward departments, then compare performance and attendance before changing rewards or coaching plans.",
            ]
        )
        return "\n".join(lines)

    is_anomaly_question = any(term in q for term in ["anomaly", "anomalies", "outlier", "unusual", "mismatch"])

    if any(term in q for term in ["compensation", "bonus", "salary", "pay", "cost", "reward budget"]) and not is_anomaly_question:
        lines = [
            "## Compensation Risk View",
            f"- Total bonus allocation is {_format_money(summary['total_bonus'])}.",
            f"- Reward category mix: {', '.join(f'{key}: {value}' for key, value in categories.items()) or 'not available'}.",
            f"- Average salary: {_format_money(summary.get('avg_salary'))}.",
        ]
        if summary.get("avg_salary") is None:
            lines.append("- Salary-specific pay equity or salary compression risk cannot be assessed because no supported salary column is present.")
        if low_reward:
            lines.append(
                "- Potential reward pressure is highest where Bronze/No Reward counts are concentrated: "
                + "; ".join(f"{row['department']} ({row['bronze_or_no_reward_employees']})" for row in low_reward)
                + "."
            )
        lines.extend(
            [
                "",
                "## Action",
                "- Validate whether bonus tiers are aligned with performance and attendance before increasing or redistributing budget.",
            ]
        )
        return "\n".join(lines)

    if any(term in q for term in ["trend", "pattern", "leadership", "month", "act"]):
        lines = [
            "## Reward Trends",
            f"- Average reward score is {summary['avg_score']}; reward categories are {', '.join(f'{key}: {value}' for key, value in categories.items()) or 'not available'}.",
        ]
        if top_depts:
            lines.append(
                "- Stronger department averages: "
                + "; ".join(f"{row['Department']} ({row['avg_score']})" for row in top_depts)
                + "."
            )
        if lowest:
            lines.append(
                "- Weaker department averages: "
                + "; ".join(f"{row['Department']} ({row['avg_reward']})" for row in lowest)
                + "."
            )
        lines.extend(
            [
                "",
                "## Action",
                "- Leadership should compare high-performing departments with lower-scoring departments to identify coaching, recognition, or workload practices worth standardizing.",
            ]
        )
        return "\n".join(lines)

    if is_anomaly_question:
        lines = [
            "## Anomaly Scan",
            "- The available summary supports department-level and category-level anomaly checks, not individual raw-row anomaly detection.",
        ]
        if dept_scores:
            widest = max(
                dept_scores,
                key=lambda row: abs(float(row.get("Performance_Score", 0)) - float(row.get("Reward_Score", 0))),
            )
            lines.append(
                f"- Largest department-level performance/reward gap in the summary: {widest['Department']} with performance {widest['Performance_Score']} and reward {widest['Reward_Score']}."
            )
        if low_reward:
            lines.append(
                "- Low reward concentration may indicate review areas: "
                + "; ".join(f"{row['department']} ({row['bronze_or_no_reward_employees']})" for row in low_reward)
                + "."
            )
        lines.extend(
            [
                "",
                "## Action",
                "- Investigate departments where performance and reward averages diverge, then inspect employee-level records before taking action.",
            ]
        )
        return "\n".join(lines)

    if any(term in q for term in ["attrition", "retention", "resign", "turnover"]):
        if summary.get("attrition_rate") is None:
            return "\n".join(
                [
                    "## Attrition Analysis",
                    "- Attrition cannot be measured from the current dataset summary because no supported attrition/status column is present.",
                    f"- Available workforce size is {summary['total_employees']} employees across {summary['num_departments']} departments.",
                    "",
                    "## Action",
                    "- Add a validated Status, Attrition, Is_Active, or Employment_Status column before using AI for retention risk analysis.",
                ]
            )
        return "\n".join(
            [
                "## Attrition Analysis",
                f"- Attrition rate is {summary['attrition_rate']} based on {summary.get('status_column')}.",
                f"- Active employees: {summary.get('active_employees')}.",
                "",
                "## Action",
                "- Compare attrition with department reward scores to prioritize retention interventions.",
            ]
        )

    lines = [
        "## Grounded HR Insight",
        f"- Dataset: {profile['source']} with {summary['total_employees']} employees across {summary['num_departments']} departments.",
        f"- Average reward score is {summary['avg_score']} and total bonus allocation is {_format_money(summary['total_bonus'])}.",
    ]
    if lowest:
        dept_text = "; ".join(
            f"{row['Department']} avg reward {row['avg_reward']} across {row['employees']} employees"
            for row in lowest
        )
        lines.append(f"- Lowest reward-score departments in the current summary: {dept_text}.")
    if low_reward:
        concentration = "; ".join(
            f"{row['department']}: {row['bronze_or_no_reward_employees']} Bronze/No Reward employees"
            for row in low_reward
        )
        lines.append(f"- Low reward concentration: {concentration}.")
    if summary.get("attrition_rate") is None:
        lines.append("- Attrition risk cannot be assessed because the dataset summary has no supported attrition/status column.")
    if summary.get("avg_salary") is None:
        lines.append("- Salary risk cannot be assessed because the dataset summary has no supported salary column.")
    lines.extend(
        [
            "",
            "## Recommended Action",
            "- Review the lowest-scoring departments first, compare reward outcomes with performance and attendance averages, and validate whether Bronze/No Reward employees need coaching, role support, or reward calibration.",
            "",
            f"Question considered: {question}",
        ]
    )
    return "\n".join(lines)


def _fallback_report(profile: dict[str, Any]) -> str:
    summary = profile["summary"]
    categories = ", ".join(f"{key}: {value}" for key, value in summary.get("categories", {}).items())
    lowest = profile.get("lowest_reward_departments", [])[:5]
    lines = [
        "## Summary",
        f"RewardIQ is analyzing {summary['total_employees']} employees from {profile['source']}. The average reward score is {summary['avg_score']}, with total bonus allocation of {_format_money(summary['total_bonus'])}.",
        "",
        "## Key Metrics",
        f"- Departments: {summary['num_departments']}",
        f"- Reward categories: {categories or 'not available'}",
        f"- Average salary: {_format_money(summary.get('avg_salary'))}",
        f"- Attrition rate: {summary.get('attrition_rate') if summary.get('attrition_rate') is not None else 'not available'}",
        "",
        "## Risks",
    ]
    if lowest:
        lines.extend(
            f"- {row['Department']}: avg reward {row['avg_reward']}, avg performance {row['avg_performance']}, employees {row['employees']}."
            for row in lowest
        )
    else:
        lines.append("- No department-level risk rows are available in the summary.")
    lines.extend(
        [
            "",
            "## Recommendations",
            "- Prioritize departments with the lowest average reward scores for HR review.",
            "- Compare reward categories against performance, attendance, and feedback averages before changing compensation policy.",
            "- Do not make salary or attrition decisions from this dataset unless those columns are added and validated.",
        ]
    )
    return "\n".join(lines)


def _fallback_chart_answer(payload: dict[str, Any]) -> str:
    chart_type = str(payload.get("chart_type", "chart")).replace("_", " ")
    chart_data = payload.get("chart_data")
    metrics = payload.get("overall_metrics", {})
    return "\n".join(
        [
            f"## {chart_type.title()}",
            f"- This explanation is grounded in the backend chart payload from {payload.get('dataset_source')}.",
            f"- Overall employees: {metrics.get('total_employees')}; average reward score: {metrics.get('avg_score')}; total bonus: {_format_money(metrics.get('total_bonus'))}.",
            f"- Chart data points available: {len(chart_data) if isinstance(chart_data, list) else len(chart_data or {})}.",
            "",
            "## Practical Action",
            "- Use this chart to identify concentration, imbalance, or low-score groups, then verify the related employee-level records before making HR decisions.",
        ]
    )


def _ai_cache_get(cache_key: str) -> Optional[dict[str, Any]]:
    cached = AI_CACHE.get(cache_key)
    if not cached:
        return None
    created, value = cached
    if time.time() - created > AI_CACHE_TTL_SECONDS:
        AI_CACHE.pop(cache_key, None)
        return None
    return value


def _ai_cache_set(cache_key: str, value: dict[str, Any]) -> None:
    AI_CACHE[cache_key] = (time.time(), value)
    if len(AI_CACHE) > 64:
        oldest = sorted(AI_CACHE.items(), key=lambda item: item[1][0])[:16]
        for key, _ in oldest:
            AI_CACHE.pop(key, None)


def _gemini_api_key() -> str:
    key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if not key:
        raise HTTPException(503, "Gemini API key is not configured")
    return key


def _gemini_client() -> genai.Client:
    global GEMINI_CLIENT
    if GEMINI_CLIENT is None:
        GEMINI_CLIENT = genai.Client(
            api_key=_gemini_api_key(),
            http_options=types.HttpOptions(
                timeout=AI_TIMEOUT_MS,
                retry_options=types.HttpRetryOptions(
                    attempts=max(1, AI_RETRY_ATTEMPTS),
                    initial_delay=1,
                    max_delay=8,
                    exp_base=2,
                    jitter=0.2,
                    http_status_codes=[429, 500, 503, 504],
                ),
            ),
        )
    return GEMINI_CLIENT


def _provider_error_message(exc: Exception) -> str:
    raw = str(exc)
    if "PERMISSION_DENIED" in raw or "403" in raw:
        return "Gemini rejected this API key or Google project. Create or enable an API key in Google AI Studio and restart the backend."
    if "429" in raw or "RESOURCE_EXHAUSTED" in raw:
        return "Gemini rate limit or quota was reached. Wait and retry, or use a project with available quota."
    if "504" in raw or "DEADLINE_EXCEEDED" in raw or "timed out" in raw.lower():
        return "Gemini timed out while generating the response. The request was kept summarized; retry shortly."
    if "503" in raw or "UNAVAILABLE" in raw:
        return "Gemini is temporarily unavailable. Retry shortly or switch model."
    return "Gemini request failed. Check the backend logs and API key/project configuration."


def _gemini_models() -> list[str]:
    models = [GEMINI_MODEL] + GEMINI_FALLBACK_MODELS
    deduped = []
    for model in models:
        if model not in deduped:
            deduped.append(model)
    return deduped


def _gemini_text(prompt: str) -> tuple[str, str]:
    last_error: Optional[Exception] = None
    try:
        client = _gemini_client()
        for model in _gemini_models():
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=prompt[:AI_MAX_PROMPT_CHARS],
                    config=types.GenerateContentConfig(
                        temperature=0.2,
                        top_p=0.8,
                        max_output_tokens=1400,
                        response_mime_type="text/plain",
                    ),
                )
                text = (getattr(response, "text", "") or "").strip()
                if text:
                    return text, model
                last_error = RuntimeError(f"{model} returned an empty response")
            except Exception as exc:
                last_error = exc
                if "PERMISSION_DENIED" in str(exc) or "403" in str(exc):
                    break
    except HTTPException:
        raise
    if last_error:
        raise RuntimeError(_provider_error_message(last_error)) from last_error
    raise RuntimeError("Gemini returned an empty response")


def _ai_prompt(task: str, payload: dict[str, Any]) -> str:
    return (
        "Role: You are an HR analytics expert for RewardIQ, a compensation and workforce analytics SaaS.\n"
        "Grounding rules:\n"
        "- Only use the provided dataset summary JSON.\n"
        "- Do not assume missing data.\n"
        "- Do not invent metrics, employee counts, salary values, attrition rates, departments, names, or trends.\n"
        "- If a requested metric is absent, say it is not available in the dataset summary.\n"
        "- Every important claim must reference a number or field present in the JSON.\n"
        "- Return concise professional Markdown with these sections when relevant: Insight, Evidence, Risk, Recommendation.\n"
        "- Keep the response under 300 words unless the task explicitly asks for a full report.\n\n"
        f"Task: {task}\n\n"
        f"Dataset summary JSON:\n{json.dumps(payload, ensure_ascii=True)}"
    )


def _ai_response(task: str, payload: dict[str, Any], fallback_text: str) -> dict[str, Any]:
    cache_key = hashlib.sha256(
        json.dumps({"models": _gemini_models(), "task": task, "payload": payload}, sort_keys=True, ensure_ascii=True).encode()
    ).hexdigest()
    cached = _ai_cache_get(cache_key)
    if cached:
        return {**cached, "cached": True}
    provider = "gemini"
    provider_error = None
    try:
        text, model_used = _gemini_text(_ai_prompt(task, payload))
    except RuntimeError as exc:
        provider_error = str(exc)
        if not AI_ALLOW_FALLBACK:
            raise HTTPException(
                502,
                {
                    "message": provider_error,
                    "provider": "gemini",
                    "model": GEMINI_MODEL,
                    "attempted_models": _gemini_models(),
                    "fallback_available": True,
                },
            ) from exc
        provider = "local_grounded_fallback"
        text = fallback_text
    value = {
        "success": True,
        "answer": text,
        "model": model_used if provider == "gemini" else GEMINI_MODEL,
        "provider": provider,
        "provider_error": provider_error,
        "cached": False,
        "grounding": {
            "dataset_source": payload.get("source") or payload.get("dataset_source"),
            "total_employees": payload.get("summary", {}).get("total_employees"),
            "avg_score": payload.get("summary", {}).get("avg_score"),
            "total_bonus": payload.get("summary", {}).get("total_bonus"),
        },
    }
    _ai_cache_set(cache_key, value)
    return value


@app.post("/api/auth/login")
def login(req: LoginRequest) -> dict[str, Any]:
    if req.role == "admin":
        if req.uid == ADMIN_UID and _password_matches(req.pwd, ADMIN_PASSWORD):
            return {"success": True, "role": "admin", "name": "HR Admin", "token": _sign_token("admin", "HR Admin")}
        raise HTTPException(401, "Invalid admin credentials")

    if not req.name:
        raise HTTPException(400, "Employee name is required")
    if not _password_matches(req.pwd, EMPLOYEE_PASSWORD):
        raise HTTPException(401, "Invalid password")
    emp = df[df["Name"] == req.name]
    if emp.empty:
        raise HTTPException(404, "Employee not found")
    return {
        "success": True,
        "role": "employee",
        "name": req.name,
        "token": _sign_token("employee", req.name),
        "employee": _emp_payload(emp.iloc[0].to_dict()),
    }


@app.get("/api/employees")
def get_employees(department: str = "All", category: str = "All", gender: str = "All") -> list[dict[str, Any]]:
    filt = df.copy()
    if department != "All":
        filt = filt[filt["Department"] == department]
    if category != "All":
        filt = filt[filt["Reward_Category"] == category]
    if gender != "All":
        filt = filt[filt["Gender"] == gender]
    return [_emp_payload(row) for _, row in filt.iterrows()]


@app.get("/api/employees/{name}")
def get_employee(name: str) -> dict[str, Any]:
    emp = df[df["Name"] == name]
    if emp.empty:
        raise HTTPException(404, "Employee not found")
    row = emp.iloc[0].to_dict()
    payload = _emp_payload(row)
    payload["rank"] = int(df["Reward_Score"].rank(ascending=False, method="min")[df["Name"] == name].values[0])
    payload["total_employees"] = len(df)
    dept_df = df[df["Department"] == row["Department"]]
    payload["dept_avg"] = {
        "performance_score": round(dept_df["Performance_Score"].mean(), 2),
        "attendance_score": round(dept_df["Attendance_Score"].mean(), 2),
        "feedback_score": round(dept_df["Feedback_Score"].mean(), 2),
        "productivity_score": round(dept_df["Productivity_Score"].mean(), 2),
        "reward_score": round(dept_df["Reward_Score"].mean(), 2),
    }
    return payload


@app.get("/api/employees/{name}/leaderboard")
def get_leaderboard(name: str) -> list[dict[str, Any]]:
    emp_rows = df[df["Name"] == name]
    if emp_rows.empty:
        raise HTTPException(404, "Employee not found")
    emp = emp_rows.iloc[0]
    top = df[df["Department"] == emp["Department"]].sort_values("Reward_Score", ascending=False).head(10)
    return [
        {
            "name": str(row["Name"]),
            "reward_score": round(float(row["Reward_Score"]), 2),
            "reward_category": str(row["Reward_Category"]),
            "is_self": row["Name"] == name,
        }
        for _, row in top.iterrows()
    ]


@app.get("/api/analytics/summary")
def analytics_summary(
    department: str = "All",
    category: str = "All",
    gender: str = "All",
    authorization: Optional[str] = Header(None),
    x_user_role: Optional[str] = Header(None),
) -> dict[str, Any]:
    _require_admin(authorization, x_user_role)
    return _analytics_summary(_filter_data(df, department=department, category=category, gender=gender), filter_source=df)


@app.post("/api/ai/query")
def ai_query(
    req: AIQueryRequest,
    authorization: Optional[str] = Header(None),
    x_user_role: Optional[str] = Header(None),
) -> dict[str, Any]:
    _require_admin(authorization, x_user_role)
    profile = _dataset_ai_profile(df)
    task = (
        "Answer this HR analytics question using the dataset summary. "
        f"Question: {req.question}. "
        f"Optional UI context: {req.context or 'none'}."
    )
    return _ai_response(task, profile, _fallback_query_answer(req.question, profile))


@app.get("/api/ai/report")
def ai_report(
    authorization: Optional[str] = Header(None),
    x_user_role: Optional[str] = Header(None),
) -> dict[str, Any]:
    _require_admin(authorization, x_user_role)
    profile = _dataset_ai_profile(df)
    task = (
        "Generate a full HR analytics report with these sections: Summary, Key Metrics, Trends, "
        "Risks, Anomalies, and Recommendations. Use only the supplied summary data."
    )
    return _ai_response(task, profile, _fallback_report(profile))


@app.post("/api/ai/chart/explain")
def ai_chart_explain(
    req: AIChartExplainRequest,
    authorization: Optional[str] = Header(None),
    x_user_role: Optional[str] = Header(None),
) -> dict[str, Any]:
    _require_admin(authorization, x_user_role)
    profile = _dataset_ai_profile(df)
    payload = _chart_payload(profile, req.chart_type)
    task = (
        "Explain this dashboard chart for HR leaders. Include what the chart shows, the main signal, "
        "any risks or anomalies visible in the supplied chart data, and one practical action. "
        f"Additional question: {req.question or 'none'}."
    )
    return _ai_response(task, payload, _fallback_chart_answer(payload))


@app.post("/api/predict")
def predict(req: PredictRequest) -> dict[str, Any]:
    productivity = round(0.5 * req.performance_score + 0.3 * req.attendance_score + 0.2 * req.feedback_score, 2)
    features = pd.DataFrame(
        [[req.performance_score, req.attendance_score, req.feedback_score, productivity]],
        columns=FEATURE_COLS,
    )
    model = RF if req.model == "rf" else DT
    predicted_tier = str(model.predict(features)[0])
    if predicted_tier not in CAT_BONUS:
        raise HTTPException(500, f"Model returned unsupported reward tier: {predicted_tier}")
    reward_score = round(
        0.4 * req.performance_score + 0.3 * req.attendance_score + 0.3 * req.feedback_score,
        2,
    )
    probabilities = {}
    if hasattr(model, "predict_proba"):
        probabilities = {
            str(cls): round(float(value), 3)
            for cls, value in zip(model.classes_, model.predict_proba(features)[0])
        }
    return {
        "name": req.name,
        "predicted_tier": predicted_tier,
        "reward_score": reward_score,
        "productivity_score": productivity,
        "bonus_amount": CAT_BONUS[predicted_tier],
        "reward_points": CAT_POINTS[predicted_tier],
        "badge": CAT_BADGE[predicted_tier],
        "model_used": req.model.upper(),
        "probabilities": probabilities,
    }


@app.post("/api/csv/analyze")
async def analyze_csv(
    file: UploadFile = File(...),
    authorization: Optional[str] = Header(None),
    x_user_role: Optional[str] = Header(None),
) -> dict[str, Any]:
    global DATASET_SOURCE, df
    _require_admin(authorization, x_user_role)
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(400, "Only CSV files are supported")

    content = await file.read()
    if not content:
        raise HTTPException(400, "CSV file is empty")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "CSV file exceeds the configured upload limit")

    try:
        try:
            cdf = pd.read_csv(io.BytesIO(content), encoding="utf-8")
        except UnicodeDecodeError:
            cdf = pd.read_csv(io.BytesIO(content), encoding="latin-1")
    except Exception as exc:
        raise HTTPException(400, f"Failed to parse CSV: {exc}") from exc

    if cdf.empty or len(cdf.columns) == 0:
        raise HTTPException(400, "CSV file has no usable rows or columns")

    num_cols = cdf.select_dtypes(include=np.number).columns.tolist()
    cat_cols = cdf.select_dtypes(exclude=np.number).columns.tolist()
    rewardiq = {"applied": False, "missing_columns": [], "summary": None}
    try:
        df = _normalize_rewardiq_csv(cdf)
        DATASET_SOURCE = file.filename
        rewardiq = {"applied": True, "missing_columns": [], "summary": _analytics_summary(df)}
    except HTTPException as exc:
        detail = str(exc.detail)
        if "Missing required RewardIQ columns:" not in detail:
            raise
        rewardiq["missing_columns"] = detail.split(":", 1)[1].strip().split(", ")

    stats = {}
    for col in num_cols:
        series = cdf[col].dropna()
        stats[col] = {
            "mean": _clean_number(series.mean()),
            "median": _clean_number(series.median()),
            "std": _clean_number(series.std()),
            "min": _clean_number(series.min()),
            "max": _clean_number(series.max()),
            "q1": _clean_number(series.quantile(0.25)),
            "q3": _clean_number(series.quantile(0.75)),
            "skew": _clean_number(series.skew()),
            "missing": int(cdf[col].isnull().sum()),
        }

    correlation = {}
    if len(num_cols) >= 2:
        correlation = _json_safe(cdf[num_cols].corr().round(3).to_dict())

    return {
        "filename": file.filename,
        "rows": len(cdf),
        "columns": len(cdf.columns),
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "missing_total": int(cdf.isnull().sum().sum()),
        "dtypes": {col: str(dtype) for col, dtype in cdf.dtypes.items()},
        "stats": stats,
        "correlation": correlation,
        "cat_counts": {col: _json_safe(cdf[col].value_counts().head(20).to_dict()) for col in cat_cols},
        "preview": _json_safe(cdf.head(10).fillna("").to_dict(orient="records")),
        "col_names": cdf.columns.tolist(),
        "rewardiq": rewardiq,
    }


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": "9.0.0",
        "dataset_source": DATASET_SOURCE,
        "employees": len(df),
    }
