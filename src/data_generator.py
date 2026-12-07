"""
Raw Dataset Generator for Personalized Course Recommendation Application.

Generates realistic university student profiles, course catalog (with prerequisite DAG),
and enrollment/performance records — intentionally injecting realistic data quality issues
(nulls, exact & partial duplicates, outliers, inconsistent casing, whitespace, and typos)
so the Data Mining cleaning & preparation pipeline starts from genuinely uncleaned raw data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# Seed for reproducibility
RANDOM_SEED = 42

# Realistic 30-course university CS / Data Science / AI / Software / Security / Cloud curriculum
COURSE_CATALOG: List[Dict] = [
    # Core CS & Math Foundations
    {
        "course_id": "CS101",
        "course_name": "Introduction to Programming (Python)",
        "track": "Core CS",
        "difficulty": "Beginner",
        "credits": 3,
        "prerequisites": [],
        "tags": "python,programming,logic,foundations",
        "weekly_hours": 5,
        "description": "Foundational programming concepts, control flow, functions, and data structures in Python.",
    },
    {
        "course_id": "CS102",
        "course_name": "Object-Oriented Programming",
        "track": "Software Engineering",
        "difficulty": "Beginner",
        "credits": 3,
        "prerequisites": ["CS101"],
        "tags": "oop,java,python,design,software",
        "weekly_hours": 6,
        "description": "Classes, inheritance, polymorphism, encapsulation, and modular software design.",
    },
    {
        "course_id": "MATH101",
        "course_name": "Discrete Mathematics",
        "track": "Core CS",
        "difficulty": "Beginner",
        "credits": 3,
        "prerequisites": [],
        "tags": "logic,sets,graphs,combinatorics,math",
        "weekly_hours": 5,
        "description": "Propositional logic, set theory, relations, graph theory, and proof techniques.",
    },
    {
        "course_id": "MATH201",
        "course_name": "Linear Algebra for Computing",
        "track": "AI & Data Science",
        "difficulty": "Intermediate",
        "credits": 3,
        "prerequisites": ["MATH101"],
        "tags": "matrices,vectors,eigenvalues,math,ml",
        "weekly_hours": 6,
        "description": "Vector spaces, matrix decompositions, eigenvalues, and applications in machine learning.",
    },
    {
        "course_id": "STAT201",
        "course_name": "Probability & Statistics",
        "track": "AI & Data Science",
        "difficulty": "Intermediate",
        "credits": 3,
        "prerequisites": ["MATH101"],
        "tags": "probability,statistics,distributions,hypothesis,data",
        "weekly_hours": 6,
        "description": "Probability distributions, statistical inference, regression, and experimental design.",
    },
    {
        "course_id": "CS201",
        "course_name": "Data Structures & Algorithms",
        "track": "Core CS",
        "difficulty": "Intermediate",
        "credits": 4,
        "prerequisites": ["CS102", "MATH101"],
        "tags": "algorithms,trees,graphs,complexity,coding",
        "weekly_hours": 8,
        "description": "Trees, heaps, graphs, sorting, dynamic programming, and asymptotic complexity.",
    },
    {
        "course_id": "CS202",
        "course_name": "Database Management Systems",
        "track": "Data & Systems",
        "difficulty": "Intermediate",
        "credits": 3,
        "prerequisites": ["CS102"],
        "tags": "sql,relational,normalization,indexing,databases",
        "weekly_hours": 6,
        "description": "Relational modeling, SQL querying, normalization, transactions, and query optimization.",
    },
    {
        "course_id": "CS203",
        "course_name": "Computer Networks",
        "track": "Cybersecurity & Networks",
        "difficulty": "Intermediate",
        "credits": 3,
        "prerequisites": ["CS101"],
        "tags": "tcpip,routing,protocols,networking,security",
        "weekly_hours": 6,
        "description": "OSI & TCP/IP models, routing protocols, socket programming, and network diagnostics.",
    },
    {
        "course_id": "CS204",
        "course_name": "Operating Systems",
        "track": "Data & Systems",
        "difficulty": "Intermediate",
        "credits": 4,
        "prerequisites": ["CS201"],
        "tags": "processes,threads,memory,linux,concurrency",
        "weekly_hours": 7,
        "description": "Process scheduling, concurrency, deadlocks, virtual memory, and file systems.",
    },
    # AI & Data Science Track
    {
        "course_id": "DS210",
        "course_name": "Data Wrangling & Exploratory Analysis",
        "track": "AI & Data Science",
        "difficulty": "Beginner",
        "credits": 3,
        "prerequisites": ["CS101"],
        "tags": "pandas,cleaning,eda,visualization,python",
        "weekly_hours": 5,
        "description": "Data cleaning, feature preparation, exploratory visuals, and storytelling with Python.",
    },
    {
        "course_id": "DS301",
        "course_name": "Data Mining & Pattern Discovery",
        "track": "AI & Data Science",
        "difficulty": "Intermediate",
        "credits": 3,
        "prerequisites": ["CS202", "STAT201", "DS210"],
        "tags": "apriori,fpgrowth,clustering,mining,patterns",
        "weekly_hours": 7,
        "description": "Association rule mining, frequent itemsets, clustering, anomaly detection, and mining pipelines.",
    },
    {
        "course_id": "AI301",
        "course_name": "Machine Learning Foundations",
        "track": "AI & Data Science",
        "difficulty": "Intermediate",
        "credits": 4,
        "prerequisites": ["CS201", "MATH201", "STAT201"],
        "tags": "regression,classification,svm,trees,scikit-learn",
        "weekly_hours": 8,
        "description": "Supervised and unsupervised learning, model validation, regularization, and ensemble methods.",
    },
    {
        "course_id": "AI302",
        "course_name": "Recommender Systems & Personalization",
        "track": "AI & Data Science",
        "difficulty": "Advanced",
        "credits": 3,
        "prerequisites": ["DS301", "AI301"],
        "tags": "collaborative filtering,svd,recommendations,ranking",
        "weekly_hours": 7,
        "description": "Collaborative filtering, matrix factorization, association-based and hybrid recommenders.",
    },
    {
        "course_id": "AI401",
        "course_name": "Deep Learning & Neural Networks",
        "track": "AI & Data Science",
        "difficulty": "Advanced",
        "credits": 4,
        "prerequisites": ["AI301", "MATH201"],
        "tags": "neural networks,pytorch,cnn,transformers,dl",
        "weekly_hours": 9,
        "description": "Backpropagation, CNNs, sequence models, attention mechanisms, and regularization.",
    },
    {
        "course_id": "AI402",
        "course_name": "Natural Language Processing",
        "track": "AI & Data Science",
        "difficulty": "Advanced",
        "credits": 3,
        "prerequisites": ["AI401"],
        "tags": "nlp,embeddings,llms,text,transformers",
        "weekly_hours": 8,
        "description": "Text representation, sequence tagging, language models, and modern transformer applications.",
    },
    {
        "course_id": "AI403",
        "course_name": "Computer Vision",
        "track": "AI & Data Science",
        "difficulty": "Advanced",
        "credits": 3,
        "prerequisites": ["AI401"],
        "tags": "vision,cnn,detection,segmentation,opencv",
        "weekly_hours": 8,
        "description": "Image features, convolutional architectures, object detection, and visual understanding.",
    },
    {
        "course_id": "DS302",
        "course_name": "Big Data Analytics & Spark",
        "track": "Data & Systems",
        "difficulty": "Advanced",
        "credits": 3,
        "prerequisites": ["CS202", "DS301"],
        "tags": "spark,distributed,etl,bigdata,streaming",
        "weekly_hours": 7,
        "description": "Distributed data processing, MapReduce, PySpark pipelines, and scalable analytics.",
    },
    # Software Engineering & Web/Cloud Track
    {
        "course_id": "SE210",
        "course_name": "Web Application Development",
        "track": "Software Engineering",
        "difficulty": "Beginner",
        "credits": 3,
        "prerequisites": ["CS101"],
        "tags": "html,css,javascript,flask,apis,web",
        "weekly_hours": 6,
        "description": "Full-stack web fundamentals, RESTful APIs, frontend interactivity, and backend routing.",
    },
    {
        "course_id": "SE301",
        "course_name": "Software Engineering & Design Patterns",
        "track": "Software Engineering",
        "difficulty": "Intermediate",
        "credits": 3,
        "prerequisites": ["CS102", "CS201"],
        "tags": "architecture,patterns,testing,agile,git",
        "weekly_hours": 6,
        "description": "SOLID principles, GoF design patterns, automated testing, and agile team workflows.",
    },
    {
        "course_id": "SE302",
        "course_name": "Mobile Application Development",
        "track": "Software Engineering",
        "difficulty": "Intermediate",
        "credits": 3,
        "prerequisites": ["CS102", "SE210"],
        "tags": "mobile,flutter,react native,ui,apps",
        "weekly_hours": 7,
        "description": "Cross-platform mobile UI, state management, local persistence, and API integration.",
    },
    {
        "course_id": "SE401",
        "course_name": "Software Testing & Quality Assurance",
        "track": "Software Engineering",
        "difficulty": "Intermediate",
        "credits": 3,
        "prerequisites": ["SE301"],
        "tags": "qa,unit testing,ci,coverage,automation",
        "weekly_hours": 5,
        "description": "Test-driven development, integration testing, mocking, and CI quality gates.",
    },
    {
        "course_id": "CLD301",
        "course_name": "Cloud Computing & Microservices",
        "track": "Cloud & DevOps",
        "difficulty": "Intermediate",
        "credits": 3,
        "prerequisites": ["CS203", "CS204", "SE210"],
        "tags": "aws,docker,kubernetes,microservices,cloud",
        "weekly_hours": 7,
        "description": "Virtualization, containers, orchestration, serverless APIs, and cloud-native architecture.",
    },
    {
        "course_id": "CLD401",
        "course_name": "DevOps & MLOps Engineering",
        "track": "Cloud & DevOps",
        "difficulty": "Advanced",
        "credits": 3,
        "prerequisites": ["CLD301", "SE301"],
        "tags": "cicd,terraform,monitoring,mlops,containers",
        "weekly_hours": 7,
        "description": "CI/CD automation, infrastructure as code, observability, and model deployment pipelines.",
    },
    # Cybersecurity & Networks Track
    {
        "course_id": "SEC210",
        "course_name": "Introduction to Cybersecurity",
        "track": "Cybersecurity & Networks",
        "difficulty": "Beginner",
        "credits": 3,
        "prerequisites": ["CS101"],
        "tags": "security,threats,cia,hygiene,cyber",
        "weekly_hours": 5,
        "description": "Threat landscape, authentication, access control, and security risk fundamentals.",
    },
    {
        "course_id": "SEC301",
        "course_name": "Applied Cryptography",
        "track": "Cybersecurity & Networks",
        "difficulty": "Intermediate",
        "credits": 3,
        "prerequisites": ["MATH101", "SEC210"],
        "tags": "encryption,rsa,aes,hashing,pki",
        "weekly_hours": 6,
        "description": "Symmetric and asymmetric ciphers, hash functions, digital signatures, and TLS.",
    },
    {
        "course_id": "SEC302",
        "course_name": "Network Security & Ethical Hacking",
        "track": "Cybersecurity & Networks",
        "difficulty": "Intermediate",
        "credits": 3,
        "prerequisites": ["CS203", "SEC210"],
        "tags": "pentesting,firewalls,ids,vulnerabilities,kali",
        "weekly_hours": 7,
        "description": "Vulnerability scanning, penetration testing methodology, firewalls, and intrusion detection.",
    },
    {
        "course_id": "SEC401",
        "course_name": "Digital Forensics & Incident Response",
        "track": "Cybersecurity & Networks",
        "difficulty": "Advanced",
        "credits": 3,
        "prerequisites": ["CS204", "SEC302"],
        "tags": "forensics,incident,malware,logs,soc",
        "weekly_hours": 7,
        "description": "Disk and memory forensics, log analysis, malware triage, and incident containment.",
    },
    # Specialized & Capstone Courses
    {
        "course_id": "HCI210",
        "course_name": "Human-Computer Interaction & UX",
        "track": "Software Engineering",
        "difficulty": "Beginner",
        "credits": 3,
        "prerequisites": ["SE210"],
        "tags": "ux,ui,usability,prototyping,design",
        "weekly_hours": 5,
        "description": "User-centered design, wireframing, usability testing, and accessible interfaces.",
    },
    {
        "course_id": "IOT301",
        "course_name": "Embedded Systems & IoT",
        "track": "Data & Systems",
        "difficulty": "Intermediate",
        "credits": 3,
        "prerequisites": ["CS101", "CS203"],
        "tags": "iot,sensors,microcontrollers,mqtt,embedded",
        "weekly_hours": 6,
        "description": "Microcontroller programming, sensor networks, MQTT telemetry, and edge computing.",
    },
    {
        "course_id": "CAP490",
        "course_name": "Senior Capstone Project",
        "track": "Core CS",
        "difficulty": "Advanced",
        "credits": 4,
        "prerequisites": ["CS201", "SE301"],
        "tags": "capstone,teamwork,research,system,project",
        "weekly_hours": 10,
        "description": "End-to-end team software or AI research project from proposal to production demo.",
    },
]

TRACK_CHOICES = [
    "AI & Data Science",
    "Software Engineering",
    "Cybersecurity & Networks",
    "Cloud & DevOps",
    "Data & Systems",
]

LEARNING_STYLES = ["Visual", "Hands-On", "Reading/Theory", "Collaborative"]


def _score_to_letter(score: float) -> str:
    if score >= 93:
        return "A"
    if score >= 90:
        return "A-"
    if score >= 87:
        return "B+"
    if score >= 83:
        return "B"
    if score >= 80:
        return "B-"
    if score >= 75:
        return "C+"
    if score >= 70:
        return "C"
    if score >= 60:
        return "D"
    return "F"


def _can_take(course: Dict, completed: set) -> bool:
    return all(p in completed for p in course["prerequisites"])


def generate_raw_datasets(
    output_dir: str | Path = "data/raw",
    n_students: int = 650,
    seed: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Generate dirty raw CSVs:
      - courses_raw.csv
      - students_raw.csv
      - enrollments_raw.csv
    Returns the three raw DataFrames after saving them to `output_dir`.
    """
    rng = np.random.default_rng(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Build clean base course catalog first for simulation
    course_rows = []
    for c in COURSE_CATALOG:
        course_rows.append(
            {
                "course_id": c["course_id"],
                "course_name": c["course_name"],
                "track": c["track"],
                "difficulty": c["difficulty"],
                "credits": c["credits"],
                "prerequisites": ";".join(c["prerequisites"]) if c["prerequisites"] else "None",
                "tags": c["tags"],
                "expected_weekly_hours": c["weekly_hours"],
                "description": c["description"],
            }
        )
    courses_clean = pd.DataFrame(course_rows)
    course_map = {c["course_id"]: c for c in COURSE_CATALOG}

    # 2. Simulate realistic student profiles and multi-semester course trajectories
    student_records = []
    enrollment_records = []

    for i in range(1, n_students + 1):
        sid = f"STU{i:04d}"
        primary_interest = rng.choice(TRACK_CHOICES, p=[0.34, 0.26, 0.16, 0.12, 0.12])
        secondary_interest = rng.choice([t for t in TRACK_CHOICES if t != primary_interest])
        interests = f"{primary_interest}; {secondary_interest}"

        semester_level = int(rng.integers(2, 10))  # Semesters 2..9 (supports advanced/capstone courses)
        base_ability = float(np.clip(rng.normal(3.15, 0.48), 1.8, 3.98))
        study_hours = float(np.clip(rng.normal(13 + (base_ability - 2.8) * 4, 4.2), 3.0, 35.0))
        video_comp = float(np.clip(rng.normal(68 + (base_ability - 2.8) * 14, 14.0), 20.0, 100.0))
        quiz_avg = float(np.clip(rng.normal(66 + (base_ability - 2.5) * 18, 10.0), 35.0, 99.0))
        forum_posts = int(np.clip(rng.poisson(4 + max(0, (study_hours - 10) * 0.4)), 0, 35))
        attendance = float(np.clip(rng.normal(76 + (base_ability - 2.8) * 10, 11.0), 35.0, 100.0))
        learning_style = str(rng.choice(LEARNING_STYLES, p=[0.32, 0.36, 0.16, 0.16]))

        # Simulate semester-by-semester enrollment honoring prerequisites + track affinity
        completed = set()
        attempted_grades = []
        target_courses = int(np.clip(semester_level * rng.uniform(1.8, 2.5), 2, 20))

        for sem_idx in range(1, semester_level):
            if len(completed) >= target_courses:
                break
            eligible = [
                c
                for c in COURSE_CATALOG
                if c["course_id"] not in completed and _can_take(c, completed)
            ]
            if not eligible:
                break

            # Weight courses by primary/secondary track + Core CS
            weights = []
            for c in eligible:
                w = 1.0
                if c["track"] == primary_interest:
                    w += 5.5
                elif c["track"] == secondary_interest:
                    w += 2.6
                elif c["track"] == "Core CS":
                    w += 2.2
                # Early semesters favor Beginner courses
                if sem_idx <= 2 and c["difficulty"] == "Beginner":
                    w += 2.5
                elif sem_idx >= 4 and c["difficulty"] == "Advanced":
                    w += 1.8
                weights.append(w)

            probs = np.array(weights, dtype=float)
            probs /= probs.sum()
            n_this_sem = min(len(eligible), int(rng.integers(2, 4)))
            chosen = rng.choice(eligible, size=n_this_sem, replace=False, p=probs)

            for c in chosen:
                diff_penalty = {"Beginner": 3.0, "Intermediate": 0.0, "Advanced": -4.0}[c["difficulty"]]
                track_bonus = 5.5 if c["track"] == primary_interest else (2.5 if c["track"] == secondary_interest else 0.0)
                eng_bonus = (video_comp - 70.0) * 0.12 + (study_hours - 14.0) * 0.35
                raw_score = (
                    56.0
                    + (base_ability - 2.0) * 17.0
                    + diff_penalty
                    + track_bonus
                    + eng_bonus
                    + rng.normal(0, 5.5)
                )
                grade_score = float(np.clip(round(raw_score, 1), 42.0, 99.5))

                # Determine completion status
                if grade_score < 55.0 and rng.random() < 0.35:
                    status = "Dropped"
                elif grade_score < 60.0:
                    status = "Failed"
                else:
                    status = "Completed"
                    completed.add(c["course_id"])

                attempted_grades.append(grade_score)
                sat = int(
                    np.clip(
                        round(
                            2.5
                            + (grade_score - 70.0) / 14.0
                            + (0.7 if c["track"] == primary_interest else 0.0)
                            + rng.normal(0, 0.55)
                        ),
                        1,
                        5,
                    )
                )
                time_spent = float(
                    np.clip(
                        round(c["weekly_hours"] * 12 * rng.uniform(0.75, 1.35) + (study_hours - 14) * 1.2, 1),
                        12.0,
                        160.0,
                    )
                )
                enrollment_records.append(
                    {
                        "student_id": sid,
                        "course_id": c["course_id"],
                        "semester": f"Sem-{sem_idx}",
                        "grade_score": grade_score,
                        "grade_letter": _score_to_letter(grade_score),
                        "satisfaction_rating": sat,
                        "completion_status": status,
                        "time_spent_hours": time_spent,
                    }
                )

        realized_gpa = (
            float(np.clip(round((np.mean(attempted_grades) - 50.0) / 12.2, 2), 1.2, 4.0))
            if attempted_grades
            else round(base_ability, 2)
        )

        student_records.append(
            {
                "student_id": sid,
                "semester_level": semester_level,
                "gpa": realized_gpa,
                "interests": interests,
                "study_hours_per_week": round(study_hours, 1),
                "video_completion_pct": round(video_comp, 1),
                "quiz_avg_score": round(quiz_avg, 1),
                "forum_posts": forum_posts,
                "attendance_rate": round(attendance, 1),
                "learning_style": learning_style,
            }
        )

    students_df = pd.DataFrame(student_records)
    enrollments_df = pd.DataFrame(enrollment_records)

    # =========================================================================
    # 3. INJECT REALISTIC DATA QUALITY DEFECTS (NOT CLEAN FROM THE BEGINNING)
    # =========================================================================
    # --- A) Courses Raw Defects ---
    courses_raw = courses_clean.copy()
    # Inconsistent casing & whitespace in track and difficulty
    courses_raw.loc[1, "track"] = "software engineering "
    courses_raw.loc[4, "track"] = "ai & data science"
    courses_raw.loc[10, "track"] = "AI & Data Science  "
    courses_raw.loc[23, "track"] = "cybersecurity & networks"
    courses_raw.loc[3, "difficulty"] = "intermediate"
    courses_raw.loc[13, "difficulty"] = "ADVANCED "
    # Missing descriptions / expected_weekly_hours
    courses_raw.loc[[5, 17], "description"] = np.nan
    courses_raw.loc[[8, 22], "expected_weekly_hours"] = np.nan
    # Inject 2 exact duplicate course rows
    courses_raw = pd.concat([courses_raw, courses_raw.iloc[[2, 11]]], ignore_index=True)

    # --- B) Students Raw Defects ---
    students_raw = students_df.copy()
    n_s = len(students_raw)

    # Inject Nulls (~4-7% across key columns)
    for col, frac in [
        ("gpa", 0.055),
        ("interests", 0.045),
        ("study_hours_per_week", 0.06),
        ("video_completion_pct", 0.05),
        ("quiz_avg_score", 0.055),
        ("attendance_rate", 0.045),
        ("learning_style", 0.05),
    ]:
        idx = rng.choice(n_s, size=max(1, int(n_s * frac)), replace=False)
        students_raw.loc[idx, col] = np.nan

    # Inject Outliers / Invalid domain values
    outlier_gpa_idx = rng.choice(n_s, size=10, replace=False)
    students_raw.loc[outlier_gpa_idx[:5], "gpa"] = rng.uniform(4.4, 6.2, size=5).round(2)
    students_raw.loc[outlier_gpa_idx[5:], "gpa"] = rng.uniform(-1.5, -0.1, size=5).round(2)

    outlier_hours_idx = rng.choice(n_s, size=12, replace=False)
    students_raw.loc[outlier_hours_idx[:6], "study_hours_per_week"] = rng.uniform(-12.0, -1.0, size=6).round(1)
    students_raw.loc[outlier_hours_idx[6:], "study_hours_per_week"] = rng.uniform(75.0, 130.0, size=6).round(1)

    outlier_vid_idx = rng.choice(n_s, size=8, replace=False)
    students_raw.loc[outlier_vid_idx[:4], "video_completion_pct"] = rng.uniform(112.0, 155.0, size=4).round(1)
    students_raw.loc[outlier_vid_idx[4:], "video_completion_pct"] = rng.uniform(-25.0, -2.0, size=4).round(1)

    # Inject Typos & Inconsistent Casing in learning_style and interests
    style_typo_map = {
        "Visual": ["visual", "Visual ", "Vsiual"],
        "Hands-On": ["hands-on", "Hands On", "Hands-On "],
        "Reading/Theory": ["reading/theory", "Reading / Theory"],
        "Collaborative": ["collaborative", "Collabrative"],
    }
    typo_candidates = students_raw[students_raw["learning_style"].notna()].sample(n=45, random_state=seed).index
    for idx in typo_candidates:
        orig = students_raw.loc[idx, "learning_style"]
        if orig in style_typo_map:
            students_raw.loc[idx, "learning_style"] = rng.choice(style_typo_map[orig])

    interest_candidates = students_raw[students_raw["interests"].notna()].sample(n=40, random_state=seed + 1).index
    for idx in interest_candidates:
        val = str(students_raw.loc[idx, "interests"])
        if rng.random() < 0.5:
            students_raw.loc[idx, "interests"] = val.lower().replace("ai & data science", "ai_ds")
        else:
            students_raw.loc[idx, "interests"] = "  " + val.replace(";", ",") + " "

    # Inject 18 exact duplicate student rows + 6 near-duplicate student rows (whitespace in ID)
    dup_students = students_raw.sample(n=18, random_state=seed + 2).copy()
    near_dup = students_raw.sample(n=6, random_state=seed + 3).copy()
    near_dup["student_id"] = near_dup["student_id"].astype(str) + " "
    students_raw = pd.concat([students_raw, dup_students, near_dup], ignore_index=True)

    # --- C) Enrollments Raw Defects ---
    enrollments_raw = enrollments_df.copy()
    n_e = len(enrollments_raw)

    # Inject nulls in grade_score (some recoverable from grade_letter!), grade_letter, satisfaction_rating, time_spent
    for col, frac in [
        ("grade_score", 0.05),
        ("grade_letter", 0.04),
        ("satisfaction_rating", 0.065),
        ("time_spent_hours", 0.045),
        ("completion_status", 0.025),
    ]:
        idx = rng.choice(n_e, size=max(1, int(n_e * frac)), replace=False)
        enrollments_raw.loc[idx, col] = np.nan

    # Inject invalid grade scores & ratings
    bad_grade_idx = rng.choice(n_e, size=18, replace=False)
    enrollments_raw.loc[bad_grade_idx[:9], "grade_score"] = rng.uniform(104.0, 130.0, size=9).round(1)
    enrollments_raw.loc[bad_grade_idx[9:], "grade_score"] = rng.uniform(-18.0, -1.0, size=9).round(1)

    bad_sat_idx = rng.choice(n_e, size=14, replace=False)
    enrollments_raw.loc[bad_sat_idx[:7], "satisfaction_rating"] = rng.integers(6, 10, size=7)
    enrollments_raw.loc[bad_sat_idx[7:], "satisfaction_rating"] = rng.integers(-2, 1, size=7)

    # Inconsistent completion_status strings
    status_variants = {
        "Completed": ["completed", "DONE", "Completed ", "pass"],
        "Failed": ["failed", "FAIL", "Failed "],
        "Dropped": ["dropped", "withdrawn", "Dropped "],
    }
    status_idx = enrollments_raw[enrollments_raw["completion_status"].notna()].sample(n=120, random_state=seed + 4).index
    for idx in status_idx:
        orig = enrollments_raw.loc[idx, "completion_status"]
        if orig in status_variants:
            enrollments_raw.loc[idx, "completion_status"] = rng.choice(status_variants[orig])

    # Inject 85 duplicate enrollment rows
    dup_enr = enrollments_raw.sample(n=85, random_state=seed + 5).copy()
    enrollments_raw = pd.concat([enrollments_raw, dup_enr], ignore_index=True)

    # Shuffle rows so duplicates aren't all sitting at the bottom
    courses_raw = courses_raw.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    students_raw = students_raw.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    enrollments_raw = enrollments_raw.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # Save raw files
    courses_raw.to_csv(out_path / "courses_raw.csv", index=False)
    students_raw.to_csv(out_path / "students_raw.csv", index=False)
    enrollments_raw.to_csv(out_path / "enrollments_raw.csv", index=False)

    manifest = {
        "courses_raw_rows": int(len(courses_raw)),
        "students_raw_rows": int(len(students_raw)),
        "enrollments_raw_rows": int(len(enrollments_raw)),
        "seed": seed,
    }
    (out_path / "raw_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return courses_raw, students_raw, enrollments_raw


if __name__ == "__main__":
    c, s, e = generate_raw_datasets()
    print(f"Generated raw datasets: courses={len(c)}, students={len(s)}, enrollments={len(e)}")
