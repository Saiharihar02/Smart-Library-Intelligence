from pathlib import Path
import sys

import random
from datetime import date, timedelta

import altair as alt
import joblib
import pandas as pd
import streamlit as st


# ---------------------------------------------------------
# Project paths and imports
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
SRC_DIR = BASE_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from seat_availability import (
    calculate_available_seats,
    occupancy_status,
    predict_study_area_seats,
    get_recommended_study_area,
)


st.set_page_config(
    page_title="Smart Library Occupancy & Resource Intelligence",
    page_icon="📚",
    layout="wide",
)

OCCUPANCY_MODEL_PATH = BASE_DIR / "models" / "occupancy_model.pkl"
OCCUPANCY_DATA_PATH = BASE_DIR / "data" / "occupancy_data.csv"


# ---------------------------------------------------------
# Book catalogue (sample data; replace with actual library data)
# ---------------------------------------------------------
BOOKS = [
    {"id": 1, "title": "Python Crash Course", "author": "Eric Matthes",
     "branch": "CSE", "course": "Python Programming", "semester": "1-2",
     "total": 10, "available": 6},
    {"id": 2, "title": "Introduction to Algorithms", "author": "Thomas H. Cormen",
     "branch": "CSE", "course": "Data Structures and Algorithms", "semester": "2-4",
     "total": 8, "available": 3},
    {"id": 3, "title": "Database System Concepts", "author": "Abraham Silberschatz",
     "branch": "CSE", "course": "Database Management Systems", "semester": "3-5",
     "total": 7, "available": 4},
    {"id": 4, "title": "Pattern Recognition and Machine Learning",
     "author": "Christopher Bishop", "branch": "CSE", "course": "Machine Learning",
     "semester": "5-8", "total": 5, "available": 2},
    {"id": 5, "title": "Computer Networking: A Top-Down Approach",
     "author": "James Kurose", "branch": "CSE", "course": "Computer Networks",
     "semester": "4-6", "total": 6, "available": 3},
    {"id": 6, "title": "Operating System Concepts", "author": "Abraham Silberschatz",
     "branch": "CSE", "course": "Operating Systems", "semester": "3-5",
     "total": 6, "available": 2},
    {"id": 7, "title": "Clean Code", "author": "Robert C. Martin",
     "branch": "IT", "course": "Software Engineering", "semester": "4-7",
     "total": 5, "available": 3},
    {"id": 8, "title": "Effective Java", "author": "Joshua Bloch",
     "branch": "IT", "course": "Java Programming", "semester": "2-5",
     "total": 6, "available": 4},
    {"id": 9, "title": "Digital Design", "author": "M. Morris Mano",
     "branch": "ECE", "course": "Digital Electronics", "semester": "2-4",
     "total": 7, "available": 4},
    {"id": 10, "title": "Microelectronic Circuits", "author": "Adel Sedra",
     "branch": "ECE", "course": "Electronic Circuits", "semester": "3-6",
     "total": 5, "available": 2},
    {"id": 11, "title": "Electric Machinery Fundamentals", "author": "Stephen Chapman",
     "branch": "EEE", "course": "Electrical Machines", "semester": "3-6",
     "total": 5, "available": 3},
    {"id": 12, "title": "Power System Analysis", "author": "Hadi Saadat",
     "branch": "EEE", "course": "Power Systems", "semester": "4-7",
     "total": 4, "available": 1},
    {"id": 13, "title": "Engineering Mechanics", "author": "R. C. Hibbeler",
     "branch": "Mechanical", "course": "Engineering Mechanics", "semester": "1-3",
     "total": 8, "available": 5},
    {"id": 14, "title": "Thermodynamics: An Engineering Approach",
     "author": "Yunus Cengel", "branch": "Mechanical", "course": "Thermodynamics",
     "semester": "3-5", "total": 6, "available": 2},
    {"id": 15, "title": "Surveying", "author": "B. C. Punmia",
     "branch": "Civil", "course": "Surveying", "semester": "2-4",
     "total": 6, "available": 4},
    {"id": 16, "title": "Design of Concrete Structures", "author": "M. S. Shetty",
     "branch": "Civil", "course": "Structural Engineering", "semester": "4-7",
     "total": 5, "available": 2},
    {"id": 17, "title": "Fundamentals of Chemical Engineering",
     "author": "David Himmelblau", "branch": "Chemical",
     "course": "Chemical Engineering", "semester": "2-6",
     "total": 5, "available": 3},
    {"id": 18, "title": "Engineering Mathematics", "author": "B. S. Grewal",
     "branch": "All Branches", "course": "Engineering Mathematics",
     "semester": "1-4", "total": 12, "available": 8},
    {"id": 19, "title": "Engineering Physics", "author": "H. K. Malik",
     "branch": "All Branches", "course": "Engineering Physics",
     "semester": "1-2", "total": 10, "available": 6},
    {"id": 20, "title": "Engineering Chemistry", "author": "Jain and Jain",
     "branch": "All Branches", "course": "Engineering Chemistry",
     "semester": "1-2", "total": 8, "available": 0},

    {"id": 21, "title": "Artificial Intelligence: A Modern Approach", "author": "Stuart Russell",
     "branch": "CSE", "course": "Artificial Intelligence", "semester": "5-8",
     "total": 8, "available": 5},

    {"id": 22, "title": "Data Science from Scratch", "author": "Joel Grus",
     "branch": "CSE", "course": "Data Science", "semester": "4-8",
     "total": 6, "available": 4},

    {"id": 23, "title": "Hands-On Machine Learning", "author": "Aurelien Geron",
     "branch": "CSE", "course": "Machine Learning", "semester": "5-8",
     "total": 7, "available": 3},

    {"id": 24, "title": "Deep Learning", "author": "Ian Goodfellow",
     "branch": "CSE", "course": "Deep Learning", "semester": "6-8",
     "total": 5, "available": 2},

    {"id": 25, "title": "Computer Organization and Design", "author": "David Patterson",
     "branch": "CSE", "course": "Computer Organization", "semester": "2-4",
     "total": 6, "available": 4},

    {"id": 26, "title": "Software Engineering", "author": "Ian Sommerville",
     "branch": "CSE", "course": "Software Engineering", "semester": "4-7",
     "total": 7, "available": 5},

    {"id": 27, "title": "Web Development with HTML, CSS and JavaScript", "author": "Jon Duckett",
     "branch": "CSE", "course": "Web Development", "semester": "2-5",
     "total": 6, "available": 3},

    {"id": 28, "title": "Computer Graphics", "author": "Donald Hearn",
     "branch": "CSE", "course": "Computer Graphics", "semester": "4-6",
     "total": 5, "available": 2},

    {"id": 29, "title": "Cloud Computing", "author": "Rajkumar Buyya",
     "branch": "CSE", "course": "Cloud Computing", "semester": "5-8",
     "total": 6, "available": 4},

    {"id": 30, "title": "Cyber Security", "author": "William Stallings",
     "branch": "CSE", "course": "Cyber Security", "semester": "4-8",
     "total": 7, "available": 3},

    {"id": 31, "title": "Computer Networks", "author": "Andrew S. Tanenbaum",
     "branch": "IT", "course": "Computer Networks", "semester": "3-6",
     "total": 6, "available": 4},

    {"id": 32, "title": "Data Structures Using C", "author": "Reema Thareja",
     "branch": "IT", "course": "Data Structures", "semester": "1-3",
     "total": 8, "available": 6},

    {"id": 33, "title": "Java: The Complete Reference", "author": "Herbert Schildt",
     "branch": "IT", "course": "Java Programming", "semester": "2-5",
     "total": 7, "available": 4},

    {"id": 34, "title": "Digital Electronics", "author": "M. Morris Mano",
     "branch": "ECE", "course": "Digital Electronics", "semester": "2-4",
     "total": 6, "available": 3},

    {"id": 35, "title": "Signals and Systems", "author": "Alan V. Oppenheim",
     "branch": "ECE", "course": "Signals and Systems", "semester": "3-5",
     "total": 5, "available": 2},

    {"id": 36, "title": "Electronic Devices and Circuit Theory", "author": "Robert Boylestad",
     "branch": "ECE", "course": "Electronic Circuits", "semester": "2-5",
     "total": 7, "available": 4},

    {"id": 37, "title": "Power System Engineering", "author": "D. P. Kothari",
     "branch": "EEE", "course": "Power Systems", "semester": "4-7",
     "total": 6, "available": 3},

    {"id": 38, "title": "Electrical Machines", "author": "P. S. Bimbhra",
     "branch": "EEE", "course": "Electrical Machines", "semester": "3-6",
     "total": 5, "available": 2},

    {"id": 39, "title": "Fluid Mechanics", "author": "Frank M. White",
     "branch": "Mechanical", "course": "Fluid Mechanics", "semester": "2-5",
     "total": 8, "available": 5},

    {"id": 40, "title": "Manufacturing Engineering and Technology", "author": "Serope Kalpakjian",
     "branch": "Mechanical", "course": "Manufacturing", "semester": "3-6",
     "total": 6, "available": 3},

    {"id": 41, "title": "Strength of Materials", "author": "R. K. Bansal",
     "branch": "Civil", "course": "Strength of Materials", "semester": "2-4",
     "total": 7, "available": 4},

    {"id": 42, "title": "Building Materials", "author": "S. K. Duggal",
     "branch": "Civil", "course": "Construction Materials", "semester": "2-5",
     "total": 5, "available": 3},

    {"id": 43, "title": "Chemical Engineering Thermodynamics", "author": "Y. V. C. Rao",
     "branch": "Chemical", "course": "Chemical Engineering", "semester": "3-6",
     "total": 6, "available": 4},

    {"id": 44, "title": "Mass Transfer Operations", "author": "Robert E. Treybal",
     "branch": "Chemical", "course": "Mass Transfer", "semester": "4-7",
     "total": 5, "available": 2},

    {"id": 45, "title": "Discrete Mathematics and Its Applications", "author": "Kenneth H. Rosen",
     "branch": "All Branches", "course": "Discrete Mathematics", "semester": "1-4",
     "total": 10, "available": 7},

    {"id": 46, "title": "Computer System Architecture", "author": "M. Morris Mano",
     "branch": "IT", "course": "Computer Architecture", "semester": "2-4",
     "total": 6, "available": 4},

    {"id": 47, "title": "Operating Systems: Internals and Design Principles", "author": "William Stallings",
     "branch": "IT", "course": "Operating Systems", "semester": "3-5",
     "total": 7, "available": 5},

    {"id": 48, "title": "Introduction to Information Retrieval", "author": "Christopher Manning",
     "branch": "IT", "course": "Information Retrieval", "semester": "4-7",
     "total": 5, "available": 3},

    {"id": 49, "title": "Communication Systems", "author": "Simon Haykin",
     "branch": "ECE", "course": "Communication Systems", "semester": "3-6",
     "total": 7, "available": 4},

    {"id": 50, "title": "Microelectronic Circuits", "author": "Adel Sedra",
     "branch": "ECE", "course": "Microelectronics", "semester": "4-7",
     "total": 6, "available": 3},

    {"id": 51, "title": "Digital Signal Processing", "author": "John G. Proakis",
     "branch": "ECE", "course": "Digital Signal Processing", "semester": "4-7",
     "total": 5, "available": 2},

    {"id": 52, "title": "Electrical Power Systems", "author": "C. L. Wadhwa",
     "branch": "EEE", "course": "Power Systems", "semester": "4-7",
     "total": 7, "available": 5},

    {"id": 53, "title": "Control Systems Engineering", "author": "Norman S. Nise",
     "branch": "EEE", "course": "Control Systems", "semester": "3-6",
     "total": 6, "available": 4},

    {"id": 54, "title": "Power Electronics", "author": "Muhammad H. Rashid",
     "branch": "EEE", "course": "Power Electronics", "semester": "4-7",
     "total": 5, "available": 2},

    {"id": 55, "title": "Theory of Machines", "author": "R. S. Khurmi",
     "branch": "Mechanical", "course": "Theory of Machines", "semester": "3-5",
     "total": 8, "available": 5},

    {"id": 56, "title": "Heat and Mass Transfer", "author": "Yunus Cengel",
     "branch": "Mechanical", "course": "Heat Transfer", "semester": "4-6",
     "total": 6, "available": 3},

    {"id": 57, "title": "Engineering Mechanics", "author": "S. Timoshenko",
     "branch": "Mechanical", "course": "Engineering Mechanics", "semester": "1-3",
     "total": 7, "available": 4},

    {"id": 58, "title": "Design of Reinforced Concrete Structures", "author": "N. Krishna Raju",
     "branch": "Civil", "course": "Structural Engineering", "semester": "4-7",
     "total": 6, "available": 4},

    {"id": 59, "title": "Geotechnical Engineering", "author": "B. C. Punmia",
     "branch": "Civil", "course": "Geotechnical Engineering", "semester": "3-6",
     "total": 7, "available": 5},

    {"id": 60, "title": "Transportation Engineering", "author": "L. R. Kadiyali",
     "branch": "Civil", "course": "Transportation Engineering", "semester": "4-7",
     "total": 5, "available": 2},

    {"id": 61, "title": "Chemical Engineering Design", "author": "Gavin Towler",
     "branch": "Chemical", "course": "Chemical Process Design", "semester": "5-8",
     "total": 6, "available": 4},

    {"id": 62, "title": "Unit Operations of Chemical Engineering", "author": "Warren McCabe",
     "branch": "Chemical", "course": "Unit Operations", "semester": "3-6",
     "total": 7, "available": 5},

    {"id": 63, "title": "Chemical Reaction Engineering", "author": "Octave Levenspiel",
     "branch": "Chemical", "course": "Reaction Engineering", "semester": "4-7",
     "total": 5, "available": 3},
]


# ---------------------------------------------------------
# Room numbers for books
# Replace these placeholder room numbers with your real ones.
# To give one specific book its own room, add a "room" key to it,
# e.g. {"id": 4, ..., "room": "Room 105"}.
# ---------------------------------------------------------
BRANCH_ROOMS = {
    "CSE": "Room 101",
    "IT": "Room 102",
    "ECE": "Room 201",
    "EEE": "Room 202",
    "Mechanical": "Room 301",
    "Civil": "Room 302",
    "Chemical": "Room 303",
    "All Branches": "Room 001 (General Section)",
}


def get_book_room(book):
    return book.get("room") or BRANCH_ROOMS.get(book["branch"], "Ask at the help desk")


# ---------------------------------------------------------
# Room numbers for study areas
# Replace these placeholder room numbers with your real ones.
# The keys must match the "Study Area" names from seat_availability.py.
# ---------------------------------------------------------
STUDY_AREA_ROOMS = {
    "Reading Hall": "Room G-01",
    "Digital Study Area": "Room G-02",
    "Group Study Area": "Room 103",
    "Reference Section": "Room 104",
    "Silent Study Room": "Room 105",
    "Open Study Lounge": "Room 106",
    "Discussion Room": "Room 107",
    "Computer Lab": "Room 108",
    "Individual Study Cubicles": "Room 109",
}


def get_study_area_room(area_name):
    return STUDY_AREA_ROOMS.get(area_name, "Ask at the help desk")


# ---------------------------------------------------------
# Floors and seat numbers for study areas
# Replace the floors with your real ones. Seat numbers look like RH-01,
# RH-02 ... (area code + seat number) and run from 1 to the area's seats.
# ---------------------------------------------------------
STUDY_AREA_FLOORS = {
    "Reading Hall": "Ground Floor",
    "Digital Study Area": "Ground Floor",
    "Group Study Area": "First Floor",
    "Reference Section": "First Floor",
    "Silent Study Room": "First Floor",
    "Open Study Lounge": "Second Floor",
    "Discussion Room": "Second Floor",
    "Computer Lab": "Second Floor",
    "Individual Study Cubicles": "Second Floor",
}

FLOOR_ORDER = ["Ground Floor", "First Floor", "Second Floor"]


def get_study_area_floor(area_name):
    return STUDY_AREA_FLOORS.get(area_name, "Ask at the help desk")


def _largest_remainder(values, total):
    # Round a list of non-negative numbers to whole numbers that add up to total.
    base = [int(v) for v in values]
    order = sorted(range(len(values)), key=lambda i: values[i] - base[i], reverse=True)
    remainder = int(total) - sum(base)
    position = 0
    while remainder > 0 and order:
        base[order[position % len(order)]] += 1
        remainder -= 1
        position += 1
    return base


def reconcile_area_seats(areas, total_seats, filled_seats):
    # Make the study-area numbers agree with the overall library prediction:
    # the area capacities add up to the library's total seats, and the filled
    # seats across all areas add up to the overall predicted filled seats.
    areas = areas.copy()
    raw_caps = [float(c) for c in areas["Total Seats"]]
    cap_sum = sum(raw_caps)
    total_seats = int(total_seats)
    if cap_sum <= 0 or total_seats <= 0:
        return areas

    caps = _largest_remainder(
        [c * total_seats / cap_sum for c in raw_caps], total_seats
    )
    filled_seats = max(0, min(total_seats, int(filled_seats)))

    # Busier areas (higher predicted occupancy) get a bigger share of the filled seats.
    weights = [
        max(c * max(float(o), 0.0) / 100.0, 1e-9)
        for c, o in zip(caps, areas["Occupancy (%)"])
    ]
    allocation = [0.0] * len(caps)
    active = list(range(len(caps)))
    for _ in range(len(caps) + 1):
        remaining = filled_seats - sum(allocation)
        if remaining <= 1e-9 or not active:
            break
        weight_sum = sum(weights[i] for i in active)
        for i in active:
            allocation[i] = min(
                caps[i], allocation[i] + remaining * weights[i] / weight_sum
            )
        active = [i for i in active if allocation[i] < caps[i] - 1e-9]

    filled = [int(a) for a in allocation]
    leftover = filled_seats - sum(filled)
    by_fraction = sorted(
        range(len(caps)), key=lambda i: allocation[i] - filled[i], reverse=True
    )
    for i in by_fraction:
        if leftover <= 0:
            break
        if filled[i] < caps[i]:
            filled[i] += 1
            leftover -= 1

    areas["Total Seats"] = caps
    areas["Predicted Filled Seats"] = filled
    areas["Predicted Empty Seats"] = [c - f for c, f in zip(caps, filled)]
    areas["Occupancy (%)"] = [
        round(f / c * 100, 1) if c > 0 else 0.0 for c, f in zip(caps, filled)
    ]
    try:
        areas["Status"] = [occupancy_status(f, c) for c, f in zip(caps, filled)]
    except Exception:
        pass
    return areas.sort_values(
        "Predicted Empty Seats", ascending=False, kind="stable"
    ).reset_index(drop=True)


def seat_prefix(area_name):
    # "Reading Hall" -> "RH", "Individual Study Cubicles" -> "ISC"
    letters = "".join(word[0] for word in area_name.split() if word).upper()
    return letters or "S"


def estimate_empty_seats(area_name, total_seats, filled_seats, seed_text):
    # The model predicts HOW MANY seats are filled, not which ones. The filled
    # seats are picked in a fixed pseudo-random way (same hour, day and exam
    # setting always give the same seats), so the empty seat numbers are
    # estimates for this demo, not live sensor data.
    rng = random.Random(f"{area_name}|{seed_text}")
    total_seats = int(total_seats)
    filled_seats = max(0, min(total_seats, int(filled_seats)))
    filled_numbers = set(rng.sample(range(1, total_seats + 1), filled_seats))
    return [n for n in range(1, total_seats + 1) if n not in filled_numbers]


def pick_seats(empty_numbers, count):
    # Prefer a run of seats side by side; otherwise take the first free seats.
    run = []
    for number in empty_numbers:
        if run and number == run[-1] + 1:
            run.append(number)
        else:
            run = [number]
        if len(run) == count:
            return run, True
    return empty_numbers[:count], False


# ---------------------------------------------------------
# Help for unavailable books
# ---------------------------------------------------------
HELP_DESK_ROOM = "Room 001 (General Section)"


def get_expected_return(book):
    # A book can set its own date with an "expected_return" key, e.g. "25 Nov".
    # Otherwise a sample date a few days from today is shown (demo data only).
    if book.get("expected_return"):
        return book["expected_return"]
    return (date.today() + timedelta(days=3 + book["id"] % 5)).strftime("%d %b")


def get_similar_available_books(book, limit=3):
    # Same subject first; if none, fall back to other books of the same branch.
    def is_free(other):
        return (
            other["id"] != book["id"]
            and st.session_state.book_availability[other["id"]] > 0
        )

    same_course = [
        b for b in BOOKS if is_free(b) and b["course"] == book["course"]
    ]
    if same_course:
        return same_course[:limit], "this subject"

    same_branch = [
        b for b in BOOKS if is_free(b) and b["branch"] == book["branch"]
    ]
    return same_branch[:limit], "this branch"


# ---------------------------------------------------------
# Cached model and dataset loading
# ---------------------------------------------------------
@st.cache_resource
def load_model(path_string):
    return joblib.load(path_string)


@st.cache_data
def load_csv(path_string):
    return pd.read_csv(path_string)


# ---------------------------------------------------------
# Page heading
# ---------------------------------------------------------
st.title("📚 Smart Library Occupancy & Resource Intelligence")
st.write(
    "Predict library occupancy, compare study-area seat estimates, "
    "and search for books by branch and course."
)


# ---------------------------------------------------------
# Load and validate required occupancy files only
# ---------------------------------------------------------
missing_files = [
    str(path)
    for path in (OCCUPANCY_MODEL_PATH, OCCUPANCY_DATA_PATH)
    if not path.exists()
]

if missing_files:
    st.error("Required files were not found:")
    for missing in missing_files:
        st.write(f"- `{missing}`")
    st.info(
        "Check that the occupancy model and occupancy CSV exist. "
        "The book catalogue in this app uses sample data and does not "
        "require the demand model or resource-demand CSV."
    )
    st.stop()

try:
    occupancy_model = load_model(str(OCCUPANCY_MODEL_PATH))
    occupancy_df = load_csv(str(OCCUPANCY_DATA_PATH))
except Exception as error:
    st.error(f"Could not load the occupancy model or dataset: {error}")
    st.stop()

required_occupancy_columns = {
    "hour",
    "day_of_week",
    "is_weekend",
    "exam_period",
    "total_seats",
    "occupied_seats",
}

missing_columns = required_occupancy_columns.difference(
    occupancy_df.columns
)

if missing_columns:
    st.error(
        "The occupancy dataset is missing columns: "
        + ", ".join(sorted(missing_columns))
    )
    st.stop()


# ---------------------------------------------------------
# Sidebar prediction inputs
# ---------------------------------------------------------
# University name at the top of the sidebar
st.sidebar.markdown("🎓 **Lovely Professional University**")
st.sidebar.divider()

st.sidebar.header("⚙️ Prediction Settings")

hour = st.sidebar.slider(
    "Select Hour",
    min_value=0,
    max_value=23,
    value=17,
    help="0 = midnight; 23 = 11 PM.",
)

day_names = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday",
]

day_name = st.sidebar.selectbox(
    "Select Day",
    day_names,
    index=0,
)

day_of_week = day_names.index(day_name)
is_weekend = int(day_of_week >= 5)
exam_period = int(st.sidebar.checkbox("Exam Period", value=False))

total_seats = int(occupancy_df["total_seats"].max())

st.sidebar.caption(f"Model library capacity: {total_seats} seats")


# ---------------------------------------------------------
# Overall occupancy prediction
# ---------------------------------------------------------
model_input = pd.DataFrame([{
    "hour": hour,
    "day_of_week": day_of_week,
    "is_weekend": is_weekend,
    "exam_period": exam_period,
    "total_seats": total_seats,
}])

try:
    predicted_occupied = float(occupancy_model.predict(model_input)[0])
except Exception as error:
    st.error(f"Occupancy prediction failed: {error}")
    st.stop()

predicted_occupied = max(
    0.0,
    min(float(total_seats), predicted_occupied),
)

filled_seats = int(round(predicted_occupied))
available_seats = calculate_available_seats(
    total_seats,
    predicted_occupied,
)
overall_percentage = (
    predicted_occupied / total_seats * 100
    if total_seats > 0
    else 0.0
)
status = occupancy_status(predicted_occupied, total_seats)


st.divider()
st.subheader("📊 Overall Library Prediction")

metric1, metric2, metric3, metric4 = st.columns(4)
metric1.metric("Total Seats", total_seats)
metric2.metric("Predicted Filled Seats", filled_seats)
metric3.metric("Predicted Empty Seats", available_seats)
metric4.metric("Occupancy", f"{overall_percentage:.1f}%")

def status_color(status_text, percentage):
    # High = red, Moderate/Medium = orange, Low = green.
    text = str(status_text).casefold()
    if "high" in text or "full" in text or "busy" in text:
        return "#ef4444"
    if "moderate" in text or "medium" in text:
        return "#f97316"
    if "low" in text or "quiet" in text:
        return "#22c55e"
    if percentage < 40:
        return "#22c55e"
    if percentage < 70:
        return "#f97316"
    return "#ef4444"


bar_percentage = max(0.0, min(100.0, overall_percentage))
bar_color = status_color(status, bar_percentage)
st.markdown(
    f"""
    <div style="width:100%; height:14px; border-radius:999px;
                background:rgba(128,128,128,0.3); overflow:hidden; margin:8px 0 12px 0;">
        <div style="width:{bar_percentage:.1f}%; height:100%; border-radius:999px;
                    background:{bar_color};"></div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    f"**Occupancy Status:** "
    f"<span style='color:{bar_color}; font-weight:700;'>{status}</span>",
    unsafe_allow_html=True,
)
st.caption(
    f"Selected conditions: {day_name}, {hour:02d}:00, "
    f"Exam period: {'Yes' if exam_period else 'No'}"
)


# ---------------------------------------------------------
# Study-area predictions
# ---------------------------------------------------------
st.divider()
st.subheader("📍 Recommended Study Areas")
st.write(
    "Compare estimated filled and empty seats for each study area. "
    "The area capacities and weights are configured in "
    "`src/seat_availability.py`."
)

try:
    area_predictions = predict_study_area_seats(overall_percentage)
except Exception as error:
    st.error(f"Study-area predictions failed: {error}")
    st.stop()

if area_predictions.empty:
    st.info("No study-area predictions are available.")
else:
    area_predictions = reconcile_area_seats(
        area_predictions, total_seats, filled_seats
    )
    area_predictions["Room"] = area_predictions["Study Area"].map(get_study_area_room)
    area_predictions["Floor"] = area_predictions["Study Area"].map(get_study_area_floor)

    best_area = area_predictions.iloc[0]

    st.success(
        f"Suggested area: {best_area['Study Area']} ({best_area['Floor']}, {best_area['Room']}) — "
        f"{best_area['Predicted Empty Seats']} estimated empty seats."
    )

    area_col1, area_col2 = st.columns(2)
    area_col1.metric("Number of Study Areas", len(area_predictions))
    area_col2.metric(
        "Combined Listed Capacity",
        int(area_predictions["Total Seats"].sum()),
    )

    area_table = area_predictions[
        [
            "Study Area",
            "Floor",
            "Room",
            "Total Seats",
            "Predicted Filled Seats",
            "Predicted Empty Seats",
            "Occupancy (%)",
            "Status",
        ]
    ]

    st.dataframe(
        area_table,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Occupancy (%)": st.column_config.ProgressColumn(
                "Occupancy (%)",
                min_value=0,
                max_value=100,
                format="%.1f%%",
            ),
        },
    )

    st.download_button(
        "⬇️ Download study-area table (CSV)",
        data=area_table.to_csv(index=False).encode("utf-8"),
        file_name="study_area_prediction.csv",
        mime="text/csv",
    )

    st.caption(
        "Area-level figures are estimates based on configured weights, "
        "not separate trained predictions for each room. Area capacities "
        f"are scaled to the library's {total_seats} seats, so the areas add up "
        "to the overall prediction above."
    )

    # -----------------------------------------------------
    # Seat finder: which floor and which seat numbers are free
    # -----------------------------------------------------
    st.markdown("#### 🪑 Find seats by floor")
    seats_needed = st.number_input(
        "How many seats do you need?",
        min_value=1,
        max_value=20,
        value=1,
        step=1,
        key="seats_needed",
        help="For a group, choose the group size. Seats side by side are suggested when available.",
    )

    seed_text = f"{hour}|{day_of_week}|{exam_period}"
    seat_map = {}
    for _, area_row in area_predictions.iterrows():
        area_name = area_row["Study Area"]
        seat_map[area_name] = {
            "floor": area_row["Floor"],
            "room": area_row["Room"],
            "empty": estimate_empty_seats(
                area_name,
                area_row["Total Seats"],
                area_row["Predicted Filled Seats"],
                seed_text,
            ),
        }

    floors_in_use = [f for f in FLOOR_ORDER if any(v["floor"] == f for v in seat_map.values())]
    for floor_name in sorted({v["floor"] for v in seat_map.values()}):
        if floor_name not in floors_in_use:
            floors_in_use.append(floor_name)

    floor_columns = st.columns(len(floors_in_use))
    for column, floor_name in zip(floor_columns, floors_in_use):
        floor_empty = sum(
            len(v["empty"]) for v in seat_map.values() if v["floor"] == floor_name
        )
        column.metric(floor_name, f"{floor_empty} empty seats")

    any_match = False
    for floor_name in floors_in_use:
        matching_areas = [
            (name, info) for name, info in seat_map.items()
            if info["floor"] == floor_name and len(info["empty"]) >= seats_needed
        ]
        if not matching_areas:
            continue

        any_match = True
        st.markdown(f"**{floor_name}**")
        matching_areas.sort(key=lambda item: len(item[1]["empty"]), reverse=True)
        for name, info in matching_areas:
            prefix = seat_prefix(name)
            chosen, side_by_side = pick_seats(info["empty"], int(seats_needed))
            chosen_text = ", ".join(f"{prefix}-{n:02d}" for n in chosen)
            together = "side by side" if side_by_side else "not side by side"

            with st.container(border=True):
                st.write(
                    f"**{name}** · {info['room']} · "
                    f"{len(info['empty'])} empty seats"
                )
                st.success(f"Suggested seats ({together}): {chosen_text}")
                with st.expander("See all empty seat numbers"):
                    st.write(
                        ", ".join(f"{prefix}-{n:02d}" for n in info["empty"])
                    )

    if not any_match:
        most_empty_name = max(seat_map, key=lambda n: len(seat_map[n]["empty"]))
        most_empty = len(seat_map[most_empty_name]["empty"])
        st.warning(
            f"No single study area has {seats_needed} empty seats at this time. "
            f"The most empty seats in one area is {most_empty} "
            f"({most_empty_name}, {seat_map[most_empty_name]['floor']}). "
            "Try fewer seats, split the group, or choose another hour."
        )

    st.caption(
        "The model predicts how many seats are filled, not which ones, so the "
        "empty seat numbers are estimates for this demo. Floors and seat codes "
        "are placeholders: change `STUDY_AREA_FLOORS` to match your library."
    )


# ---------------------------------------------------------
# Book search and catalogue
# ---------------------------------------------------------
st.divider()
st.subheader("📚 Books & Resources")
st.write(
    "Search by book title, author, subject, branch, or room number. Use the "
    "filters to narrow the results, then request a book directly from its result."
)

if "book_requests" not in st.session_state:
    st.session_state.book_requests = []

if "book_availability" not in st.session_state:
    st.session_state.book_availability = {
        book["id"]: book["available"] for book in BOOKS
    }

# The search input is the main control; matching books appear directly below.
search_text = st.text_input(
    "🔎 Search books",
    placeholder="Try 'machine', 'Python', an author's name, a subject, or 'Room 101'...",
    key="book_search",
).strip().casefold()

filter_col1, filter_col2, filter_col3, filter_col4 = st.columns(4)
branch_options = [
    "All Branches", "CSE", "IT", "ECE", "EEE",
    "Mechanical", "Civil", "Chemical",
]
with filter_col1:
    selected_branch = st.selectbox(
        "Branch", branch_options, key="book_branch"
    )

branch_books = [
    book for book in BOOKS
    if selected_branch == "All Branches"
    or book["branch"] in (selected_branch, "All Branches")
]
course_options = sorted({book["course"] for book in branch_books})
with filter_col2:
    selected_course = st.selectbox(
        "Course / Subject",
        ["All Courses"] + course_options,
        key="book_course",
    )
with filter_col3:
    availability_filter = st.selectbox(
        "Availability",
        ["All Books", "Available now", "Currently unavailable"],
        key="book_availability_filter",
    )
with filter_col4:
    sort_option = st.selectbox(
        "Sort by",
        ["Title (A-Z)", "Author (A-Z)", "Most copies available"],
        key="book_sort",
    )

filtered_books = []
for book in branch_books:
    # When the user types a search, let the search term find matching
    # titles/authors/subjects even if a different course was selected earlier.
    # The course filter applies when the search box is empty.
    if (
        not search_text
        and selected_course != "All Courses"
        and book["course"] != selected_course
    ):
        continue

    available_copies = st.session_state.book_availability[book["id"]]
    if availability_filter == "Available now" and available_copies <= 0:
        continue
    if availability_filter == "Currently unavailable" and available_copies > 0:
        continue

    searchable_text = " ".join([
        book["title"], book["author"], book["course"],
        book["branch"], book["semester"], get_book_room(book),
    ]).casefold()
    # Support multi-word searches such as "machine learning" by matching
    # each word against the book's searchable fields.
    search_terms = search_text.split()
    if search_terms and not all(term in searchable_text for term in search_terms):
        continue
    filtered_books.append(book)

if sort_option == "Title (A-Z)":
    filtered_books.sort(key=lambda b: b["title"].casefold())
elif sort_option == "Author (A-Z)":
    filtered_books.sort(key=lambda b: b["author"].casefold())
else:
    filtered_books.sort(
        key=lambda b: st.session_state.book_availability[b["id"]],
        reverse=True,
    )

if search_text:
    st.caption(
        f"Search results for **{search_text}**. "
        "While searching, the search term takes priority over the Course / Subject filter."
    )

# Show books only after the user searches or picks a filter, so the page
# stays short instead of listing the whole catalogue.
has_search_or_filter = bool(
    search_text
    or selected_branch != "All Branches"
    or selected_course != "All Courses"
    or availability_filter != "All Books"
)

if not has_search_or_filter:
    st.info(
        "🔎 Type a book name, author, subject or room number above "
        "(or choose a filter) to see matching books."
    )
elif not filtered_books:
    st.warning(
        "No books match your search and filters. Try a shorter search term "
        "or choose different filters."
    )
else:
    st.write(f"**{len(filtered_books)} matching book(s)**")

    for book in filtered_books:
        book_id = book["id"]
        available_copies = st.session_state.book_availability[book_id]
        total_copies = book["total"]
        borrowed_copies = max(0, total_copies - available_copies)
        book_room = get_book_room(book)

        with st.container(border=True):
            title_col, status_col = st.columns([4, 1])
            with title_col:
                st.markdown(f"#### 📖 {book['title']}")
                st.write(f"**Author:** {book['author']}")
                st.caption(
                    f"Branch: {book['branch']}  ·  Subject: {book['course']}  ·  "
                    f"Suggested semesters: {book['semester']}"
                )
                st.write(f"**📍 Room:** {book_room}")
            with status_col:
                if available_copies > 0:
                    st.success("Available")
                else:
                    st.warning("Unavailable")

            count_col1, count_col2, count_col3 = st.columns(3)
            count_col1.metric("Total copies", total_copies)
            count_col2.metric("Available", available_copies)
            count_col3.metric("Borrowed", borrowed_copies)

            is_urgent = False
            if available_copies <= 0:
                st.write(f"**📅 Expected back:** {get_expected_return(book)}")

                similar_books, similar_scope = get_similar_available_books(book)
                if similar_books:
                    st.write(f"**Other available books in {similar_scope}:**")
                    for similar in similar_books:
                        st.write(
                            f"- {similar['title']} by {similar['author']} "
                            f"— 📍 {get_book_room(similar)}"
                        )
                else:
                    st.write(
                        f"**Other available books in {similar_scope}:** none right now."
                    )

                st.info(
                    f"Need it urgently? Ask at the help desk in {HELP_DESK_ROOM}."
                )
                is_urgent = st.checkbox(
                    "🚨 Mark my request as urgent",
                    key=f"urgent_{book_id}",
                    help="Urgent requests appear at the top of your request list.",
                )

            if st.button(
                "📚 Request This Book" if available_copies > 0
                else "🕒 Request When Available",
                key=f"request_book_{book_id}",
                use_container_width=True,
            ):
                existing_request = next(
                    (
                        request for request in st.session_state.book_requests
                        if request["book_id"] == book_id
                        and request["status"] in ("Pending", "Waiting for availability")
                    ),
                    None,
                )
                if existing_request:
                    if is_urgent and existing_request.get("priority") != "Urgent":
                        existing_request["priority"] = "Urgent"
                        st.session_state.book_requests.sort(
                            key=lambda r: r.get("priority") != "Urgent"
                        )
                        st.success("Your existing request is now marked as Urgent.")
                    else:
                        st.info("You already have an active request for this book.")
                else:
                    request_status = (
                        "Pending" if available_copies > 0
                        else "Waiting for availability"
                    )
                    st.session_state.book_requests.append({
                        "book_id": book_id,
                        "title": book["title"],
                        "branch": book["branch"],
                        "course": book["course"],
                        "room": book_room,
                        "status": request_status,
                        "priority": "Urgent" if is_urgent else "Normal",
                    })
                    # Keep urgent requests at the top of the list.
                    st.session_state.book_requests.sort(
                        key=lambda r: r.get("priority") != "Urgent"
                    )
                    if request_status == "Pending":
                        st.success(
                            f"Request submitted for '{book['title']}'. Status: Pending. "
                            f"Collect it from {book_room}. "
                            "This is a demo request saved for this app session only."
                        )
                    else:
                        st.warning(
                            f"'{book['title']}' is currently unavailable. "
                            "You have been added to the demo waiting list. "
                            f"It is shelved in {book_room}. "
                            f"Expected back: {get_expected_return(book)}. "
                            "Status: Waiting for availability. This is saved for this app session only."
                        )

# ---------------------------------------------------------
# Current-session book requests
# ---------------------------------------------------------
st.divider()
st.subheader("📋 My Book Requests")

if st.session_state.book_requests:
    requests_df = pd.DataFrame(st.session_state.book_requests)
    if "priority" not in requests_df.columns:
        requests_df["priority"] = "Normal"
    requests_df = requests_df[
        ["title", "branch", "course", "room", "priority", "status"]
    ].rename(columns={
        "title": "Book",
        "branch": "Branch",
        "course": "Course",
        "room": "Room",
        "priority": "Priority",
        "status": "Request Status",
    })

    st.dataframe(
        requests_df,
        use_container_width=True,
        hide_index=True,
    )

    action_col1, action_col2 = st.columns([3, 1])
    with action_col1:
        cancel_index = st.selectbox(
            "Cancel a request",
            options=list(range(len(st.session_state.book_requests))),
            format_func=lambda i: (
                f"{st.session_state.book_requests[i]['title']} "
                f"({st.session_state.book_requests[i]['status']}, "
                f"{st.session_state.book_requests[i].get('priority', 'Normal')})"
            ),
            key="cancel_request_select",
        )
    with action_col2:
        st.write("")
        st.write("")
        if st.button("❌ Cancel request", use_container_width=True):
            st.session_state.book_requests.pop(cancel_index)
            st.session_state.pop("cancel_request_select", None)
            st.rerun()

    st.download_button(
        "⬇️ Download my requests (CSV)",
        data=requests_df.to_csv(index=False).encode("utf-8"),
        file_name="my_book_requests.csv",
        mime="text/csv",
    )
else:
    st.info("You have not submitted any book requests in this session.")


# ---------------------------------------------------------
# Historical occupancy chart - responds to selected conditions
# ---------------------------------------------------------
st.divider()
st.subheader("📈 Historical Occupancy by Hour")

if "occupancy_rate" in occupancy_df.columns:
    chart_df = occupancy_df.copy()

    # Match the selected day and exam-period setting so the graph
    # changes when the dashboard inputs change.
    chart_df = chart_df[
        (pd.to_numeric(chart_df["day_of_week"], errors="coerce") == day_of_week)
        & (pd.to_numeric(chart_df["exam_period"], errors="coerce") == exam_period)
    ]

    if chart_df.empty:
        st.info(
            "No historical rows match this day and exam-period setting. "
            "Showing all available historical data instead."
        )
        chart_df = occupancy_df.copy()

    # Average occupancy percentage for each hour under the selected conditions.
    hourly_history = (
        chart_df.groupby("hour", as_index=False)["occupancy_rate"]
        .mean()
        .sort_values("hour")
    )
    hourly_history["hour"] = hourly_history["hour"].astype(int)
    selected_hour_label = f"{hour:02d}:00"

    # The line is the historical average for the selected day. The red
    # dashed line, red dot and orange diamond all move with the hour slider.
    hour_axis = alt.X(
        "hour:Q",
        title="Hour of day",
        scale=alt.Scale(domain=[0, 23]),
        axis=alt.Axis(
            values=list(range(24)),
            labelExpr="(datum.value < 10 ? '0' : '') + datum.value + ':00'",
            labelAngle=-90,
        ),
    )
    occupancy_axis = alt.Y(
        "occupancy_rate:Q",
        title="Occupancy (%)",
        scale=alt.Scale(domain=[0, 100]),
    )

    history_line = (
        alt.Chart(hourly_history)
        .mark_line(color="#7cc4ff")
        .encode(
            x=hour_axis,
            y=occupancy_axis,
            tooltip=[
                alt.Tooltip("hour:Q", title="Hour"),
                alt.Tooltip("occupancy_rate:Q", title="Historical avg (%)", format=".1f"),
            ],
        )
    )

    selected_rule = (
        alt.Chart(pd.DataFrame({"hour": [hour]}))
        .mark_rule(color="#ff4b4b", strokeDash=[6, 4], strokeWidth=2)
        .encode(x="hour:Q")
    )

    selected_history_point = (
        alt.Chart(hourly_history[hourly_history["hour"] == hour])
        .mark_point(color="#ff4b4b", filled=True, size=160)
        .encode(
            x="hour:Q",
            y="occupancy_rate:Q",
            tooltip=[
                alt.Tooltip("hour:Q", title="Selected hour"),
                alt.Tooltip("occupancy_rate:Q", title="Historical avg (%)", format=".1f"),
            ],
        )
    )

    predicted_point = (
        alt.Chart(
            pd.DataFrame({
                "hour": [hour],
                "occupancy_rate": [overall_percentage],
            })
        )
        .mark_point(color="#ffa62b", filled=True, shape="diamond", size=200)
        .encode(
            x="hour:Q",
            y="occupancy_rate:Q",
            tooltip=[
                alt.Tooltip("hour:Q", title="Selected hour"),
                alt.Tooltip("occupancy_rate:Q", title="Model prediction (%)", format=".1f"),
            ],
        )
    )

    st.caption(
        f"Historical averages for {day_name}; "
        f"exam period: {'Yes' if exam_period else 'No'}. "
        f"Selected hour: {selected_hour_label}. "
        "Blue line: historical average. Red dot and dashed line: selected hour. "
        "Orange diamond: model prediction for the selected conditions. "
        "This is historical data, not a live occupancy sensor."
    )
    st.altair_chart(
        history_line + selected_rule + selected_history_point + predicted_point,
        use_container_width=True,
    )

    selected_rows = chart_df[
        pd.to_numeric(chart_df["hour"], errors="coerce") == hour
    ]
    if not selected_rows.empty:
        historical_at_selected_hour = float(
            pd.to_numeric(
                selected_rows["occupancy_rate"], errors="coerce"
            ).mean()
        )
        st.metric(
            f"Historical average at {selected_hour_label}",
            f"{historical_at_selected_hour:.1f}%",
        )
    else:
        st.info("There is no historical value for the selected hour.")

    # -----------------------------------------------------
    # Best time to visit (typical opening hours 08:00-21:00)
    # -----------------------------------------------------
    st.subheader("🕒 Best Time to Visit")
    open_hours = hourly_history[
        (hourly_history["hour"] >= 8) & (hourly_history["hour"] <= 21)
    ].sort_values("occupancy_rate")

    if open_hours.empty:
        st.info("Not enough historical data to suggest a quiet time.")
    else:
        best_cols = st.columns(min(3, len(open_hours)))
        for col, (_, row) in zip(best_cols, open_hours.head(3).iterrows()):
            col.metric(
                f"{int(row['hour']):02d}:00",
                f"{row['occupancy_rate']:.1f}%",
            )
        st.caption(
            f"Quietest hours on {day_name} between 08:00 and 21:00, based on "
            f"historical averages (exam period: {'Yes' if exam_period else 'No'})."
        )

    # -----------------------------------------------------
    # Weekly heatmap: average occupancy by day and hour
    # -----------------------------------------------------
    st.subheader("🗓️ Weekly Occupancy Heatmap")
    heat_df = occupancy_df.copy()
    heat_df["day_of_week"] = pd.to_numeric(heat_df["day_of_week"], errors="coerce")
    heat_df["hour"] = pd.to_numeric(heat_df["hour"], errors="coerce")
    heat_df = heat_df[
        pd.to_numeric(heat_df["exam_period"], errors="coerce") == exam_period
    ]
    if heat_df.empty:
        heat_df = occupancy_df.copy()
        heat_df["day_of_week"] = pd.to_numeric(heat_df["day_of_week"], errors="coerce")
        heat_df["hour"] = pd.to_numeric(heat_df["hour"], errors="coerce")

    heat_df = (
        heat_df.dropna(subset=["day_of_week", "hour"])
        .groupby(["day_of_week", "hour"], as_index=False)["occupancy_rate"]
        .mean()
    )
    heat_df["Day"] = heat_df["day_of_week"].astype(int).map(
        lambda d: day_names[d] if 0 <= d < 7 else str(d)
    )

    heatmap = (
        alt.Chart(heat_df)
        .mark_rect()
        .encode(
            x=alt.X(
                "hour:O",
                title="Hour of day",
                axis=alt.Axis(labelAngle=0),
            ),
            y=alt.Y("Day:N", sort=day_names, title=None),
            color=alt.Color(
                "occupancy_rate:Q",
                title="Occupancy (%)",
                scale=alt.Scale(scheme="redyellowgreen", reverse=True, domain=[0, 100]),
            ),
            tooltip=[
                alt.Tooltip("Day:N"),
                alt.Tooltip("hour:O", title="Hour"),
                alt.Tooltip("occupancy_rate:Q", title="Avg occupancy (%)", format=".1f"),
            ],
        )
    )
    st.altair_chart(heatmap, use_container_width=True)
    st.caption(
        "Green = quiet, red = busy. "
        f"Exam period: {'Yes' if exam_period else 'No'}."
    )
else:
    st.info(
        "The historical chart is unavailable because "
        "`occupancy_rate` is missing from the occupancy dataset."
    )


# ---------------------------------------------------------
# Model accuracy
# ---------------------------------------------------------
@st.cache_data
def evaluate_model(_model, data):
    from sklearn.metrics import mean_absolute_error, r2_score

    features = ["hour", "day_of_week", "is_weekend", "exam_period", "total_seats"]
    X = data[features]
    y = data["occupied_seats"]
    predictions = _model.predict(X)
    return (
        float(mean_absolute_error(y, predictions)),
        float(r2_score(y, predictions)),
    )


st.divider()
with st.expander("🤖 About the model (accuracy)"):
    try:
        mae, r2 = evaluate_model(occupancy_model, occupancy_df)
        model_col1, model_col2 = st.columns(2)
        model_col1.metric("Mean absolute error", f"{mae:.1f} seats")
        model_col2.metric("R² score", f"{r2:.3f}")
        st.caption(
            "Measured on the same dataset the app uses. If the model was "
            "trained on this data, these scores look better than they would "
            "on completely new days, so use a separate test set for your report."
        )

        final_estimator = occupancy_model
        if hasattr(occupancy_model, "steps"):
            final_estimator = occupancy_model.steps[-1][1]
        if hasattr(final_estimator, "feature_importances_"):
            importance = pd.Series(
                final_estimator.feature_importances_,
                index=["hour", "day_of_week", "is_weekend", "exam_period", "total_seats"],
                name="Importance",
            ).sort_values(ascending=False)
            st.write("**Feature importance**")
            st.bar_chart(importance)
    except Exception as error:
        st.info(f"Model accuracy could not be calculated: {error}")


st.caption(
    "This prototype uses generated occupancy data and a sample book "
    "catalogue. Per-area seat counts are estimates. Book availability "
    "and requests are not connected to a live library database."
)