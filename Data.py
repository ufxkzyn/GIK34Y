"""
Data.py
-------
Loads and organises the survey data from rawdata/columns.csv and
rawdata/responses.csv.

Run directly for a full overview:
    python Data.py

Or import into any other script:
    from Data import df, col_map, get_group, COLUMN_GROUPS, CATEGORIES
"""

import csv
from pathlib import Path
import pandas as pd


# ── Paths ─────────────────────────────────────────────────────────────────────

BASE_DIR   = Path(__file__).parent          # folder where Data.py lives
RAW_DIR    = BASE_DIR / "rawdata"
COLUMNS_CSV   = RAW_DIR / "columns.csv"
RESPONSES_CSV = RAW_DIR / "responses.csv"

# ── Internal parser ───────────────────────────────────────────────────────────

def _parse_nested_csv(path: Path) -> list[list[str]]:
    """
    Both CSVs wrap every row in an extra layer of quoting, causing
    standard parsers to see the whole row as one giant column name.
    This strips that outer layer and returns plain rows.
    """
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for outer in csv.reader(f):
            if outer:
                rows.append(next(csv.reader([outer[0]])))
    return rows

# ── Column map ────────────────────────────────────────────────────────────────

def _load_col_map() -> pd.DataFrame:
    """
    Returns a DataFrame with columns:
        'original'  – full question text from the survey
        'short'     – abbreviated name used as column header in responses.csv
    """
    rows = _parse_nested_csv(COLUMNS_CSV)
    _, *data = rows   # drop header row

    cleaned = []
    for row in data:
        if len(row) >= 2:
            short    = row[-1].strip()
            original = ", ".join(p.strip() for p in row[:-1])
            cleaned.append({"original": original, "short": short})

    return pd.DataFrame(cleaned)

# ── Responses ─────────────────────────────────────────────────────────────────

# Columns whose values are free-text categories, not Likert 1-5 numbers
_TEXT_COLS = {
    "Smoking", "Alcohol", "Punctuality", "Lying",
    "Gender", "Left - right handed", "Education",
    "Only child", "Village - town", "House - block of flats",
    "Internet usage",
}

def _load_responses() -> pd.DataFrame:
    """
    Returns a DataFrame with 1 010 rows and 150 columns.
    - Likert columns → nullable integer (Int8 or Int16)
    - Categorical text columns → pandas Categorical
    """
    rows = _parse_nested_csv(RESPONSES_CSV)
    header, *data = rows

    df = pd.DataFrame(data, columns=header)

    for col in df.columns:
        if col in _TEXT_COLS:
            df[col] = df[col].str.strip().astype("category")
        else:
            numeric = pd.to_numeric(df[col], errors="coerce")
            col_max = numeric.max(skipna=True)
            dtype   = "Int8" if (pd.isna(col_max) or col_max <= 127) else "Int16"
            df[col] = numeric.astype(dtype)

    return df

# ── Public data objects ───────────────────────────────────────────────────────

col_map: pd.DataFrame = _load_col_map()
"""
150-row mapping table.
  col_map['original']  – full question wording
  col_map['short']     – column name used in `df`
"""

df: pd.DataFrame = _load_responses()
"""
Main data table. 1 010 respondents × 150 columns.
Use df.columns to see all column names.
"""

# ── Column groups ─────────────────────────────────────────────────────────────

COLUMN_GROUPS: dict[str, list[str]] = {
    "Music": [
        "Music", "Slow songs or fast songs", "Dance", "Folk", "Country",
        "Classical music", "Musical", "Pop", "Rock", "Metal or Hardrock",
        "Punk", "Hiphop, Rap", "Reggae, Ska", "Swing, Jazz", "Rock n roll",
        "Alternative", "Latino", "Techno, Trance", "Opera",
    ],
    "Movies": [
        "Movies", "Horror", "Thriller", "Comedy", "Romantic", "Sci-fi",
        "War", "Fantasy/Fairy tales", "Animated", "Documentary", "Western",
        "Action",
    ],
    "Hobbies & Interests": [
        "History", "Psychology", "Politics", "Mathematics", "Physics",
        "Internet", "PC", "Economy Management", "Biology", "Chemistry",
        "Reading", "Geography", "Foreign languages", "Medicine", "Law",
        "Cars", "Art exhibitions", "Religion", "Countryside, outdoors",
        "Dancing", "Musical instruments", "Writing", "Passive sport",
        "Active sport", "Gardening", "Celebrities", "Shopping",
        "Science and technology", "Theatre", "Fun with friends",
        "Adrenaline sports", "Pets",
    ],
    "Phobias": [
        "Flying", "Storm", "Darkness", "Heights", "Spiders", "Snakes",
        "Rats", "Ageing", "Dangerous dogs", "Fear of public speaking",
    ],
    "Health & Habits": [
        "Smoking", "Alcohol", "Healthy eating",
    ],
    "Personality & Values": [
        "Daily events", "Prioritising workload", "Writing notes",
        "Workaholism", "Thinking ahead", "Final judgement", "Reliability",
        "Keeping promises", "Loss of interest", "Friends versus money",
        "Funniness", "Fake", "Criminal damage", "Decision making",
        "Elections", "Self-criticism", "Judgment calls", "Hypochondria",
        "Empathy", "Eating to survive", "Giving", "Compassion to animals",
        "Borrowed stuff", "Loneliness", "Cheating in school", "Health",
        "Changing the past", "God", "Dreams", "Charity",
    ],
    "Social & Lifestyle": [
        "Number of friends", "Punctuality", "Lying", "Waiting",
        "New environment", "Mood swings", "Appearence and gestures",
        "Socializing", "Achievements", "Responding to a serious letter",
        "Children", "Assertiveness", "Getting angry",
        "Knowing the right people", "Public speaking", "Unpopularity",
        "Life struggles", "Happiness in life", "Energy levels",
        "Small - big dogs", "Personality", "Finding lost valuables",
        "Getting up", "Interests or hobbies", "Parents' advice",
        "Questionnaires or polls", "Internet usage", "Finances",
        "Shopping centres", "Branded clothing", "Entertainment spending",
        "Spending on looks", "Spending on gadgets",
        "Spending on healthy eating",
    ],
    "Demographics": [
        "Age", "Height", "Weight", "Number of siblings", "Gender",
        "Left - right handed", "Education", "Only child",
        "Village - town", "House - block of flats",
    ],
}

CATEGORIES: list[str] = list(COLUMN_GROUPS.keys())
"""All available group names: Music, Movies, Hobbies & Interests, Phobias,
Health & Habits, Personality & Values, Social & Lifestyle, Demographics."""


def get_group(group: str) -> pd.DataFrame:
    """
    Slice df to only the columns belonging to the named group.

    Parameters
    ----------
    group : str
        One of the keys in COLUMN_GROUPS / CATEGORIES.

    Returns
    -------
    pd.DataFrame

    Example
    -------
    from Data import get_group
    music_df = get_group("Music")
    phobia_df = get_group("Phobias")
    """
    if group not in COLUMN_GROUPS:
        raise ValueError(
            f"Unknown group '{group}'.\n"
            f"Available groups: {CATEGORIES}"
        )
    cols = [c for c in COLUMN_GROUPS[group] if c in df.columns]
    return df[cols]


def question(short_name: str) -> str:
    """
    Look up the full original question text for a column name.

    Example
    -------
    from Data import question
    print(question("Music"))
    # → 'I enjoy listening to music.'
    """
    match = col_map.loc[col_map["short"] == short_name, "original"]
    if match.empty:
        return f"(no entry found for '{short_name}')"
    return match.iloc[0]


def filter_by(column: str, value) -> pd.DataFrame:
    """
    Return rows where df[column] == value.

    Example
    -------
    from Data import filter_by
    females    = filter_by("Gender", "female")
    city_folk  = filter_by("Village - town", "city")
    graduates  = filter_by("Education", "college/bachelor degree")
    """
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in df.")
    return df[df[column] == value]


def summary(group: str | None = None) -> pd.DataFrame:
    """
    Descriptive statistics for a group (or the whole dataset if group=None).
    Only numeric columns are included.

    Example
    -------
    from Data import summary
    print(summary("Music"))
    print(summary("Demographics"))
    print(summary())          # entire dataset
    """
    target = get_group(group) if group else df
    return target.select_dtypes(include="number").describe().T


# ── Overview when run directly ────────────────────────────────────────────────

if __name__ == "__main__":
    SEP = "─" * 60

    print(SEP)
    print(f"  Responses : {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"  Col map   : {len(col_map)} entries")
    print(SEP)

    # All column names
    print("\nALL COLUMNS")
    for i, col in enumerate(df.columns, 1):
        print(f"  {i:>3}. {col}")

    # Column groups
    print(f"\n{SEP}\nCOLUMN GROUPS")
    for grp, cols in COLUMN_GROUPS.items():
        print(f"\n  [{grp}]  ({len(cols)} columns)")
        print("  " + ",  ".join(cols))

    # Full column map
    print(f"\n{SEP}\nCOLUMN MAP  (original question → short name)")
    print(col_map.to_string(index=False))

    # Numeric summary per group
    print(f"\n{SEP}\nNUMERIC SUMMARY BY GROUP")
    for grp in CATEGORIES:
        grp_df = get_group(grp).select_dtypes(include="number")
        if grp_df.empty:
            continue
        print(f"\n  [{grp}]")
        means = grp_df.mean().sort_values(ascending=False)
        for col, val in means.items():
            print(f"    {col:<35} mean={val:.2f}")

    # Categorical breakdowns
    print(f"\n{SEP}\nCATEGORICAL BREAKDOWNS")
    for col in _TEXT_COLS:
        if col in df.columns:
            print(f"\n  {col}:")
            counts = df[col].value_counts(dropna=False)
            for val, n in counts.items():
                print(f"    {str(val):<40} {n:>5}")

    # Missing values
    print(f"\n{SEP}\nMISSING VALUES  (columns with any nulls)")
    nulls = df.isnull().sum()
    nulls = nulls[nulls > 0].sort_values(ascending=False)
    if nulls.empty:
        print("  None")
    else:
        for col, n in nulls.items():
            print(f"  {col:<40} {n:>4} missing")