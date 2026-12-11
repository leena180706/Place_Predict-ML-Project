
import pandas as pd
import os

CSV_PATH = "data/student_career_success_dataset.csv"
CLEAN_PATH = "data/cleaned_student_career_success_dataset.csv"


def load_dataset():

    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(
            "CSV file not found inside the data folder. "
            "Check the filename and location."
        )

    df = pd.read_csv(CSV_PATH)

    return df


def clean_dataset(df):

    print("\nOriginal Dataset Shape:", df.shape)

    # 1. Remove extra spaces from column names
    df.columns = df.columns.str.strip()

    # 2. Remove extra spaces from text values
    for column in df.select_dtypes(include="object").columns:
        df[column] = df[column].str.strip()

    # 3. Remove duplicate rows
    duplicates = df.duplicated().sum()
    df = df.drop_duplicates()

    print("\nDuplicate Rows Removed:", duplicates)

    # 4. Remove duplicate student IDs
    if "Student_ID" in df.columns:
        duplicate_ids = df["Student_ID"].duplicated().sum()

        df = df.drop_duplicates(
            subset=["Student_ID"],
            keep="first"
        )

        print("Duplicate Student IDs Removed:", duplicate_ids)

    # 5. Convert numerical columns
    numeric_columns = [
        "Age",
        "Attendance_Percentage",
        "Study_Hours_Per_Week",
        "CGPA",
        "Programming_Skill",
        "Projects_Completed",
        "Certifications",
        "Hackathons",
        "Internships",
        "Resume_Score",
        "Communication_Skills",
        "Teamwork",
        "Problem_Solving",
        "Interview_Score",
        "Employability_Score",
        "Starting_Salary_USD"
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    # 6. Handle target column
    if "Placement_Status" not in df.columns:
        raise ValueError(
            "Placement_Status column not found!"
        )

    df["Placement_Status"] = (
        df["Placement_Status"]
        .astype("string")
        .str.strip()
        .str.title()
    )

    df = df[
        df["Placement_Status"].isin(
            ["Placed", "Not Placed"]
        )
    ].copy()

    # 7. Check invalid numerical values
    valid_ranges = {
        "Attendance_Percentage": (0, 100),
        "CGPA": (0, 4),
        "Programming_Skill": (0, 10),
        "Communication_Skills": (0, 10),
        "Teamwork": (0, 10),
        "Problem_Solving": (0, 10),
        "Resume_Score": (0, 100),
        "Interview_Score": (0, 100)
    }

    for column, limits in valid_ranges.items():

        if column in df.columns:

            minimum, maximum = limits

            invalid = (
                (df[column] < minimum) |
                (df[column] > maximum)
            )

            df.loc[invalid, column] = pd.NA

    # 8. Display missing values
    print("\nMissing Values in Each Column:")
    print(df.isnull().sum())

    print(
        "\nTotal Missing Values:",
        df.isnull().sum().sum()
    )

    # 9. Display final dataset shape
    print("\nFinal Dataset Shape:", df.shape)

    return df


def main():

    print("Loading Dataset...")

    df = load_dataset()

    print("Cleaning Dataset...")

    cleaned_df = clean_dataset(df)

    os.makedirs("data", exist_ok=True)

    cleaned_df.to_csv(
        CLEAN_PATH,
        index=False
    )

    print("\nDataset Cleaning Completed!")
    print("Cleaned Dataset Saved At:", CLEAN_PATH)


if __name__ == "__main__":
    main()
