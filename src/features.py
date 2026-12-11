import pandas as pd

def add_engineered_features(df):
    """Create placement-related scores from the original input columns."""
    data = df.copy()

    # Convert skill values to a common 0-10 scale before combining them.
    data["Technical_Strength_Score"] = (
        data["Programming_Skill"] + data["Problem_Solving"]
    ) / 2

    # Scale counts to 0-10 so one count column does not dominate the score.
    practical = (
        (data["Projects_Completed"] / 15) * 10
        + (data["Certifications"] / 8) * 10
        + (data["Internships"] / 5) * 10
        + (data["Hackathons"] / 10) * 10
    ) / 4
    data["Practical_Experience_Score"] = practical

    # Convert English level into a 0-10 score.
    english_map = {"Basic": 3.33, "Intermediate": 6.67, "Advanced": 10}
    english_score = data["English_Proficiency"].map(english_map).fillna(0)

    data["Communication_Score"] = (
        data["Communication_Skills"] + data["Teamwork"] + english_score
    ) / 3

    data["Interview_Readiness_Score"] = (
        data["Resume_Score"] / 10 + data["Interview_Score"] / 10
    ) / 2

    github = data["GitHub_Profile"].map({"Yes": 10, "No": 0}).fillna(0)
    linkedin = data["LinkedIn_Profile"].map({"Yes": 10, "No": 0}).fillna(0)
    leadership = data["Leadership_Experience"].map({"Yes": 10, "No": 0}).fillna(0)

    data["Professional_Profile_Score"] = (
        github + linkedin + leadership + (data["Hackathons"] / 10 * 10)
    ) / 4

    return data
