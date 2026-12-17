def recommendations(values: dict, predicted_grade: float) -> list[str]:
    suggestions = []
    if values.get("studytime", 0) <= 2:
        suggestions.append("Increase structured study time and maintain a consistent weekly timetable.")
    if values.get("failures", 0) > 0:
        suggestions.append("Seek subject-specific tutoring and meet teachers to address prior failure areas.")
    if values.get("absences", 0) > 10:
        suggestions.append("Improve attendance and discuss barriers to regular class participation.")
    if values.get("G1") is not None and values.get("G2") is not None:
        if values["G2"] < values.get("G1", values["G2"]):
            suggestions.append("Review the recent grade decline and prioritize weaker subjects.")
    if values.get("famsup") == "no":
        suggestions.append("Create a support plan with teachers, mentors, or family members.")
    if values.get("internet") == "no":
        suggestions.append("Use school or public library access for online learning resources.")
    if predicted_grade < 10:
        suggestions.append("Arrange an early academic support meeting and set short-term measurable goals.")
    if not suggestions:
        suggestions.append("Maintain current study habits and use regular practice tests to sustain performance.")
    return suggestions


def risk_assessment(grade: float, failures: int = 0, absences: int = 0) -> str:
    if grade < 8 or failures >= 2 or absences > 20:
        return "High"
    if grade < 12 or failures >= 1 or absences > 10:
        return "Medium"
    return "Low"
