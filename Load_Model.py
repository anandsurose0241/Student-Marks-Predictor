import joblib
import pandas as pd

# Save केलेला Model Load करा
model = joblib.load("student_marks_model.pkl")

# नवीन Student Data
new_student = pd.DataFrame({
    "StudyHours": [7],
    "Attendance": [92],
    "SleepHours": [8]
})

# Prediction
prediction = model.predict(new_student)

print("Predicted Marks:", round(prediction[0], 2))