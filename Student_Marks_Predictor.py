import pandas as pd 
df = pd.read_csv("student_marks.csv")
print(df.head())
print("\nShape:",df.shape)
print("\nColumns:")
print(df.columns)


df =pd.read_csv("student_marks.csv")
print("First 5 Rows :")
print(df.head())
print("\nData Information:")
print(df.info())
print("\nStatistics:")
print(df.describe())
print("\nMissing Values:")
print(df.isnull().sum())

X = df[["StudyHours","Attendance","SleepHours"]]
y = df["Marks"]

print("Features (X):")
print(X.head())
print("\nTarget (y):")
print(y.head())

from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test = train_test_split(
    X,y,
    test_size=0.25,
    random_state=42
)
print("X Train:")
print(X_train)
print("\nX Test")
print(X_test)

print("Y Train:")
print(y_train)

print("\nY Test:")
print(y_test)

from  sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(X_train,y_train)
print("Model Trained Successfully!")

new_student = pd.DataFrame({
    "StudyHours":[6],
    "Attendance":[88],
    "SleepHours":[8]
})
prediction = model.predict(new_student)
print("Predicted Makrs:",round(prediction[0],2))

score = model.score(X_test,y_test)
print("Model Score:",score)
import joblib
joblib.dump(model,"student_marks_model.pkl")
print("Model Saved Successfully!")