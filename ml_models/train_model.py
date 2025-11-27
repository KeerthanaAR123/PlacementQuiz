import pandas as pd
from sklearn.linear_model import LogisticRegression
import pickle
import os  # <--- IMPORT THIS

# 1. Setup the Path dynamically
# This gets the directory where THIS script is located
base_dir = os.path.dirname(os.path.abspath(__file__))
# This joins that directory with the filename
model_path = os.path.join(base_dir, 'placement_model.pkl')

print(f"Saving model to: {model_path}") # Debug print to show you where it's going

# 2. Create Dummy Data
data = {
    'quiz_score': [10, 20, 30, 50, 60, 80, 90, 95],
    'time_taken_min': [30, 25, 20, 15, 10, 15, 10, 5],
    'placed': [0, 0, 0, 0, 1, 1, 1, 1] 
}
df = pd.DataFrame(data)

# 3. Train Model
X = df[['quiz_score', 'time_taken_min']]
y = df['placed']
model = LogisticRegression()
model.fit(X, y)

# 4. Save Model using the absolute path
try:
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print("Success! Model trained and saved.")
except Exception as e:
    print(f"Error saving file: {e}")