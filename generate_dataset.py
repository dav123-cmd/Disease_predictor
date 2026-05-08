import pandas as pd# Importing the pandas library for data manipulation and analysis
import random# Importing the random library to generate random numbers for symptom presence

# 20 symptoms
symptoms = [
    "fever", "cough", "headache", "fatigue", "vomiting",
    "chest_pain", "rash", "sweating", "nausea", "dizziness",
    "shortness_of_breath", "joint_pain", "abdominal_pain",
    "loss_of_appetite", "weight_loss", "blurred_vision",
    "thirst", "palpitations", "diarrhea", "body_ache"
]

# 20 diseases with their core symptoms
disease_symptom_map = {
    "Flu": ["fever", "cough", "headache", "fatigue", "body_ache"],
    "Malaria": ["fever", "sweating", "headache", "nausea", "fatigue"],
    "Typhoid": ["fever", "abdominal_pain", "loss_of_appetite", "fatigue"],
    "COVID19": ["fever", "cough", "shortness_of_breath", "fatigue"],
    "Pneumonia": ["fever", "cough", "chest_pain", "shortness_of_breath"],
    "Asthma": ["cough", "shortness_of_breath", "chest_pain"],
    "Tuberculosis": ["cough", "weight_loss", "fatigue", "sweating"],
    "Diabetes": ["thirst", "weight_loss", "blurred_vision", "fat",]
    "Hypertension": ["headache", "chest_pain", "dizziness"],
    "Heart Disease": ["chest_pain", "palpitations", "shortness_of_breath"],
    "Migraine": ["headache", "nausea", "dizziness"],
    "Food Poisoning": ["vomiting", "nausea", "diarrhea", "abdominal_pain"],
    "Dengue": ["fever", "rash", "joint_pain", "headache"],
    "Cholera": ["diarrhea", "vomiting", "fatigue"],
    "Gastritis": ["abdominal_pain", "nausea", "loss_of_appetite"],
    "Arthritis": ["joint_pain", "fatigue"],
    "Anemia": ["fatigue", "dizziness", "palpitations"],
    "Kidney Infection": ["fever", "abdominal_pain", "nausea"],
    "Allergy": ["rash", "cough"],
    "Bronchitis": ["cough", "chest_pain", "fatigue"]
}

data = []# Initialize an empty list to store the generated dataset

rows_per_disease = 100  # 20 diseases × 100 = 2000 rows for generating a balanced dataset

for disease, core_symptoms in disease_symptom_map.items():# Loop through each disease and its core symptoms
    for _ in range(rows_per_disease):# Generate a row for each disease

        row = {}# Initialize an empty dictionary to represent a single row of the dataset

        for symptom in symptoms:
            if symptom in core_symptoms:
                # Core symptoms appear with high probability
                row[symptom] = 1 if random.random() < 0.8 else 0
            else:
                # Other symptoms appear rarely
                row[symptom] = 1 if random.random() < 0.1 else 0

        row["disease"] = disease# Add the disease label to the row
        data.append(row)# Append the row to the dataset

# Convert to DataFrame
df = pd.DataFrame(data)

# Shuffle dataset
df = df.sample(frac=1).reset_index(drop=True)

# Save CSV
df.to_csv("disease_dataset.csv", index=False)

print("2000-row dataset generated successfully!")