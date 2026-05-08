from django.shortcuts import render
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
import numpy as np
import joblib
import re
from difflib import get_close_matches

from Detector.serializers import PredictionSerializer
from Detector.models import Symptom

# ==============================
# LOAD MODEL FILES
# ==============================

model = joblib.load('LogisticRegression_model.pkl')
scaler = joblib.load('scaler.pkl')
label_encoder = joblib.load('label_encoder.pkl')
feature_names = joblib.load("feature_names.pkl")


# ==============================
# CLEAN + NORMALIZATION FUNCTIONS
# ==============================

def normalize(text):
    """
    Convert input into standard format:
    - lowercase
    - remove spaces
    - replace spaces with underscore
    - remove special characters
    """
    text = text.lower().strip()
    text = text.replace(" ", "_")
    text = re.sub(r'[^a-z_]', '', text)
    return text


def correct_symptom(symptom, valid_symptoms):
    """
    Auto-correct spelling using fuzzy matching
    """
    symptom = normalize(symptom)

    match = get_close_matches(symptom, valid_symptoms, n=1, cutoff=0.7)

    if match:
        return match[0]

    return symptom


# ==============================
# HOME PAGE
# ==============================

def home(request):
    symptoms = Symptom.objects.all()
    return render(request, 'dashboard.html', {'symptoms': symptoms})


# ==============================
# HTML PREDICTION VIEW
# ==============================

def predict_disease(request):
    if request.method == 'POST':

        raw_input = request.POST.getlist('symptoms')

        if not raw_input:
            return render(request, 'dashboard.html', {
                'error': 'Please enter at least one symptom.'
            })

        # Normalize feature names (training order safety)
        clean_features = [normalize(f) for f in feature_names]

        # Clean + auto-correct user input
        input_symptoms = [
            correct_symptom(s, clean_features)
            for s in raw_input
        ]

        # Convert to ML vector
        input_vector = [
            1 if symptom in input_symptoms else 0
            for symptom in clean_features
        ]

        input_array = np.array(input_vector).reshape(1, -1)
        input_scaled = scaler.transform(input_array)

        prediction = model.predict(input_scaled)
        predicted_disease = label_encoder.inverse_transform(prediction)[0]

        return render(request, 'results.html', {
            'predicted_disease': predicted_disease
        })

    return render(request, 'dashboard.html')


# ==============================
# API VIEW (POSTMAN / FRONTEND)
# ==============================

class Ailment(APIView):

    def post(self, request):

        serializer = PredictionSerializer(data=request.data)

        if not serializer.is_valid():
            return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)

        raw_input = serializer.validated_data['symptoms']

        if not raw_input:
            return Response({
                "error": "No symptoms provided"
            }, status=status.HTTP_400_BAD_REQUEST)

        clean_features = [normalize(f) for f in feature_names]

        input_symptoms = [
            correct_symptom(s, clean_features)
            for s in raw_input
        ]

        input_vector = [
            1 if symptom in input_symptoms else 0
            for symptom in clean_features
        ]

        input_array = np.array(input_vector).reshape(1, -1)
        input_scaled = scaler.transform(input_array)

        prediction = model.predict(input_scaled)
        predicted_disease = label_encoder.inverse_transform(prediction)[0]

        return Response({
            "predicted_disease": predicted_disease
        })