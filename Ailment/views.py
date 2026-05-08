from django.shortcuts import render
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
import numpy as np
import joblib
from Detector.serializers import PredictionSerializer
from Detector.models import Symptom

# ==============================
# LOAD TRAINED MODEL FILES
# ==============================

model = joblib.load('LogisticRegression_model.pkl')
scaler = joblib.load('scaler.pkl')
label_encoder = joblib.load('label_encoder.pkl')
feature_names = joblib.load("feature_names.pkl")


# ==============================
# HOME PAGE
# ==============================

def home(request):
    symptoms = Symptom.objects.all()
    return render(request, 'dashboard.html', {'symptoms': symptoms})


# ==============================
# HTML FORM PREDICTION
# ==============================

def predict_disease(request):
    if request.method == 'POST':

        input_symptoms = request.POST.getlist('symptoms')

        if not input_symptoms:
            return render(request, 'dashboard.html', {
                'error': 'Please select at least one symptom.'
            })

        # 🔥 USE feature_names (NOT database order)
        input_vector = [
            1 if symptom in input_symptoms else 0
            for symptom in feature_names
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
# API VIEW (POSTMAN)
# ==============================

class Ailment(APIView):

    def post(self, request):

        serializer = PredictionSerializer(data=request.data)

        if not serializer.is_valid():
            return Response(
                {'errors': serializer.errors},
                status=status.HTTP_400_BAD_REQUEST
            )

        input_symptoms = serializer.validated_data['symptoms']

        if not input_symptoms:
            return Response(
                {"error": "No symptoms provided"},
                status=status.HTTP_400_BAD_REQUEST
            )

        input_vector = [
            1 if symptom in input_symptoms else 0
            for symptom in feature_names
        ]

        input_array = np.array(input_vector).reshape(1, -1)

        input_scaled = scaler.transform(input_array)

        prediction = model.predict(input_scaled)
        predicted_disease = label_encoder.inverse_transform(prediction)[0]

        return Response({
            "predicted_disease": predicted_disease
        })