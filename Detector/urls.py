
from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('predict/', views.predict_disease, name='predict'),
    
    path('api/predict/', views.Ailment.as_view(), name='api_predict'),
    
]
