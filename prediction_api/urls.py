# File: prediction_api/urls.py

from django.urls import path
from . import views

urlpatterns = [
    # 任務 1.2: 預測高品質/低品質
    path('predict-quality/', views.predict_quality, name='predict_quality'),
    
    # 任務 1.3: 預測KMeans分群與風格
    path('get-cluster-style/', views.get_cluster_style, name='get_cluster_style'),
]