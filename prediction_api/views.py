# Create your views here.
# File: prediction_api/views.py

import os
import joblib
import json
import traceback
import numpy as np
import pandas as pd
from rest_framework.decorators import api_view
from rest_framework.response import Response
from django.conf import settings
from sklearn.tree import export_text


# 設置模型路徑 (絕對路徑確保在任何地方都能載入)
MODEL_DIR = os.path.join(settings.BASE_DIR, 'prediction_api', 'models')
DT_MODEL_PATH = os.path.join(MODEL_DIR, 'api_wine_quality_dt_model.pkl')
SCALER_PATH = os.path.join(MODEL_DIR, 'scaler.pkl')
KMEANS_MODEL_PATH = os.path.join(MODEL_DIR, 'api_kmeans_model_n4.pkl')
STYLE_MAP_PATH = os.path.join(MODEL_DIR, 'style_map.json')
SHAP_EXPLAINER_PATH = os.path.join(MODEL_DIR, 'shap_wine_quality_dt_model.pkl')

# --- 全域模型載入與解包 ---
# 最佳實踐：只在伺服器啟動時載入一次模型
try:
    DT_MODEL = joblib.load(DT_MODEL_PATH)
    SCALER = joblib.load(SCALER_PATH)
    SHAP_LOADED_DATA = joblib.load(SHAP_EXPLAINER_PATH)
    EXPLAINER = SHAP_LOADED_DATA['explainer']
    FEATURE_INFO = SHAP_LOADED_DATA['feature_info']
    

    if not hasattr(SCALER, 'mean_'):
        raise AttributeError("Loaded Scaler does not have 'mean_' attribute. It was not fitted correctly.")
    print("✅ DT Model, Scaler and SHAP explainer loaded successfully.")

    KMEANS_MODEL = joblib.load(KMEANS_MODEL_PATH)
    with open(STYLE_MAP_PATH, 'r', encoding='utf-8') as f:
        # 確保風格映射是 {ID(str): Style(str)} 格式
        STYLE_MAP = json.load(f) 
    print("✅ K-Means Model and Style Map loaded successfully.")

except FileNotFoundError as e:
    print(f"❌ ERROR: Model file not found. Please check path: {e}")
    # 在實際部署時，可以選擇拋出錯誤讓伺服器無法啟動
    DT_MODEL = None
    SCALER = None
    EXPLAINER = None
    FEATURE_INFO = None

    print(f"❌ ERROR: K-Means file not found. Please check path: {e}")
    KMEANS_MODEL = None
    STYLE_MAP = {}
 

def sort_shap_values(feature_names, shap_values): # SHAP 排序表
    shap_dict = {"Feature": feature_names,
                "shap_value": shap_values
                }
    sort_values = pd.DataFrame(shap_dict).sort_values(by="shap_value", ascending=False)
    return sort_values

def shap_explain(explainer, feature_names, input_scaled, output_pred):
    shap_info = explainer(input_scaled)
    shap_values = shap_info[0, :, output_pred].values
    base_values = shap_info[0, :, output_pred].base_values
    shap_values_sort = sort_shap_values(feature_names, shap_values)
    return shap_values_sort, base_values

def cluster_chemical_desc(input_array):
    overall_mean={"fixed acidity(固定酸)":8.319637,
                    "volatile acidity(揮發酸)":0.527821,
                    "citric acid(檸檬酸)":0.270976,
                    "residual sugar(殘糖)":2.538806,
                    "chlorides(氯化物（鹽分)":0.087467,
                    "free sulfur dioxide(游離 SO₂)":15.874922,
                    "total sulfur dioxide(總 SO₂)":46.467792,
                    "density(密度)":0.996747,
                    "pH(酸鹼值)":3.311113,
                    "sulphates(硫酸鹽)":0.658149,
                    "alcohol(酒精濃度)":10.422983}
    overall_mean_values = np.array(list(overall_mean.values())).reshape(1, -1)
    chemical_features_values = (input_array/overall_mean_values).round(2)*100-100
    overall_mean_keys = list(overall_mean.keys())
    chemical_features_desc=""
    for i in range(len(overall_mean_keys)):
        str1 = f"{overall_mean_keys[i]}"
        str2 = f"{'高' if chemical_features_values[0][i]>0 else '低'}{abs(int(chemical_features_values[0][i]))}%"
        chemical_features_desc += str1+str2+","
    return chemical_features_desc

    
@api_view(['POST'])
def predict_quality(request):
    """
    API: 接收 11 個特徵，使用 Decision Tree 預測紅酒的高/低品質。
    """
    
    if DT_MODEL is None or SCALER is None:
        return Response({"error": "DT Model not loaded. Server configuration issue."}, status=500)


    try:
        # 輸入數據:一個包含 11 個數值的列表或字典
        data = request.data.get('features') 
        if not data or len(data) != 11:
            return Response({"error": "Need 11 features."}, status=400)

        # 數據處理與預測
        input_array = np.array(data).reshape(1, -1)
        input_scaled = SCALER.transform(input_array)
        prediction = DT_MODEL.predict(input_scaled)[0]
        pred_label = "高品質" if int(prediction) == 1 else "低品質"

        # 模型資訊
        model_summary = f"模型類型：Decision Tree（深度={DT_MODEL.get_depth()}）"
        feature_names = FEATURE_INFO.index.to_list()
        model_rules = export_text(DT_MODEL, feature_names=feature_names)
        
        # 特徵描述
        shap_values_sort, base_values = shap_explain(EXPLAINER, feature_names, input_scaled, prediction)

        # 返回結果
        return Response({
            "quality_prediction": prediction,
            "pred_label": pred_label,
            "model_summary": model_summary,
            "model_rules": model_rules,
            "shap_values_sort": shap_values_sort,
            "base_values": base_values,
        })
          
    except Exception as e:
        # 處理模型運行時的錯誤
        print(f"!!! Django 預測出錯: {str(e)}")
        traceback.print_exc() # 印出完整錯誤行號
        return Response({"error": str(e)}, status=500)
    


@api_view(['POST'])
def get_cluster_style(request):
    """
    API: 接收 11 個特徵，使用 K-Means 預測紅酒分群和風格。
    """
    if KMEANS_MODEL is None or SCALER is None:
        return Response({"error": "K-Means Model not loaded. Server configuration issue."}, status=500)
    
    
    try:
        # 輸入數據:一個包含 11 個數值的列表或字典
        data = request.data.get('features') 
        if not data or len(data) != 11:
            return Response({"error": "Need 11 features."}, status=400)
        
        # 數據處理與預測
        input_array = np.array(data).reshape(1, -1)
        input_scaled = SCALER.transform(input_array)
        cluster_id = KMEANS_MODEL.predict(input_scaled)[0]
        
        # 獲取風格描述
        cluster_id_str = str(cluster_id)
        style_desc = STYLE_MAP.get(cluster_id_str, "未知風格 (ID: {})".format(cluster_id_str))
        style_desc["chemical_features"]=cluster_chemical_desc(input_array)
        
        # 返回結果
        return Response({
            "cluster_id": int(cluster_id),
            "style_desc": style_desc
        })
        
    except Exception as e:
        # 處理模型運行時的錯誤
        print(f"!!! Django 預測出錯: {str(e)}")
        traceback.print_exc() # 印出完整錯誤行號
        return Response({"error": str(e)}, status=500)