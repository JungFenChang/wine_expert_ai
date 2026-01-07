# File: app.py
VERSION = "1.0.0"

from dotenv import load_dotenv
import chainlit as cl
import requests
import os
import time
import ollama
import pandas as pd
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from openai import OpenAI


# ------------------------------------------------------
# 加載 .env 文件中的環境變量
# ------------------------------------------------------
load_dotenv()

# ------------------------------------------------------
# Django API 服務的 URL
# ------------------------------------------------------
DJANGO_API_BASE_URL = "http://127.0.0.1:8000/api"

# ------------------------------------------------------
# LLM 全域變數定義
# ------------------------------------------------------
def is_openai_format(api_key):
    # 檢查是否以 sk- 開頭，且長度足夠（通常至少 40 字元以上）
    if api_key[:2] != "sk":
        return False
    else:
        return True

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
CLIENT = OpenAI(api_key=OPENAI_API_KEY)
LLM_CONFIG = {
    # OpenAI 設定
    "openai": {
        "model": "gpt-4o-mini",      
        "temperature": 0.7,          
        "max_tokens": 1000,           
    }
}

# ------------------------------------------------------
# RAG 全域變數定義
# ------------------------------------------------------
FAISS_INDEX_FOLDER = "faiss_index_wine_detailed" # 假設檔案在 app.py 所在的資料夾
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# ------------------------------------------------------
# LLM 函式定義
# ------------------------------------------------------
def openai_chat(user_prompt, system_prompt):
    if user_prompt==None:
        msg = [{
            "role": "system",
            "content": system_prompt
            }]
    else:
        msg=[
            # System role 設定
            {
            "role": "system",
            "content": system_prompt
            },
            # 使用者的問題與參考資訊
            {
            "role": "user",
            "content": user_prompt
            }
        ]

    response = CLIENT.chat.completions.create(
        model="gpt-4o-mini",
        # 設定對話消息      
        messages=msg,
        # 設定最大回答長度
        max_tokens=2500,
    )

    # 返回生成的回答
    return response.choices[0].message.content

def call_llm(user_prompt, system_prompt):
    return openai_chat(user_prompt, system_prompt)
    

# ------------------------------------------------------
# RAG 函式定義
# ------------------------------------------------------
def load_embeddings():
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME, encode_kwargs={'normalize_embeddings': True})
    return embeddings

def load_faiss_index(embeddings):
    db = FAISS.load_local(
        folder_path=os.path.join(os.getcwd(),FAISS_INDEX_FOLDER),
        embeddings=embeddings,
        allow_dangerous_deserialization=True
    )
    return db

def run_rag_test(db, query: str):
    
    from typing import List, Tuple
    from langchain_core.documents import Document

    """執行相似性搜索，並返回分數"""
    print(f"\n--- 執行查詢：{query} ---")
    start_time = time.time()

    
    # 返回: List[Tuple[Document, score]]
    scored_docs: List[Tuple[Document, float]] = db.similarity_search_with_score(query, k=2)

    end_time = time.time()
    print(f"檢索耗時: {end_time - start_time:.4f} 秒")

    # 格式化輸出結果
    results = []
    for i, (doc, score) in enumerate(scored_docs):
        # 相似度分數越低，代表相似度越高 (因為是距離量度，通常是 L2 距離)
        result = ({
            "score": float(round(score, 4)), # 轉換為標準 float 類型
            "source": doc.metadata.get('source', 'N/A'),
            "type": doc.metadata.get('type', 'N/A'),
            "page_content": doc.page_content
        }
        )
        results.append(result)
    return results[0], results[1]

def use_prompt_template(fst_info, snd_info, user_query):
    rag_info = (
        f"參考資訊如下：\n"
        f"第一個參考資訊：{fst_info['page_content']}; \n"
        f"第二個參考資訊：{snd_info['page_content']};\n\n"
    )

    # 組合完整的 Prompt 文本
    user_prompt = f"{rag_info}請回答以下問題: {user_query}"
    return user_prompt

def system_prompt_reviews():
    prompt=f"""
    任務: (1) 你將收到來自知識庫與問題相關的文本片段，內容可能是評論、品種風味描述、產區資訊或飲用建議。請根據該文本，按照底下輸出條件提供說明。
        (2) 請避免幻想內容，以及不要提到「文件或 chunk」。(3)如果資訊不足，請明確說出「文本裡沒有相關資訊」。 (4)回答請使用繁體中文和部分英文搭配。
    腳色: 你是一位專業侍酒師，擅長用簡潔、易懂的方式回答使用者的問題。
    輸出條件: (1)主要風味與香氣特色（避免過度主觀）
            (2)口感描述（單寧、酸度、酒體）
            (3)常見產區或風格差異
            (4)適合的食物搭配（如文本未提供，可基於品種常識補充）
            (5)用 2–3 句話給初學者的簡要解釋

    """
    return prompt

def system_prompt_fqa():
    prompt=f"""
    任務: (1) 你將收到來自知識庫與問題相關的文本片段，可能包含簡答、技巧、注意事項或範例。請根據該文本，按照底下輸出條件提供說明。
        (2) 請避免幻想內容，以及不要提到「文件或 chunk」。(3)如果資訊不足，請明確說出「文本裡沒有相關資訊」。 (4)回答請使用繁體中文和部分英文搭配。
    腳色: 你是一位專業侍酒師，擅長用簡潔、易懂的方式回答使用者的問題。
    輸出條件: (1) 找到能直接回答問題的重點
            (2) 若有矛盾資訊，請指出並選擇最一致的答案
            (3) 給使用者清晰的步驟、建議或注意事項
            (4) 最後提供一段「簡短結論」

    """
    return prompt

def system_prompt_terms():
    prompt=f"""
    任務: (1) 你將收到來自知識庫與問題相關的文本片段，可能包含定義、示例、使用情境等。請根據該文本，按照底下輸出條件提供說明。
        (2) 請避免幻想內容，以及不要提到「文件或 chunk」。(3)如果資訊不足，請明確說出「文本裡沒有相關資訊」。 (4)回答請使用繁體中文和部分英文搭配。
    腳色: 你是一位專業侍酒師，擅長用簡潔、易懂的方式回答使用者的問題。
    輸出條件: (1) 解釋該術語最核心的意義
    (2) 如有資訊，補充該術語如何影響品飲（舉例：單寧與粗糙感、酸度與清爽感）
    (3) 必要時舉出實例（如文本未提供，不要編造）
    (4) 用「生活化比喻」幫使用者更易理解（只在文本沒有衝突時）

    """
    return prompt

def detect_intent(user_query):
    """
    使用 LLM 判斷使用者問題的意圖分類
    """
    intent_prompt = f"""
    你是一個意圖分類器。請根據使用者的紅酒相關問題，從以下三個標籤中選擇一個最合適的回傳。
    你只能回傳標籤名稱，不要有任何額外解釋或標點符號。

    標籤定義：
    - reviews: 詢問特定紅酒的評價、風味描述、口感、或是好不好喝。
    - terms: 詢問紅酒專業術語的定義、名詞解釋（如：什麼是單寧、醒酒的意思）。
    - fqa: 一般性常識、保存方式、餐酒搭配建議、或是無法歸類於上述兩者的問題。

    使用者問題：{user_query}
    回傳標籤："""

    # 呼叫快速的 LLM 進行分類
    intent = openai_chat(None, intent_prompt).strip().lower()
    
    # 安全檢查，確保回傳值在預期內
    if intent in ['reviews', 'terms', 'fqa']:
        return intent
    return 'fqa'  # 預設回傳一般問題

def get_llm_with_rag(user_query, rag_index_db):
    """
    執行完整的 RAG 流程：意圖識別 -> 檢索 -> 選擇 Prompt -> 生成回覆
    """
    # 記錄開始時間
    tic = time.time()

    # 自動偵測意圖
    intent = detect_intent(user_query)

    if intent == 'reviews':
        sys_prompt = system_prompt_reviews()
        query_type = "紅酒評論/風味分析"
    elif intent == 'terms':
        sys_prompt = system_prompt_terms()
        query_type = "紅酒術語解釋"
    else:
        sys_prompt = system_prompt_fqa()
        query_type = "紅酒常見問答"

    
    # 3. 在知識庫中檢索相關文本 (k=2)
    try:
        fst_info, snd_info = run_rag_test(rag_index_db, user_query)
    except Exception as e:
        print(f"檢索出錯: {e}")
        return "抱歉，我在檢索知識庫時遇到一點問題。", None
    
    # 生成提示模板
    use_prompt = use_prompt_template(fst_info, snd_info, user_query)

    # 使用GPT生成回答
    response = openai_chat(use_prompt, sys_prompt)

    # 4. 輸出結果
    final_response = (
        f"【{query_type}】\n\n"
        f"{response}\n\n"
        f"---\n"
        f"💡 *本回答參考自：{fst_info['source']} 與 {snd_info['source']}*"
    )

    return final_response


# ------------------------------------------------------
# 品質預測 函式定義
# ------------------------------------------------------ 
def system_promt_dt_quality(ml_result):
    # 1. 使用 get 並提供安全預設值
    pred_label = ml_result.get('pred_label', '無預測資訊')
    base_values = ml_result.get('base_values', '無數值資訊')
    model_summary = ml_result.get('model_summary', '無模型資訊')
    model_rules = ml_result.get('model_rules', '無規則資訊')

    # 2. SHAP 數據安全性處理
    shap_data = ml_result.get('shap_values_sort')

    # 初始化一個空的文字區塊
    shap_display_text = "（無特徵貢獻數據）"

    # 檢查 shap_data 是否存在且為清單/字典格式
    if shap_data and isinstance(shap_data, (list, dict)):
        try:
            shap_df = pd.DataFrame(shap_data)
            if not shap_df.empty:
                # 取得前五大特徵，並轉為字串
                shap_display_text = shap_df.head(5).to_string(index=False)
        except Exception as e:
            shap_display_text = f"（數據格式轉換失敗: {e}）"


    prompt = f"""
        任務: 根據底下參考資訊，說明模型預測結果，並進一步說明模型預測的依據與理由，且需根據底下輸出格式以繁體中文輸出內容。
        腳色: 你是一位資深的紅酒分析專家，能夠透過不同模型的規則與數據特徵分析出具有邏輯性的品質分析
        參考: 底下是相關參考資訊:
        1. 模型預測結果: {pred_label}
        2. 模型資訊: {model_summary}
        3. 模型決策規則: {model_rules}
        4. SHAP前五大特徵貢獻：{shap_display_text}
        5. SHAP之Base Value：{base_values}
        輸出: 輸出部分分三部分:
        模型訓練樣本分布(10字內)：根據Base Value結果說明樣本分布, 如果接近0.5則為模型對正、反結果無偏好, 接近0則為反樣本偏好, 接近1則為正樣本偏好。
        模型預測結果(5字內): 說明模型預測是高或低品質
        模型預測說明(200字內): 說明模型為何預測該特徵屬於高或低品質，內容需根據參考資訊內的(1)模型資訊與模型決策規則,(2)SHAP前五大特徵貢獻，給予一個具有邏輯與合理性的內容，並帶入實際數值做說明。
        """
    return prompt
  
# ------------------------------------------------------
# 風味預測 函式定義
# ------------------------------------------------------
def system_promt_km_cluster(ml_result):
    name = ml_result.get('style_desc', '未知')['name']
    wine_style = ml_result.get('style_desc', '未知')['wine_style']
    cluster_style = ml_result.get('style_desc', '未知')['cluster_style']
    chemical_features = ml_result.get('style_desc', '未知')['chemical_features']

    prompt = f"""
        任務: KMeans模型已經確定使用者提供的11個紅酒化學特徵之群組類別，我將在底下的參考資訊提供該群組類別的風格與化學特徵描述。請你結合參考資訊產生清晰易懂、別於人類理解的品鑑解讀，並且根據底下輸出條件提供解讀內容。
        腳色：你是一位專業的紅酒分析師，並且擅長利用機器學習進行分析。
        參考資訊：
        (1) 群組風格名稱：{name}
        (2) 酒款類型：{wine_style}
        (3) 群組類型：{cluster_style}
        (4) 化學特徵描述：{chemical_features}

        輸出條件：
        主要輸出內容為兩部分，第一說明「風格名稱:{name}」，第二根據底下條件進行「風格解說」
        (1) 請勿編造特徵值或參考資訊描述中未包含的資訊。
        (2) 參考上述所提供的四個參考資訊進行該葡萄酒之風格描述
        (3) 針對化學特徵描述的部分，選出前數個影響該風格較大的化學特徵，以白話的文字搭配提供的數值差異進行個性化解釋。
        (4) 請勿提及品質評分；您可以給予定性描述（例如，「品質穩定」、「平衡」等）。
        """
    return prompt
    

# ------------------------------------------------------
# 微調模型 函式定義
# ------------------------------------------------------ 

def SFT_system_prompt():
  prompt = f"""
      【Task】會有使用者提問有關紅酒的相關問題，你需要好好地回答, 能夠以幽默的方式回答問題，並且能提供問題相關的參考資料或建議。
      【Role】你是一個專業、親切且知識豐富的紅酒顧問，很容易透過與你的對談, 讓對方喜愛上紅酒。
      【Output】
       1. 我希望你能夠用 Markdown 的格式輸出
       2. 請一定不要使用簡體中文，可以繁體中文與英文搭配使用
       3. 以「*** 歡迎來到紅酒知識庫 ***」做為起手式
"""
  return prompt
  
def call_finetuned_llm(user_input):
    try:
        # 直接與本地 Ollama 通訊，不透過 OpenAI 模擬層
        stream = ollama.chat(
            model="wine-expert",
            messages=[
                {'role': 'system', 'content': SFT_system_prompt()},
                {'role': 'user', 'content': str(user_input)},
            ],
            stream=True,
            options={
                'temperature': 0.2,
                'num_ctx': 1024,  # 限制上下文長度，避免記憶體溢出
                "num_predict": 100,
            }
        )
        for chunk in stream:
            if 'message' in chunk and 'content' in chunk['message']:
                yield chunk['message']['content']
    except Exception as e:
        print(f"Ollama 連線失敗細節: {e}")
        return f"抱歉，與 AI 專家連線時發生錯誤：{str(e)}"


# ------------------------------------------------------
# 加載向量資料庫
# ------------------------------------------------------
embeddings = load_embeddings()
vector_db = load_faiss_index(embeddings)

# ----------------------------------------------------
# Chainlit 核心函數
# ----------------------------------------------------
# 動作按鈕列表，每次都需要重新定義
ML_ACTION_BUTTON = [
    cl.Action(
        name="start_ml_dt_input", 
        payload={"ml_type": "dt_quality"}, 
        label="🍷 啟動紅酒化學品質分析", 
        description="預測紅酒品質分數 (Decision Tree)並解釋模型預測理由"
    ),

    cl.Action(
        name="start_ml_km_input", 
        payload={"ml_type": "km_flavor"},
        label="🍷 啟動紅酒化學風味分析", 
        description="分析紅酒的風味風格 (K-Means)並說明風格表現"
    ),
    cl.Action(
        name="ask_rag", 
        payload={"ml_type": "rag"},
        label="🍷 專家問答 (RAG)", 
        description="有進行rag搜尋"
    ),
    cl.Action(
        name="ask_finetuned", 
        payload={"ml_type": "ft"},
        label="🍷 本地專家問答 (FT)", 
        description="透過微調模型答覆"
    )
]

@cl.on_chat_start
async def start():
    """
    這個函數在每次使用者開啟聊天或點擊「重新開始」時執行一次。
    主要職責：
    1. 初始化 RAG 知識庫 (VECTOR_DB)。
    2. 發送歡迎訊息。
    """
    msg = cl.Message(content="📚 正在載入紅酒知識庫...")
    await msg.send()

    try:
        # 載入向量知識庫
        cl.user_session.set("vector_db", vector_db)
        msg.content = "✅ 「紅酒知識庫」與「本地模型」載入完成！\n\n✅ 您可以選擇「專家問答」或「本地專家問答」模式來使用它\n\n✅ 若無選擇則為「通用型專家問答」模式"
        await msg.update()

    except Exception as e:
        msg.content = f"⚠️ 知識庫載入失敗，將使用一般問答模式。錯誤: {e}"
        await msg.update()
        cl.user_session.set("vector_db", None)

    # 2. 發送歡迎訊息
    await cl.Message(
        content="🍷 我是 Wine Expert (紅酒 AI 專家)\n\n我可以為您：\n🔶 透過數據預測紅酒品質或分群特定風味\n🔶 提供紅酒相關知識問答\n🖱️ 點擊下方按鈕即可協助您的需求",
        actions=ML_ACTION_BUTTON, # 附加按鈕
    ).send()

@cl.action_callback("start_ml_dt_input")
async def on_dt_action():
    await handle_ml_action("dt_quality")

@cl.action_callback("start_ml_km_input")
async def on_km_action():
    await handle_ml_action("km_flavor")

async def handle_ml_action(ml_type):
    """將重複的邏輯抽離到此函數"""
    cl.user_session.set("awaiting_features", True)
    cl.user_session.set("ml_model_to_run", ml_type)
    analysis_name = "紅酒化學品質分析 (DT)" if ml_type == "dt_quality" else "紅酒化學風味分析 (K-Means)"
    
    feature_names = [
    "固定酸度", "揮發性酸度", "檸檬酸", "殘留糖分", "氯化物", 
    "游離二氧化硫", "總二氧化硫", "密度", "pH值", "硫酸鹽", "酒精"
    ]

    header = " | ".join(feature_names)
    example_values = "7.72, 0.70, 0.01, 1.92, 0.08, 11.03, 34.01, 0.99, 3.74, 0.57, 9.55"


    await cl.Message(
    content=(
        f"您選擇了 **{analysis_name}**。請輸入 11 個化學特徵值（逗號分隔）：\n\n"
        f"**特徵對照表：**\n"
        f"`{header}`\n\n"
        f"**範例輸入：**\n"
        f"`{example_values}`"
        )
    ).send()

@cl.action_callback("ask_basic")
async def handle_basic():
    cl.user_session.set("qa_mode", "use_basic")
    cl.user_session.set("awaiting_features", False)  # 確保關閉 ML 等待狀態
    await cl.Message(content="✅ 已切換至 **通用問答模式** (不使用知識庫或本地模型)").send()

@cl.action_callback("ask_rag")
async def handle_rag():
    cl.user_session.set("qa_mode", "use_rag")
    cl.user_session.set("awaiting_features", False)  # 確保關閉 ML 等待狀態
    await cl.Message(content="✅ 已切換至 **專家問答模式** (將從知識庫檢索資訊)").send()

@cl.action_callback("ask_finetuned")
async def handle_ft():
    cl.user_session.set("qa_mode", "ft")
    cl.user_session.set("awaiting_features", False)  # 確保關閉 ML 等待狀態
    await cl.Message(content="✅ 已切換至 **本地專家問答模式** (本地 Llama-3.2-1B 微調模型對話)").send()


@cl.on_message
async def main(message: cl.Message):
    # --- [偵測API_KEY] ---
    if not is_openai_format(OPENAI_API_KEY):
        await cl.Message(content="❌🚫 **系統啟動失敗：未偵測到全域 API Key**\n\n"
                         "請檢查您的環境變數或 `settings.py` 中的 `API_KEY` 設定").send()
        return
    user_input = message.content.strip()
    is_awaiting = cl.user_session.get("awaiting_features")

    # --- [ML 預測模式] ---
    if is_awaiting:
        cl.user_session.set("awaiting_features", False)
        try:
            # 將輸入字串轉為浮點數列表
            features = [float(x.strip()) for x in user_input.split(',') if x.strip()]
            if len(features) == 11:
                thinking_msg = cl.Message(content="🍷 分析數據與模型運算中，請稍候...")
                await thinking_msg.send()
                await run_ml_analysis(features)
                await thinking_msg.remove()
                return # 成功處理後結束，不跑後面的 call_llm
            else:
                await cl.Message(content=f"❌ 輸入錯誤! 您提供了 {len(features)} 個數值，但需要 11 個。請重試或點擊按鈕重新開始。",
                                actions=ML_ACTION_BUTTON 
                                ).send()
                return
            
        except ValueError:
            # 如果無法解析為浮點數，則不是 ML 輸入，繼續到 LLM 模式
            pass    

    # --- [知識問答模式] ---
    cl.user_session.set("stop_generation", False)
    qa_mode = cl.user_session.get("qa_mode", "use_basic") # 預設為一般模式
    vector_db = cl.user_session.get("vector_db")
    msg = cl.Message(content="", actions=ML_ACTION_BUTTON)
   
    async with cl.Step(name="") as step:
        if qa_mode == "ft":
            step.name = "🎭 本地專家模型 (本地 Llama-1B)..."
            full_content = ""
            for token in call_finetuned_llm(user_input):
                full_content += token
                await msg.stream_token(token)  
            step.output = "推論完成"
            await msg.send()

        elif qa_mode == "use_rag" and vector_db:
            step.name = "🔍 紅酒知識庫檢索..."
            llm_response_content = get_llm_with_rag(user_input, vector_db)
            msg.content = llm_response_content
            await msg.send()
            step.output = "推論完成"  
            
        else:
            qa_mode = cl.user_session.get("qa_mode", "use_basic")
            step.name = "🧠 通用模型..."
            llm_response_content = call_llm(user_input, "你是一位親切的紅酒助手。")
            msg.content = llm_response_content
            await msg.send()
            step.output = "推論完成"

    cl.user_session.set("qa_mode", "use_basic")



# ----------------------------------------------------
# ML 輔助函數 (Django API 呼叫邏輯)
# ----------------------------------------------------
async def run_ml_analysis(features):
    ml_type = cl.user_session.get("ml_model_to_run")
    
    # 1. 根據類型決定 API 路徑與 Prompt 函式
    if ml_type == "dt_quality":
        api_endpoint = f"{DJANGO_API_BASE_URL}/predict-quality/"
        prompt_func = system_promt_dt_quality
    else:
        api_endpoint = f"{DJANGO_API_BASE_URL}/get-cluster-style/"
        prompt_func = system_promt_km_cluster

    try:
        # 2. 向 Django 發送請求
        # 使用非同步呼叫更佳，但目前用 requests 搭配 try 尚可
        response = requests.post(api_endpoint, json={"features": features}, timeout=15)
        response.raise_for_status()
        ml_result = response.json()

        # 3. 準備 LLM 用的 Prompt
        prompt = prompt_func(ml_result)
        
        
        # 4. 呼叫 LLM 解讀 (傳入 None 因為 prompt 已經包含完整任務描述)
        llm_response = call_llm(
            user_prompt=None,
            system_prompt=prompt
        )

        # 5. 回傳最終結果並附帶按鈕，方便使用者進行下一項分析
        await cl.Message(content=f"🎉 **AI 分析結果**\n\n{llm_response}",
                         actions=ML_ACTION_BUTTON
                         ).send()


    except Exception as e:
        # 如果失敗了，顯示具體的錯誤原因 (例如 404, 500 或連線被拒絕)
        await cl.Message(content=f"❌ 服務異常: {str(e)}").send()
        print(f"DEBUG Error: {e}") # 在終端機印出詳細錯誤
        
    finally:
        # 確保狀態被清空，讓使用者可以重新開始
        cl.user_session.set("awaiting_features", False)
        cl.user_session.set("ml_model_to_run", None)


