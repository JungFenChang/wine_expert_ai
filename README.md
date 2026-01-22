# 🍷 Wine Expert
## _This is an integrated AI project that combines large language models (LLMs), retrieval-augmented generation (RAG), and traditional machine learning (ML) techniques to provide professional services for wine quality prediction, flavor classification and knowledge querying._
---
## 🌟 Core Features of the Project
- **Quality Prediction & Explainable Analysis (ML & XAI)**：By integrating pre-trained prediction models with prompt engineering, the LLM produces detailed analytical reports on wine quality from the perspective of chemical characteristics.
  
- **Flavor Feature Clustering (Clustering)**：Using unsupervised learning, the system automatically identifies flavor attributes from the chemical features of wine, and—through prompt design—uses the LLM to provide descriptive explanations of those flavors.
  
- **Intelligent Knowledge Q&A System (RAG)**：A professional wine knowledge base is built to mitigate hallucinations in large language models and to deliver accurate answers supported by reliable sources.
  
- **Localized Expert Model (Fine-tuned)**：Demonstrating a complete pipeline, the project covers fine-tuning, GGUF quantization, and local deployment with Ollama.
---
## 🚀 Feature Demos
<h3>0️⃣ General Purpose Chat</h3>
<ul>
  <li><b>Technical Implementation：</b> Base LLM Interaction</li>
  <li><b>Feature Description：</b> If no analysis feature or Q&A mode is selected, the system defaults to general-purpose chat.</li>
  <li><b>Technical Highlights：</b> The system flexibly switches modes, understands user intent, and ensures seamless Q&A without interruption.</li>
</ul>
<img src="./assets/0_general_chat.gif" alt="general_chat" width="100%">


<h3>1️⃣ Chemical Quality Analysis of Wine (XAI)</h3>
<ul>
  <li><b>Technical Implementation：</b> Decision Tree, SHAP (SHapley Additive exPlanations), Prompt Engineering</li>
  <li><b>Feature Description：</b> Predicts the quality level (high/low) from the chemical features of wine and provides transparent explanations of the model’s decisions.</li>
  <li><b>Technical Highlights：</b> By combining the decision logic of a Decision Tree with SHAP contribution analysis as part of the prompt design, the LLM converts complex numerical explanations into clear and persuasive analytical reports, achieving practical Explainable AI (XAI).</li>
</ul>
<img src="./assets/1_quality.gif" alt="quality" width="100%">
   

<h3>2️⃣ Chemical Flavor Analysis of Wine (K-Means)</h3>
<ul>
  <li><b>Technical Implementation：</b> K-Means Clustering, Prompt Engineering</li>
  <li><b>Feature Description：</b> Automatically identifies the flavor categories associated with wine chemical features, and—through prompt design—enables the LLM to provide precise flavor analysis explanations.</li>
  <li><b>Technical Highlights：</b> K-Means is used for unsupervised clustering, and the LLM is guided to reference a predefined domain knowledge base to generate accurate flavor evaluations for each cluster.</li>
</ul>
<img src="./assets/2_flavor.gif" alt="lavor" width="100%">

<h3>3️⃣ Expert Q&A (RAG)</h3>
<ul>
  <li><b>Technical Implementation：</b> Vector Database (FAISS), OpenAI/HuggingFace Embedding, RAG</li>
  <li><b>Feature Description：</b> Integrates retrieval-augmented generation (RAG), enabling the model to read local professional documents and reducing hallucination issues.</li>
  <li><b>Technical Highlights：</b> Using a FAISS vector database for semantic retrieval, the model can deliver accurate, evidence-based answers from external knowledge without additional training.</li>
</ul>
<img src="./assets/3_rag.gif" alt="rag" width="100%">


<h3>4️⃣ Local Expert Q&A (LoRA)</h3>
<ul>
  <li><b>Technical Implementation：</b> SFT (Supervised Fine-Tuning), LoRA (Low-Rank Adaptation)</li>
  <li><b>Feature Description：</b> Through supervised fine-tuning, the model learns the professional vocabulary and contextual patterns used in wine reviews.</li>
  <li><b>Technical Highlights：</b> By adopting LoRA lightweight fine-tuning, the model significantly improves style fidelity in the wine-review domain, even under limited resources.</li>
  <li><b>Deployment Challenges🔺：</b> The model shows strong FP16 performance during development, but inference quality drops after conversion to GGUF for local deployment. We are examining precision alignment issues in the LoRA merge stage to further improve deployment performance.</li>
</ul>
<img src="./assets/4_finetune.gif" alt="finetune" width="100%">

---
## 📊 Data Flow Diagram
To ensure accuracy and explainability, the system adopts a dual-layer architecture consisting of a “prediction engine” and a “language brain.”
```mermaid
graph TD
    subgraph Input_Layer
        A[11 chemical feature values] 
        B[User natural-language query]
    end

    subgraph ML_Engine[ML Analytics Engine]
        C{Decision Tree} -->|Quality Prediction| E[SHAP Contribution Analysis]
        D{K-Means} -->|Flavor Clustering| F[Domain Knowledge Reference]
    end

    subgraph Knowledge_Layer[Knowledge Retrieval and Fine-tuning]
        G[(FAISS Vector DB)] -->|Retrieval| H[RAG]
        I[SFT / LoRA] -->|Fine-tuning Parameters| J[Local Domain Expert Model]
    end

    E --> K[Prompt Engineering]
    F --> K
    H --> K
    J --> K

    K --> L[Generate expert-level wine tasting reports and Q&A]
```
---
## 🏗️ Project Architecture
```text
wine-expert-ai/
├── .chainlit/                  # Chainlit interface configurations
│   └── config.toml             # UI settings (theme, display mode, etc.)
├── assets/                     # Project visualization & demo gifs
├── faiss_index_wine_detailed/  # RAG Vector Database (Index & Metadata)
│   ├── index.faiss             # FAISS vector index file for semantic search
│   └── index.pkl               # Mapping of original text and metadata
├── prediction_api/             # ML Engine: Django backend for wine analytics
│   ├── urls.py                 # API routing and endpoint definitions
│   ├── views.py                # Inference logic (Quality & XAI/SHAP)
│   └── models/                 # Pre-trained models and preprocessing artifacts
│       ├── api_wine_quality_dt_model.pkl   # Decision Tree for quality classification
│       ├── api_kmeans_model_n4.pkl         # K-Means for flavor clustering (K=4)
│       ├── scaler.pkl                      # Data standardizer (StandardScaler)
│       ├── shap_wine_quality_dt_model.pkl  # SHAP explainer for XAI
│       └── style_map.json                  # Mapping for flavor style labels
├── wine_expert_ai/             # Django core project configurations
│   ├── asgi.py                 # Asynchronous server gateway interface
│   ├── settings.py             # Global project settings (DB, Middleware, etc.)
│   ├── urls.py                 # Main URL declarations (Root routing)
│   └── wsgi.py                 # Web server gateway interface
├── app.py                      # Main entry point for Chainlit UI
├── chainlit.md                 # UI welcome page content
├── manage.py                   # Django management script
├── Modelfile                   # Ollama model definition & system prompts
├── environment.yml             # Conda environment configuration file
├── requirements.txt            # Project dependencies
├── .env.example                # Template for environment variables (Copy to .env)
├── .env                        # [Ignored] Private credentials (API Keys)
├── README.md                   # Project documentation & setup guide
└── (wine_expert_ft.gguf)       # [Required] Fine-tuned weights (Link in Setup section)
```
---
## 🛠️ Installation & Setup
### 1. Environment Variables (.env)
This project requires an .env file to manage sensitive API keys. Please use the provided template.
- Create a new file named .env in the root directory.
- Open the file and insert your API key:
    ```env
    # .env example
    OPENAI_API_KEY=your_actual_api_key_here
    ```
    ⚠️ Security Note: Never upload your .env file containing real keys to any public repository.

### 2. Virtual Environment Setup
To ensure dependency consistency, it is highly recommended to use a virtual environment.
- Option A: Using Conda (Recommended)
    ```bash
    # Create the environment from the yml file (Default name: llm_env)
    conda env create -f environment.yml

    # Activate the environment
    conda activate llm_env
    ```

- Option B: Using venv (Pip only)
    ```bash
    # Create a virtual environment
    python -m venv venv

    # Activate the environment
    # Windows:
    venv\Scripts\activate
    # Linux/macOS:
    source venv/bin/activate

    # Install dependencies
    pip install -r requirements.txt
    ```

### 3. Model Configuration (Ollama)
The system uses a fine-tuned GGUF model. Please follow these steps.
- Ensure Ollama is installed and running.
- Download `wine_expert_ft.gguf` from [gguf link](https://drive.google.com/file/d/1L5ltmgx6jULqiU3xaiF0qtvwbjqvaGGr/view?usp=sharing).
- Place the .gguf file in the project root.
- Register the model using the provided Modelfile:
    ```bash
    ollama create wine_expert -f Modelfile
    ```

### 4.Running the Project
The platform requires two separate terminal instances to run simultaneously.
- **Terminal A**<br>- Start the ML prediction backend (Django API)<br>- Handles model inference (runs on port 8000 by default)
    ```bash
    conda activate llm_env
    python manage.py runserver
    ```
    <img src="./assets/terminal_a.gif" alt="terminal_a" width="100%">

- **Terminal B**<br>- Start the AI expert chat interface (Chainlit)<br>- Handles LLM conversation, RAG retrieval, and frontend display<br>*Note: We specify `--port 8080` to avoid conflict with the Django backend (defaulting to 8000).*

    ```bash
    conda activate llm_env
    chainlit run app.py -w --port 8080
    ```
    <img src="./assets/terminal_b.gif" alt="terminal_b" width="100%">
---
## 📊 Data Source
The dataset used in the researches as follow:
- https://www.kaggle.com/datasets/zynicide/wine-reviews
- https://cparty.com.tw/
- https://sraml.com/wine-terms/
- https://www.ec-ff.com/
- https://www.eurocave.com.tw/


