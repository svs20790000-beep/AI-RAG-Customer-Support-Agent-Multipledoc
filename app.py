import streamlit as st
import logging
import os
from rag_pipeline.engine import RAGEngine

# 1. Logging Configuration
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("./logs/app.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# 2. Cache the Engine Instance
@st.cache_resource
def get_rag_engine():
    """Ensures the heavy models are only loaded once."""
    return RAGEngine()

engine = get_rag_engine()

# 3. Streamlit UI
st.set_page_config(page_title="AI Support Agent", layout="wide")
st.title('AI Customer Support Agent')

# --- SIDEBAR: Folder Management ---
with st.sidebar:
    st.header("📂 Local Knowledge Base")
    st.info(f"Monitoring folder: `{engine.path}`")
    
    # List files currently in the folder
    if os.path.exists(engine.path):
        files = [f for f in os.listdir(engine.path) if os.path.isfile(os.path.join(engine.path, f))]
        if files:
            st.write("**Files found:**")
            for file in files:
                st.text(f"📄 {file}")
        else:
            st.warning("Folder is empty.")
    
    st.divider()

    # Re-sync button
    if st.button("🔄 Sync & Re-index Folder"):
        with st.spinner("Re-scanning folder and updating FAISS index..."):
            try:
                # Force the engine to clear existing processed data and re-read the folder
                processed_json = os.path.join(engine.path, "processed", "chunked_documents.json")
                if os.path.exists(processed_json):
                    os.remove(processed_json)
                
                # Re-run the preparation logic from RAGEngine
                st.cache_data.clear() 
                engine.prepare_knowledge_base()
                st.success("Index updated successfully!")
            except Exception as e:
                st.error(f"Sync failed: {e}")

    st.divider()
    if st.button("📊 Run System Evaluation"):
        from evaluation.results_analysis import EvaluationRunner
        runner = EvaluationRunner(engine)
        results_df = runner.run_full_test()
        st.metric("System Accuracy", f"{results_df['Correct_Answer'].mean() * 100:.2f}%")

# --- MAIN CHAT INTERFACE ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat Input
if prompt := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing local documents..."):
            try:
                response = engine.generate_answer(prompt)
                st.markdown(response)
                st.session_state.messages.append({"role": "assistant", "content": response})
            except Exception as e:
                st.error(f"Error: {e}")
                logger.error(f"Generation error: {e}")