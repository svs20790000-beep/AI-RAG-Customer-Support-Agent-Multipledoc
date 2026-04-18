import torch
import faiss
import numpy as np
import os
import logging
import streamlit as st
import yaml
import json
from dotenv import load_dotenv
from pathlib import Path
from datetime import datetime
import pandas as pd
from transformers import (
    DPRQuestionEncoder, DPRQuestionEncoderTokenizer,
    DPRContextEncoder, DPRContextEncoderTokenizer,
    AutoModelForSeq2SeqLM, AutoTokenizer
)
from langchain_community.document_loaders import (
    DirectoryLoader, 
    TextLoader, 
    Docx2txtLoader,
    PyMuPDFLoader)
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load environment variables
load_dotenv("./config/secrets.env")

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("./logs/app.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# 1. Configuration & Device Setup
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
#logger.info(f"System initialized. Using device: {DEVICE}")

class RAGEngine:
        def __init__(self, config_path='./config/config.yaml'):
            # 1. Load Config First
            if not os.path.exists(config_path):
                raise FileNotFoundError(f"Config file not found at {config_path}")
            
            with open(config_path, 'r') as f:
                self.cfg = yaml.safe_load(f)
            
            # 2. Set Basic Attributes IMMEDIATELY (Fixes the AttributeError)
            self.path = self.cfg['paths']['knowledge_base']
            self.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
            self.knowledge_texts = []
            self.faiss_index = None
            self.loader_mapping = {
                ".txt": TextLoader,
                ".pdf": PyMuPDFLoader,
                ".docx": Docx2txtLoader
            }

            # 3. Load Models
            logger.info(f"Initializing models on {self.DEVICE}...")
            models = self.load_models(self.cfg['models'])
            (self.ctx_tok, self.ctx_mod, 
            self.q_tok, self.q_mod, 
            self.gen_tok, self.gen_mod) = models

            # 4. Initialize Knowledge Base
            self.knowledge_texts, self.faiss_index = self.prepare_knowledge_base()
            logger.info("System fully initialized.")

        @staticmethod
        @st.cache_resource
        def load_models(model_cfg): # model_cfg is the dictionary passed above
            logger.info("Loading models into memory...")
            try:
                device = "cuda" if torch.cuda.is_available() else "cpu"
                # We need BOTH encoders for DPR to work correctly
                ctx_tokenizer = DPRContextEncoderTokenizer.from_pretrained(model_cfg['ctx_encoder'])
                ctx_model = DPRContextEncoder.from_pretrained(model_cfg['ctx_encoder']).to(DEVICE)
                    
                q_tokenizer = DPRQuestionEncoderTokenizer.from_pretrained(model_cfg['q_encoder'])
                q_model = DPRQuestionEncoder.from_pretrained(model_cfg['q_encoder']).to(DEVICE)
                    
                # Using flan-t5-large for significantly better reasoning if memory allows
                gen_tokenizer = AutoTokenizer.from_pretrained(model_cfg['gen_model'])
                gen_model = AutoModelForSeq2SeqLM.from_pretrained(model_cfg['gen_model']).to(DEVICE)
                    
                return ctx_tokenizer, ctx_model, q_tokenizer, q_model, gen_tokenizer, gen_model
            except Exception as e:
                logger.error(f"Error loading models: {str(e)}")
                raise e
            
        @staticmethod
        def clean_text(text):
            """Clean null bytes and normalize whitespace."""
            if not text:
                return ""
            return " ".join(text.replace('\x00', '').split())

        

        def load_and_process_files(self):
            """Loads TXT, PDF, and DOCX with perfect search formatting."""
            all_chunks = []
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=600, 
                chunk_overlap=120,
                separators=["\n\n", "\n", ". ", " ", ""]
            )

            if not os.listdir(self.path):
                logger.warning(f"No files found in {self.path}")
                return []

            for file in os.listdir(self.path):
                file_path = os.path.join(self.path, file)
                ext = os.path.splitext(file)[-1].lower()
                
                if ext in self.loader_mapping:
                    try:
                        loader = self.loader_mapping[ext](file_path)
                        docs = loader.load()
                        
                        for doc in docs:
                            # Clean the text to prevent encoding errors
                            cleaned = self.clean_text(doc.page_content)
                            # Add Source metadata directly into text for better retrieval context
                            doc.page_content = f"Source: {file}\nContent: {cleaned}"
                        
                        chunks = splitter.split_documents(docs)
                        all_chunks.extend([c.page_content for c in chunks])
                        logger.info(f"Successfully processed {file}")
                        
                    except Exception as e:
                        logger.error(f"Failed to load {file}: {e}")
            return all_chunks

        @st.cache_data
        def prepare_knowledge_base(_self):
            """Orchestrates the loading and indexing of documents."""
            if not os.path.exists(_self.path):
                os.makedirs(_self.path)
                return [], None
            
            processed_path = os.path.join(_self.path, "processed")
            os.makedirs(processed_path, exist_ok=True)
            chunked_json = os.path.join(processed_path, "chunked_documents.json")
            
            # Load or Create Chunks
            if not os.path.exists(chunked_json):
                texts = _self.load_and_process_files()
                with open(chunked_json, 'w', encoding='utf-8') as f:
                    json.dump(texts, f)
            else:
                with open(chunked_json, 'r', encoding='utf-8') as f:
                    texts = json.load(f)

            # Build/Load FAISS Index
            from embeddings.create_embeddings import EmbeddingsManager
            _self.emb_manager = EmbeddingsManager(_self)
            index = _self.emb_manager.load_index()
            
            if index is None:
                index = _self.emb_manager.create_and_save(texts)
             
            return texts, index

        # 3. RAG Functions
        def retrieve(self, query, k=3):
            logger.info(f"Retrieving top {k} contexts for query: '{query}'")
            # Lazy initialize the retriever layer
            from retriever.retriever import Retriever
            search_layer = Retriever(self)
            return search_layer.get_relevant_chunks(query, k)


        def generate_answer(self, query):
            if not self.knowledge_texts:
                logger.error("Attempted to generate answer with empty knowledge base.")
                return "Knowledge base is empty. Please add .txt files to the folder."
                
            # 1. Retrieve (from Retriever Layer)
            context_chunks = self.retrieve(query)
                
            # 2. Generate (from LLM Layer)
            from llm.response_generator import ResponseGenerator
            generator = ResponseGenerator(self)
                
            response = generator.generate_final_response(query, context_chunks)
            return response
                
            #return self.gen_tok.decode(output[0], skip_special_tokens=True)
            