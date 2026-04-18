import torch
import numpy as np

class Retriever:
    def __init__(self, engine):
        self.engine = engine

    def get_relevant_chunks(self, query, k=3):
        # 1. Safety check: Is the index empty?
        if self.engine.faiss_index is None or self.engine.faiss_index.ntotal == 0:
            return []

        self.engine.q_mod.eval()
        inputs = self.engine.q_tok(
            query, 
            padding=True, 
            truncation=True, 
            return_tensors="pt"
        ).to(self.engine.DEVICE)
        
        with torch.no_grad():
            outputs = self.engine.q_mod(**inputs)
            q_emb = outputs.pooler_output.cpu().numpy().astype('float32')
        
        # 2. Search
        distances, indices = self.engine.faiss_index.search(q_emb, k)
        
        # 3. Defensive check for "out of range"
        if len(indices) == 0 or len(indices[0]) == 0:
            return []

        # Ensure indices are within the range of knowledge_texts
        valid_chunks = []
        for idx in indices[0]:
            if 0 <= idx < len(self.engine.knowledge_texts):
                valid_chunks.append(self.engine.knowledge_texts[idx])
        
        return valid_chunks