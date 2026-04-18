import torch
class ResponseGenerator:
    def __init__(self, engine):
        self.engine = engine

    def generate_final_response(self, query, contexts):
        if not contexts:
            return "I couldn't find any relevant information in the uploaded documents."

        # Combine contexts with clear separators
        context_text = "\n\n".join([f"Source {i+1}: {c}" for i, c in enumerate(contexts)])
        
        # Explicit Instruction Prompt for Flan-T5
        prompt = (
            f"Answer the following question using only the provided context. "
            f"If the answer is not in the context, say 'I do not have enough information'.\n\n"
            f"Context:\n{context_text}\n\n"
            f"Question: {query}\n\n"
            f"Answer:"
        )
        
        inputs = self.engine.gen_tok(prompt, return_tensors="pt", truncation=True, max_length=1024).to(self.engine.DEVICE)
        
        with torch.no_grad():
            output = self.engine.gen_mod.generate(
                **inputs, 
                max_new_tokens=256,
                temperature=0.3, # Lower temperature = more factual/less creative
                do_sample=True,
                top_p=0.9
            )
        
        return self.engine.gen_tok.decode(output[0], skip_special_tokens=True)