import os
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from .vector_store import VectorStoreManager

load_dotenv()


class AdvancedRAGEngine:
    """
    Production-ready RAG execution pipeline integrating vector retrieval,
    LLM prompt guardrails, page-level citation extraction, and chat history.
    """

    def __init__(
        self, 
        vector_manager: VectorStoreManager, 
        model_name: str = "llama-3.1-8b-instant",
        temperature: float = 0.1,
        api_key: Optional[str] = None
    ):
        """
        Initialize RAG engine with vector retriever and Groq LLM instance.
        
        Args:
            vector_manager: Initialized VectorStoreManager instance.
            model_name: Groq LLM model name.
            temperature: LLM sampling temperature.
            api_key: Groq API key override.
        """
        self.vector_manager = vector_manager
        self.model_name = model_name
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.history: List[Dict[str, Any]] = []

        if not self.api_key or self.api_key == "your_groq_api_key_here":
            print("Warning: GROQ_API_KEY is not configured or using placeholder value.")
            self.llm = None
        else:
            self.llm = ChatGroq(
                groq_api_key=self.api_key,
                model_name=self.model_name,
                temperature=temperature,
                max_tokens=1024,
            )
            print(f"Groq LLM initialized with model: {self.model_name}")

    def query(
        self, 
        question: str, 
        top_k: int = 4, 
        min_score: float = 0.1,
        summarize: bool = False
    ) -> Dict[str, Any]:
        """
        Execute RAG workflow: Retrieve context, format prompt with guardrails,
        generate LLM response, attach page citations, and maintain history.
        
        Args:
            question: User natural language query.
            top_k: Number of relevant chunks to retrieve.
            min_score: Minimum similarity score threshold.
            summarize: Whether to generate a 2-sentence executive summary.
            
        Returns:
            Dictionary containing answer, citations, sources, summary, and query metadata.
        """
        # 1. Retrieve relevant contexts
        retrieved_docs = self.vector_manager.retrieve(question, top_k=top_k, min_score=min_score)

        if not retrieved_docs:
            response_data = {
                "question": question,
                "answer": "I could not find relevant context in the indexed documents to answer your question accurately.",
                "sources": [],
                "summary": None,
                "history": self.history
            }
            self.history.append(response_data)
            return response_data

        # 2. Format context and source metadata
        context_blocks = []
        sources = []
        for i, doc in enumerate(retrieved_docs, start=1):
            src_file = doc["source_file"]
            page_num = doc["page"]
            score = doc["similarity_score"]
            context_blocks.append(f"--- Document [{i}]: {src_file} (Page {page_num}) ---\n{doc['content']}")
            sources.append({
                "index": i,
                "source_file": src_file,
                "page": page_num,
                "similarity_score": score,
                "preview": doc["content"][:150] + "..."
            })

        full_context = "\n\n".join(context_blocks)

        # 3. If LLM is available, generate response using strict guardrail prompt
        if self.llm:
            system_prompt = (
                "You are an expert AI document research assistant. Your task is to answer user questions "
                "strictly using the provided document context below.\n\n"
                "STRICT RULES:\n"
                "1. Base your answer ONLY on the context provided. Do NOT use outside knowledge or make assumptions.\n"
                "2. If the context does not contain enough information to answer the question, state: "
                "'Insufficient information available in the provided documents.'\n"
                "3. Include inline page citations like [Doc 1, Page X] when referencing facts.\n"
                "4. Keep the answer clear, structured, and factual."
            )
            
            user_prompt = f"Context:\n{full_context}\n\nQuestion: {question}\n\nAnswer:"
            
            try:
                llm_response = self.llm.invoke([
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_prompt)
                ])
                raw_answer = llm_response.content
            except Exception as e:
                raw_answer = f"Error generating LLM response: {str(e)}\n\nExtracted Context:\n{full_context[:500]}..."
        else:
            raw_answer = (
                "LLM API Key missing. Extracted Relevant Context:\n\n" + 
                "\n\n".join([f"• [{doc['source_file']}, Page {doc['page']}]: {doc['content'][:250]}..." for doc in retrieved_docs])
            )

        # 4. Optional Executive Summary
        summary_text = None
        if summarize and self.llm and "Insufficient information" not in raw_answer:
            try:
                summary_prompt = f"Summarize the following answer into 2 bullet points:\n{raw_answer}"
                summary_resp = self.llm.invoke([HumanMessage(content=summary_prompt)])
                summary_text = summary_resp.content
            except Exception:
                summary_text = None

        # 5. Format response packet
        response_data = {
            "question": question,
            "answer": raw_answer,
            "sources": sources,
            "summary": summary_text,
            "history": self.history
        }

        self.history.append(response_data)
        return response_data
