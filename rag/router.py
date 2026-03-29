import sys
from pathlib import Path
from typing import Dict, Any
import yaml
import os

sys.path.append(str(Path(__file__).parent.parent))

class Router:
    """Route queries to GRAPH, VECTOR, or HYBRID based on query characteristics."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = self._load_config(config_path)
        self.provider = self.config['llm']['provider']
        self.model_name = self.config['llm']['model_name']
        self.temperature = self.config['llm']['temperature']
        
        # Initialize LLM client
        if self.provider == "groq":
            from groq import Groq
            api_key = os.getenv(self.config['llm']['api_key_env'])
            self.client = Groq(api_key=api_key)
        elif self.provider == "openai":
            from openai import OpenAI
            api_key = os.getenv(self.config['llm']['api_key_env'])
            self.client = OpenAI(api_key=api_key)
        else:  # lmstudio
            from openai import OpenAI
            self.client = OpenAI(
                base_url="http://localhost:1234/v1",
                api_key="lm-studio"
            )
    
    def _load_config(self, config_path: str):
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    def route_query(self, query: str) -> str:
        """
        Classify query as GRAPH, VECTOR, or HYBRID.
        
        Returns:
            str: "GRAPH", "VECTOR", or "HYBRID"
        """
        prompt = f"""Classify this query:
- GRAPH: Relational reasoning, entity connections, multi-hop paths, family trees
- VECTOR: Narrative summaries, thematic analysis, open-ended text questions
- HYBRID: Requires both structured relationships AND narrative context

Query: {query}
Output: GRAPH | VECTOR | HYBRID"""
        
        try:
            if self.provider in ["groq", "openai"]:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": "You are a query router. Classify queries as GRAPH, VECTOR, or HYBRID."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=self.temperature,
                    max_tokens=10
                )
                result = response.choices[0].message.content.strip()
            else:  # lmstudio
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": "You are a query router. Classify queries as GRAPH, VECTOR, or HYBRID."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=self.temperature,
                    max_tokens=10
                )
                result = response.choices[0].message.content.strip()
            
            if "HYBRID" in result:
                return "HYBRID"
            elif "GRAPH" in result:
                return "GRAPH"
            elif "VECTOR" in result:
                return "VECTOR"
            else:
                return "HYBRID"  # Default
                
        except Exception as e:
            print(f"Error in query routing: {e}")
            return "HYBRID"  # Safe fallback


if __name__ == "__main__":
    router = Router()
    
    # Test queries
    test_queries = [
        "What is the relationship between Harry and Hermione?",
        "Summarize the events in Chapter 1",
        "Who killed Dumbledore and why?"
    ]
    
    print("=== Query Router Test ===\n")
    for query in test_queries:
        route = router.route_query(query)
        print(f"Query: {query}")
        print(f"Route: {route}\n")
