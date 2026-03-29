import sys
from pathlib import Path
from typing import Dict, List, Any
import yaml
import os
from datetime import datetime
import argparse

sys.path.append(str(Path(__file__).parent.parent))

from rag.hybrid_rag import HybridRAG
from rag.router import Router

class QueryEngine:
    """Main query interface for the Hybrid RAG system."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = self._load_config(config_path)
        self.router = Router(config_path)
        self.hybrid_rag = HybridRAG(config_path)
        self.provider = self.config['llm']['provider']
        self.model_name = self.config['llm']['model_name']
        self.temperature = self.config['llm']['temperature']
        self.max_tokens = self.config['llm']['max_tokens']
        self.story_title = self.config['story']['title']
        self.author = self.config['story']['author']
        
        # Initialize LLM client
        self._init_llm_client()
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    def _init_llm_client(self):
        """Initialize LLM client."""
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
    
    def ask(self, query: str) -> Dict[str, Any]:
        """
        Ask a question and get a comprehensive answer.
        
        Returns:
            dict with:
            - answer: str (LLM-synthesized answer)
            - route: str (GRAPH, VECTOR, HYBRID)
            - entities_found: list (entity IDs found)
            - graph_context: str (raw graph data)
            - source_chunks: list (source text chunks)
            - confidence: float (estimated answer confidence)
        """
        # Get hybrid retrieval results
        retrieval_result = self.hybrid_rag.hybrid_retrieve(query)
        
        # Synthesize answer
        answer = self.synthesize_answer(query, retrieval_result)
        
        # Calculate confidence
        confidence = self._calculate_confidence(retrieval_result)
        
        return {
            "answer": answer,
            "route": retrieval_result['route'],
            "entities_found": retrieval_result['entities_found'],
            "graph_context": retrieval_result['graph_context'],
            "source_chunks": retrieval_result['source_chunks'],
            "confidence": confidence
        }
    
    def synthesize_answer(self, query: str, retrieval_result: Dict[str, Any]) -> str:
        """
        Synthesize answer from contexts using LLM.
        """
        system_prompt = f"""You are an expert AI assistant for the story '{self.story_title}' by {self.author}.

Answer using ONLY the provided context. If context is insufficient, say so - do not hallucinate.

Format with markdown:
- **Bold** for entity names
- Bullet lists for relationships
- Numbered lists for event sequences"""
        
        user_prompt = f"""Question: {query}

[GRAPH CONTEXT]
{retrieval_result['graph_context']}

[TEXT CONTEXT]
{retrieval_result['vector_context']}

Answer:"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            print(f"Error in LLM synthesis: {e}")
            # Fallback: return raw contexts
            return f"LLM error. Contexts:\n\nGraph: {retrieval_result['graph_context']}\n\nText: {retrieval_result['vector_context']}"
    
    def _calculate_confidence(self, retrieval_result: Dict[str, Any]) -> float:
        """
        Calculate estimated answer confidence.
        Based on:
        - Number of sources found
        - Match between route and available data
        - Context content length
        """
        # Base confidence
        confidence = 0.5
        
        # Boost for entities found
        if retrieval_result['entities_found']:
            confidence += 0.2
        
        # Boost for source chunks
        if retrieval_result['source_chunks']:
            confidence += 0.15
            if len(retrieval_result['source_chunks']) >= 3:
                confidence += 0.1
        
        # Boost for graph context
        if retrieval_result['graph_context']:
            confidence += 0.15
        
        # Penalty for HYBRID with missing component
        if retrieval_result['route'] == 'HYBRID':
            if not retrieval_result['graph_context'] or not retrieval_result['vector_context']:
                confidence -= 0.2
        
        # Penalty for empty results
        if not retrieval_result['entities_found'] and not retrieval_result['source_chunks']:
            confidence -= 0.4
        
        return max(0.0, min(1.0, confidence))
    
    def run_test_queries(self, test_queries_path: str = None):
        """
        Run test queries to validate the system.
        """
        # Default test queries
        test_queries = [
            "Who is the main protagonist?",
            "What are the key relationships in the story?",
            "Summarize the beginning of the story",
            "What themes are explored?",
            "How do characters interact with each other?"
        ] if test_queries_path is None else self._load_test_queries(test_queries_path)
        
        print("=== Testing Query Engine ===\n")
        
        results = []
        
        for i, query in enumerate(test_queries, 1):
            print(f"Test {i}/{len(test_queries)}: {query}")
            
            try:
                start_time = datetime.now()
                result = self.ask(query)
                end_time = datetime.now()
                
                duration = (end_time - start_time).total_seconds()
                
                print(f"Route: {result['route']}")
                print(f"Confidence: {result['confidence']:.2f}")
                print(f"Duration: {duration:.2f}s")
                print(f"Answer: {result['answer'][:200]}...")
                print("-" * 50)
                
                results.append({
                    "query": query,
                    "route": result['route'],
                    "confidence": result['confidence'],
                    "duration": duration,
                    "success": bool(result['answer'])
                })
                
            except Exception as e:
                print(f"Error: {e}")
                print("-" * 50)
                
                results.append({
                    "query": query,
                    "route": "ERROR",
                    "confidence": 0.0,
                    "duration": 0.0,
                    "success": False
                })
        
        # Print summary
        print("\n=== Test Summary ===")
        successful = [r for r in results if r['success']]
        routes = [r['route'] for r in results]
        
        print(f"Total: {len(results)} queries")
        print(f"Successful: {len(successful)}")
        print(f"Average confidence: {sum(r['confidence'] for r in successful) / len(successful) if successful else 0:.2f}")
        print(f"Average duration: {sum(r['duration'] for r in successful) / len(successful) if successful else 0:.2f}s")
        
        route_counts = {}
        for route in routes:
            route_counts[route] = route_counts.get(route, 0) + 1
        
        print("Routes triggered:")
        for route, count in route_counts.items():
            print(f"  {route}: {count}")
        
        return results


def main():
    parser = argparse.ArgumentParser(description="Query Engine")
    parser.add_argument("--config", default="config/config.yaml", help="Config file path")
    parser.add_argument("--query", help="Ask a single query")
    parser.add_argument("--test", action="store_true", help="Run test queries")
    
    args = parser.parse_args()
    
    engine = QueryEngine(args.config)
    
    if args.query:
        result = engine.ask(args.query)
        
        print(f"\n=== Query Result ===")
        print(f"Query: {args.query}")
        print(f"Route: {result['route']}")
        print(f"Confidence: {result['confidence']:.2f}")
        print("\nAnswer:")
        print("-" * 50)
        print(result['answer'])
    
    elif args.test:
        engine.run_test_queries()
    
    else:
        print("Query Engine initialized successfully")


if __name__ == "__main__":
    main()
