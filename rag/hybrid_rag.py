import sys
from pathlib import Path
from typing import Dict, List, Any
import argparse

sys.path.append(str(Path(__file__).parent.parent))

from rag.router import Router
from rag.graph_rag import GraphRAGEngine
from rag.traditional_rag import TraditionalRAGRetriever

class HybridRAG:
    """Hybrid RAG engine that fuses graph and vector retrieval."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        # Initialize components
        self.router = Router(config_path)
        self.graph_engine = GraphRAGEngine(config_path)
        self.vector_engine = TraditionalRAGRetriever(config_path)
    
    def hybrid_retrieve(self, query: str) -> Dict[str, Any]:
        """
        Hybrid retrieval that combines graph and vector based on routing.
        
        1. Route query (GRAPH, VECTOR, HYBRID)
        2. If route includes graph: extract entities and get graph context
        3. If route includes vector: get vector context
        4. Weight and combine contexts
        5. Return structured results
        """
        # Step 1: Route the query
        route = self.router.route_query(query)
        
        result = {
            "route": route,
            "entities_found": [],
            "graph_context": "",
            "vector_context": "",
            "source_chunks": []
        }
        
        # Step 2: Collect graph context if needed
        if route in ["GRAPH", "HYBRID"]:
            graph_result = self.graph_engine.retrieve(query)
            result["entities_found"] = graph_result["entities_found"]
            result["graph_context"] = graph_result["graph_context"]
        
        # Step 3: Collect vector context if needed
        if route in ["VECTOR", "HYBRID"]:
            vector_results = self.vector_engine.retrieve(query)
            
            if vector_results:
                result["source_chunks"] = vector_results
                result["vector_context"] = self._format_chunks_as_context(vector_results)
        
        return result
    
    def _format_chunks_as_context(self, chunks: List[Dict[str, Any]]) -> str:
        """Format vector chunks into a readable context string."""
        if not chunks:
            return ""
        
        context_parts = ["=== TEXT CONTEXT ==="]
        
        for chunk in chunks:
            if chunks.index(chunk) >= 3:  # Limit to top 3
                break
            
            text = chunk.get('text', '')
            chapter = chunk.get('chapter_title', '')
            score = chunk.get('score', 0)
            
            context_parts.append(f"\nFrom {chapter} (relevance: {score:.3f}):")
            context_parts.append(text[:500] + "..." if len(text) > 500 else text)
        
        return "\n".join(context_parts)
    
    def synthesize_answer(self, query: str, retrieval_result: Dict[str, Any], config_path: str) -> str:
        """
        Use LLM to synthesize answer from retrieval results.
        """
        from rag.query_engine import QueryEngine
        
        # Reuse QueryEngine's synthesis logic
        query_engine = QueryEngine(config_path)
        return query_engine.synthesize_answer(query, retrieval_result)


def main():
    parser = argparse.ArgumentParser(description="Hybrid RAG Engine")
    parser.add_argument("--config", default="config/config.yaml", help="Config file path")
    parser.add_argument("--query", help="Query to test")
    
    args = parser.parse_args()
    
    engine = HybridRAG(args.config)
    
    if args.query:
        result = engine.hybrid_retrieve(args.query)
        answer = engine.synthesize_answer(args.query, result, args.config)
        
        print(f"\n=== Hybrid RAG Test ===")
        print(f"Query: {args.query}")
        print(f"Route: {result['route']}\n")
        
        print("Answer:")
        print("-" * 50)
        print(answer)
        
        # Debug info
        print(f"\nEntities found: {result['entities_found']}")
        print(f"Chunks retrieved: {len(result['source_chunks'])}")
    
    else:
        print("Hybrid RAG Engine initialized successfully")


if __name__ == "__main__":
    main()
