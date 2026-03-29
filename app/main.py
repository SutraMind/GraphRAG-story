from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any
import sys
from pathlib import Path
import json
import yaml

sys.path.append(str(Path(__file__).parent.parent))

from rag.query_engine import QueryEngine

# Pydantic models
class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    answer: str
    route: str
    entities_found: List[str]
    confidence: float
    graph_context: str
    source_chunks: List[Dict[str, Any]]

class EntityResponse(BaseModel):
    id: str
    name: str
    type: str
    description: str = ""

class ChapterResponse(BaseModel):
    id: str
    title: str
    number: int
    volume_id: str
    volume_title: str

# Global query engine
query_engine = QueryEngine("config/config.yaml")

app = FastAPI(
    title="Hybrid RAG API",
    description="Story Book Knowledge Graph + Hybrid RAG Pipeline",
    version="1.0.0"
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    """Root endpoint with system info."""
    return {
        "message": "Hybrid RAG API",
        "title": query_engine.config['story']['title'],
        "author": query_engine.config['story']['author'],
        "endpoints": [
            "/query",
            "/entities",
            "/chapters",
            "/graph/stats",
            "/health"
        ]
    }

@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    Main query endpoint. Ask questions about the story.
    Returns structured answer with route, entities, and sources.
    """
    try:
        result = query_engine.ask(request.query)
        
        return QueryResponse(
            answer=result["answer"],
            route=result["route"],
            entities_found=result.get("entities_found", []),
            confidence=result.get("confidence", 0.5),
            graph_context=result.get("graph_context", ""),
            source_chunks=result.get("source_chunks", [])
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/entities", response_model=List[EntityResponse])
async def list_entities():
    """List all entities (characters, locations) in the knowledge graph."""
    try:
        import csv
        from pathlib import Path
        
        entities = []
        
        # Load characters
        char_file = Path("data/processed/characters.csv")
        if char_file.exists():
            with open(char_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    entities.append(EntityResponse(
                        id=row['id'],
                        name=row['name'],
                        type="character",
                        description=row.get('description', '')
                    ))
        
        # Load locations
        loc_file = Path("data/processed/locations.csv")
        if loc_file.exists():
            with open(loc_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    entities.append(EntityResponse(
                        id=row['id'],
                        name=row['name'],
                        type="location",
                        description=row.get('description', '')
                    ))
        
        return entities
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/entities/{entity_name}")
async def get_entity(entity_name: str):
    """Get details about a specific entity."""
    try:
        from rag.graph_rag import GraphRAGEngine
        
        graph_engine = GraphRAGEngine("config/config.yaml")
        context = graph_engine.build_graph_context([entity_name.lower().replace(' ', '_')])
        
        if context.strip():
            return {"entity": entity_name, "context": context}
        else:
            raise HTTPException(status_code=404, detail=f"Entity '{entity_name}' not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/graph/stats")
async def get_graph_stats():
    """Get statistics about the knowledge graph."""
    try:
        from neo4j import GraphDatabase
        
        config_path = Path("config/config.yaml")
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        uri = config['neo4j']['uri']
        user = config['neo4j']['username']
        password = config['neo4j']['password']
        
        driver = GraphDatabase.driver(uri, auth=(user, password))
        
        with driver.session() as session:
            # Count nodes by label
            node_counts = session.run("""
                CALL db.labels() YIELD label
                CALL apoc.cypher.run("MATCH (n:`" + label + "`) RETURN count(n) as count", {})
                YIELD value
                RETURN label, value.count as count
            """)
            
            nodes_by_label = {record['label']: record['count'] for record in node_counts}
            
            # Count relationships by type
            rel_counts = session.run("""
                CALL db.relationshipTypes() YIELD relationshipType
                CALL apoc.cypher.run("MATCH ()-[r:`" + relationshipType + "`]->() RETURN count(r) as count", {})
                YIELD value
                RETURN relationshipType, value.count as count
            """)
            
            relationships_by_type = {record['relationshipType']: record['count'] for record in rel_counts}
            
            total_nodes = sum(nodes_by_label.values())
            total_relationships = sum(relationships_by_type.values())
            
            return {
                "total_nodes": total_nodes,
                "total_relationships": total_relationships,
                "nodes_by_label": nodes_by_label,
                "relationships_by_type": relationships_by_type
            }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/chapters", response_model=List[ChapterResponse])
async def list_chapters():
    """List all chapters with metadata."""
    try:
        import json
        chapters_file = Path("data/processed/chapters.json")
        
        if not chapters_file.exists():
            raise HTTPException(status_code=404, detail="Chapters file not found")
        
        with open(chapters_file, 'r', encoding='utf-8') as f:
            chapters = json.load(f)
        
        chapter_responses = [
            ChapterResponse(
                id=chap['chapter_id'],
                title=chap['chapter_title'],
                number=chap['chapter_number'],
                volume_id=chap['volume_id'],
                volume_title=chap['volume_title']
            )
            for chap in chapters
        ]
        
        return chapter_responses
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    try:
        # Test that we can access the config
        config_path = Path("config/config.yaml")
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        # Test that query engine is initialized
        test_query = engine = query_engine 
        
        return {
            "status": "healthy",
            "title": config['story']['title'],
            "config_loaded": True,
            "query_engine_ready": True
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=True)
