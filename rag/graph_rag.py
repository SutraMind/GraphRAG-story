import os
import sys
import json
import yaml
import re
from pathlib import Path
from typing import Dict, List, Any, Set, Tuple, Optional
import argparse

sys.path.append(str(Path(__file__).parent.parent))

from neo4j import GraphDatabase

class GraphRAGEngine:
    """Graph RAG retrieval engine using Neo4j."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = self._load_config(config_path)
        self.hop_depth = self.config['retrieval']['hop_depth']
        self.driver = self._connect_to_neo4j()
        self.alias_map = self._load_alias_map()
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    def _connect_to_neo4j(self):
        """Connect to Neo4j database."""
        uri = self.config['neo4j']['uri']
        user = self.config['neo4j']['username']
        password = self.config['neo4j']['password']
        
        try:
            driver = GraphDatabase.driver(uri, auth=(user, password))
            print(f"Connected to Neo4j at {uri}")
            return driver
        except Exception as e:
            print(f"Failed to connect to Neo4j: {e}")
            raise
    
    def _load_alias_map(self) -> Dict[str, str]:
        """Load alias to canonical ID mappings."""
        import csv
        alias_map = {}
        
        # Load characters
        char_file = "data/processed/characters.csv"
        if Path(char_file).exists():
            with open(char_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    char_id = row['id']
                    names = [row['name']] + row['aliases'].split(',')
                    for name in names:
                        name_clean = name.strip().lower()
                        if name_clean:
                            alias_map[name_clean] = char_id
        
        # Load locations
        loc_file = "data/processed/locations.csv"
        if Path(loc_file).exists():
            with open(loc_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    loc_id = row['id']
                    names = [row['name']] + row['aliases'].split(',')
                    for name in names:
                        name_clean = name.strip().lower()
                        if name_clean:
                            alias_map[name_clean] = loc_id
        
        return alias_map
    
    def extract_entities_from_query(self, query: str) -> List[str]:
        """
        Extract entity names from query.
        
        First pass: string matching against alias_map keys (case-insensitive)
        Second pass: Fallback to simple noun extraction if needed
        """
        query_lower = query.lower()
        entities = set()
        
        # First pass: exact matching against alias map
        for alias, entity_id in self.alias_map.items():
            if alias in query_lower:
                entities.add(entity_id)
                continue
            
            # Check for multi-word matches
            if ' ' in alias:
                pattern = r'\\b' + re.escape(alias) + r'\\b'
                if re.search(pattern, query_lower):
                    entities.add(entity_id)
        
        return list(entities)
    
    def query_entity_info(self, entity_name: str) -> Dict[str, Any]:
        """Query 1: Get entity info and all outgoing relationships."""
        query = """
        MATCH (e {id: $entity_id})
        OPTIONAL MATCH (e)-[r]->(t)
        WHERE NOT type(r) IN ['SIMILAR_TO', 'INTERACTS_IN_CHAPTER', 'CO_OCCURS_WITH']
        RETURN e.id as entity_id, e.name as entity_name, labels(e) as entity_type,
               collect(DISTINCT {rel: type(r), target: t.name, target_id: t.id, target_type: labels(t)}) as relationships
        """
        
        with self.driver.session() as session:
            result = session.run(query, {"entity_id": entity_name})
            record = result.single()
            
            if not record:
                return {}
            
            return {
                "entity_id": record["entity_id"],
                "entity_name": record["entity_name"],
                "entity_type": record["entity_type"],
                "relationships": record["relationships"]
            }
    
    def query_events_involving_entity(self, entity_name: str) -> List[Dict[str, Any]]:
        """Query 2: Get events entity participates in."""
        query = """
        MATCH (e {id: $entity_id})-[:PARTICIPATES_IN]->(ev:Event)
        RETURN ev.id as event_id, ev.name as event_name, ev.type as event_type, 
               ev.description as event_description, ev.chapter_id as chapter_id
        """
        
        with self.driver.session() as session:
            result = session.run(query, {"entity_id": entity_name})
            return [dict(record) for record in result]
    
    def query_multi_hop_connections(self, entity_name: str, max_hops: int = None) -> List[Dict[str, Any]]:
        """Query 3: Get multi-hop connections."""
        if max_hops is None:
            max_hops = self.hop_depth
        
        query = """
        MATCH path = (e {id: $entity_id})-[*1..$max_hops]-(connected)
        WHERE NOT connected:TextChunk AND NOT connected:Paragraph AND NOT connected:Paragraph
        RETURN DISTINCT connected.id as connected_id, 
               connected.name as connected_name,
               labels(connected) as connected_type, 
               length(path) as hops
        ORDER BY hops
        LIMIT 20
        """
        
        with self.driver.session() as session:
            result = session.run(query, {"entity_id": entity_name, "max_hops": max_hops})
            return [dict(record) for record in result]
    
    def query_shared_events(self, entity_a: str, entity_b: str) -> List[Dict[str, Any]]:
        """Query 4: Get shared events between two entities."""
        query = """
        MATCH (a {id: $entity_a_id})-[:PARTICIPATES_IN]->(ev:Event)
        MATCH (b {id: $entity_b_id})-[:PARTICIPATES_IN]->(ev)
        RETURN ev.id as event_id, ev.name as event_name, ev.description as event_description, 
               ev.type as event_type, ev.chapter_id as chapter_id
        """
        
        with self.driver.session() as session:
            result = session.run(query, {
                "entity_a_id": entity_a,
                "entity_b_id": entity_b
            })
            return [dict(record) for record in result]
    
    def query_co_occurrence(self, entity_a: str, entity_b: str) -> Dict[str, Any]:
        """Query 5: Get co-occurrence strength."""
        query = """
        MATCH (a:Character {id: $entity_a_id})-[r:CO_OCCURS_WITH]-(b:Character {id: $entity_b_id})
        RETURN r.count as co_occurrence_count, r.sentiment as sentiment, 
               r.sentiment_label as sentiment_label
        """
        
        with self.driver.session() as session:
            result = session.run(query, {
                "entity_a_id": entity_a,
                "entity_b_id": entity_b
            })
            record = result.single()
            return dict(record) if record else {}
    
    def build_graph_context(self, entity_ids: List[str]) -> str:
        """Build formatted graph context string."""
        context_parts = []
        
        for entity_id in entity_ids:
            # Query 1: Entity info
            entity_info = self.query_entity_info(entity_id)
            if not entity_info:
                continue
            
            part = f"""=== GRAPH CONTEXT ===
Entity: {entity_info.get('entity_name', entity_id)} ({', '.join(entity_info.get('entity_type', []))})
"""
            
            # Add relationships if available
            relationships = entity_info.get('relationships', [])
            if relationships:
                part += "\nRelationships:\n"
                for rel in relationships:
                    part += f"- {rel['rel']}: {rel['target']} ({', '.join(rel['target_type'])})\n"
            
            # Query 2: Events
            events = self.query_events_involving_entity(entity_id)
            if events:
                part += "\nEvents Participated In:\n"
                for ev in events:
                    part += f"- {ev['event_name']} ({ev['event_type']}): {ev['event_description'][:100]}...\n"
            
            context_parts.append(part)
        
        # If multiple entities, query for shared events
        if len(entity_ids) >= 2:
            shared_events = self.query_shared_events(entity_ids[0], entity_ids[1])
            if shared_events:
                shared_part = "\n=== SHARED EVENTS ===\n"
                for ev in shared_events:
                    shared_part += f"- {ev['event_name']}: {ev['event_description'][:100]}...\n"
                context_parts.append(shared_part)
            
            # Add co-occurrence info
            cooccurrence = self.query_co_occurrence(entity_ids[0], entity_ids[1])
            if cooccurrence:
                cooc_part = "\n=== CO-OCCURRENCE ===\n"
                cooc_part += f"Count: {cooccurrence.get('co_occurrence_count', 'N/A')}\n"
                cooc_part += f"Sentiment: {cooccurrence.get('sentiment', 'N/A')}\n"
                context_parts.append(cooc_part)
        
        return "\n".join(context_parts)
    
    def retrieve(self, query: str, top_k: int = None) -> Dict[str, Any]:
        """Main retrieval function."""
        entity_ids = self.extract_entities_from_query(query)
        
        if not entity_ids:
            return {
                "entities_found": [],
                "graph_context": "",
                "query_results": []
            }
        
        graph_context = self.build_graph_context(entity_ids)
        
        return {
            "entities_found": entity_ids,
            "graph_context": graph_context,
            "query_results": []
        }


def main():
    parser = argparse.ArgumentParser(description="Graph RAG Engine")
    parser.add_argument("--config", default="config/config.yaml", help="Config file path")
    parser.add_argument("--test", help="Test retrieval with query")
    
    args = parser.parse_args()
    
    engine = GraphRAGEngine(args.config)
    
    if args.test:
        result = engine.retrieve(args.test)
        
        print(f"\n=== Graph RAG Test ===")
        print(f"Query: {args.test}")
        print(f"Entities found: {result['entities_found']}\n")
        print("Graph Context:")
        print("-" * 50)
        print(result['graph_context'])
    
    else:
        print("Graph RAG Engine initialized successfully")


if __name__ == "__main__":
    main()
