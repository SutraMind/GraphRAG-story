import os
import sys
import json
import csv
import yaml
import re
from pathlib import Path
from typing import Dict, List, Any, Set, Tuple
import argparse
import time
import pandas as pd

sys.path.append(str(Path(__file__).parent.parent))

class EntityAliasMapper:
    """Map entity names and aliases to canonical IDs."""
    
    def __init__(self, characters_csv: str, locations_csv: str, events_csv: str):
        self.name_to_id = {}
        self.id_to_entity = {}
        self.load_entities(characters_csv, "character")
        self.load_entities(locations_csv, "location")
        self.load_entities(events_csv, "event")
    
    def load_entities(self, csv_path: str, entity_type: str):
        """Load entities from CSV and build name->ID mappings."""
        try:
            with open(csv_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    entity_id = row['id']
                    name = row['name'].strip()
                    aliases = row['aliases'].split(',') if row.get('aliases') else []
                    
                    # Add canonical name
                    self.name_to_id[name.lower()] = (entity_id, entity_type)
                    self.id_to_entity[entity_id] = {**row, 'type': entity_type}
                    
                    # Add aliases
                    for alias in aliases:
                        alias_clean = alias.strip().lower()
                        if alias_clean:
                            self.name_to_id[alias_clean] = (entity_id, entity_type)
        except FileNotFoundError:
            print(f"Warning: {csv_path} not found")
    
    def map_entity(self, entity_name: str) -> Tuple[str, str]:
        """Map entity name to (canonical_id, entity_type)."""
        # Try exact match first
        name_lower = entity_name.strip().lower()
        if name_lower in self.name_to_id:
            return self.name_to_id[name_lower]
        
        # Try fuzzy matching with Levenshtein distance
        best_match = None
        best_score = float('inf')
        
        try:
            from Levenshtein import distance
            for name, (entity_id, entity_type) in self.name_to_id.items():
                dist = distance(name_lower, name)
                if dist < best_score and dist <= 2:  # Allow max 2 edits
                    best_score = dist
                    best_match = (entity_id, entity_type)
            
            if best_match:
                return best_match
        except ImportError:
            # If Levenshtein not available, skip fuzzy matching
            pass
        
        return (entity_name.lower().replace(' ', '_'), 'unknown')


class RelationshipLLMClient:
    """LLM client for relationship extraction."""
    
    def __init__(self, config: Dict[str, Any], allowed_relationships: List[str]):
        self.config = config
        self.allowed_relationships = allowed_relationships
        self.provider = config['llm']['provider']
        self.model_name = config['llm']['model_name']
        self.temperature = config['llm']['temperature']
        self.max_tokens = config['llm']['max_tokens']
        
        if self.provider == "groq":
            from groq import Groq
            api_key = os.getenv(config['llm']['api_key_env'])
            self.client = Groq(api_key=api_key)
        elif self.provider == "openai":
            from openai import OpenAI
            api_key = os.getenv(config['llm']['api_key_env'])
            self.client = OpenAI(api_key=api_key)
        else:  # lmstudio or local
            from openai import OpenAI
            self.client = OpenAI(
                base_url="http://localhost:1234/v1",
                api_key="lm-studio"
            )
    
    def extract_relationships(self, chapter_text: str, chapter_id: str, story_title: str) -> List[Dict[str, Any]]:
        """Extract relationships from chapter text."""
        
        # Prepare the allowed relationship types list
        relationship_list = ', '.join(self.allowed_relationships)
        
        prompt = f"""You are an expert literary analyst. Given the following chapter text from the story "{story_title}", extract all relationships between entities.

Use ONLY these relationship types: {relationship_list}

For each relationship output JSON with fields: "source_entity": string, "relationship_type": string, "target_entity": string, "evidence_quote": string

Rules:
- Extract all explicit relationships between characters, locations, and events
- Relationship type must be exactly one of the allowed values
- Evidence quote must be the exact text from the chapter that proves this relationship
- Be thorough and extract every relationship mentioned in the text
- Only include relationships that are clearly stated or strongly implied
- Do not invent relationships not supported by the text

Chapter Text:
{chapter_text[:8000]}  # Limit text length to avoid token limits

Output: JSON array only, no commentary."""
        
        try:
            # Call the appropriate LLM API
            if self.provider in ["groq", "openai"]:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": "You are a literary analysis expert. Extract relationships between entities."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens
                )
                content = response.choices[0].message.content
            else:  # lmstudio
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": "You are a literary analysis expert. Extract relationships between entities."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens
                )
                content = response.choices[0].message.content
            
            # Parse JSON response
            content = content.strip()
            if content.startswith("```json"):
                content = content[7:]
            if content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]
            
            relationships = json.loads(content.strip())
            
            # Add chapter_id to each relationship
            for rel in relationships:
                rel['chapter_id'] = chapter_id
                
            return relationships
            
        except Exception as e:
            print(f"Error in LLM relationship extraction: {e}")
            return []


class RelationshipExtractor:
    """Main relationship extraction pipeline."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = self._load_config(config_path)
        self.allowed_relationships = self.config['relationships']['custom_types']
        self.llm_client = RelationshipLLMClient(self.config, self.allowed_relationships)
        self.story_title = self.config['story']['title']
        
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    def load_chapters(self, chapters_path: str) -> List[Dict[str, Any]]:
        """Load chapters from JSON file."""
        with open(chapters_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def assign_confidence_scores(self, relationships: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Assign confidence scores based on relationship explicitness."""
        scored_relationships = []
        
        for rel in relationships:
            evidence = rel.get('evidence_quote', '').lower()
            
            # Base confidence on relationship type and evidence
            if rel['relationship_type'] == 'KILLS' or 'not' in evidence:
                confidence = 0.3
            elif 'said' in evidence or 'told' in evidence:
                confidence = 0.7
            elif 'is' in evidence or 'was' in evidence or rel['relationship_type'] in evidence:
                confidence = 0.9
            else:
                confidence = 0.5
            
            # Boost confidence for strong evidence
            if len(evidence) > 20 and rel['relationship_type'].lower() in evidence.lower():
                confidence = min(confidence + 0.1, 1.0)
            
            rel['confidence'] = confidence
            scored_relationships.append(rel)
        
        return scored_relationships
    
    def map_entities_to_ids(self, relationships: List[Dict[str, Any]], alias_mapper: EntityAliasMapper) -> List[Dict[str, Any]]:
        """Map entity names to canonical IDs."""
        mapped_relationships = []
        
        for rel in relationships:
            source_name = rel.get('source_entity', '').strip()
            target_name = rel.get('target_entity', '').strip()
            
            if not source_name or not target_name:
                continue
            
            # Map to canonical IDs
            source_id, source_type = alias_mapper.map_entity(source_name)
            target_id, target_type = alias_mapper.map_entity(target_name)
            
            # Skip if either entity is unknown (low confidence)
            if source_type == 'unknown' or target_type == 'unknown':
                continue
            
            # Create relationship record
            mapped_rel = {
                'source_id': source_id,
                'source_name': source_name,
                'relationship_type': rel['relationship_type'],
                'target_id': target_id,
                'target_name': target_name,
                'evidence_text': rel.get('evidence_quote', ''),
                'chapter_id': rel['chapter_id'],
                'confidence': rel.get('confidence', 0.5)
            }
            
            mapped_relationships.append(mapped_rel)
        
        return mapped_relationships
    
    def save_relationships_csv(self, relationships: List[Dict[str, Any]], output_path: str):
        """Save relationships to CSV."""
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=[
                'source_id', 'source_name', 'relationship_type', 'target_id', 'target_name', 
                'evidence_text', 'chapter_id', 'confidence'
            ])
            writer.writeheader()
            
            for rel in relationships:
                writer.writerow(rel)
    
    def run(self, chapters_path: str = "data/processed/chapters.json"):
        """Run the complete relationship extraction pipeline."""
        print("=== Relationship Extraction Pipeline ===")
        
        chapters = self.load_chapters(chapters_path)
        print(f"Loaded {len(chapters)} chapters")
        
        # Load entity alias mapper
        print("\nLoading entity mappings...")
        alias_mapper = EntityAliasMapper(
            "data/processed/characters.csv",
            "data/processed/locations.csv",
            "data/processed/events.csv"
        )
        print(f"Loaded {len(alias_mapper.name_to_id)} entity names")
        
        all_relationships = []
        
        # Extract relationships from each chapter
        for i, chapter in enumerate(chapters):
            print(f"\nProcessing chapter {i+1}/{len(chapters)}: {chapter['chapter_title']}...")
            
            chapter_relationships = self.llm_client.extract_relationships(
                chapter['full_text'], chapter['chapter_id'], self.story_title
            )
            
            if chapter_relationships:
                # Assign confidence scores
                scored_relationships = self.assign_confidence_scores(chapter_relationships)
                
                # Map entities to IDs
                mapped_relationships = self.map_entities_to_ids(scored_relationships, alias_mapper)
                
                all_relationships.extend(mapped_relationships)
                print(f"  Extracted {len(mapped_relationships)} valid relationships")
            else:
                print(f"  No relationships extracted from this chapter")
            
            # Add small delay to avoid rate limits
            time.sleep(0.5)
        
        # Flag low confidence relationships for review
        low_confidence = [r for r in all_relationships if r['confidence'] < 0.6]
        
        # Save relationships
        print("\n=== Saving Relationships ===")
        os.makedirs("data/processed", exist_ok=True)
        
        self.save_relationships_csv(all_relationships, "data/processed/relationships.csv")
        
        # Save low confidence relationships for review
        if low_confidence:
            self.save_relationships_csv(low_confidence, "data/processed/relationships_review.csv")
            print(f"Saved {len(low_confidence)} low-confidence relationships for review")
        
        # Print summary
        print(f"\n=== Summary ===")
        print(f"Total relationships extracted: {len(all_relationships)}")
        print(f"Average confidence: {sum(r['confidence'] for r in all_relationships) / len(all_relationships):.2f}")
        print(f"Relationships needing review: {len(low_confidence)}")
        
        return all_relationships


def main():
    parser = argparse.ArgumentParser(description="Extract relationships from story chapters")
    parser.add_argument("--config", default="config/config.yaml", help="Config file path")
    parser.add_argument("--chapters", default="data/processed/chapters.json", help="Chapters JSON path")
    
    args = parser.parse_args()
    
    extractor = RelationshipExtractor(args.config)
    extractor.run(args.chapters)


if __name__ == "__main__":
    main()
