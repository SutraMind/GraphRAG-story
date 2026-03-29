import os
import sys
import json
import yaml
import csv
import re
from pathlib import Path
from typing import Dict, List, Any, Set
import argparse
import time

sys.path.append(str(Path(__file__).parent.parent))

class LLMClient:
    """Minimal LLM client for entity extraction."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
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
    
    def extract_entities(self, chapter_text: str, entity_type: str, story_title: str) -> List[Dict[str, Any]]:
        """Extract entities using LLM."""
        
        # Define schemas based on entity type
        if entity_type == "character":
            field_schema = '"id": string (snake_case), "name": string, "aliases": string[], "type": string (character_type), "description": string, "importance_score": float'
        elif entity_type == "location":
            field_schema = '"id": string (snake_case), "name": string, "aliases": string[], "type": string (location_type), "description": string'
        elif entity_type == "event":
            field_schema = '"id": string (snake_case), "name": string, "type": string (event_type), "description": string, "participants": string[], "location": string'
        else:
            field_schema = '"id": string, "name": string, "description": string'
        
        prompt = f"""You are an expert literary analyst. Given the following chapter text from the story "{story_title}", extract all {entity_type} entities.

For each entity output JSON with fields: {field_schema}

Rules:
- Only extract entities explicitly mentioned in the text
- Assign a unique snake_case id for each entity (e.g., harry_potter, lord_voldemort)
- Capture ALL aliases/nicknames used in the text
- Do not invent entities not present in the text
- Be thorough and extract every single {entity_type} mentioned

Chapter Text:
{chapter_text[:8000]}  # Limit text length to avoid token limits

Output: JSON array only, no commentary."""
        
        try:
            # Call the appropriate LLM API
            if self.provider in ["groq", "openai"]:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": "You are a literary analysis expert. Extract entities from text."},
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
                        {"role": "system", "content": "You are a literary analysis expert. Extract entities from text."},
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
            
            entities = json.loads(content.strip())
            return entities
            
        except Exception as e:
            print(f"Error in LLM extraction: {e}")
            return []


class EntityExtractor:
    """Main entity extraction pipeline."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = self._load_config(config_path)
        self.llm_client = LLMClient(self.config)
        self.story_title = self.config['story']['title']
        
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    def load_chapters(self, chapters_path: str) -> List[Dict[str, Any]]:
        """Load chapters from JSON file."""
        with open(chapters_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def extract_character_entities(self, chapter: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract character entities from a chapter."""
        chapter_text = chapter['full_text']
        chapter_id = chapter['chapter_id']
        
        print(f"  Extracting characters from {chapter_id}...")
        entities = self.llm_client.extract_entities(chapter_text, "character", self.story_title)
        
        # Add chapter metadata
        for entity in entities:
            entity['first_appearance_chapter'] = chapter_id
            entity['chapter_appearances'] = [chapter_id]
            
            # Validate importance_score
            if 'importance_score' not in entity:
                entity['importance_score'] = 0.3
            elif isinstance(entity['importance_score'], str):
                try:
                    entity['importance_score'] = float(entity['importance_score'])
                except:
                    entity['importance_score'] = 0.3
        
        return entities
    
    def extract_location_entities(self, chapter: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract location entities from a chapter."""
        chapter_text = chapter['full_text']
        chapter_id = chapter['chapter_id']
        
        print(f"  Extracting locations from {chapter_id}...")
        entities = self.llm_client.extract_entities(chapter_text, "location", self.story_title)
        
        # Add chapter metadata
        for entity in entities:
            entity['associated_chapters'] = [chapter_id]
        
        return entities
    
    def extract_event_entities(self, chapter: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract event entities from a chapter."""
        chapter_text = chapter['full_text']
        chapter_id = chapter['chapter_id']
        
        print(f"  Extracting events from {chapter_id}...")
        entities = self.llm_client.extract_entities(chapter_text, "event", self.story_title)
        
        # Add chapter metadata
        for entity in entities:
            entity['chapter_id'] = chapter_id
            
            # Convert participants to comma-separated string if list
            if isinstance(entity.get('participants'), list):
                entity['participants'] = ', '.join(entity['participants'])
            elif 'participants' not in entity:
                entity['participants'] = ''
                
            # Handle location
            if 'location' not in entity:
                entity['location'] = ''
        
        return entities
    
    def deduplicate_entities(self, all_entities: List[Dict[str, Any]], entity_type: str) -> List[Dict[str, Any]]:
        """Deduplicate entities across chapters using alias matching."""
        id_to_entity = {}
        name_to_id = {}
        
        for entity in all_entities:
            entity_id = (entity.get('id') or '').lower().replace(' ', '_')
            name = (entity.get('name') or '').strip()
            aliases = entity.get('aliases', [])
            
            if isinstance(aliases, str):
                aliases = [a.strip() for a in aliases.split(',') if a.strip()]
            
            # Check for duplicate by name or aliases
            found_duplicate = False
            for alias in [name] + aliases:
                alias_normalized = alias.lower().strip()
                if alias_normalized in name_to_id:
                    # Duplicate found - merge
                    existing_id = name_to_id[alias_normalized]
                    existing_entity = id_to_entity[existing_id]
                    
                    # Merge chapter appearances
                    if entity_type == 'character':
                        if entity.get('chapter_appearances'):
                            existing_entity['chapter_appearances'].extend(entity['chapter_appearances'])
                            existing_entity['chapter_appearances'] = list(set(existing_entity['chapter_appearances']))
                    elif entity_type == 'location':
                        if entity.get('associated_chapters'):
                            existing_entity['associated_chapters'].extend(entity['associated_chapters'])
                            existing_entity['associated_chapters'] = list(set(existing_entity['associated_chapters']))
                    
                    found_duplicate = True
                    break
            
            if not found_duplicate:
                # New entity
                entity['id'] = entity_id or name.lower().replace(' ', '_')
                entity['name'] = name
                
                if entity_type == 'character':
                    entity['aliases'] = aliases
                else:
                    entity['aliases'] = ','.join(aliases) if aliases else ''
                
                id_to_entity[entity['id']] = entity
                name_to_id[name.lower()] = entity['id']
                for alias in aliases:
                    name_to_id[alias.lower()] = entity['id']
        
        return list(id_to_entity.values())
    
    def save_characters_csv(self, characters: List[Dict[str, Any]], output_path: str):
        """Save characters to CSV."""
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=[
                'id', 'name', 'aliases', 'type', 'first_appearance_chapter', 
                'description', 'importance_score', 'chapter_appearances'
            ])
            writer.writeheader()
            
            for char in characters:
                row = {
                    'id': char['id'],
                    'name': char['name'],
                    'aliases': ','.join(char.get('aliases', [])) if isinstance(char.get('aliases'), list) else char.get('aliases', ''),
                    'type': char.get('type', 'supporting'),
                    'first_appearance_chapter': char.get('first_appearance_chapter', ''),
                    'description': char.get('description', ''),
                    'importance_score': char.get('importance_score', 0.3),
                    'chapter_appearances': ','.join(char.get('chapter_appearances', []))
                }
                writer.writerow(row)
    
    def save_locations_csv(self, locations: List[Dict[str, Any]], output_path: str):
        """Save locations to CSV."""
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=[
                'id', 'name', 'aliases', 'type', 'description', 'associated_chapters'
            ])
            writer.writeheader()
            
            for loc in locations:
                row = {
                    'id': loc.get('id', loc['name'].lower().replace(' ', '_')),
                    'name': loc['name'],
                    'aliases': loc['aliases'],
                    'type': loc.get('type', 'region'),
                    'description': loc.get('description', ''),
                    'associated_chapters': ','.join(loc.get('associated_chapters', []))
                }
                writer.writerow(row)
    
    def save_events_csv(self, events: List[Dict[str, Any]], output_path: str):
        """Save events to CSV."""
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=[
                'id', 'name', 'type', 'description', 'chapter_id', 'participants', 'location_id', 'location_name'
            ])
            writer.writeheader()
            
            for ev in events:
                row = {
                    'id': ev.get('id', f"event_{ev.get('chapter_id', 'unknown')}_{hash(ev.get('name', ''))}"),
                    'name': ev['name'],
                    'type': ev.get('type', 'event'),
                    'description': ev.get('description', ''),
                    'chapter_id': ev.get('chapter_id', ''),
                    'participants': ev.get('participants', ''),
                    'location_id': '',  # Will be mapped later
                    'location_name': ev.get('location', '')
                }
                writer.writerow(row)
    
    def run(self, chapters_path: str = "data/processed/chapters.json"):
        """Run the complete entity extraction pipeline."""
        print("=== Entity Extraction Pipeline ===")
        
        chapters = self.load_chapters(chapters_path)
        print(f"Loaded {len(chapters)} chapters")
        
        all_characters = []
        all_locations = []
        all_events = []
        
        # Extract entities from each chapter
        for i, chapter in enumerate(chapters):
            print(f"\nProcessing chapter {i+1}/{len(chapters)}: {chapter['chapter_title']}...")
            
            # Extract different entity types
            chapter_characters = self.extract_character_entities(chapter)
            chapter_locations = self.extract_location_entities(chapter)
            chapter_events = self.extract_event_entities(chapter)
            
            all_characters.extend(chapter_characters)
            all_locations.extend(chapter_locations)
            all_events.extend(chapter_events)
            
            # Add small delay to avoid rate limits
            time.sleep(0.5)
        
        # Deduplicate entities
        print("\n=== Deduplicating Entities ===")
        dedup_characters = self.deduplicate_entities(all_characters, "character")
        dedup_locations = self.deduplicate_entities(all_locations, "location")
        dedup_events = self.deduplicate_entities(all_events, "event")
        
        print(f"Characters: {len(all_characters)} → {len(dedup_characters)}")
        print(f"Locations: {len(all_locations)} → {len(dedup_locations)}")
        print(f"Events: {len(all_events)} → {len(dedup_events)}")
        
        # Save to CSV files
        print("\n=== Saving to CSV ===")
        os.makedirs("data/processed", exist_ok=True)
        
        self.save_characters_csv(dedup_characters, "data/processed/characters.csv")
        print("Saved characters.csv")
        
        self.save_locations_csv(dedup_locations, "data/processed/locations.csv")
        print("Saved locations.csv")
        
        self.save_events_csv(dedup_events, "data/processed/events.csv")
        print("Saved events.csv")
        
        # Print summary
        print(f"\n=== Summary ===")
        print(f"Total unique characters: {len(dedup_characters)}")
        print(f"Total unique locations: {len(dedup_locations)}")
        print(f"Total unique events: {len(dedup_events)}")
        
        return dedup_characters, dedup_locations, dedup_events


def main():
    parser = argparse.ArgumentParser(description="Extract entities from story chapters")
    parser.add_argument("--config", default="config/config.yaml", help="Config file path")
    parser.add_argument("--chapters", default="data/processed/chapters.json", help="Chapters JSON path")
    
    args = parser.parse_args()
    
    extractor = EntityExtractor(args.config)
    extractor.run(args.chapters)


if __name__ == "__main__":
    main()
