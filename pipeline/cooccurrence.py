import json
import csv
from pathlib import Path
from typing import Dict, List, Any
from collections import defaultdict, Counter
import re
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

class CooccurrenceAnalyzer:
    """Analyze character co-occurrence and sentiment."""
    
    def __init__(self):
        self.analyzer = SentimentIntensityAnalyzer()
    
    def load_data(self, chapters_path: str = "data/processed/chapters.json", 
                  characters_path: str = "data/processed/characters.csv") -> tuple:
        """Load chapters and character data."""
        # Load chapters
        with open(chapters_path, 'r', encoding='utf-8') as f:
            self.chapters = json.load(f)
        
        # Load characters
        self.characters = []
        if Path(characters_path).exists():
            import csv
            with open(characters_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    self.characters.append(row)
        
        return self.chapters, self.characters
    
    def extract_sentiment(self, text: str) -> tuple:
        """Extract sentiment score and label from text."""
        scores = self.analyzer.polarity_scores(text)
        compound_score = scores['compound']
        
        if compound_score >= 0.05:
            label = "positive"
        elif compound_score <= -0.05:
            label = "negative"
        else:
            label = "neutral"
        
        return compound_score, label
    
    def build_cooccurrence_matrix(self) -> List[Dict[str, Any]]:
        """Build co-occurrence matrix with sentiment analysis."""
        print("Building co-occurrence matrix...")
        
        cooccurrence_records = []
        
        # Build name to ID map
        name_to_id = {}
        for char in self.characters:
            name_to_id[char['name'].lower()] = char['id']
            aliases = char.get('aliases', '').split(',')
            for alias in aliases:
                if alias.strip():
                    name_to_id[alias.strip().lower()] = char['id']
        
        # Ship if no characters
        if not self.characters:
            print("Warning: No character data found")
            return []
        
        # Process each chapter
        for chapter in self.chapters:
            chapter_text = chapter['full_text'].lower()
            chapter_id = chapter['chapter_id']
            
            # Find all character appearances
            appearing_chars = {}
            for char in self.characters:
                char_id = char['id']
                char_names = [char['name'].lower()] + \
                    [alias.strip().lower() for alias in char.get('aliases', '').split(',') if alias.strip()]
                
                # Check if character appears
                for name in char_names:
                    if name in chapter_text or \
                       (len(name) > 2 and any(name in word for word in re.findall(r'\b\w+\b', chapter_text))):
                        appearing_chars[char_id] = char['name']
                        break
            
            # Count co-occurrences and sentiment
            appearing_char_ids = list(appearing_chars.keys())
            for i, char_a_id in enumerate(appearing_char_ids):
                for char_b_id in appearing_char_ids[i+1:]:
                    # Sentiment analysis for sentences with both characters
                    cooc_text = self._extract_cooccurrence_text(
                        chapter_text, 
                        appearing_chars[char_a_id],
                        appearing_chars[char_b_id]
                    )
                    
                    sentiment_score, sentiment_label = self.extract_sentiment(cooc_text)
                    
                    cooccurrence_records.append({
                        'char_a_id': char_a_id,
                        'char_a_name': appearing_chars[char_a_id],
                        'char_b_id': char_b_id,
                        'char_b_name': appearing_chars[char_b_id],
                        'chapter_id': chapter_id,
                        'co_occurrence_count': 1,
                        'sentiment_score': sentiment_score,
                        'sentiment_label': sentiment_label
                    })
        
        # Aggregate counts
        aggregated = defaultdict(lambda: {
            'co_occurrence_count': 0,
            'sentiment_scores': []
        })
        
        for record in cooccurrence_records:
            key = (record['char_a_id'], record['char_b_id'], record['chapter_id'])
            aggregated[key]['co_occurrence_count'] += 1
            aggregated[key]['sentiment_scores'].append(record['sentiment_score'])
        
        # Final records
        final_records = []
        for (char_a_id, char_b_id, chapter_id), data in aggregated.items():
            char_a_name = next((r['char_a_name'] for r in cooccurrence_records 
                              if r['char_a_id'] == char_a_id and r['chapter_id'] == chapter_id), 'Unknown')
            char_b_name = next((r['char_b_name'] for r in cooccurrence_records 
                              if r['char_b_id'] == char_b_id and r['chapter_id'] == chapter_id), 'Unknown')
            
            avg_sentiment = sum(data['sentiment_scores']) / len(data['sentiment_scores'])
            
            # Determine sentiment label
            if avg_sentiment >= 0.05:
                sentiment_label = "positive"
            elif avg_sentiment <= -0.05:
                sentiment_label = "negative"
            else:
                sentiment_label = "neutral"
            
            final_records.append({
                'char_a_id': char_a_id,
                'char_a_name': char_a_name,
                'char_b_id': char_b_id,
                'char_b_name': char_b_name,
                'chapter_id': chapter_id,
                'co_occurrence_count': data['co_occurrence_count'],
                'sentiment_score': avg_sentiment,
                'sentiment_label': sentiment_label
            })
        
        return final_records
    
    def _extract_cooccurrence_text(self, text: str, char_a_name: str, char_b_name: str) -> str:
        """Extract text where both characters appear."""
        sentences = re.split(r'[.!?]\s+', text)
        
        relevant_sentences = []
        char_a_lower = char_a_name.lower()
        char_b_lower = char_b_name.lower()
        
        for sentence in sentences:
            sentence_lower = sentence.lower()
            if char_a_lower in sentence_lower and char_b_lower in sentence_lower:
                relevant_sentences.append(sentence)
        
        return ' '.join(relevant_sentences)
    
    def save_cooccurrence_csv(self, records: List[Dict[str, Any]], output_path: str = "data/processed/cooccurrence.csv"):
        """Save co-occurrence data to CSV."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=[
                'char_a_id', 'char_a_name', 'char_b_id', 'char_b_name',
                'chapter_id', 'co_occurrence_count', 'sentiment_score', 'sentiment_label'
            ])
            writer.writeheader()
            writer.writerows(records)
        
        print(f"Saved {len(records)} co-occurrence records to {output_path}")
    
    def run(self):
        """Run the full co-occurrence analysis pipeline."""
        print("=== Co-occurrence Analysis Pipeline ===")
        
        self.load_data()
        
        if not self.characters:
            print("Warning: No character data available")
            return
        
        if not self.chapters:
            print("Warning: No chapter data available")
            return
        
        records = self.build_cooccurrence_matrix()
        
        if records:
            self.save_cooccurrence_csv(records)
            
            # Print summary
            chapters_covered = len(set(r['chapter_id'] for r in records))
            avg_sentiment = sum(r['sentiment_score'] for r in records) / len(records)
            
            print(f"\n=== Summary ===")
            print(f"Character pairs analyzed: {len(records)}")
            print(f"Chapters with interactions: {chapters_covered}")
            print(f"Average sentiment: {avg_sentiment:.3f}")
        else:
            print("No co-occurrence records generated")


if __name__ == "__main__":
    analyzer = CooccurrenceAnalyzer()
    analyzer.run()
