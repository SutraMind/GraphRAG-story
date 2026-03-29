import os
import sys
import json
import re
import yaml
from pathlib import Path
from typing import Dict, List, Any
import argparse

sys.path.append(str(Path(__file__).parent.parent))

class StoryParser:
    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = self._load_config(config_path)
        self.source_path = Path(self.config['story']['source_path'])
        self.source_format = self.config['story']['source_format']
        self.structure = self.config['structure']
        
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    def detect_structure_with_llm(self, text: str) -> Dict[str, List[str]]:
        """Use LLM to detect structural boundaries when regex fails."""
        print("Using LLM to detect story structure...")
        # For now, fallback to simple paragraph splitting
        # In a real implementation, would call LLM API
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        return {
            'volumes': ['Volume 1'],
            'chapters': [f'Chapter {i+1}' for i in range(min(len(paragraphs) // 50, 10))],
            'paragraphs': paragraphs
        }
    
    def parse_txt_file(self, file_path: Path) -> List[Dict[str, Any]]:
        """Parse plain text file."""
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        return self._parse_text_content(text, file_path.stem)
    
    def parse_pdf_file(self, file_path: Path) -> List[Dict[str, Any]]:
        """Parse PDF file using PyMuPDF (fitz)."""
        try:
            import fitz
            doc = fitz.open(str(file_path))
            text = ""
            for page in doc:
                text += page.get_text()
            return self._parse_text_content(text, file_path.stem)
        except ImportError:
            print("Warning: PyMuPDF (fitz) not installed. Install with: pip install PyMuPDF")
            return []
    
    def _parse_text_content(self, text: str, title: str) -> List[Dict[str, Any]]:
        """Parse text content into structured chapters."""
        # Try regex-based chapter detection first
        chapter_pattern = r'(?:Chapter|CHAPTER|Book|BOOK)\s+(\d+)[\s:]*(.+?)(?=\n\n|$)'
        chapter_matches = list(re.finditer(chapter_pattern, text, re.MULTILINE))
        
        chapters = []
        volume_counter = 1
        chapter_counter = 1
        
        if chapter_matches:
            # Use detected chapters
            for i, match in enumerate(chapter_matches):
                chapter_num = int(match.group(1))
                chapter_title = match.group(2).strip() if match.group(2) else f"Chapter {chapter_num}"
                
                # Determine content boundaries
                start_pos = match.end()
                end_pos = chapter_matches[i+1].start() if i+1 < len(chapter_matches) else len(text)
                chapter_content = text[start_pos:end_pos].strip()
                
                chapters.append(self._create_chapter_dict(
                    volume_id=f"vol_{volume_counter:03d}",
                    volume_title=f"Volume {volume_counter}",
                    chapter_id=f"ch_{volume_counter:03d}_{chapter_counter:03d}",
                    chapter_title=chapter_title,
                    chapter_number=chapter_counter,
                    content=chapter_content
                ))
                chapter_counter += 1
        else:
            # Fallback: split into chunks of paragraphs
            print("No chapter structure detected. Splitting into logical chunks...")
            paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
            chunk_size = 50  # paragraphs per chunk
            
            for i in range(0, len(paragraphs), chunk_size):
                chunk = paragraphs[i:i+chunk_size]
                chapter_title = f"Section {chapter_counter}"
                chapter_content = '\n\n'.join(chunk)
                
                chapters.append(self._create_chapter_dict(
                    volume_id=f"vol_{volume_counter:03d}",
                    volume_title=f"Volume {volume_counter}",
                    chapter_id=f"ch_{volume_counter:03d}_{chapter_counter:03d}",
                    chapter_title=chapter_title,
                    chapter_number=chapter_counter,
                    content=chapter_content
                ))
                chapter_counter += 1
        
        return chapters
    
    def _create_chapter_dict(self, volume_id: str, volume_title: str, chapter_id: str, 
                           chapter_title: str, chapter_number: int, content: str) -> Dict[str, Any]:
        """Create a chapter dictionary with proper structure."""
        # Split content into paragraphs
        paragraphs = []
        para_counter = 1
        
        # Split by double newlines or numbered paragraphs
        for para_text in re.split(r'\n\n|\n\s*\d+\.\s*', content):
            para_text = para_text.strip()
            if para_text and len(para_text) > 10:  # Min length to avoid fragments
                paragraph_id = f"par_{volume_id.split('_')[1]}_{chapter_id.split('_')[2]}_{para_counter:03d}"
                paragraphs.append({
                    "id": paragraph_id,
                    "text": para_text,
                    "position": para_counter
                })
                para_counter += 1
        
        return {
            "id": chapter_id,
            "volume_id": volume_id,
            "volume_title": volume_title,
            "chapter_id": chapter_id,
            "chapter_title": chapter_title,
            "chapter_number": chapter_number,
            "paragraphs": paragraphs,
            "full_text": content
        }
    
    def process_source_files(self) -> List[Dict[str, Any]]:
        """Process all source files in the source directory."""
        all_chapters = []
        
        if not self.source_path.exists():
            print(f"Warning: Source path {self.source_path} does not exist. Creating it.")
            self.source_path.mkdir(parents=True, exist_ok=True)
            return []
        
        # Find source files
        files = []
        if self.source_format == "txt":
            files = list(self.source_path.glob("*.txt"))
        elif self.source_format == "pdf":
            files = list(self.source_path.glob("*.pdf"))
        elif self.source_format == "epub":
            files = list(self.source_path.glob("*.epub"))
        else:
            files = list(self.source_path.glob("*.*"))
        
        if not files:
            print(f"Warning: No files found in {self.source_path}")
            return []
        
        for file_path in files:
            print(f"Processing {file_path}...")
            
            if self.source_format == "txt":
                chapters = self.parse_txt_file(file_path)
            elif self.source_format == "pdf":
                chapters = self.parse_pdf_file(file_path)
            else:
                print(f"Warning: Unsupported format {self.source_format}")
                continue
            
            all_chapters.extend(chapters)
            print(f"  Extracted {len(chapters)} chapters")
        
        return all_chapters
    
    def save_chapters(self, chapters: List[Dict[str, Any]], output_path: str = "data/processed/chapters.json"):
        """Save chapters to JSON file."""
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(chapters, f, indent=2, ensure_ascii=False)
        
        print(f"Saved {len(chapters)} chapters to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Parse story text into structured chapters")
    parser.add_argument("--config", default="config/config.yaml", help="Config file path")
    parser.add_argument("--output", default="data/processed/chapters.json", help="Output JSON path")
    
    args = parser.parse_args()
    
    story_parser = StoryParser(args.config)
    
    print("=== Story Parsing Pipeline ===")
    print(f"Source format: {story_parser.source_format}")
    print(f"Source path: {story_parser.source_path}")
    print("=" * 30)
    
    chapters = story_parser.process_source_files()
    
    if chapters:
        story_parser.save_chapters(chapters, args.output)
        
        # Print summary
        total_paragraphs = sum(len(ch['paragraphs']) for ch in chapters)
        print(f"\n=== Summary ===")
        print(f"Total chapters: {len(chapters)}")
        print(f"Total paragraphs: {total_paragraphs}")
    else:
        print("No chapters extracted.")
        print("Please ensure there are source files in the data/raw/ directory.")


if __name__ == "__main__":
    main()
