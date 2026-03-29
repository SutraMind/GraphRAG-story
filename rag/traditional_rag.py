import os
import json
import yaml
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional
import argparse
import numpy as np

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

sys.path.append(str(Path(__file__).parent.parent))

class TraditionalRAGBuilder:
    """Build and manage traditional RAG vector store."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = self._load_config(config_path)
        self.vector_store_config = self.config['vector_store']
        self.retrieval_config = self.config['retrieval']
        self.embeddings = None
        self.vector_store = None
        
        # Initialize embedding model
        self._init_embeddings()
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    def _init_embeddings(self):
        """Initialize the embedding model."""
        embedding_model = self.vector_store_config['embedding_model']
        
        try:
            from langchain.embeddings import HuggingFaceEmbeddings
            self.embeddings = HuggingFaceEmbeddings(
                model_name=embedding_model,
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )
            print(f"Initialized embeddings: {embedding_model}")
        except ImportError:
            print("Warning: langchain.embeddings not available, using fallback")
            # Simple fallback for testing
            class DummyEmbeddings:
                def embed_documents(self, texts):
                    return np.random.rand(len(texts), 384).tolist()
                def embed_query(self, text):
                    return np.random.rand(384)
            self.embeddings = DummyEmbeddings()
    
    def load_chapters(self, chapters_path: str) -> List[Dict[str, Any]]:
        """Load chapters from JSON file."""
        with open(chapters_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def chunk_text(self, text: str, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Split text into chunks with overlap."""
        chunk_size = self.vector_store_config['chunk_size']
        chunk_overlap = self.vector_store_config['chunk_overlap']
        
        # Use RecursiveCharacterTextSplitter
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", "! ", "? ", ", ", " ", ""]
        )
        
        # Create Document objects
        docs = text_splitter.create_documents([text])
        
        chunked_data = []
        for i, doc in enumerate(docs):
            chunked_data.append({
                'text': doc.page_content,
                'metadata': {
                    **metadata,
                    'chunk_index': i,
                    'chunk_id': f"{metadata['chapter_id']}_chunk_{i:04d}"
                }
            })
        
        return chunked_data
    
    def build_vector_store(self, chapters_path: str = "data/processed/chapters.json"):
        """Build vector store from chapters."""
        print("=== Building Traditional RAG Vector Store ===")
        
        chapters = self.load_chapters(chapters_path)
        print(f"Loaded {len(chapters)} chapters")
        
        all_chunks = []
        story_title = self.config['story']['title']
        
        # Process each chapter
        for chapter in chapters:
            chapter_text = chapter['full_text']
            
            metadata = {
                'chapter_id': chapter['chapter_id'],
                'chapter_title': chapter['chapter_title'],
                'volume_id': chapter['volume_id'],
                'volume_title': chapter['volume_title'],
                'story_title': story_title
            }
            
            # Chunk the text
            chunks = self.chunk_text(chapter_text, metadata)
            all_chunks.extend(chunks)
            
            print(f"  Chapter {chapter['chapter_number']}: {len(chunks)} chunks")
        
        print(f"\nTotal chunks: {len(all_chunks)}")
        
        # Create documents for vector store
        documents = [
            Document(page_content=chunk['text'], metadata=chunk['metadata'])
            for chunk in all_chunks
        ]
        
        # Build vector store
        provider = self.vector_store_config['provider']
        
        if provider == "chromadb":
            self._build_chromadb(documents)
        elif provider == "faiss":
            self._build_faiss(documents)
        else:
            print(f"Warning: Vector store provider {provider} not implemented")
            return
        
        # Save chunks for reference
        self.save_chunks(all_chunks)
    
    def _build_chromadb(self, documents: List[Document]):
        """Build ChromaDB vector store."""
        print("\nBuilding ChromaDB vector store...")
        
        try:
            from langchain.vectorstores import Chroma
            
            # Create or load collection
            persist_directory = "data/embeddings/chromadb"
            collection_name = self.vector_store_config['collection_name']
            
            vector_store = Chroma.from_documents(
                documents=documents,
                embedding=self.embeddings,
                persist_directory=persist_directory,
                collection_name=collection_name
            )
            
            # Persist
            vector_store.persist()
            self.vector_store = vector_store
            
            print(f"Vector store persisted to {persist_directory}")
        except ImportError:
            print("Warning: Chroma not installed. Install with: pip install chromadb")
    
    def _build_faiss(self, documents: List[Document]):
        """Build FAISS vector store."""
        print("\nBuilding FAISS vector store...")
        
        try:
            from langchain.vectorstores import FAISS
            
            vector_store = FAISS.from_documents(
                documents=documents,
                embedding=self.embeddings
            )
            
            # Save
            save_path = "data/embeddings/faiss"
            Path(save_path).mkdir(parents=True, exist_ok=True)
            vector_store.save_local(save_path)
            
            self.vector_store = vector_store
            print(f"Vector store saved to {save_path}")
        except ImportError:
            print("Warning: FAISS not installed. Install with: pip install faiss-cpu")
    
    def save_chunks(self, chunks: List[Dict[str, Any]]):
        """Save chunk metadata for reference."""
        save_path = "data/processed/chunks.json"
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(chunks, f, indent=2, ensure_ascii=False)
        print(f"Saved {len(chunks)} chunks to {save_path}")
    
    def load_vector_store(self):
        """Load existing vector store."""
        provider = self.vector_store_config['provider']
        
        try:
            if provider == "chromadb":
                from langchain.vectorstores import Chroma
                persist_directory = "data/embeddings/chromadb"
                
                if Path(persist_directory).exists():
                    self.vector_store = Chroma(
                        persist_directory=persist_directory,
                        embedding_function=self.embeddings,
                        collection_name=self.vector_store_config['collection_name']
                    )
                    return True
                
            elif provider == "faiss":
                from langchain.vectorstores import FAISS
                save_path = "data/embeddings/faiss"
                
                if Path(save_path).exists():
                    self.vector_store = FAISS.load_local(
                        save_path,
                        self.embeddings
                    )
                    return True
        except Exception as e:
            print(f"Error loading vector store: {e}")
        
        return False


class TraditionalRAGRetriever:
    """Retrieve relevant chunks from vector store."""
    
    def __init__(self, config_path: str = "config/config.yaml"):
        self.config = self._load_config(config_path)
        self.builder = TraditionalRAGBuilder(config_path)
        
        # Load vector store
        if not self.builder.load_vector_store():
            raise RuntimeError("Vector store not found. Build it first with --build")
    
    def _load_config(self, config_path: str):
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    def retrieve(self, query: str, top_k: int = None) -> List[Dict[str, Any]]:
        """Retrieve top-K relevant chunks for a query."""
        if top_k is None:
            top_k = self.config['retrieval']['vector_top_k']
        
        # Get similar documents
        results = self.builder.vector_store.similarity_search_with_score(
            query,
            k=top_k
        )
        
        formatted_results = []
        for doc, score in results:
            formatted_results.append({
                'text': doc.page_content,
                'chapter_title': doc.metadata.get('chapter_title', ''),
                'volume_title': doc.metadata.get('volume_title', ''),
                'score': float(score),
                'metadata': doc.metadata
            })
        
        return formatted_results


def main():
    parser = argparse.ArgumentParser(description="Traditional RAG Vector Store")
    parser.add_argument("--config", default="config/config.yaml", help="Config file path")
    parser.add_argument("--build", action="store_true", help="Build vector store")
    parser.add_argument("--test", help="Test retrieval with query")
    
    args = parser.parse_args()
    
    if args.build:
        builder = TraditionalRAGBuilder(args.config)
        builder.build_vector_store()
    
    if args.test:
        retriever = TraditionalRAGRetriever(args.config)
        results = retriever.retrieve(args.test)
        
        print(f"\n=== Test Retrieval ===")
        print(f"Query: {args.test}")
        print(f"Found {len(results)} results:\n")
        
        for i, result in enumerate(results, 1):
            print(f"#{i} (Score: {result['score']:.3f})")
            print(f"Chapter: {result['chapter_title']}")
            print(f"Text: {result['text'][:200]}...")
            print("-" * 50)


if __name__ == "__main__":
    main()
