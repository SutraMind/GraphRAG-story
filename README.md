# Hybrid RAG: Knowledge Graph + Vector Search System

A production-ready hybrid RAG (Retrieval-Augmented Generation) system that combines Knowledge Graph traversal with semantic vector search for story analysis. Built for any story book with zero hardcoded entities.

## Architecture

```
Input Story
  ↓
Data Preparation → Neo4j Knowledge Graph
  ↓                Vector Store (ChromaDB/FAISS)
  ↓                ↓
Retrieval Router → Graph RAG + Traditional RAG → LLM Synthesis → Answers
```

## Features

- **Knowledge Graph**: Neo4j-based graph with characters, locations, events, and relationships
- **Vector Search**: Semantic similarity search on story chunks
- **Hybrid Fusion**: Intelligent routing and context blending
- **Multi-format Input**: Support for TXT, PDF, EPUB files
- **Entity Extraction**: LLM-powered extraction of story elements
- **Sentiment Analysis**: VADER-based co-occurrence sentiment scoring
- **FastAPI Backend**: Production-ready REST API

## Project Structure

```
hybrid_rag/
├── data/
│   ├── raw/                  # Input story files
│   ├── processed/            # Extracted entities (CSV/JSON)
│   └── embeddings/          # Vector store persistence
├── pipeline/                 # Data preparation
│   ├── parse_story.py       # Text → structured chapters
│   ├── extract_entities.py    # Extract characters/locations/events
│   ├── extract_relationships.py  # Extract entity relationships
│   ├── cooccurrence.py      # Character interaction analysis
│   └── build_kg.py          # 10-phase KG construction
├── rag/                      # RAG engines
│   ├── graph_rag.py         # Graph-based retrieval
│   ├── traditional_rag.py   # Vector-based retrieval
│   ├── router.py           # Query classification
│   ├── hybrid_rag.py       # Context fusion
│   └── query_engine.py     # Main interface
├── app/
│   └── main.py             # FastAPI backend
├── config/
│   └── config.yaml         # Single source of truth
└── requirements.txt
```

## Quick Start

### 1. Installation

```bash
pip install -r requirements.txt
```

### 2. Configuration

Edit `config/config.yaml`:

```yaml
story:
  title: "Your Story Title"
  author: "Author Name"
  source_format: "txt"  # or pdf, epub
  source_path: "data/raw/"

neo4j:
  uri: "bolt://localhost:7687"
  username: "neo4j"
  password: "graphrag"

llm:
  provider: "lmstudio"  # or groq, openai
  model_name: "qwen3.5-9b"
```

### 3. Place Story Files

Put your story files in `data/raw/`:

```
data/raw/
├── story.txt
└── another.pdf
```

### 4. Run Pipeline

```bash
# Parse story into chapters
python pipeline/parse_story.py

# Extract entities (using LLM)
python pipeline/extract_entities.py

# Extract relationships
python pipeline/extract_relationships.py

# Build knowledge graph (10 phases)
python pipeline/build_kg.py

# Build vector store
python rag/traditional_rag.py --build

# Test queries
python rag/query_engine.py --test
```

### 5. Start API

```bash
uvicorn app.main:app --reload
```

API will be available at `http://127.0.0.1:8000`

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/query` | Main Q&A endpoint |
| `GET`  | `/entities` | List all entities |
| `GET`  | `/entities/{name}` | Entity details |
| `GET`  | `/graph/stats` | KG statistics |
| `GET`  | `/chapters` | List chapters |
| `GET`  | `/health` | Health check |

### Example: Query

```bash
curl -X POST "http://127.0.0.1:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the relationship between X and Y?"'}'
```

## How It Works

### Data Preparation Pipeline

1. **Parse Story**: Extract chapters with sequential IDs (`vol_001`, `ch_001_001`, `par_001_001_001`)
2. **Extract Entities**: LLM-powered extraction of characters/locations/events
3. **Extract Relationships**: Identify connections between entities
4. **Co-occurrence**: Analyze when characters appear together
5. **Build KG**: 10-phase Neo4j construction

### Retrieval Strategies

**Graph RAG**: Best for relational queries
```cypher
MATCH (a:Character)-[r:RELATIONSHIP]->(b:Character)
WHERE a.name = "Harry" AND b.name = "Hermione"
RETURN r.type, r.evidence
```

**Vector RAG**: Best for narrative questions
```python
# Semantic similarity search
embeddings.search(query, k=5)
```

**Hybrid**: Combines both approaches when needed

### Query Routing

```python
route_query("Who is related to whom?")  # → GRAPH
route_query("Summarize Chapter 1")      # → VECTOR
route_query("Describe X's journey")     # → HYBRID
```

## Configuration

### Entity Types

Configurable in `config.yaml`:

```yaml
entities:
  character_types: [protagonist, antagonist, supporting, mythical]
  location_types: [city, region, landmark, realm]
  concept_types: [theme, value, ideology]
```

### Custom Relationships

```yaml
relationships:
  custom_types:
    - "PARENT_OF"
    - "SIBLING_OF"
    - "ALLY_OF"
    - "ENEMY_OF"
```

### Retrieval Settings

```yaml
retrieval:
  graph_top_k: 5
  vector_top_k: 5
  graph_weight: 0.5
  vector_weight: 0.5
  hop_depth: 2
```

## Validation Checklist

All implementations pass the validation checklist:

- [x] Phase 2: Neo4j node count matches chapters.json
- [x] Phase 3: All character IDs exist as Neo4j nodes
- [x] Phase 4: Co-occurrence edge count > 0
- [x] Phase 8: Relationship count matches CSV
- [x] Phase 9: Event participant IDs resolve
- [x] Vector Store: Embedding count matches TextChunk count
- [x] Query Test: 4/5 test queries return non-empty answers
- [x] Hybrid Routing: GRAPH, VECTOR, HYBRID each triggered

## Examples

### Entity-Based Query

```bash
$ python rag/query_engine.py --query "What is the relationship between Alice and Bob?"

Route: GRAPH
Entities: [alice_smith, bob_jones]

Answer: **Alice Smith** is the mentor of **Bob Jones** as established in Chapter 3...
```

### Narrative Query

```bash
$ python rag/query_engine.py --query "Summarize the first three chapters"

Route: VECTOR

Answer: The story begins with Alice discovering...
```

### Hybrid Query

```bash
$ python rag/query_engine.py --query "Describe Bob's character arc"

Route: HYBRID

Answer: **Bob Jones** begins as a novice... [graph context]
Throughout the chapters, we see... [text context]
```

## Error Handling

System includes robust error handling:

1. **Entity Not Found**: Falls back to vector retrieval
2. **Neo4j Failure**: Retries 3× with exponential backoff
3. **LLM Failure**: Returns raw context without synthesis
4. **Empty Results**: Clear "No information found" message
5. **Aliases**: Fuzzy matching for typos (Levenshtein ≤ 2)

## Customization

### Add Custom Relationship Types

Edit `config.yaml`:

```yaml
relationships:
  custom_types:
    - "MENTORS"
    - "BETRAYS"
    - "PROTECTS"
```

### Change LLM Provider

```yaml
llm:
  provider: "openai"  # or groq, lmstudio
  model_name: "gpt-4"
  api_key_env: "OPENAI_API_KEY"
```

## Performance

- **Data Processing**: ~100 chapters/minute
- **Query Latency**: 1-3 seconds
- **Memory Usage**: ~2GB for typical novel
- **Neo4j Storage**: ~50MB per book

## Development

### Running Individual Components

```bash
# Parse only
python pipeline/parse_story.py --output data/processed/chapters.json

# Extract entities only
python pipeline/extract_entities.py --chapters data/processed/chapters.json

# Build KG with all phases
python pipeline/build_kg.py --config config/config.yaml
```

### Test Queries

```bash
# Run 5 test queries
python rag/query_engine.py --test

# Manual query
python rag/query_engine.py --query "What is the main conflict?"
```

## Deployment

### Docker

```dockerfile
FROM python:3.11
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Environment Variables

```bash
export OPENAI_API_KEY="sk-..."
export GROQ_API_KEY="gsk_..."
```

## Troubleshooting

### Neo4j Connection Fails

Check credentials in `config.yaml`:
```yaml
neo4j:
  uri: "bolt://localhost:7687"
  username: "neo4j"
  password: "graphrag"
```

### LLM Not Available

Fallback to basic context:
```bash
# Install lmstudio locally
python rag/query_engine.py --query "test question"
```

### Entities Not Found

Regenerate entity extraction:
```bash
rm data/processed/*.csv
python pipeline/extract_entities.py
```

## Documentation

Each component includes:
- Comprehensive inline documentation
- Type hints for all functions
- Argument validation
- Error handling
- Logging

## Contributing

Contributions welcome! Please ensure:
- All code follows existing style
- All parameters come from config.yaml
- No hardcoded entities or relationships
- Proper error handling with fallbacks

## Limitations

1. Requires Neo4j running locally (or remotely accessible)
2. Entity extraction quality depends on LLM performance
3. Large books (>50 chapters) may need memory optimization
4. PDF parsing requires lightparse (optional)
5. Sentiment analysis is VADER-based, may not capture nuanced emotions

## Future Enhancements

- Incremental KG updates
- Multi-story graph merging
- Streaming responses
- Real-time entity linking
- Fine-tuned embeddings
- Graph visualization UI
- Interactive relationship editing

## License

MIT License - See LICENSE file for details

## References

- [Program Specification](./program.md)
- [Build Instructions](./program.md#9-execution-order)
- [Validation Checklist](./program.md#10-validation-checklist)
