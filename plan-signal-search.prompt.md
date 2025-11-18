# Plan: Signal Search

A standalone greenfield project implementing semantic time-series analysis using foundation models and LLMs via the **Embed → Cluster → Describe → Infer** workflow. Designed for multi-machine deployment with cross-facility data integration.

## Project Architecture

**Core Components (3-layer design)**

1. **Foundation Layer** (`signal_search/core/`)
   - `embedder.py`: Foundation model interface (TimesFM, Lag-Llama) with async API calls, caching, batch processing
   - `models.py`: Pydantic schemas for embeddings, segments, statistics, API responses
   - `cache.py`: Embedding cache with versioning, model-specific storage paths

2. **Analysis Layer** (`signal_search/analysis/`)
   - `clusterer.py`: HDBSCAN-based segmentation with multi-scale support, automatic parameter selection
   - `descriptor.py`: Mathematical characterization (mean, std, derivatives, shape metrics) from segments
   - `interpreter.py`: LLM interface for semantic labeling with prompt templates, confidence scoring
   - `analyzer.py`: High-level orchestration API combining all analysis steps

3. **Storage Layer** (`signal_search/storage/`)
   - `vector_store.py`: ChromaDB wrapper with segment CRUD operations, similarity search, metadata filtering
   - `schema.py`: Storage schema definitions (embedding metadata, statistics, provenance)

4. **CLI Layer** (`signal_search/cli/`)
   - `index.py`: Index time-series data (single file, directory, or database query)
   - `search.py`: Search for similar segments with filtering
   - `analyze.py`: Run analysis queries from command line
   - `inspect.py`: Debug embeddings, view segments, validate storage

## Coding Guidelines

### Package Management
- **Package manager**: `uv` exclusively
- **Add dependencies**: `uv add <package>`
- **Add dev dependencies**: `uv add --dev <package>`
- **Sync and lock**: `uv sync`

### Python Style
- **Python version**: 3.13 (minimum 3.11)
- **Modern syntax**: Use `list[str]` not `List[str]`, no `from __future__` imports
- **Type annotations**: All functions and classes must be typed
- **Async operations**: Use `anyio` for all I/O (API calls, file operations, database)

### Import Order
```python
# 1. Standard library
import os
import sys

# 2. Third-party packages
import anyio
import numpy as np
import pydantic

# 3. Local imports
from signal_search.core import embedder
```

### Data Structures
- **Schemas/configs**: Use `pydantic.BaseModel`
- **Data classes**: Use `@dataclass` for non-validated structures
- **Avoid**: Bare `class` definitions where dataclasses/pydantic apply

### CLI Tools
- **Framework**: `click` for all CLI commands
- **Output**: `rich` for progress bars, tables, formatted output
- **Entry points**: Configure in `[project.scripts]` section of `pyproject.toml`

### Error Handling
- Use specific exceptions (`ValueError`, `ConnectionError`)
- Validate inputs early with clear error messages
- Let exceptions propagate unless you can handle meaningfully
- Use exception chaining: `raise NewError(...) from original_error`

### Documentation
- Docstrings for all public methods and classes
- Include usage examples in docstring (markdown format)
- Document exceptions that may be raised

### Testing Philosophy
- **Target**: >90% coverage (excluding external API wrappers)
- **Framework**: `pytest` with `pytest-asyncio`
- **Test behavior, not implementation**: Focus on what code does, not how
- **Dual-mode testing**: Use `@pytest.mark.requires_api` for API-dependent tests
- **Mock external dependencies**: Foundation models, LLM APIs, but avoid excessive mocking
- **Mirror structure**: `tests/` mirrors `signal_search/` structure
- **Fixtures**: Reusable fixtures in `conftest.py`

### Code Quality
- **Linting/formatting**: `ruff` (configure in `pyproject.toml`)
- **Pre-commit hooks**: Enable for all commits
- **Line length**: 100 characters
- **All tests must pass** before committing

### Version Control
- **Branch**: `main` as default
- **Commit format**: Conventional commits with detailed body
- **Versioning**: Use `hatch-vcs` for git-based version management

### Design Philosophy
- **Composition over inheritance**: Prefer composing objects
- **Explicit over implicit**: Clear, readable code
- **Greenfield mindset**: Write code as if it's always been this way (no "new", "refactored", "legacy" terminology)

## Implementation Steps

**Step 1: Project Bootstrap**

```bash
# Initialize project
uv init signal-search
cd signal-search

# Add production dependencies
uv add anyio pydantic numpy scipy scikit-learn hdbscan chromadb
uv add anthropic  # or openai for LLM
uv add click rich  # CLI tools

# Add dev dependencies
uv add --dev pytest pytest-asyncio pytest-cov
uv add --dev ruff pre-commit
uv add --dev hatch-vcs  # Git-based versioning

# Sync environment
uv sync
```

**Configure `pyproject.toml`:**
```toml
[project]
name = "signal-search"
dynamic = ["version"]
requires-python = ">=3.11"
dependencies = [
    "anyio>=4.0.0",
    "pydantic>=2.0.0",
    "numpy>=1.24.0",
    "scipy>=1.11.0",
    "scikit-learn>=1.3.0",
    "hdbscan>=0.8.33",
    "chromadb>=0.4.0",
    "anthropic>=0.18.0",
    "click>=8.1.0",
    "rich>=13.0.0",
]

[project.scripts]
signal-search = "signal_search.cli:main"
ss-index = "signal_search.cli.index:main"
ss-search = "signal_search.cli.search:main"
ss-analyze = "signal_search.cli.analyze:main"

[dependency-groups]
dev = [
    "pytest>=7.4.0",
    "pytest-asyncio>=0.21.0",
    "pytest-cov>=4.1.0",
    "ruff>=0.1.0",
    "pre-commit>=3.5.0",
]

[build-system]
requires = ["hatchling", "hatch-vcs"]
build-backend = "hatchling.build"

[tool.hatch.version]
source = "vcs"

[tool.ruff]
line-length = 100
target-version = "py311"

[tool.ruff.lint]
select = ["E", "F", "W", "I", "N", "UP", "B", "A"]

[tool.pytest.ini_options]
minversion = "7.0"
testpaths = ["tests"]
asyncio_mode = "auto"
markers = [
    "requires_api: tests requiring external API access",
]
```

**Create directory structure:**
```bash
mkdir -p signal_search/{core,analysis,storage,cli}
mkdir -p tests/{core,analysis,storage,cli}
touch signal_search/__init__.py
touch signal_search/{core,analysis,storage,cli}/__init__.py
touch tests/{__init__.py,conftest.py}
```

**Create `.gitignore`:**
```
# Python
__pycache__/
*.py[cod]
*.egg-info/
dist/
build/
.pytest_cache/
.coverage
.ruff_cache/

# Project-specific
.signal_search/
embeddings/
*.db
*.chroma

# IDEs
.vscode/
.idea/
*.swp

# Environment
.env
.venv/
```

**Initialize version control:**
```bash
git init
git add .
git commit -m "feat: initial project structure"
gh repo create signal-search --public --description "Semantic time-series analysis using foundation models"
git push -u origin main
```

**Step 2: Foundation Model Interface**

**File: `signal_search/core/models.py`**
```python
import numpy as np
import pydantic
from datetime import datetime

class EmbeddingRequest(pydantic.BaseModel):
    """Request to generate embeddings."""
    data: list[float]
    window_size: float
    model_name: str = "timesfm-1.0-200m"

class EmbeddingResponse(pydantic.BaseModel):
    """Response containing embeddings."""
    embedding: list[float]  # Will be converted to numpy array
    model_name: str
    model_version: str
    computed_at: datetime

class SegmentMetadata(pydantic.BaseModel):
    """Metadata for a segment."""
    machine_name: str
    shot_id: int
    standard_name: str
    time_start: float
    time_end: float
    embedding_scale: float
```

**File: `signal_search/core/embedder.py`**
```python
import hashlib
import anyio
import numpy as np
from pathlib import Path
from abc import ABC, abstractmethod

from signal_search.core.models import EmbeddingRequest, EmbeddingResponse

class EmbeddingBackend(ABC):
    """Abstract base for embedding backends."""
    
    @abstractmethod
    async def embed(self, data: np.ndarray) -> np.ndarray:
        """Generate embedding for time-series data."""
        pass

class TimesFMBackend(EmbeddingBackend):
    """TimesFM foundation model backend."""
    
    def __init__(self, model_name: str = "timesfm-1.0-200m"):
        self.model_name = model_name
        # TODO: Initialize TimesFM client
    
    async def embed(self, data: np.ndarray) -> np.ndarray:
        """Generate embedding using TimesFM."""
        # TODO: Call TimesFM API
        pass

class Embedder:
    """High-level embedding interface with caching."""
    
    def __init__(self, backend: EmbeddingBackend, cache_dir: Path):
        self.backend = backend
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def _cache_key(self, data: np.ndarray, model_name: str) -> str:
        """Generate cache key from data and model."""
        data_hash = hashlib.sha256(data.tobytes()).hexdigest()[:16]
        return f"{model_name}_{data_hash}"
    
    async def embed_window(self, data: np.ndarray) -> np.ndarray:
        """Embed a single window with caching."""
        cache_key = self._cache_key(data, self.backend.model_name)
        cache_file = self.cache_dir / f"{cache_key}.npy"
        
        if cache_file.exists():
            return np.load(cache_file)
        
        embedding = await self.backend.embed(data)
        np.save(cache_file, embedding)
        return embedding
    
    async def embed_segment(self, data: np.ndarray) -> np.ndarray:
        """Embed an entire segment (post-clustering)."""
        return await self.embed_window(data)
    
    async def embed_batch(self, windows: list[np.ndarray]) -> list[np.ndarray]:
        """Embed multiple windows concurrently."""
        async with anyio.create_task_group() as tg:
            results = []
            for window in windows:
                results.append(await tg.start_soon(self.embed_window, window))
        return results
```

**File: `tests/core/test_embedder.py`**
```python
import numpy as np
import pytest
from pathlib import Path
from signal_search.core.embedder import Embedder, EmbeddingBackend

class MockBackend(EmbeddingBackend):
    """Mock embedding backend for testing."""
    
    async def embed(self, data: np.ndarray) -> np.ndarray:
        # Return deterministic embedding based on data
        return np.array([data.mean(), data.std(), len(data)])

@pytest.fixture
def embedder(tmp_path):
    backend = MockBackend()
    return Embedder(backend, cache_dir=tmp_path / "cache")

async def test_embed_window_returns_array(embedder):
    data = np.random.randn(100)
    result = await embedder.embed_window(data)
    assert isinstance(result, np.ndarray)
    assert len(result) == 3

async def test_embed_window_uses_cache(embedder):
    data = np.random.randn(100)
    result1 = await embedder.embed_window(data)
    result2 = await embedder.embed_window(data)
    np.testing.assert_array_equal(result1, result2)
```

**Step 3: Clustering and Segmentation**
- Implement `Clusterer` class with HDBSCAN backend
- Add multi-scale analysis: accept list of embedding_scales [2.0, 0.5, 0.05]
- Implement sliding window generation with configurable stride
- Add segment boundary detection from cluster labels
- Compute cluster representative embeddings (centroid or medoid)
- Create `Segment` dataclass with time_start, time_end, embedding, embedding_scale
- Write tests with synthetic time-series (ramps, plateaus, noise)

**Step 4: Mathematical Description**
- Implement `Descriptor` class for segment characterization
- Add statistical computations: mean, std, min, max, percentiles
- Add derivative calculations: first and second derivatives via numpy.gradient
- Add shape metrics: linearity (R² from polyfit), monotonicity, volatility
- Generate natural language descriptions: "5.8s stable at 5.2 (std=0.1)"
- Create `SegmentStatistics` Pydantic model
- Write tests verifying mathematical correctness

**Step 5: Vector Storage**
- Implement `VectorStore` wrapper around ChromaDB
- Create collection schema with metadata fields: machine_name, shot_id, standard_name, time_start, time_end, embedding_scale, embedding_model, embedding_version, indexed_at, statistics
- Add methods: `store_segment()`, `search_similar()`, `get_by_id()`, `filter_by_metadata()`
- Implement model-specific storage: separate DBs per foundation model
- Add batch operations for efficient indexing
- Support multi-machine indexing with machine_name identifier
- Write integration tests with temporary ChromaDB instances

**Step 6: LLM Interpretation**
- Implement `Interpreter` class with async LLM API calls
- Create prompt templates for segment labeling with physics context
- Add methods: `label_segments()`, `interpret_query()`, `validate_with_multi_signal()`
- Implement confidence scoring and uncertainty handling
- Add optional label caching (LLM-generated labels stored separately)
- Support multiple LLM backends (Claude, GPT-4, local models)
- Write tests with mocked LLM responses

**Step 7: Query Orchestration**
- Implement `TimeSeriesAnalyzer` high-level API in `analyzer.py`
- Add `analyze()` method orchestrating: signal selection → embedding → clustering → description → interpretation
- Implement scale selection logic based on query keywords
- Add progressive refinement: start coarse, drill down if confidence low
- Implement response formatting with hierarchical detail levels
- Add multi-signal correlation for validation
- Support cross-machine queries and comparisons
- Write end-to-end integration tests

**Step 8: CLI Tools**
- Implement `index` command: accept file paths or database queries, embed and store segments
- Add `--machine` flag to specify machine name for multi-facility support
- Add progress bars with rich for batch indexing operations
- Implement `search` command: find similar segments with metadata filters, support cross-machine search
- Implement `analyze` command: run analysis queries directly from CLI
- Implement `inspect` command: view segment details, validate embeddings
- Add `--help` documentation with examples
- Write CLI integration tests using click.testing.CliRunner

**Step 9: Testing and Validation**
- Create comprehensive test suite mirroring package structure
- Add `conftest.py` with fixtures: mock foundation model, temporary vector DB, sample time-series data
- Implement dual-mode testing: `@pytest.mark.requires_api` for actual API calls
- Add mock fixtures for offline testing without API keys
- Achieve >90% coverage (excluding external API wrappers)
- Add performance benchmarks for embedding and search operations

## Storage Schema (Final)

```python
# embeddings/{model_name}.db
{
  "id": "jt60sa_12345_ip_2.5_8.3",
  "embedding": np.ndarray,  # 128-dim vector
  "metadata": {
    # Multi-machine identification
    "machine_name": "jt60sa",  # or "iter", "jet", "diii-d", etc.
    "shot_id": 12345,
    "standard_name": "ip",  # Standardized signal name (CF conventions or similar)
    
    # Temporal bounds
    "time_start": 2.5,
    "time_end": 8.3,
    
    # Embedding provenance
    "embedding_scale": 0.5,
    "embedding_model": "timesfm-1.0-200m",  # Implicit from DB file
    "embedding_version": "v1.0.2",
    "indexed_at": "2025-11-18T10:30:00Z",
    
    # Mathematical characterization
    "statistics": {
      "mean": 5.2,
      "std": 0.1,
      "min": 5.0,
      "max": 5.3,
      "derivative_mean": 0.002,
      "derivative_std": 0.05,
      "second_derivative_mean": 0.0001,
      "linearity": 0.95,
      "monotonicity": 0.98,
      "volatility": 0.02
    }
  }
}
```

**Multi-Machine Support:**
- `machine_name`: Identifies the facility/tokamak (enables cross-machine pattern search)
- `shot_id`: Machine-specific shot/pulse identifier
- `standard_name`: Uses standardized naming convention (e.g., CF Standard Names or domain-specific ontology)
- Enables queries like: "Find similar flat-tops across all machines" or "Compare JT-60SA shot 12345 to ITER shot 5000"

## Python API Interface

```python
from signal_search import TimeSeriesAnalyzer

analyzer = TimeSeriesAnalyzer()

# Analyze with natural language query
result = await analyzer.analyze(
    machine_name="jt60sa",
    shot_id=12345,
    query="How long was the stable phase?",
    focus_region=(2.0, 9.0),  # Optional
    detail_level="summary"     # "summary", "detailed", or "full"
)

# Search for similar segments across machines
similar = await analyzer.search_similar(
    reference_segment=my_segment,
    filters={
        "machine_name": ["jt60sa", "iter"],  # Cross-machine search
        "duration": (4.0, 8.0)
    },
    limit=10
)

# Compare shots across facilities
comparison = await analyzer.compare_shots(
    shot_a=("jt60sa", 12345),
    shot_b=("iter", 5000),
    aspect="flat_top_quality"
)
```

## Configuration Management

### Application Config

**Config file** (`~/.signal_search/config.toml`):
```toml
[foundation_model]
provider = "timesfm"
model = "timesfm-1.0-200m"
api_key_env = "TIMESFM_API_KEY"  # or local path

[llm]
provider = "anthropic"
model = "claude-3-5-sonnet-20241022"
api_key_env = "ANTHROPIC_API_KEY"

[storage]
embeddings_dir = "~/.signal_search/embeddings"
cache_size_gb = 10

[clustering]
min_cluster_size_ratio = 0.05  # 5% of signal duration
embedding_scales = [2.0, 0.5, 0.05]

[machines]
# Define known machines and their signal naming conventions
[machines.jt60sa]
full_name = "JT-60SA"
signal_mappings = { "ip" = "plasma_current", "ne_avg" = "line_averaged_density" }

[machines.iter]
full_name = "ITER"
signal_mappings = { "ip" = "plasma_current", "ne" = "line_averaged_density" }
```

## Key Design Decisions

**Async everywhere**: All I/O operations use `anyio` for concurrent embedding generation, LLM calls, and database operations

**Type safety**: Pydantic models for all API boundaries, comprehensive type hints throughout

**Caching strategy**: Embeddings cached by model name, segments stored in ChromaDB with rich metadata

**Model isolation**: Different foundation models use separate vector DBs (not comparable across models)

**LLM-agnostic**: Interpreter supports multiple LLM backends via provider abstraction

**Scale-aware**: Multi-scale embeddings stored together with `embedding_scale` metadata, queries select appropriate scale automatically

**Incremental indexing**: New data appended to vector store without reprocessing existing segments

**Multi-machine architecture**: First-class support for cross-facility data storage and comparison with machine_name identifier

**Standardized naming**: Uses standard_name field for signal identification, enabling cross-machine pattern matching despite local naming conventions

**Extensible**: Design supports future MCP integration as additional layer on top of core API

## Testing Strategy

**Unit tests**: Mock foundation model and LLM APIs, test mathematical operations, clustering logic

**Integration tests**: Use actual ChromaDB with temporary directories, test end-to-end workflows with synthetic data

**API tests**: `@pytest.mark.requires_api` for tests needing actual foundation model/LLM access, skipped by default

**Performance tests**: Benchmark embedding generation, clustering, and vector search at scale (1K, 10K, 100K segments)

**Multi-machine tests**: Validate cross-machine queries, signal name standardization, machine-specific configurations

## Example Usage Patterns

### Basic Analysis
```python
import asyncio
from signal_search import TimeSeriesAnalyzer
import numpy as np

# Load your time-series data
time = np.linspace(0, 10, 1000)
data = np.concatenate([
    np.linspace(0, 5, 250),        # Ramp up
    5 + 0.1 * np.random.randn(580),  # Flat top with noise
    np.linspace(5, 0, 170)         # Ramp down
])

async def analyze():
    analyzer = TimeSeriesAnalyzer()
    
    result = await analyzer.analyze(
        machine_name="test_machine",
        shot_id=1,
        signal_data=(time, data),
        standard_name="test_signal",
        query="How long was the stable phase?"
    )
    
    print(result["answer"])
    print(f"Confidence: {result['confidence']}")

if __name__ == "__main__":
    asyncio.run(analyze())
```

### CLI Workflow
```bash
# Index a signal from CSV file
ss-index \
  --machine jt60sa \
  --shot-id 12345 \
  --standard-name ip \
  --file plasma_current.csv \
  --time-column time \
  --data-column current

# Search for similar segments
ss-search \
  --machine jt60sa \
  --shot-id 12345 \
  --standard-name ip \
  --segment 2.5-8.3 \
  --limit 10

# Analyze with natural language query
ss-analyze \
  --machine jt60sa \
  --shot-id 12345 \
  --query "Did this shot disrupt?"
```

### Multi-Machine Comparison
```python
async def compare_facilities():
    analyzer = TimeSeriesAnalyzer()
    
    # Find similar flat-tops across machines
    similar = await analyzer.search_similar(
        reference=("jt60sa", 12345, "ip", 2.5, 8.3),
        filters={
            "machine_name": ["jt60sa", "iter", "jet"],
            "duration": (4.0, 8.0)
        },
        limit=20
    )
    
    for match in similar:
        print(f"{match['machine_name']} shot {match['shot_id']}: "
              f"similarity={match['score']:.3f}")
```

## Documentation Deliverables

1. `README.md`: Quick start, installation, basic usage examples
2. `ARCHITECTURE.md`: System design, component interactions, data flow
3. `API.md`: Python API reference with examples
4. `CLI.md`: Command-line interface documentation
5. `MULTI_MACHINE.md`: Cross-facility deployment, signal standardization, machine configuration
6. `DEPLOYMENT.md`: Installation, configuration, scaling considerations
7. `examples/`: Working code examples (basic analysis, multi-signal, similarity search, cross-machine comparison)

## Migration Path from jt60sa-agent

**Phase 1**: Implement standalone library, test independently

**Phase 2**: Add jt60sa-specific adapter in jt60sa-agent that calls signal_search library

**Phase 3**: Implement JT-60SA-specific signal fetching as plugin to generic framework

**Separation of concerns**: Generic time-series analysis (signal_search) vs. JT-60SA data access (jt60sa-agent)
