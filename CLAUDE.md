# CLAUDE.md - AI Assistant Guide for Gemma Codebase

**Last Updated**: 2025-11-16
**Version**: 3.0.2
**Purpose**: Comprehensive guide for AI assistants working with the Gemma codebase

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Codebase Structure](#codebase-structure)
3. [Development Environment](#development-environment)
4. [Code Style and Conventions](#code-style-and-conventions)
5. [Architecture Patterns](#architecture-patterns)
6. [Key Components](#key-components)
7. [Common Development Tasks](#common-development-tasks)
8. [Testing Conventions](#testing-conventions)
9. [Git Workflow](#git-workflow)
10. [Important Notes for AI Assistants](#important-notes-for-ai-assistants)

---

## Project Overview

**Gemma** is Google DeepMind's open-weights Large Language Model library built on JAX/Flax. It provides tools for using and fine-tuning the Gemma family of models (Gemma 2 and Gemma 3) with support for multi-modal inputs (text + images).

### Key Facts
- **Language**: Python 3.11+
- **Core Framework**: JAX + Flax
- **Training Framework**: Kauldron
- **License**: Apache 2.0
- **Package**: `gemma` on PyPI
- **Docs**: https://gemma-llm.readthedocs.io/
- **Total Files**: ~91 Python files (~20 test files)

### Technology Stack
```
jax              # Core computation framework
flax             # Neural network library (linen)
kauldron         # Training framework (Google)
orbax-checkpoint # Checkpoint management
jaxtyping        # Type annotations for arrays
sentencepiece    # Tokenization
einops           # Tensor operations
grain            # Data pipeline (not Windows)
etils            # Google utility library
```

---

## Codebase Structure

### Directory Layout
```
gemma/
├── gemma/                    # Main package
│   ├── gm/                  # Core Gemma module (primary API)
│   │   ├── nn/              # Neural network models and layers
│   │   ├── text/            # Tokenization and sampling
│   │   ├── ckpts/           # Checkpoint loading/saving
│   │   ├── data/            # Data pipeline (Grain-based)
│   │   ├── vision/          # Multi-modal vision utilities
│   │   ├── math/            # Mathematical operations (RoPE, etc.)
│   │   ├── losses/          # Loss functions (DPO, etc.)
│   │   ├── evals/           # Evaluation utilities
│   │   ├── sharding/        # Distributed training sharding
│   │   ├── utils/           # General utilities and types
│   │   ├── testing/         # Test utilities (dummy models)
│   │   └── typing/          # Type aliases
│   ├── peft/                # Parameter Efficient Fine-Tuning
│   └── multimodal/          # Multi-modal vision components
├── examples/                # Example training scripts
├── docs/                    # Sphinx documentation
├── colabs/                  # Colab notebooks
└── .github/                 # CI/CD workflows
```

### Module Hierarchy (`gemma/gm/`)

```
gm/
├── nn/                              # NEURAL NETWORKS
│   ├── _transformer.py              # Base Transformer class
│   ├── _gemma.py                    # Model definitions (2B, 9B, 27B, etc.)
│   ├── _modules.py                  # Components (Attention, Block, FeedForward)
│   ├── _layers.py                   # Base layers (Einsum, RMSNorm)
│   ├── _config.py                   # TransformerConfig dataclass
│   ├── _lora.py                     # LoRA wrapper
│   └── _quantization.py             # Quantization wrappers
├── text/                            # TEXT PROCESSING
│   ├── _tokenizer.py                # Tokenizer (v2 and v3)
│   ├── _sampler.py                  # Low-level sampler
│   ├── _chat_sampler.py             # High-level chat interface
│   ├── _sampling.py                 # Sampling strategies (TopK, Greedy)
│   └── _template.py                 # Chat templates
├── ckpts/                           # CHECKPOINTS
│   ├── _checkpoint.py               # Load/save utilities
│   ├── _paths.py                    # Checkpoint path constants
│   ├── _lora.py                     # LoRA checkpoint handling
│   └── _quantization.py             # Quantization utilities
├── data/                            # DATA PIPELINE
│   ├── _transforms.py               # Tokenize, Pad, FormatText
│   ├── _tasks.py                    # Seq2SeqTask, ContrastiveTask
│   ├── _parquet.py                  # Parquet data source
│   └── _functional.py               # Functional utilities
├── vision/                          # VISION
│   ├── _token_utils.py              # Multi-modal token handling
│   └── _preprocess.py               # Image preprocessing
└── utils/                           # UTILITIES
    ├── _types.py                    # Input, Output, InputConfig types
    ├── _attention_mask.py           # Attention mask utilities
    └── _jax_utils.py                # JAX helper functions
```

---

## Development Environment

### Installation

```bash
# 1. Install JAX (choose CPU, GPU, or TPU)
# See: https://jax.readthedocs.io/en/latest/installation.html

# 2. Install Gemma
pip install -e .

# 3. Install dev dependencies
pip install -e .[dev]
```

### Required Tools
- **Python**: 3.11+
- **Formatter**: `pyink` (Google's Black fork)
- **Linter**: `pylint` (Google style)
- **Testing**: `pytest` + `pytest-xdist`
- **Build**: `flit_core`

### Running Tests
```bash
# Run all tests
pytest

# Run with parallelization
pytest -n auto

# Run specific test file
pytest gemma/gm/nn/_transformer_test.py

# Run with verbose output
pytest -v
```

### Code Formatting
```bash
# Format all Python files
pyink .

# Check formatting without modifying
pyink --check .
```

### Linting
```bash
# Run pylint on a module
pylint gemma/gm/nn/

# Run on specific file
pylint gemma/gm/nn/_transformer.py
```

---

## Code Style and Conventions

### Formatting Rules (pyink)
```toml
line-length = 80              # Google style
pyink-indentation = 2         # 2-space indentation (NOT 4!)
pyink-use-majority-quotes = true
```

### Naming Conventions
- **Functions**: `snake_case` (e.g., `load_params`, `make_attention_layers_types`)
- **Classes**: `PascalCase` (e.g., `Transformer`, `Gemma3_4B`, `ChatSampler`)
- **Private modules**: Prefix with `_` (e.g., `_transformer.py`, `_sampler.py`)
- **Constants**: `UPPER_SNAKE_CASE` (e.g., `SOFT_TOKEN_PLACEHOLDER`, `DEFAULT_VOCAB`)
- **Type variables**: `PascalCase` (e.g., `T`, `ModelT`)

### File Organization Pattern

```python
# Copyright 2025 DeepMind Technologies Limited.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""One-line module description.

Optional longer description if needed.
"""

# Standard library imports
from typing import Any, Callable

# Third-party imports
import jax
import jax.numpy as jnp
from flax import linen as nn
from jaxtyping import Array, Float, Int

# Local imports
from gemma.gm import utils
from gemma.gm.nn import config
```

### Import Conventions

**Lazy API Imports** (in `__init__.py` files):
```python
from etils import epy as _epy

with _epy.lazy_api_imports(globals()):
    from gemma.gm import nn
    from gemma.gm import text
    from gemma.gm import ckpts
```

**Standard Usage**:
```python
# CORRECT: Use this pattern
from gemma import gm

model = gm.nn.Gemma3_4B()
tokenizer = gm.text.Tokenizer.from_version(3)

# INCORRECT: Don't use this
import gemma as gm  # This won't work!
```

### Type Annotations

Use `jaxtyping` for array shape annotations:

```python
from jaxtyping import Array, Float, Int

def forward(
    x: Int['B L'],              # Batch, Length
    weights: Float['D E'],      # Dim, Embed
) -> Float['B L V']:           # Batch, Length, Vocab
    ...

# Common dimension letters:
# B = Batch
# L = Length (sequence length)
# D = Dimension (hidden dim)
# E = Embed (embedding dim)
# V = Vocab (vocabulary size)
# H = Heads (number of attention heads)
# N = Number (e.g., number of images)
```

### Docstring Style

Use Google-style docstrings:

```python
def load_params(path: str, format: str = 'FLAT') -> dict:
  """Loads model parameters from checkpoint.

  Args:
    path: Path to the checkpoint directory.
    format: Checkpoint format ('FLAT', 'NESTED', or 'KAULDRON').

  Returns:
    Dictionary of model parameters.

  Raises:
    ValueError: If the checkpoint format is not recognized.
  """
  ...
```

---

## Architecture Patterns

### 1. Module Organization

**Private Implementation Pattern**:
- Implementation in `_*.py` files (e.g., `_transformer.py`)
- Public API exposed via `__init__.py`
- Lazy imports for performance

### 2. Model Definition Pattern

All models inherit from `Transformer` base class:

```python
class Gemma3_4B(gm.nn.Transformer):
  """Gemma 3 4B parameter model."""

  config: gm.nn.config.TransformerConfig = gm.nn.config.TransformerConfig(
      num_embed=262144,          # Vocabulary size
      embed_dim=2560,            # Hidden dimension
      hidden_dim=10240,          # FFN dimension
      num_heads=16,              # Attention heads
      num_kv_heads=8,            # KV heads (for GQA)
      num_layers=28,             # Transformer layers
      attention_types=gm.nn.config.make_attention_layers_types(
          pattern=GEMMA3_ATTENTION_PATTERN,
          num_layers=28,
      ),
      # ... more config
  )

  INFO = gm.nn.ModelInfo(
      tokenizer_version=3,
      default_ckpt=gm.ckpts.CheckpointPath.GEMMA3_4B_IT,
  )
```

### 3. Wrapper Pattern (Model Surgery)

**LoRA Wrapper**:
```python
# Wrap existing model with LoRA
model = gm.nn.LoRA(
    rank=4,
    model=gm.nn.Gemma3_4B(),
)
```

**Quantization Wrapper**:
```python
# Wrap with INT4 quantization
model = gm.nn.IntWrapper(
    model=gm.nn.Gemma3_4B(),
)
```

### 4. Dataclass Pattern

Use `@dataclasses.dataclass` for configuration:

```python
@dataclasses.dataclass(kw_only=True, frozen=True)
class TransformerConfig:
  """Transformer model configuration."""
  num_embed: int
  embed_dim: int
  hidden_dim: int
  num_heads: int
  num_layers: int
  # ...
```

Use `@flax.struct.dataclass` for pytree-compatible structures:

```python
@flax.struct.dataclass
class Output:
  """Model output."""
  logits: Float['B L V'] | Float['B V']
  cache: dict[str, Any] | None = None
  hidden_states: Float['B L D'] | None = None
```

### 5. Multi-modal Token Handling

Special token system for images:

```python
SOFT_TOKEN_PLACEHOLDER = -2  # Placeholder for vision tokens

# Input handling
Input(
    text=tokens,           # Int['B L'] - text tokens only
    images=images,         # UInt8['B N H W C'] or None
    config=InputConfig,    # Model metadata
)

# Provides:
# - tokens_with_mm: tokens with image placeholders expanded
# - attention_mask: bidirectional mask for image tokens
# - positions: position indices
# - inputs_mask: valid token mask
```

---

## Key Components

### Neural Networks (`gm.nn`)

**Model Classes**:
- `Transformer`: Base class for all models
- `Gemma2_2B`, `Gemma2_9B`, `Gemma2_27B`: Gemma 2 models
- `Gemma3_1B`, `Gemma3_4B`, `Gemma3_12B`, `Gemma3_27B`: Gemma 3 models

**Building Blocks**:
- `Embedder`: Token and vision embedding + decoding
- `Block`: Transformer block (attention + FFN + norms)
- `Attention`: Multi-head grouped query attention
- `FeedForward`: Feed-forward network with SwiGLU

**Special Layers**:
- `Einsum`: Einsum-based linear layer
- `RMSNorm`: Root Mean Square normalization
- `LoRA`: Low-Rank Adaptation wrapper
- `IntWrapper`: Quantization wrapper

**Attention Patterns** (Gemma 3):
```python
GEMMA3_ATTENTION_PATTERN = (
    AttentionType.LOCAL_SLIDING,  # 5x local sliding window
    AttentionType.LOCAL_SLIDING,
    AttentionType.LOCAL_SLIDING,
    AttentionType.LOCAL_SLIDING,
    AttentionType.LOCAL_SLIDING,
    AttentionType.GLOBAL,          # 1x global attention
)
# Pattern repeats for all 28 layers
```

### Text Processing (`gm.text`)

**Tokenizer**:
```python
# Version 3 (Gemma 3)
tokenizer = gm.text.Tokenizer.from_version(3)

# Special tokens
tokenizer.bos_id          # Beginning of sequence
tokenizer.eos_id          # End of sequence
tokenizer.pad_id          # Padding
tokenizer.start_turn_id   # <start_of_turn>
tokenizer.end_turn_id     # <end_of_turn>
tokenizer.start_image_id  # <start_of_image>
tokenizer.end_image_id    # <end_of_image>
```

**Samplers**:
```python
# Low-level sampler (stateless)
sampler = gm.text.Sampler(
    model=model,
    params=params,
    sampling=gm.text.TopkSampling(k=40),
)
output = sampler(prompt="Hello")

# High-level chat sampler (multi-turn)
chat_sampler = gm.text.ChatSampler(
    model=model,
    params=params,
    multi_turn=True,
)
response = chat_sampler.chat("Hello!", images=[img])
```

**Sampling Strategies**:
- `Greedy()`: Greedy decoding (argmax)
- `RandomSampling()`: Sample from full distribution
- `TopkSampling(k=40)`: Top-k sampling
- Custom: Implement `SamplingAlgorithm` protocol

### Checkpoints (`gm.ckpts`)

**Loading Checkpoints**:
```python
# Load from predefined path
params = gm.ckpts.load_params(gm.ckpts.CheckpointPath.GEMMA3_4B_IT)

# Load from custom path
params = gm.ckpts.load_params('/path/to/checkpoint')

# Load with format conversion
params = gm.ckpts.load_params(path, format='NESTED')
```

**Checkpoint Formats**:
- `FLAT`: Flat parameter dictionary
- `NESTED`: Nested structure matching model
- `KAULDRON`: Kauldron training format

**LoRA Checkpoints**:
```python
# Skip LoRA when loading base model
init_transform = gm.ckpts.SkipLoRA(
    wrapped=gm.ckpts.LoadCheckpoint(path=checkpoint_path)
)

# Save only LoRA parameters
gm.ckpts.save_params(
    path=save_path,
    params=lora_params,
    format='FLAT',
)
```

### Data Pipeline (`gm.data`)

**Basic Usage** (Grain-based):
```python
# Load Parquet dataset
ds = gm.data.Parquet(path='data.parquet')

# Apply transformations
ds = ds.map(gm.data.Tokenize(tokenizer=tokenizer))
ds = ds.map(gm.data.Pad(max_length=512))
ds = ds.map(gm.data.FormatText(
    input_template="Question: {question}\nAnswer:",
    target_template="{answer}",
))

# Use in training
for batch in ds:
    ...
```

**Task Definitions**:
```python
# Seq2Seq task
task = gm.data.Seq2SeqTask(
    tokenizer=tokenizer,
    max_length=512,
)

# Contrastive task (for classification)
task = gm.data.ContrastiveTask(
    tokenizer=tokenizer,
    classes=['positive', 'negative'],
)
```

### PEFT Module (`gemma.peft`)

**LoRA**:
```python
from gemma import peft

# Apply LoRA to specific layers
lora_dense = peft.LoRADense(rank=4, base_layer=dense_layer)

# Or use wrapper on entire model
model = gm.nn.LoRA(rank=4, model=gm.nn.Gemma3_4B())
```

**Quantization**:
```python
# INT4 quantization
quantized_dense = peft.Int4Dense(base_layer=dense_layer)

# Quantize checkpoint
quantized_params = peft.quantize_checkpoint(
    params=params,
    model=model,
    bits=4,
)
```

**Module Surgery** (Advanced):
```python
# Dynamically replace modules during forward pass
def replace_fn(path, module):
    if isinstance(module, nn.Dense):
        return peft.LoRADense(rank=4, base_layer=module)
    return module

with peft.ModuleInterceptor(replace_fn):
    output = model(input)
```

---

## Common Development Tasks

### 1. Create a Basic Sampler

```python
from gemma import gm

# Load model and checkpoint
model = gm.nn.Gemma3_4B()
params = gm.ckpts.load_params(gm.ckpts.CheckpointPath.GEMMA3_4B_IT)

# Create sampler
sampler = gm.text.ChatSampler(
    model=model,
    params=params,
    multi_turn=True,
)

# Generate text
response = sampler.chat("What is the capital of France?")
print(response)
```

### 2. Multi-modal Chat

```python
from gemma import gm
import PIL.Image

# Load model
model = gm.nn.Gemma3_4B()
params = gm.ckpts.load_params(gm.ckpts.CheckpointPath.GEMMA3_4B_IT)

# Create chat sampler
sampler = gm.text.ChatSampler(model=model, params=params)

# Load images
img1 = PIL.Image.open('image1.jpg')
img2 = PIL.Image.open('image2.jpg')

# Chat with images
prompt = """Which image shows a cat?
Image 1: <start_of_image>
Image 2: <start_of_image>"""

response = sampler.chat(prompt, images=[img1, img2])
```

### 3. Fine-tune with LoRA

```python
import kauldron as kd
from gemma import gm

# Create LoRA model
model = gm.nn.LoRA(rank=4, model=gm.nn.Gemma3_4B())

# Configure training
trainer = kd.train.Trainer(
    model=model,

    # Load base model, skip LoRA
    init_transform=gm.ckpts.SkipLoRA(
        wrapped=gm.ckpts.LoadCheckpoint(
            path=gm.ckpts.CheckpointPath.GEMMA3_4B_IT
        )
    ),

    # Only update LoRA parameters
    optimizer=kd.optim.partial_updates(
        optax.adafactor(learning_rate=1e-4),
        mask=kd.optim.select("lora"),
    ),

    # Training data
    train_ds=train_dataset,

    # Loss
    train_losses={
        'nll': gm.losses.CrossEntropy(),
    },

    # ... other config
)

# Train
trainer.train()
```

### 4. Custom Model Configuration

```python
from gemma.gm.nn import config

# Create custom config
custom_config = config.TransformerConfig(
    num_embed=100000,
    embed_dim=1024,
    hidden_dim=4096,
    num_heads=8,
    num_kv_heads=4,
    num_layers=12,
    attention_types=config.make_attention_layers_types(
        pattern=(
            config.AttentionType.GLOBAL,
            config.AttentionType.LOCAL_SLIDING,
        ),
        num_layers=12,
    ),
    # ... more config
)

# Create model with custom config
class MyModel(gm.nn.Transformer):
  config: config.TransformerConfig = custom_config
  INFO = gm.nn.ModelInfo(tokenizer_version=3)

model = MyModel()
```

### 5. Evaluation

```python
from gemma import gm

# Load model
model = gm.nn.Gemma3_4B()
params = gm.ckpts.load_params(gm.ckpts.CheckpointPath.GEMMA3_4B_IT)

# Prepare evaluation data
eval_ds = ...  # Your evaluation dataset

# Run evaluation
for batch in eval_ds:
    logits = model.apply(params, batch['input'])
    # Compute metrics
    ...
```

---

## Testing Conventions

### Test File Organization

Tests are **co-located** with source files:
```
gemma/gm/nn/
├── _transformer.py
├── _transformer_test.py      # Tests for _transformer.py
├── _modules.py
├── _modules_test.py           # Tests for _modules.py
└── ...
```

### Test Naming

```python
# File: module_name_test.py
# Test functions: test_<what_is_tested>

def test_transformer_forward():
    """Test transformer forward pass."""
    ...

def test_transformer_with_cache():
    """Test transformer with KV cache."""
    ...
```

### Common Test Patterns

**1. Parametrized Tests**:
```python
import pytest
from gemma import gm

@pytest.mark.parametrize('model_cls', [
    gm.nn.Gemma3_1B,
    gm.nn.Gemma3_4B,
    gm.nn.Gemma3_12B,
])
def test_model_shapes(model_cls):
    model = model_cls()
    # ... test logic
```

**2. Shape Testing** (without parameters):
```python
import jax

def test_output_shape():
    model = gm.nn.Gemma3_4B()

    # Use eval_shape to avoid actual computation
    def init_fn():
        out, params = model.init_with_output(
            jax.random.key(0),
            inputs=inputs,
        )
        return out, params['params']

    out, _ = jax.eval_shape(init_fn)

    assert out.logits.shape == (batch_size, seq_len, vocab_size)
```

**3. Using Test Utilities**:
```python
from gemma.gm import testing

# Use dummy model for fast tests
model = testing.DummyGemma()

# Use dummy tokenizer
tokenizer = testing.DummyTokenizer()

# Use hermetic tokenizer (for reproducibility)
with testing.use_hermetic_tokenizer():
    tokenizer = gm.text.Tokenizer.from_version(3)
    # ... test logic
```

### Running Specific Tests

```bash
# Run all tests in a file
pytest gemma/gm/nn/_transformer_test.py

# Run specific test function
pytest gemma/gm/nn/_transformer_test.py::test_transformer_forward

# Run with verbose output
pytest -v gemma/gm/nn/_transformer_test.py

# Run in parallel
pytest -n auto
```

---

## Git Workflow

### Branch Naming
- Feature branches: `claude/feature-name-<session-id>`
- Bug fixes: `claude/fix-name-<session-id>`
- **CRITICAL**: Branch must start with `claude/` and end with matching session ID

### Commit Message Style

Follow conventional commits and existing repository style:

```bash
# Look at recent commits for style
git log --oneline -10

# Good examples:
# "Add support for Gemma 3.5 models"
# "Fix attention mask for multi-modal inputs"
# "Update checkpoint loading to support new format"
# "Refactor tokenizer initialization"
```

### Typical Workflow

```bash
# 1. Create feature branch (if not exists)
git checkout -b claude/add-feature-01TMrmnYZezyHp815kPy3Dku

# 2. Make changes
# ... edit files ...

# 3. Check status
git status
git diff

# 4. Stage changes
git add gemma/gm/nn/_new_module.py
git add gemma/gm/nn/__init__.py

# 5. Commit with descriptive message
git commit -m "Add new attention mechanism for sparse models"

# 6. Push to remote
git push -u origin claude/add-feature-01TMrmnYZezyHp815kPy3Dku
```

### Push with Retry Logic

If push fails due to network errors, retry with exponential backoff:

```bash
# Try push
git push -u origin <branch-name> || sleep 2 && \
git push -u origin <branch-name> || sleep 4 && \
git push -u origin <branch-name> || sleep 8 && \
git push -u origin <branch-name>
```

### Creating Pull Requests

```bash
# 1. Ensure all changes are pushed
git push -u origin claude/feature-name-01TMrmnYZezyHp815kPy3Dku

# 2. Use GitHub web interface or gh CLI (if available)
# Note: `gh` CLI is NOT available in this environment
# Inform user to create PR manually at:
# https://github.com/google-deepmind/gemma/compare
```

### Contributing

- **CLA Required**: Must sign Google Contributor License Agreement
- **Code Review**: All PRs require review
- **Guidelines**: Follow [Google's Open Source Community Guidelines](https://opensource.google/conduct/)
- See [CONTRIBUTING.md](./CONTRIBUTING.md) for full details

---

## Important Notes for AI Assistants

### 1. Import Pattern (CRITICAL!)

```python
# CORRECT - Always use this pattern:
from gemma import gm
model = gm.nn.Gemma3_4B()

# WRONG - This will NOT work:
import gemma as gm  # Don't use this!
```

The `gemma` package uses lazy imports and `__getattr__` magic that requires the `from gemma import gm` pattern.

### 2. Indentation (2 Spaces!)

**This codebase uses 2-space indentation, NOT 4!**

```python
# CORRECT:
def foo():
  if condition:
    do_something()

# WRONG:
def foo():
    if condition:
        do_something()
```

### 3. File Modification Strategy

- **ALWAYS prefer editing** existing files over creating new ones
- Check `__init__.py` for API exports when adding new modules
- Follow existing patterns in similar files

### 4. Type Annotations Required

All functions should have type annotations:

```python
# Good
def load_params(path: str) -> dict[str, Any]:
  ...

# Better (with jaxtyping)
def forward(x: Int['B L'], weights: Float['D E']) -> Float['B L V']:
  ...
```

### 5. Multi-modal Token Handling

When working with multi-modal inputs:
- Use `Input` dataclass, not raw tokens
- Understand `SOFT_TOKEN_PLACEHOLDER = -2`
- Image tokens need bidirectional attention masks

### 6. Checkpoint Formats

Three formats exist:
- `FLAT`: Single-level dict
- `NESTED`: Nested dict matching model structure
- `KAULDRON`: Training checkpoint with extra metadata

Auto-conversion happens, but be aware of format differences.

### 7. LoRA Training Pattern

When training LoRA:
1. Wrap model: `gm.nn.LoRA(rank=4, model=base_model)`
2. Load checkpoint with `SkipLoRA`
3. Use `partial_updates` with `select("lora")` for optimizer
4. Only LoRA parameters will be trained

### 8. Test Before Committing

```bash
# Run tests related to your changes
pytest gemma/gm/nn/  # If you modified nn/

# Run formatter
pyink .

# Run linter
pylint gemma/gm/nn/_your_module.py
```

### 9. Documentation

- Update docstrings when changing function signatures
- Use Google-style docstrings
- Keep line length ≤ 80 characters

### 10. Common Gotchas

**Pytree Compatibility**:
- Use `@flax.struct.dataclass` for pytrees, not regular `@dataclass`
- Models and params must be pytrees for JAX transformations

**JAX Immutability**:
- JAX arrays are immutable
- Use `.at[].set()` for updates: `x = x.at[0].set(value)`

**Shape Annotations**:
- Always include batch dimension in shapes
- Use standard letters: `B L D E V H N`

**Lazy Imports**:
- Module-level imports in `__init__.py` use lazy loading
- Don't import submodules in implementation files

---

## Quick Reference

### Common Imports

```python
# Main API
from gemma import gm

# PEFT utilities
from gemma import peft

# JAX
import jax
import jax.numpy as jnp

# Flax
from flax import linen as nn

# Typing
from jaxtyping import Array, Float, Int

# Kauldron (for training)
import kauldron as kd
```

### Model Sizes

| Model | Parameters | Vocab | Layers | Heads | Hidden Dim |
|-------|-----------|--------|--------|-------|------------|
| Gemma3_1B | 1B | 262K | 18 | 8 | 2048 |
| Gemma3_4B | 4B | 262K | 28 | 16 | 2560 |
| Gemma3_12B | 12B | 262K | 40 | 32 | 4096 |
| Gemma3_27B | 27B | 262K | 46 | 32 | 4608 |
| Gemma2_2B | 2B | 256K | 26 | 8 | 2304 |
| Gemma2_9B | 9B | 256K | 42 | 16 | 3584 |
| Gemma2_27B | 27B | 256K | 46 | 32 | 4608 |

### File Locations

- **Models**: `gemma/gm/nn/_gemma.py`
- **Transformer**: `gemma/gm/nn/_transformer.py`
- **Config**: `gemma/gm/nn/_config.py`
- **Tokenizer**: `gemma/gm/text/_tokenizer.py`
- **Samplers**: `gemma/gm/text/_sampler.py`, `_chat_sampler.py`
- **Checkpoints**: `gemma/gm/ckpts/_checkpoint.py`
- **LoRA**: `gemma/gm/nn/_lora.py`, `gemma/peft/`
- **Data**: `gemma/gm/data/`
- **Tests**: Co-located as `*_test.py`

### Key Files to Reference

When making changes, reference these files for patterns:
- **New model**: See `gemma/gm/nn/_gemma.py`
- **New layer**: See `gemma/gm/nn/_modules.py`
- **New sampler**: See `gemma/gm/text/_sampler.py`
- **New transform**: See `gemma/gm/data/_transforms.py`
- **New test**: See any `*_test.py` file

---

## Additional Resources

- **Documentation**: https://gemma-llm.readthedocs.io/
- **GitHub**: https://github.com/google-deepmind/gemma
- **PyPI**: https://pypi.org/project/gemma/
- **Gemma Website**: https://ai.google.dev/gemma
- **Technical Reports**:
  - [Gemma 1 Report](https://goo.gle/GemmaReport)
  - [Gemma 2 Report](https://goo.gle/gemma2report)
  - [Gemma 3 Report](https://storage.googleapis.com/deepmind-media/gemma/Gemma3Report.pdf)

---

## Version History

- **3.0.2** (Current): Latest stable release
- See [CHANGELOG.md](./CHANGELOG.md) for detailed version history

---

**Remember**: When in doubt, look at existing code for patterns. This codebase is well-structured and consistent—following existing conventions will lead to success.
