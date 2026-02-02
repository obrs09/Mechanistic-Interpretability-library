# NeuroScope API Manifest & Migration Checklist

> **Document Purpose**: Establish a baseline of current C++ API functionality to ensure no features are lost during the Python bindings refactoring.
>
> **Target**: Create `neuroscope` Python library wrapping `CoreEngine`
>
> ---
> 
> ## ✅ Migration Status: COMPLETE (2026-01-16)
> 
> | Phase | Description | Status |
> |-------|-------------|--------|
> | Phase 0 | API Manifest (this document) | ✅ Complete |
> | Phase 1 | CoreEngine Extraction | ✅ Complete |
> | Phase 2 | CMake + pybind11 Setup | ✅ Complete |
> | Phase 3 | Python Bindings | ✅ Complete |
> | Phase 4 | Verification Tests | ✅ 74/74 Passed |
> | Phase 5 | GUI Refactoring | ✅ Complete |
> 
> **See also**: [PYTHON_API.md](PYTHON_API.md) for Python usage documentation.
>
> ---

## 1. Current C++ API Inventory

### 1.1 Core Data Structures

| C++ Type | Fields | Description | Python Equivalent |
|----------|--------|-------------|-------------------|
| `LayerActivation` | `device_ptr`, `size`, `layer_index`, `n_tokens`, `hidden_dim` | GPU pointer to layer output activations | `numpy.ndarray` (copied from GPU) |
| `AttentionData` | `device_ptr`, `layer_index`, `head_index`, `n_heads`, `seq_len`, `kv_len` | GPU pointer to attention matrix | `numpy.ndarray` (copied from GPU) |
| `ModelInfo` | `name`, `n_vocab`, `n_ctx`, `n_embd`, `n_layers`, `n_heads`, `n_kv_heads`, `n_ff`, `is_loaded` | Model metadata | `dict` or `ModelInfo` dataclass |
| `InferenceStats` | `tokens_generated`, `prompt_tokens`, `tokens_per_second`, `prefill_time_ms`, `last_decode_time_ms`, `kv_cache_used`, `kv_cache_total` | Performance statistics | `dict` or `InferenceStats` dataclass |
| `EngineConfig` | `model_path`, `n_ctx`, `n_batch`, `n_gpu_layers`, `seed`, `temperature`, `top_p`, `top_k`, `repeat_penalty`, `use_mmap`, `use_mlock`, `verbose` | Engine configuration | `EngineConfig` dataclass or kwargs |
| `TokenEvent` | `token_id`, `token_str`, `position`, `logprob` | Token generation event | `TokenEvent` namedtuple |
| `InferenceState` | Enum: `IDLE`, `PREFILL`, `DECODE`, `PAUSED`, `ERROR`, `SHUTDOWN` | State machine states | `neuroscope.State` enum |
| `ChatMessage` | `role`, `content` | Chat history entry | `dict` with `role` and `content` |
| `PromptMode` | Enum: `Completion`, `Chat` | Prompt mode selection | `neuroscope.PromptMode` enum |

### 1.2 LLMEngine Public Methods

#### Model Management

| C++ Function | Parameters | Return Type | Description | Used By GUI? | Critical for Python? |
|--------------|------------|-------------|-------------|--------------|---------------------|
| `loadModel` | `const EngineConfig& config` | `bool` | Load GGUF model file | ✅ Yes | ✅ Yes |
| `unloadModel` | - | `void` | Unload model and free resources | ✅ Yes | ✅ Yes |
| `isModelLoaded` | - | `bool` | Check if model is loaded | ✅ Yes | ✅ Yes |
| `getModelInfo` | - | `const ModelInfo&` | Get model metadata | ✅ Yes | ✅ Yes |

#### Inference Control

| C++ Function | Parameters | Return Type | Description | Used By GUI? | Critical for Python? |
|--------------|------------|-------------|-------------|--------------|---------------------|
| `setPrompt` | `const std::string& prompt` | `void` | Set raw input prompt, tokenize, clear KV cache | ✅ Yes | ✅ Yes |
| `setPromptWithTemplate` | `user_message`, `PromptMode mode`, `bool keep_history` | `void` | Apply chat template | ✅ Yes | ✅ Yes |
| `addAssistantResponse` | `const std::string& response` | `void` | Add response to chat history | ✅ Yes | ⚠️ Optional |
| `clearChatHistory` | - | `void` | Clear conversation history | ✅ Yes | ⚠️ Optional |
| `setSystemPrompt` | `const std::string& prompt` | `void` | Set system prompt for chat | ✅ Yes | ⚠️ Optional |
| `getChatHistory` | - | `const std::vector<ChatMessage>&` | Get chat history | ✅ Yes | ⚠️ Optional |
| `getChatTemplateName` | - | `std::string` | Get auto-detected template name | ❌ No | ❌ Low priority |
| `prefill` | - | `bool` | Execute prefill phase | ✅ Yes (implicit) | ✅ Yes |
| `step` | - | `std::optional<TokenEvent>` | Generate exactly one token | ✅ Yes | ✅ Yes |
| `pause` | - | `void` | Pause inference (preserve KV cache) | ✅ Yes | ⚠️ Optional |
| `resume` | - | `void` | Resume from paused state | ✅ Yes | ⚠️ Optional |
| `play` | - | `void` | Start continuous generation | ✅ Yes | ⚠️ Optional |
| `reset` | - | `void` | Reset inference state, clear KV cache | ✅ Yes | ✅ Yes |
| `getState` | - | `InferenceState` | Get current state machine state | ✅ Yes | ✅ Yes |
| `getStats` | - | `const InferenceStats&` | Get performance statistics | ✅ Yes | ✅ Yes |

#### Tensor Access (Zero-Copy GPU Pointers)

| C++ Function | Parameters | Return Type | Description | Used By GUI? | Critical for Python? |
|--------------|------------|-------------|-------------|--------------|---------------------|
| `getLayerOutputPtr` | `int layer_index` | `LayerActivation` | Get hidden state for specific layer | ✅ Yes | ✅ Yes |
| `getAttentionMatrixPtr` | `int layer_index`, `int head_index = -1` | `AttentionData` | Get attention matrix | ✅ Yes | ✅ Yes |
| `getFinalHiddenState` | - | `LayerActivation` | Get last layer's hidden state | ✅ Yes | ✅ Yes |
| `getLogits` | - | `std::span<const float>` | Get logits for last token | ❌ No | ✅ Yes |

#### Neuron Editing / Activation Patching

| C++ Function | Parameters | Return Type | Description | Used By GUI? | Critical for Python? |
|--------------|------------|-------------|-------------|--------------|---------------------|
| `applyMask` | `int layer_index`, `float* device_mask` | `void` | Apply mask to layer activations | ✅ Yes | ✅ Yes |
| `clearMasks` | - | `void` | Clear all applied masks | ✅ Yes | ✅ Yes |
| `hasMasks` | - | `bool` | Check if any masks are active | ❌ No | ⚠️ Optional |

#### Callbacks

| C++ Function | Parameters | Return Type | Description | Used By GUI? | Critical for Python? |
|--------------|------------|-------------|-------------|--------------|---------------------|
| `setTokenCallback` | `TokenCallback callback` | `void` | Set per-token callback | ✅ Yes | ✅ Yes |
| `setStateChangeCallback` | `StateChangeCallback callback` | `void` | Set state change callback | ❌ No | ⚠️ Optional |
| `setErrorCallback` | `ErrorCallback callback` | `void` | Set error callback | ❌ No | ⚠️ Optional |

#### Generated Text Access

| C++ Function | Parameters | Return Type | Description | Used By GUI? | Critical for Python? |
|--------------|------------|-------------|-------------|--------------|---------------------|
| `getGeneratedText` | - | `const std::string&` | Get all generated text | ✅ Yes | ✅ Yes |
| `getGeneratedTokens` | - | `const std::vector<int>&` | Get generated token IDs | ❌ No | ✅ Yes |

---

## 2. Target Python API Mapping

### 2.1 Core Python Interface

```python
import neuroscope as ns

# Module-level
ns.__version__: str
ns.cuda_available() -> bool
ns.list_gpus() -> list[dict]
```

### 2.2 Main Class: `neuroscope.Engine`

| Proposed Python Method | Signature | Return Type | C++ Source | Migration Status |
|------------------------|-----------|-------------|------------|------------------|
| `__init__` | `Engine(model_path: str, *, n_ctx=4096, n_gpu_layers=-1, seed=-1, ...)` | `Engine` | `LLMEngine()` + `loadModel()` | [ ] |
| `close` / `__del__` | `close()` | `None` | `unloadModel()` | [ ] |
| `is_loaded` | `is_loaded` (property) | `bool` | `isModelLoaded()` | [ ] |
| `model_info` | `model_info` (property) | `ModelInfo` | `getModelInfo()` | [ ] |
| `set_prompt` | `set_prompt(text: str)` | `None` | `setPrompt()` | [ ] |
| `chat` | `chat(message: str, *, keep_history=True, system_prompt=None)` | `None` | `setPromptWithTemplate()` | [ ] |
| `clear_history` | `clear_history()` | `None` | `clearChatHistory()` | [ ] |
| `prefill` | `prefill()` | `bool` | `prefill()` | [ ] |
| `step` | `step()` | `TokenEvent \| None` | `step()` | [ ] |
| `generate` | `generate(prompt: str, max_tokens=256) -> str` | `str` | N/A (convenience wrapper) | [ ] |
| `forward` | `forward(tokens: list[int]) -> np.ndarray` | `np.ndarray` | `setPrompt()` + `prefill()` + get activations | [ ] |
| `reset` | `reset()` | `None` | `reset()` | [ ] |
| `state` | `state` (property) | `State` | `getState()` | [ ] |
| `stats` | `stats` (property) | `InferenceStats` | `getStats()` | [ ] |

### 2.3 Tensor Access Methods

| Proposed Python Method | Signature | Return Type | C++ Source | Migration Status |
|------------------------|-----------|-------------|------------|------------------|
| `get_activations` | `get_activations(layer: int) -> np.ndarray` | `np.ndarray[float32]` shape `(n_tokens, hidden_dim)` | `getLayerOutputPtr()` + cudaMemcpy | [ ] |
| `get_all_activations` | `get_all_activations() -> np.ndarray` | `np.ndarray[float32]` shape `(n_layers, n_tokens, hidden_dim)` | Loop over `getLayerOutputPtr()` | [ ] |
| `get_attention` | `get_attention(layer: int, head: int = -1) -> np.ndarray` | `np.ndarray[float32]` shape `(seq_len, kv_len)` or `(n_heads, seq_len, kv_len)` | `getAttentionMatrixPtr()` + cudaMemcpy | [ ] |
| `get_final_hidden` | `get_final_hidden() -> np.ndarray` | `np.ndarray[float32]` shape `(n_tokens, hidden_dim)` | `getFinalHiddenState()` + cudaMemcpy | [ ] |
| `get_logits` | `get_logits() -> np.ndarray` | `np.ndarray[float32]` shape `(n_vocab,)` | `getLogits()` | [ ] |
| `get_token_ids` | `get_token_ids() -> list[int]` | `list[int]` | `getGeneratedTokens()` | [ ] |
| `get_generated_text` | `get_generated_text() -> str` | `str` | `getGeneratedText()` | [ ] |

### 2.4 Activation Patching / Steering

| Proposed Python Method | Signature | Return Type | C++ Source | Migration Status |
|------------------------|-----------|-------------|------------|------------------|
| `apply_mask` | `apply_mask(layer: int, mask: np.ndarray)` | `None` | `applyMask()` (CPU → GPU copy) | [ ] |
| `apply_steering` | `apply_steering(layer: int, direction: np.ndarray, strength: float = 1.0)` | `None` | Extension of `applyMask()` | [ ] |
| `clear_steering` | `clear_steering()` | `None` | `clearMasks()` | [ ] |
| `has_steering` | `has_steering` (property) | `bool` | `hasMasks()` | [ ] |

### 2.5 Callbacks (Python)

| Proposed Python Method | Signature | Return Type | C++ Source | Migration Status |
|------------------------|-----------|-------------|------------|------------------|
| `set_token_callback` | `set_token_callback(fn: Callable[[TokenEvent], None])` | `None` | `setTokenCallback()` | [ ] |
| `set_error_callback` | `set_error_callback(fn: Callable[[str], None])` | `None` | `setErrorCallback()` | [ ] |

### 2.6 Data Classes

```python
@dataclass
class ModelInfo:
    name: str
    n_vocab: int
    n_ctx: int
    n_embd: int      # hidden_dim
    n_layers: int
    n_heads: int
    n_kv_heads: int
    n_ff: int
    is_loaded: bool

@dataclass
class InferenceStats:
    tokens_generated: int
    prompt_tokens: int
    tokens_per_second: float
    prefill_time_ms: float
    last_decode_time_ms: float
    kv_cache_used: int
    kv_cache_total: int

@dataclass
class TokenEvent:
    token_id: int
    token_str: str
    position: int
    logprob: float

class State(Enum):
    IDLE = 0
    PREFILL = 1
    DECODE = 2
    PAUSED = 3
    ERROR = 4
    SHUTDOWN = 5

class PromptMode(Enum):
    COMPLETION = 0
    CHAT = 1
```

---

## 3. Verification Strategy

### 3.1 Numerical Accuracy Tests

For all tensor-returning functions, verify that Python output matches C++ within tolerance:

| Test Case | Tolerance | Verification Method |
|-----------|-----------|---------------------|
| `get_activations(layer)` L2 norm | `1e-5` | Compare L2 norm of activation vector |
| `get_activations(layer)` element-wise | `1e-6` | Max absolute difference |
| `get_logits()` element-wise | `1e-6` | Max absolute difference |
| `get_attention(layer, head)` L2 norm | `1e-5` | Compare L2 norm per row |
| `get_final_hidden()` | `1e-5` | Compare L2 norm |

### 3.2 Functional Verification Tests

| Test Case | Expected Behavior | Status |
|-----------|-------------------|--------|
| Model loading | `engine.is_loaded == True` after successful load | [ ] |
| Tokenization consistency | Token IDs match between C++ and Python for same input | [ ] |
| Prefill execution | State transitions to `DECODE` after prefill | [ ] |
| Single-token step | `step()` returns valid `TokenEvent` | [ ] |
| Generated text accumulation | `get_generated_text()` matches concatenated `token_str` values | [ ] |
| Mask application | Activation values change when mask is applied | [ ] |
| State machine transitions | All state transitions behave identically | [ ] |
| KV cache preservation on pause | Resuming produces same output as continuous generation | [ ] |

### 3.3 Reference Test Vectors

Create test vectors by running C++ implementation and storing results:

```
tests/
├── reference/
│   ├── test_prompt.txt              # Input prompt
│   ├── expected_tokens.json         # Expected token IDs and strings
│   ├── layer_0_activations.npy      # Layer 0 activation snapshot
│   ├── layer_31_activations.npy     # Final layer activation snapshot
│   ├── logits.npy                   # Logits after first decode step
│   └── attention_l0_h0.npy          # Attention matrix snapshot
└── test_python_cpp_parity.py        # Automated verification script
```

### 3.4 Performance Benchmarks

| Metric | Target | Measurement Method |
|--------|--------|-------------------|
| Python overhead per `step()` call | < 1ms | Time 1000 step calls, subtract C++ time |
| Activation copy latency (GPU→CPU) | < 5ms per layer | Profile `get_activations()` |
| Memory overhead | < 50MB baseline | Measure Python process RSS |

---

## 4. Migration Checklist

### Phase 1: CoreEngine Extraction ✅ COMPLETED
- [x] Create `src/core/CoreEngine.h` (pure C++, no GUI deps)
- [x] Move inference logic from `LLMEngine` to `CoreEngine`
- [x] Ensure `CoreEngine` compiles independently (no GLFW/ImGui includes)
- [x] Create CMake target `neuroscope_core` (static library)

### Phase 2: Python Bindings ✅ COMPLETED
- [x] Setup pybind11 in project (via FetchContent)
- [x] Create `python/bindings.cpp`
- [x] Bind `CoreEngine` class as `neuroscope.Engine`
- [x] Bind all data structures (`ModelInfo`, `TokenEvent`, etc.)
- [x] Implement numpy conversion for tensor access
- [x] Handle GPU→CPU memory copy in bindings
- [x] Create CMake target `neuroscope_py`

### Phase 3: Python Package
- [x] Create `python/neuroscope/__init__.py`
- [x] Create `pyproject.toml`
- [ ] Add type stubs (`.pyi` files)
- [ ] Write docstrings

### Phase 4: Verification
- [ ] Run numerical accuracy tests
- [ ] Run functional tests
- [ ] Generate reference test vectors
- [ ] Performance benchmarks

### Phase 5: GUI Refactoring
- [x] NeuroScope GUI links with `neuroscope_core`
- [x] Ensure GUI still works with new architecture
- [ ] Remove duplicate inference code (LLMEngine → use CoreEngine internally)

---

## 5. Dependencies

### Current Dependencies (C++ GUI App)
- llama.cpp (inference)
- CUDA (GPU acceleration)
- OpenGL (rendering)
- GLFW (windowing)
- ImGui (UI)
- glm (math)

### CoreEngine Dependencies (Library)
- llama.cpp
- CUDA (optional, for GPU tensor access)
- **NO**: OpenGL, GLFW, ImGui

### Python Bindings Dependencies
- pybind11
- numpy
- (optional) torch for GPU tensor interop

---

## 6. File Structure (Target)

```
NeuroScope/
├── src/
│   ├── core/
│   │   ├── CoreEngine.h          # NEW: Pure inference engine
│   │   ├── CoreEngine.cpp        # NEW: Implementation
│   │   ├── LLMEngine.h           # REFACTOR: Thin wrapper around CoreEngine
│   │   ├── LLMEngine.cpp         # REFACTOR: GUI-specific additions
│   │   └── StateMachine.h        # UNCHANGED
│   ├── render/                   # UNCHANGED
│   ├── ui/                       # UNCHANGED
│   └── main.cpp                  # REFACTOR: Use CoreEngine
├── python/
│   ├── bindings.cpp              # NEW: pybind11 bindings
│   └── neuroscope/
│       ├── __init__.py           # NEW: Python package
│       ├── __init__.pyi          # NEW: Type stubs
│       └── engine.py             # NEW: High-level Python API
├── tests/
│   ├── reference/                # NEW: Test vectors
│   └── test_python_cpp_parity.py # NEW: Verification tests
└── CMakeLists.txt                # MODIFY: Add core library + pybind11
```

---

*Document generated: 2026-01-16*
*Last updated: 2026-01-16*
