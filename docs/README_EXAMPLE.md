# NeuroScope 🧠

> A Python library for analyzing transformer model activations with GPU-accelerated llama.cpp backend

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-11.8+-green.svg)](https://developer.nvidia.com/cuda-toolkit)

---

## ✨ Features

- 🚀 **Fast Activation Extraction** - Get hidden states from any layer with zero overhead
- 🎯 **Activation Steering** - Control model behavior by manipulating internal representations
- 📊 **Logit Lens** - Visualize how predictions evolve across layers (GPU-accelerated)
- ⚡ **Batch Processing** - Process hundreds of prompts in parallel
- 🔧 **GGUF Support** - Works with quantized models (Q4, Q8) for memory efficiency
- 💾 **Memory Efficient** - Run 70B models on consumer GPUs

---

## 🚀 Quick Start

### Installation

```bash
# From source (for now)
git clone https://github.com/yourusername/neuroscope.git
cd neuroscope/build
cmake --build . --target neuroscope_py --config Release
```

### Hello Activation

```python
import neuroscope

# Load model
engine = neuroscope.Engine("llama-3-8b.gguf", n_gpu_layers=-1)

# Get activations from layer 15
engine.forward("The capital of France is")
activations = engine.get_activations(15)
print(activations.shape)  # (4096,)

# See what each layer predicts
for layer in range(0, 32, 4):
    logits = engine.logit_lens(layer)
    token = engine.detokenize([logits.argmax()])
    print(f"Layer {layer:2d} predicts: {token}")
```

**Output:**
```
Layer  0 predicts:  the
Layer  4 predicts:  Paris
Layer  8 predicts:  Paris
Layer 12 predicts:  Paris
...
```

---

## 📚 Documentation

- **[Full API Reference](docs/PYTHON_API_EN.md)** - Complete documentation
- **[Examples](examples/)** - Jupyter notebooks and scripts
- **[Troubleshooting](docs/PYTHON_API_EN.md#faq)** - Common issues and solutions

---

## 🎯 Use Cases

### Mechanistic Interpretability
```python
# Find "happiness" direction in activation space
happy_acts = engine.get_activations(15, "I am so happy!")
sad_acts = engine.get_activations(15, "I am so sad...")
happiness_direction = happy_acts - sad_acts

# Steer the model to be more positive
engine.apply_steering(15, happiness_direction, strength=3.0)
print(engine.generate("I feel"))
# Output: "I feel absolutely wonderful and grateful..."
```

### Batch Analysis
```python
# Analyze 1000 prompts in seconds
prompts = ["The capital of France is", "The capital of Germany is", ...]
engine.batch_forward(prompts)
activations = engine.batch_get_activations(15)  # (1000, 4096)

# Compute similarity matrix
from sklearn.metrics.pairwise import cosine_similarity
similarity = cosine_similarity(activations)
```

### Attention Visualization
```python
engine = neuroscope.Engine("model.gguf", disable_flash_attention=True)
engine.forward("The cat sat on the mat")

# Get attention weights
attn = engine.get_attention(layer=15, head=0)  # (seq_len, seq_len)

# Visualize with matplotlib
import matplotlib.pyplot as plt
plt.imshow(attn, cmap='viridis')
plt.show()
```

---

## 🏗️ Architecture

```
┌──────────────────┐
│  Python Layer    │  ← Your code (numpy arrays)
├──────────────────┤
│  pybind11        │  ← C++/Python binding
├──────────────────┤
│  CoreEngine      │  ← Activation capture, steering
├──────────────────┤
│  llama.cpp       │  ← GGUF inference (CUDA/CPU)
└──────────────────┘
```

---

## 🎓 Citation

If you use NeuroScope in your research, please cite:

```bibtex
@software{neuroscope2026,
  title={NeuroScope: GPU-Accelerated Transformer Activation Analysis},
  author={Your Name},
  year={2026},
  url={https://github.com/yourusername/neuroscope}
}
```

---

## 📊 Performance

**Hardware:** RTX 4090, Llama-3-8B (Q4_K_M)

| Operation | Latency |
|-----------|---------|
| Single `forward()` | 12ms |
| `batch_forward(64)` | 145ms (441 samples/s) |
| `logit_lens(layer)` | 2ms |
| `generate(100 tokens)` | 1.8s (55 tok/s) |

---

## 🛠️ Requirements

- Python 3.10+
- CUDA 11.8+ (for GPU acceleration)
- 8GB+ RAM (16GB recommended)
- CMake 3.18+

**Supported Models:**
- ✅ Llama-3, Llama-2
- ✅ Qwen-2, Qwen-MoE
- ✅ Mistral, Mixtral
- ✅ DeepSeek, Gemma-2

---

## 🤝 Contributing

Contributions welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

---

## 📄 License

NeuroScope is released under the [MIT License](LICENSE).

Built on [llama.cpp](https://github.com/ggerganov/llama.cpp) (MIT License).

---

## 🙏 Acknowledgments

- [llama.cpp](https://github.com/ggerganov/llama.cpp) - Fast GGUF inference
- [TransformerLens](https://github.com/neelnanda-io/TransformerLens) - Inspiration for interpretability tools
- The mechanistic interpretability community

---

## 🔗 Links

- [Documentation](docs/PYTHON_API_EN.md)
- [Issue Tracker](https://github.com/yourusername/neuroscope/issues)
- [Changelog](CHANGELOG.md)
- [Discussions](https://github.com/yourusername/neuroscope/discussions)

---

**Made with ❤️ for the interpretability community**
