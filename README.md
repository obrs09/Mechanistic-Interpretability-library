# NeuroScope(Working title)

**Real-time LLM Visualization & Interpretability Engine**

<p align="center">   <img src="docs/logo.png" alt="NeuroScope Logo" width="180"/> </p> > **NeuroScope** is a high-performance visualization and interpretability engine for Large Language Models (LLMs), enabling **real-time inspection, intervention, and analysis of internal model states** with **zero-copy GPU rendering** and a **full Python research API**.

**Keywords**: mechanistic interpretability · activation patching · logit lens · GPU visualization · llama.cpp

---
## key Performance

Benchmark on **NVIDIA GeForce RTX 5090** with **Llama-3-8B-Instruct F16** and TransformerLens with original **Llama-3-8B-Instruct**:


| Operation               | Time               | TransformerLens    | Speedup Notes |
| ----------------------- | ------------------ | ------------------ | ------------- |
| Model Loading           | ~5531.11 ms        | 28717.08 ms        | 5.19x faster |
| Single Forward          | ~41.62 ms              |  112.10 ms        |2.69x faster |
| Get All Activations     | ~0.9ms             | 152.04 ms  | **171.13x faster**|
|Mask + Forward            |       43.10 ms    |      119.72 ms |2.78x faster Zero first 100 neurons at layer 15|
|Steering + Forward      |         42.03 ms    |      122.24 ms |2.91x faster Add random vector at layer 15|
| Logit Lens (all layers) | ~45ms              | GPU accelerated    | |
| Generate 20 tokens      | ~393ms (~51 tok/s) | 1853.03 ms        |4.72x faster |

## ✨ Highlights

* **Watch LLMs think in real time** — token by token, layer by layer
* **Zero-copy GPU pipeline** — CUDA ↔ OpenGL interop, no CPU bottleneck
* **Full internal access** — hidden states, attention maps, logits
* **Live intervention** — activation masking, neuron steering, patching
* **Research-first Python API** — batch runs, logit lens, exports
* **Interactive GUI(stop updating)** — trajectory viewer, heatmaps, layer inspector

> Designed for **LLM interpretability, mechanistic analysis, and systems-level research**, not just demos.

---

## 📸 What You Can Do

* Visualize **hidden-state trajectories** (PCA, layer-wise evolution)
* Inspect **attention heatmaps** across tokens and heads
* Pause / step through **generation at token granularity**
* Apply **activation masking or steering** live
* Export activations for **offline analysis**
* Run **logit lens** efficiently on GPU

---

## 🧱 System Architecture (High-Level)

<pre class="overflow-visible! px-0!" data-start="1722" data-end="1965"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(var(--sticky-padding-top)+9*var(--spacing))]"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre!"><span><span>GUI (ImGui + OpenGL)
        │
        ▼
Zero-Copy CUDA Visualization Kernels
        │
        ▼
LLM Inference </span><span>Engine</span><span> </span><span>(llama.cpp backend)</span><span>
        │
        ▼
Hidden States / Attention / Logits
        │
        ▼
Python </span><span>API</span><span> </span><span>(pybind11)</span><span>
</span></span></code></div></div></pre>

Key idea: **LLM tensors stay on GPU end-to-end** — inference, visualization, and analysis share memory.

---

## 🚀 Quick Start

### Requirements

* **CMake** ≥ 3.20
* **C++20** compiler (GCC 11+, Clang 14+, MSVC 2022+)
* **CUDA** 11.x or 12.x
* **OpenGL** 4.5+ compatible GPU

---

### Build (Linux / macOS)

<pre class="overflow-visible! px-0!" data-start="2285" data-end="2474"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(var(--sticky-padding-top)+9*var(--spacing))]"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre! language-bash"><span><span>git </span><span>clone</span><span> https://github.com/obrs09/NeuroScope.git
</span><span>cd</span><span> NeuroScope

./scripts/setup_vendor.sh

</span><span>mkdir</span><span> build && </span><span>cd</span><span> build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j
</span></span></code></div></div></pre>

### Build (Windows / Visual Studio)

<pre class="overflow-visible! px-0!" data-start="2513" data-end="2732"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(var(--sticky-padding-top)+9*var(--spacing))]"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre! language-powershell"><span><span>git clone https://github.com/obrs09/NeuroScope.git
</span><span>cd</span><span> NeuroScope

scripts\setup_vendor.bat

mkdir build; </span><span>cd</span><span> build
cmake .. </span><span>-G</span><span> </span><span>"Visual Studio 17 2022"</span><span> </span><span>-T</span><span> cuda=</span><span>12.8</span><span>
cmake </span><span>--build</span><span> . </span><span>--config</span><span> Release
</span></span></code></div></div></pre>


---

## 🐍 Python API (Research-Ready)

> 📘 **Full documentation**: [`docs/PYTHON_API_EN.md`](docs/PYTHON_API_EN.md)
PYTHON_API_CN.md for Chinese version

### Example

<pre class="overflow-visible! px-0!" data-start="2931" data-end="3320"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(var(--sticky-padding-top)+9*var(--spacing))]"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre! language-python"><span><span>import</span><span> neuroscope
</span><span>import</span><span> numpy </span><span>as</span><span> np

engine = neuroscope.Engine(</span><span>"model.gguf"</span><span>, n_ctx=</span><span>2048</span><span>)

engine.forward(</span><span>"The capital of France is"</span><span>)
acts = engine.get_activations(layer=</span><span>15</span><span>)

logits = engine.logit_lens(layer=</span><span>15</span><span>)
</span><span>print</span><span>(engine.detokenize([logits.argmax()]))

mask = np.ones(engine.model_info.n_embd)
mask[:</span><span>100</span><span>] = </span><span>0</span><span>
engine.apply_mask(layer=</span><span>15</span><span>, mask=mask)

engine.unload_model()
</span></span></code></div></div></pre>

Supported via Python:

* Activation access (`get_activations`)
* Attention maps
* Logit Lens
* Batch inference
* Neuron-level interventions
* Export & replay

---

### Install Python Module

<pre class="overflow-visible! px-0!" data-start="3513" data-end="3634"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(var(--sticky-padding-top)+9*var(--spacing))]"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre! language-bash"><span><span>cd</span><span> build
cmake --build . --target neuroscope_py --config Release

</span><span>cd</span><span> ..
pip install -e . --no-build-isolation
</span></span></code></div></div></pre>

Verify:

<pre class="overflow-visible! px-0!" data-start="3645" data-end="3715"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(var(--sticky-padding-top)+9*var(--spacing))]"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre! language-bash"><span><span>python -c </span><span>"import neuroscope; print(neuroscope.version())"</span><span>
</span></span></code></div></div></pre>

---

## ⚠️ RTX 50-Series (Blackwell) Note

On RTX 5090 / 5080, CUDA Graph may cause instability in llama.cpp.
Disable it if you see launch failures:

<pre class="overflow-visible! px-0!" data-start="3869" data-end="3955"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(var(--sticky-padding-top)+9*var(--spacing))]"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre! language-python"><span><span>import</span><span> os
os.environ[</span><span>"GGML_CUDA_DISABLE_GRAPHS"</span><span>] = </span><span>"1"</span><span>
</span><span>import</span><span> neuroscope
</span></span></code></div></div></pre>

---



### Run GUI(may not working due to version conflict)

<pre class="overflow-visible! px-0!" data-start="2752" data-end="2803"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(var(--sticky-padding-top)+9*var(--spacing))]"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre! language-bash"><span><span>./NeuroScope --model path/to/model.gguf
</span></span></code></div></div></pre>


## 🧭 GUI Controls


| Key   | Action           |
| ----- | ---------------- |
| Space | Play / Pause     |
| →    | Step one token   |
| R     | Reset view       |
| C     | Clear trajectory |
| G     | Save ghost trace |
| Esc   | Exit             |

Panels include:

* Prompt / Output
* Hidden-state trajectory
* Attention heatmaps
* Layer inspector
* Neuron editor
* Data recorder

---

## 🗂 Project Structure

<pre class="overflow-visible! px-0!" data-start="4623" data-end="4932"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(var(--sticky-padding-top)+9*var(--spacing))]"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre!"><span><span>NeuroScope/
├── src/            </span><span># Core engine, CUDA, renderer, UI</span><span>
├── python/         </span><span># Python package</span><span>
├── docs/           </span><span># API & design docs</span><span>
├── tests/          </span><span># Test suites</span><span>
├── benchmarks/     </span><span># Performance benchmarks</span><span>
├── tools/          </span><span># Analysis utilities</span><span>
└── vendor/         </span><span># Third-party deps</span><span>
</span></span></code></div></div></pre>

---

## 🛣 Roadmap

**Completed**

* Zero-copy GPU visualization
* Activation capture & masking
* Logit Lens (GPU)
* Batch Python API
* Quantized model support

**Planned**

* Fine-grained hook points (pre/post RMSNorm)
* Token attribution maps
* Activation clustering (UMAP)
* Steering vector export/import
* A/B comparison mode

---

## 🤝 Contributing

PRs and issues are welcome.
Please see [`CONTRIBUTING.md`](CONTRIBUTING.md).

---

## 📄 License

MIT License. See [`LICENSE`](LICENSE).

---

## 🙏 Acknowledgments

* **llama.cpp**
* **Dear ImGui**
* **GLFW**
* **GLM**

---

<p align="center"> Made with ❤️ for LLM interpretability research </p>
