# 调试记录：forward() 函数 logits 输出错误

**日期**: 2026年1月16日  
**问题类型**: 逻辑错误 / llama.cpp API 使用  
**严重程度**: 高（核心功能输出错误）

---

## 1. 问题描述

### 1.1 症状

在运行 `cross_check.py` 对比 NeuroScope 与 HuggingFace 的输出时，发现数值相似度极低：

| 测试项 | 预期结果 | 实际结果 |
|--------|---------|---------|
| Cosine Similarity | > 0.99 | **~0.52** ❌ |
| Top-10 预测重叠 | > 80% | **0%** ❌ |
| Top-5 预测 | 相同或相似 | **完全不同** ❌ |

### 1.2 具体示例

对于 prompt `"The capital of France is"`：

| 排名 | NeuroScope 预测 | HuggingFace 预测 |
|------|----------------|-----------------|
| 1 | `,` | ` Paris` |
| 2 | `.` | ` a` |
| 3 | `.\n` | ` known` |
| 4 | `(` | ` the` |
| 5 | `and` | ` home` |

**奇怪现象**：NeuroScope 的 `generate()` 函数能正确生成 "Paris, which is located..."，但 `forward() + get_logits()` 返回完全错误的结果。

---

## 2. 调试过程

### 2.1 初始假设

1. **参数不一致** - NeuroScope 和 HuggingFace 使用了不同的 tokenizer 参数
2. **精度问题** - 数值类型或精度设置不同
3. **BOS token 处理** - 一方添加了 BOS，另一方没有

### 2.2 第一轮调试：参数验证

创建 `debug_params.py` 验证两边参数：

```python
# NeuroScope 侧
ns_ids = engine.tokenize(prompt)  # 添加 BOS

# HuggingFace 侧  
hf_ids = tokenizer.encode(prompt, add_special_tokens=True)

print(f"NeuroScope tokens: {ns_ids}")
print(f"HuggingFace tokens: {hf_ids}")
```

**结果**：token IDs 完全一致，包括 BOS token。❌ 排除参数不一致假设。

### 2.3 第二轮调试：深入分析

创建 `debug_logits_deep.py`，对比不同方式获取的 logits：

```python
# 方式 1: forward() + get_logits()
engine.forward(prompt)
ns_logits = engine.get_logits()

# 方式 2: generate() 的首个 token logits
generated = engine.generate(prompt, max_tokens=1, temp=0)
```

**关键发现**：

```
=== Testing with prompt: 'The capital of France is' ===

NeuroScope forward() logits:
  Top predictions: [',', '.', '.\n', '(', 'and']
  
NeuroScope generate() output: 'The capital of France is Paris, which is located...'

HuggingFace logits:
  Top predictions: [' Paris', ' a', ' known', ' the', ' home']
```

**结论**：`generate()` 正确，`forward()` 错误！问题在 `forward()` 实现。

### 2.4 第三轮调试：源码分析

#### 2.4.1 首先检查错误的文件

打开 `src/core/CoreEngine.cpp`，找到 `forward()` 函数：

```cpp
bool CoreEngine::forward(const std::string& prompt) {
    setPrompt(prompt);
    if (!prefill()) return false;
    if (!step()) return false;  // ← 这里有问题
    return true;
}
```

修改后重新编译... **但问题依然存在！**

#### 2.4.2 关键发现：检查 CMakeLists.txt

```cmake
# CMakeLists.txt
set(CORE_SOURCES
    src/core/CoreEngine.cu   # ← 实际编译的是 .cu 文件！
    src/core/Tokenizer.cpp
    ...
)
```

**真相**：CMake 编译的是 `CoreEngine.cu`，而不是 `CoreEngine.cpp`！两个文件都存在，但只有 `.cu` 被使用。

#### 2.4.3 检查真正的源文件

`src/core/CoreEngine.cu` 中的 `forward()` 函数：

```cpp
bool CoreEngine::forward(const std::string& prompt) {
    setPrompt(prompt);
    if (!prefill()) return false;
    if (!step()) return false;   // ← 问题根源！
    return true;
}
```

---

## 3. 根本原因

### 3.1 问题本质

`forward()` 在 `prefill()` 后额外调用了 `step()`，导致：

```
预期流程 (只获取 prompt 的 logits):
┌─────────────────────────────────────────────────────────┐
│ prompt = "The capital of France is"                     │
│                                                         │
│ 1. setPrompt(prompt) → 设置输入                        │
│ 2. prefill() → 处理整个 prompt                         │
│    → 此时 logits 是 "is" 之后下一个 token 的分布       │
│    → 应该高概率是 " Paris"                             │
│ 3. 返回 → logits 正确！                                │
└─────────────────────────────────────────────────────────┘

实际流程 (错误):
┌─────────────────────────────────────────────────────────┐
│ 1. setPrompt(prompt) → 设置输入                        │
│ 2. prefill() → 处理整个 prompt                         │
│    → logits = P(token | "The capital of France is")    │
│ 3. step() → 采样一个 token 并生成下一个位置的 logits！ │
│    → 假设采样到 " Paris"                               │
│    → logits = P(token | "...France is Paris")          │
│    → 现在 logits 变成了 ",", ".", "(" 等的高概率        │
│ 4. 返回 → logits 是错误的位置！                        │
└─────────────────────────────────────────────────────────┘
```

### 3.2 图示

```
Token 位置:  [BOS] [The] [capital] [of] [France] [is]   [???]
                                                   ↑       ↑
                                              prefill   step
                                              后的位置  后的位置

prefill() 后：logits 预测位置 6 的 token → 应该是 " Paris"
step() 后：  logits 预测位置 7 的 token → 变成了 ","、"." 等
```

### 3.3 为什么 generate() 是正确的

`generate()` 函数正确地先读取 logits，再调用 step()：

```cpp
std::string CoreEngine::generate(...) {
    prefill();
    
    for (int i = 0; i < max_tokens; ++i) {
        // 先获取当前 logits
        float* logits = getLogits();
        int next_token = sample(logits, temp);  // 采样
        
        result += decode(next_token);
        
        // 然后才 step 到下一个位置
        step();
    }
    return result;
}
```

---

## 4. 解决方案

### 4.1 修复代码

从 `forward()` 中移除 `step()` 调用：

```cpp
// CoreEngine.cu - 修复后
bool CoreEngine::forward(const std::string& prompt) {
    setPrompt(prompt);
    if (!prefill()) {
        return false;
    }
    // 不要调用 step()！prefill 之后 logits 已经可用
    return true;
}
```

### 4.2 同步修复 CoreEngine.cpp

虽然当前未被编译，但为了代码一致性也进行了修复：

```cpp
// CoreEngine.cpp - 同步修复
bool CoreEngine::forward(const std::string& prompt) {
    setPrompt(prompt);
    if (!prefill()) {
        return false;
    }
    // After prefill, logits are available for the last token position.
    // No step() call needed - that would advance to the next position.
    return true;
}
```

---

## 5. 附带发现：float16 精度问题

### 5.1 问题

修复 `forward()` 后，`cross_check.py` 仍然失败，报告 cosine similarity 为 `nan`。

### 5.2 原因

HuggingFace 返回 `float16` 类型的 logits，导致 `np.linalg.norm()` 溢出返回 `inf`：

```python
def cosine_similarity(a, b):
    a = np.asarray(a).flatten()  # 可能是 float16
    b = np.asarray(b).flatten()
    
    norm_a = np.linalg.norm(a)   # float16 溢出 → inf
    norm_b = np.linalg.norm(b)
    
    return dot / (norm_a * norm_b)  # inf → nan
```

### 5.3 修复

在计算前转换为 `float64`：

```python
def cosine_similarity(a, b):
    a = np.asarray(a).flatten().astype(np.float64)  # 添加类型转换
    b = np.asarray(b).flatten().astype(np.float64)
    
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    
    if norm_a < 1e-10 or norm_b < 1e-10:
        return 0.0
    
    return np.dot(a, b) / (norm_a * norm_b)
```

---

## 6. 测试验证

### 6.1 修复后测试结果

```
$ python tests/cross_check.py --quant f16

Testing with F16 quantization...
Using model: models/llama-3.2-1b-instruct-f16.gguf

✓ 'The science of'         Cosine: 1.000000  Top-10: 100%
✓ 'Hello, my name is'      Cosine: 1.000000  Top-10: 100%
✓ 'In the beginning'       Cosine: 0.999999  Top-10: 100%
✓ 'The capital of France'  Cosine: 1.000000  Top-10: 100%
✓ 'def fibonacci(n):'      Cosine: 0.999993  Top-10: 100%

Average Cosine Similarity: 0.999998
✅ PASSED: All tests passed numerical verification
```

### 6.2 修复前后对比

| 指标 | 修复前 | 修复后 |
|------|--------|--------|
| Cosine Similarity | ~0.52 | **0.999998** ✅ |
| Top-10 Overlap | 0% | **100%** ✅ |
| forward() 行为 | 多生成一个 token | 正确返回 prompt 的 logits |

---

## 7. 经验教训

### 7.1 代码组织

1. **检查实际编译的文件** - CMakeLists.txt 可能编译 `.cu` 而不是 `.cpp`
2. **避免同名文件共存** - `CoreEngine.cu` 和 `CoreEngine.cpp` 容易混淆
3. **保持代码同步** - 如果必须有多个实现，确保它们逻辑一致

### 7.2 API 设计

1. **`forward()` vs `generate()` 语义要清晰**：
   - `forward()`: 只处理输入，不生成新 token
   - `generate()`: 自回归生成 token 序列
   
2. **`step()` 的副作用要明确**：
   - 它会采样一个 token 并更新内部状态
   - 调用后 logits 对应的是下一个位置

### 7.3 调试技巧

1. **对比不同代码路径的输出** - 如果 `generate()` 正确但 `forward()` 错误，问题在它们的差异处
2. **理解 LLM 推理流程**：
   - `prefill()`: 一次性处理多个 token
   - `step()`: 单步生成下一个 token
3. **注意数值类型** - float16 范围有限，大规模求和/范数容易溢出

### 7.4 构建系统

1. **CUDA 项目可能有多个源文件版本** - `.cpp` (CPU) 和 `.cu` (GPU)
2. **修改代码后要确认修改的是正确的文件**
3. **使用 `grep -r` 或 IDE 搜索确认函数定义位置**

---

## 8. 相关文件

| 文件 | 修改内容 |
|------|---------|
| `src/core/CoreEngine.cu` | 移除 `forward()` 中的 `step()` 调用（主要修复） |
| `src/core/CoreEngine.cpp` | 同步移除 `step()` 调用（保持一致性） |
| `tests/cross_check.py` | 修复 float16 精度问题，更新阈值 |

---

## 9. 附录：调试脚本

调试过程中创建的临时脚本（已清理）：

| 脚本 | 用途 |
|------|------|
| `debug_params.py` | 验证 tokenizer 参数一致性 |
| `debug_logits_deep.py` | 深入对比 forward() vs generate() |
| `debug_forward_behavior.py` | 分析 forward() 的具体行为 |
| `quick_test.py` | 快速验证修复效果 |
| `verify_fix.py` | 完整验证修复后的数值一致性 |

---

## 10. 附录：关键代码位置

```
CoreEngine.cu:
  - Line ~416-432: forward() 函数定义（已修复）
  - Line ~380-410: generate() 函数（正确实现，用于参考）
  - Line ~350-375: prefill() 函数
  - Line ~320-345: step() 函数

tests/cross_check.py:
  - Line ~51-68: cosine_similarity() 函数（已修复 float16 问题）
  - Line ~41-47: 不同量化级别的阈值定义
```

---

*此文档记录了一个 API 语义混淆导致的 bug：`forward()` 不应该调用 `step()`。这是一个典型的"功能部分正确"的问题——`generate()` 工作正常掩盖了 `forward()` 的错误实现。*

---

## 11. 后续修复：边界情况验证

在修复主要问题后，还发现了一些边界情况需要改进：

### 11.1 修复的边界情况

| 问题 | 修复前 | 修复后 |
|------|--------|--------|
| `apply_mask(99999, mask)` | 静默返回 | 抛出 `IndexError` |
| `apply_steering(-1, vec)` | 静默返回 | 抛出 `IndexError` |
| `generate(max_tokens=-5)` | 无限循环 | 抛出 `ValueError` |
| `generate(temperature=-1)` | 静默接受 | 抛出 `ValueError` |
| `Engine(top_p=2.0)` | 静默接受 | 抛出 `ValueError` |
| `configure_sampler(top_k=-10)` | 静默接受 | 抛出 `ValueError` |

### 11.2 代码修改

**CoreEngine.cu**:
```cpp
void CoreEngine::applyMask(int32_t layer_idx, const std::vector<float>& mask) {
    if (layer_idx < 0 || layer_idx >= static_cast<int32_t>(impl_->layer_masks.size())) {
        throw std::out_of_range("Layer index " + std::to_string(layer_idx) + 
            " out of range [0, " + std::to_string(impl_->layer_masks.size()) + ")");
    }
    // ...
}

void CoreEngine::configureSampler(float temperature, ...) {
    if (temperature < 0.0f) {
        throw std::invalid_argument("temperature must be >= 0");
    }
    // ...
}
```

**src/python/bindings.cpp**:
```cpp
.def("generate", [](CoreEngine& self, ...) {
    if (max_tokens < -1) {
        throw std::invalid_argument("max_tokens must be >= 0 (or -1 for unlimited)");
    }
    if (temperature < 0.0f) {
        throw std::invalid_argument("temperature must be >= 0");
    }
    // ...
})
```

### 11.3 验证结果

```
============================================================
EDGE CASE VALIDATION TESTS
============================================================
[Test 1] Engine(temperature=-1)  → ✅ ValueError raised
[Test 2] Engine(top_p=2.0)       → ✅ ValueError raised
[Test 3] Engine(top_k=-5)        → ✅ ValueError raised
[Test 4] apply_mask(99999, mask) → ✅ IndexError raised
[Test 5] apply_mask(-1, mask)    → ✅ IndexError raised
[Test 6] apply_steering(99999)   → ✅ IndexError raised
[Test 7] generate(max_tokens=-5) → ✅ ValueError raised
[Test 8] generate(temperature=-1)→ ✅ ValueError raised
[Test 9] generate(top_p=-0.5)    → ✅ ValueError raised
[Test 10] configure_sampler(...)  → ✅ ValueError raised

RESULTS: 12 passed, 0 failed
✅ All edge case validations working correctly!
```

### 11.4 关于 reload_model 后 logits 不一致

测试验证后发现，在 `forward()` 函数修复后，reload_model 后的 logits 已经完全一致：

```
First load:  logits sum = -387613.5, first 5: [5.09, 1.41, 1.42, -0.02, 0.69]
After reload: logits sum = -387613.5, first 5: [5.09, 1.41, 1.42, -0.02, 0.69]
Max difference: 0.0000000000
✅ PASSED: logits are consistent after reload
```

此问题可能是 `forward()` bug 的连带影响，已随主修复一同解决。

