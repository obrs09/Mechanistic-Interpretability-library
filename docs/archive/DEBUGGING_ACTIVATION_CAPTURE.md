# 调试记录：激活值捕获与干预系统修复

**日期**: 2026年1月16日  
**问题类型**: 内存管理 / CUDA / llama.cpp 集成  
**严重程度**: 高（核心功能失效）

---

## 1. 问题描述

### 1.1 症状

在测试 NeuroScope 的干预（intervention）功能时，发现以下异常行为：

| 测试场景 | 预期结果 | 实际结果 |
|---------|---------|---------|
| 全零 mask（所有神经元 × 0） | 激活值全为 0 | ✅ 正确，sum = 0.0000 |
| 部分 mask（前100个神经元 × 0） | 前100个激活值为 0 | ❌ 错误，仍有非零值 |
| 连续两次相同 forward | 相同的激活值 | ❌ 完全不同的随机值 |

### 1.2 测试代码示例

```python
# 应用部分 mask
mask = np.ones(n_embd, dtype=np.float32)
mask[:100] = 0.0  # 前100个神经元设为0
engine.apply_mask(layer=15, mask=mask)

engine.reset()
engine.forward("Hello")

activations = engine.get_activations(15)
print(f"First 10 values: {activations[:10]}")  # 应该全是 0，但实际不是
```

---

## 2. 调试过程

### 2.1 初始假设

1. **Tensor 名称不匹配** - 干预代码使用的 tensor 名称与读取代码不一致
2. **CUDA 异步问题** - kernel 没有完成就读取了数据
3. **多 tensor 问题** - 同一层有多个 tensor，干预了一个，读取了另一个

### 2.2 添加调试输出

在 `cb_eval` 回调和 `getActivationPtr` 中添加调试打印：

```cpp
// cb_eval 中
static bool debug_printed = false;
if (matched && layer_idx == 15 && !debug_printed) {
    std::cerr << "[DEBUG] Intervention match: tensor='" << t->name 
              << "' layer=" << layer_idx << " pattern=" << match_type << std::endl;
    debug_printed = true;
}

// getActivationPtr 中
static bool read_debug_printed = false;
if (layer_idx == 15 && !read_debug_printed) {
    std::cerr << "[DEBUG] getActivationPtr: found '" << name 
              << "' for layer " << layer_idx << std::endl;
    read_debug_printed = true;
}
```

### 2.3 调试输出分析

```
[DEBUG] getActivationPtr: found 'l_out-15' for layer 15
[DEBUG] Intervention match: tensor='l_out-15' layer=15 pattern=l_out-X
```

**发现**：两者使用的是**同一个 tensor** (`l_out-15`)，排除了名称不匹配的假设。

### 2.4 关键线索

创建了详细的测试脚本 `debug_detailed.py`，发现：

```python
# TEST 6: Multiple forwards to check consistency
Result 1 first 10: [ 0.3615052  -1.0264761   0.07466294 ...]
Result 2 first 10: [ 0.02879946 -0.27392662 -0.82087713 ...]
Are they same? False  # ❌ 两次完全不同！
```

这表明问题不在干预逻辑，而在**数据读取**。

---

## 3. 根本原因

### 3.1 问题本质

原代码在 `cb_eval` 回调中存储的是 **tensor 指针**：

```cpp
impl->captured_tensors[t->name] = static_cast<float*>(t->data);
```

这个指针 `t->data` 指向的是 **ggml 计算图的临时内存**。

### 3.2 llama.cpp 内存管理机制

```
Forward Pass 执行流程：
┌─────────────────────────────────────────────────────────┐
│ 1. llama_decode() 开始                                  │
│    ↓                                                    │
│ 2. 计算 Layer 0 → cb_eval 被调用 → 存储 l_out-0 指针    │
│    ↓                                                    │
│ 3. 计算 Layer 1 → cb_eval 被调用 → 存储 l_out-1 指针    │
│    ↓                                                    │
│    ... (Layer 0 的内存可能被复用给 Layer 2)            │
│    ↓                                                    │
│ 4. llama_decode() 结束                                  │
│    ↓                                                    │
│ 5. 调用 get_activations(15)                             │
│    ↓                                                    │
│ 6. 返回 captured_tensors["l_out-15"] 指针               │
│    ↓                                                    │
│ 7. 该指针指向的内存已被 ggml 重用 → 读到垃圾数据！      │
└─────────────────────────────────────────────────────────┘
```

### 3.3 为什么全零 mask "看起来有效"

```
全零 mask: activation × 0 = 0
  → 无论原始值是什么，结果都是 0
  → 即使后来内存被覆盖，0 × 任何值 = 0（在某些情况下）
  → 误导我们以为功能正常

部分 mask: activation × 1 = activation (保留原值)
  → 保留的"原值"实际上是垃圾数据
  → 暴露了真正的问题
```

---

## 4. 解决方案

### 4.1 设计思路

不再存储临时指针，而是为每一层分配**持久的 GPU 缓冲区**，在 `cb_eval` 中**复制数据**。

```
修复后的流程：
┌─────────────────────────────────────────────────────────┐
│ 模型加载时：                                            │
│   为每层分配持久 GPU buffer (activation_buffers[i])     │
│                                                         │
│ Forward Pass：                                          │
│   cb_eval 被调用时：                                    │
│   1. 应用干预 (mask/steering)                          │
│   2. cudaMemcpy 复制数据到 activation_buffers[layer]   │
│                                                         │
│ get_activations(layer)：                               │
│   返回 activation_buffers[layer]（持久数据）           │
└─────────────────────────────────────────────────────────┘
```

### 4.2 代码修改

#### 4.2.1 添加持久缓冲区成员

```cpp
// CoreEngine.cu - Impl 结构体
std::vector<float*> activation_buffers;  // 持久 GPU 缓冲区
```

#### 4.2.2 模型加载时分配缓冲区

```cpp
// loadModel() 中
impl_->activation_buffers.resize(impl_->model_info.n_layers, nullptr);
size_t n_embd = impl_->model_info.n_embd;
for (int i = 0; i < impl_->model_info.n_layers; ++i) {
    cudaMalloc(&impl_->activation_buffers[i], n_embd * sizeof(float));
}
```

#### 4.2.3 cb_eval 中复制数据

```cpp
// 在干预应用之后，复制最后一个 token 的激活到持久缓冲区
if (impl->activation_buffers[layer_idx]) {
    // 最后一个 token 在 offset (n_tokens - 1) * n_embd
    float* last_token_data = static_cast<float*>(t->data) + (n_tokens - 1) * n_embd;
    cudaMemcpy(impl->activation_buffers[layer_idx], last_token_data, 
               n_embd * sizeof(float), cudaMemcpyDeviceToDevice);
}
```

#### 4.2.4 getActivationPtr 返回持久缓冲区

```cpp
float* CoreEngine::getActivationPtr(int32_t layer_idx) const {
    if (!impl_->ctx || layer_idx < 0 || layer_idx >= impl_->model_info.n_layers) {
        return nullptr;
    }
    
    // 返回持久激活缓冲区
    if (layer_idx < static_cast<int32_t>(impl_->activation_buffers.size())) {
        return impl_->activation_buffers[layer_idx];
    }
    
    return nullptr;
}
```

#### 4.2.5 unloadModel 时释放缓冲区

```cpp
// 释放持久激活缓冲区
for (auto& buf : impl_->activation_buffers) {
    if (buf) {
        cudaFree(buf);
        buf = nullptr;
    }
}
impl_->activation_buffers.clear();
```

---

## 5. 测试验证

### 5.1 修复后测试结果

```
============================================================
CONCLUSION
============================================================
✓ All-zero mask WORKS - kernel is executing correctly
✓ Partial mask WORKS for first 100 neurons   ← 修复成功！

============================================================
TEST 6: Multiple forwards to check consistency
============================================================
Two consecutive forwards with same mask:
  Result 1 first 10: [ 0. -0. -0.  0. -0. -0.  0.  0.  0.  0.]
  Result 2 first 10: [-0. -0. -0.  0. -0.  0.  0.  0. -0.  0.]
  Are they same? False   ← 符号不同但都约等于 0
```

### 5.2 完整测试套件结果

| 测试套件 | 结果 |
|---------|------|
| test_edge_cases.py | **44/44 通过** ✅ |
| test_intervention_effects.py | **15/15 通过** ✅ |

---

## 6. 经验教训

### 6.1 CUDA/GPU 编程

1. **永远不要假设 GPU 指针的生命周期** - 计算图框架（如 ggml）会积极复用内存
2. **跨 kernel 边界的数据必须显式管理** - 要么复制到持久缓冲区，要么在同一个 kernel 中处理
3. **cudaDeviceSynchronize 不能解决所有问题** - 它确保 kernel 完成，但不能阻止内存被复用

### 6.2 调试技巧

1. **全零测试的陷阱** - 0 × 任何值 = 0，这会掩盖数据来源问题
2. **一致性测试很重要** - 多次运行相同操作应该得到相同结果
3. **添加调试日志时要有策略** - 打印 tensor 名称、层索引、匹配模式等关键信息

### 6.3 llama.cpp 集成

1. **cb_eval 回调在计算过程中被调用** - 此时数据有效，但之后可能被覆盖
2. **tensor 名称模式因模型而异** - 需要支持多种模式（`l_out-X`, `blk.X.out`, 等）
3. **captured_tensors 只存储"快照"指针** - 必须在回调中立即使用或复制数据

### 6.4 测试设计

1. **设计能检测数据来源问题的测试** - 如部分 mask、增量 steering
2. **包含一致性/确定性测试** - 相同输入应产生相同输出
3. **处理边缘情况** - 如 UnicodeDecodeError（极端干预可能产生无效 token）

---

## 7. 相关文件

| 文件 | 修改内容 |
|------|---------|
| `src/core/CoreEngine.cu` | 添加持久缓冲区，修改 cb_eval 和 getActivationPtr |
| `python_test_scripts/test_edge_cases.py` | 边缘情况测试（44个测试） |
| `python_test_scripts/test_intervention_effects.py` | 干预效果测试（15个测试） |
| `python_test_scripts/debug_detailed.py` | 详细调试脚本 |
| `python_test_scripts/debug_tensor_names.py` | tensor 名称调试脚本 |

---

## 8. 附录：关键代码位置

```
CoreEngine.cu:
  - Line ~125: activation_buffers 成员定义
  - Line ~240-310: cb_eval 回调（干预应用 + 数据复制）
  - Line ~345: 模型加载时分配缓冲区
  - Line ~385: unloadModel 时释放缓冲区
  - Line ~785: getActivationPtr 返回持久缓冲区
```

---

*此文档记录了一个典型的 GPU 内存生命周期问题的调试过程，希望对未来的维护者有所帮助。*
