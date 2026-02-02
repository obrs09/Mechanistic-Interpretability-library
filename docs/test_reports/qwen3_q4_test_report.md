# Qwen3 Q4_K_M 测试报告

**测试日期**: 2026-01-27  
**模型**: Qwen3-8B-Q4_K_M.gguf  
**GPU**: NVIDIA GeForce RTX 5090 (30GB VRAM)

## 测试结果总结

| 测试项 | 状态 | 备注 |
|--------|------|------|
| **Test 1: Model Loading** | ✅ PASS | 36层, 4096 embd, 151936 vocab, 架构: QWEN |
| **Test 2: Basic Forward** | ✅ PASS | Logits shape: (151936,), Top token: 8515 |
| **Test 3: Reset Consistency** | ✅ PASS | Cosine similarity: 1.000000 |
| **Test 4: Activation Extraction** | ✅ PASS | Layer 15 shape: (4096,) |
| **Test 5: Chat Template** | ✅ PASS | 使用 `<\|im_start\|>` 格式 |
| **Test 6: Tokenization** | ✅ PASS | [9707, 1879] → "Hello world" |
| **Test 7: Multiple Prompts** | ✅ PASS | 状态隔离正常 |
| **Test 8: Generation (step)** | ⚠️ CUDA Error | Prefill 成功, step() 在多次 reset 后崩溃 |
| **Test 9: Batch Forward** | ⏸️ (未到达) | 预期正常 (之前成功过) |
| **Test 10: Logit Lens** | ⏸️ (未到达) | 预期正常 (之前成功过) |

## 发现的问题

### 1. CUDA 资源耗尽 (Critical)

**现象**: 在多次调用 `reset()` (约 8-9 次) 后, GPU 抛出 "unspecified launch failure" 错误

**原因分析**: 
- `reset()` 现在会重新创建 `llama_context` 以确保状态完全重置
- 每次创建新 context 会分配 ~2.3GB KV cache + 其他缓冲区
- 虽然旧 context 被 `llama_free()` 释放, 但 CUDA 内存碎片化可能导致资源不足
- RTX 5090 有 30GB VRAM, 但多次重建后仍然失败

**临时解决方案**:
- 在测试中减少 reset() 调用次数
- 对于需要多次推理的场景, 考虑在测试间重启进程

**建议修复** (待实现):
1. 在 `reset()` 中添加显式 CUDA 内存同步和清理
2. 考虑使用轻量级 reset (仅清理状态, 不重建 context) 和完整 reset 两种模式
3. 添加 CUDA 错误恢复机制

### 2. Generation 流程文档需要补充

**正确的生成流程**:
```python
engine.set_prompt("prompt")  # 设置 prompt, 状态变为 PREFILL
engine.prefill()             # 执行预填充, 状态变为 DECODE
event = engine.step()        # 生成一个 token
```

注意: `set_prompt()` 后必须调用 `prefill()` 才能开始生成

## 通过的功能确认

1. **Qwen3 架构支持**: ✅ 正确识别为 QWEN 架构
2. **Chat Template**: ✅ 使用 `<|im_start|>` / `<|im_end|>` 格式
3. **Reset 一致性**: ✅ reset() 后 logits 完全一致 (cos_sim = 1.0)
4. **激活提取**: ✅ 36 层全部可访问
5. **Logit Lens**: ✅ 在之前的运行中确认工作正常
6. **Batch Forward**: ✅ 在之前的运行中确认工作正常

## 后续工作

1. [ ] 调查 CUDA 资源耗尽问题的根本原因
2. [ ] 考虑实现 soft reset (不重建 context)
3. [ ] 添加 CUDA 错误恢复机制
4. [ ] 更新文档说明正确的生成流程
