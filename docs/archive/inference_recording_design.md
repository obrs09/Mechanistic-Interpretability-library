# NeuroScope 推理记录与回放系统设计

## 概述

本文档描述了 NeuroScope 推理过程记录和回放功能的设计方案，旨在支持：
- 保存完整推理过程
- 回放历史推理轨迹
- 对比分析不同推理会话

## 存储架构

### 分层存储策略

| 数据类型 | 大小估算 | 存储位置 | 说明 |
|---------|----------|---------|------|
| **元数据** | ~100 bytes/token | 内存 | Token ID, 时间戳, 采样参数 |
| **降维隐状态** | 12 bytes/token | 内存 | PCA 3D 坐标，用于轨迹回放 |
| **Top-K Logits** | ~80 bytes/token | 内存 | 前 10 候选 token 及概率 |
| **注意力摘要** | ~4KB/token | 内存 | 聚合后的注意力分布 |
| **完整隐状态** | 8KB/token | 磁盘 | 4096 dim × fp16，按需加载 |
| **完整注意力矩阵** | ~MB级/token | 不存储 | 太大，实时计算即可 |

### 存储容量估算

对于 100 token 的推理会话：
- **最小模式**（仅回放）: ~20KB
- **标准模式**（含分析数据）: ~500KB  
- **完整模式**（含隐状态存档）: ~1MB

## 数据结构设计

### TokenSnapshot - 单个 Token 快照

```cpp
struct TokenSnapshot {
    // === 基础信息 (总是保存) ===
    llama_token token_id;           // Token ID
    std::string token_text;         // Token 文本
    double timestamp;               // 生成时间 (相对于会话开始)
    int step_index;                 // 第几个生成的 token
    
    // === 3D 可视化数据 ===
    glm::vec3 pca_position;         // PCA 降维后的 3D 坐标
    glm::vec3 color;                // 轨迹颜色 (用于回放)
    
    // === 采样信息 ===
    float entropy;                  // 输出分布熵值
    float top_prob;                 // 最高概率
    float temperature;              // 采样温度
    float top_p;                    // Top-P 值
    int top_k;                      // Top-K 值
    
    // === Top-K 候选 ===
    struct Candidate {
        llama_token id;
        std::string text;
        float prob;
        float logit;
    };
    std::array<Candidate, 10> top_candidates;
    
    // === 注意力摘要 (可选) ===
    std::vector<float> attention_entropy_per_head;  // 每个头的注意力熵
    std::vector<int> attention_focus_position;      // 每个头主要关注的位置
    
    // === 完整数据路径 (按需加载) ===
    std::string hidden_state_file;  // 完整隐状态文件路径 (可选)
};
```

### InferenceSession - 推理会话

```cpp
struct InferenceSession {
    // === 会话元信息 ===
    std::string session_id;         // 唯一 ID (如 "20260115_143022_abc123")
    std::string model_name;         // 模型名称
    std::string model_path;         // 模型文件路径
    std::string created_at;         // 创建时间 ISO 8601
    
    // === 模型配置 ===
    int n_ctx;                      // 上下文长度
    int n_embd;                     // 嵌入维度
    int n_layers;                   // 层数
    int n_heads;                    // 注意力头数
    
    // === 输入 ===
    std::string system_prompt;      // 系统提示词
    std::string user_prompt;        // 用户输入
    std::string full_prompt;        // 完整格式化后的提示词
    
    // === 采样配置 ===
    SamplerConfig sampler_config;   // 采样器配置快照
    
    // === Token 序列 ===
    std::vector<TokenSnapshot> snapshots;
    
    // === 统计信息 ===
    int total_tokens;               // 总 token 数
    double total_time_seconds;      // 总耗时
    double tokens_per_second;       // 生成速度
    
    // === 方法 ===
    void save(const std::string& directory);
    static InferenceSession load(const std::string& directory);
    
    TokenSnapshot& addSnapshot();
    void finalize();  // 计算统计信息
};
```

## 文件格式

### 目录结构

```
sessions/
├── 20260115_143022_abc123/
│   ├── session.json           # 会话元数据和快照
│   ├── hidden_states/         # 完整隐状态 (可选)
│   │   ├── step_000.bin
│   │   ├── step_001.bin
│   │   └── ...
│   └── attention/             # 注意力数据 (可选)
│       ├── step_000.bin
│       └── ...
├── 20260115_150000_def456/
│   └── ...
└── index.json                 # 会话索引
```

### session.json 格式

```json
{
  "version": "1.0",
  "session_id": "20260115_143022_abc123",
  "model": {
    "name": "Qwen2.5-7B-Instruct",
    "path": "models/qwen2.5-7b-instruct-q4_k_m.gguf",
    "n_ctx": 4096,
    "n_embd": 4096,
    "n_layers": 32,
    "n_heads": 32
  },
  "input": {
    "system_prompt": "You are a helpful assistant.",
    "user_prompt": "What is the capital of France?",
    "full_prompt": "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n..."
  },
  "sampler": {
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 40,
    "repeat_penalty": 1.1
  },
  "stats": {
    "total_tokens": 42,
    "total_time_seconds": 3.5,
    "tokens_per_second": 12.0
  },
  "snapshots": [
    {
      "step": 0,
      "token_id": 791,
      "token_text": "The",
      "timestamp": 0.082,
      "pca_position": [1.23, -0.45, 2.01],
      "color": [0.2, 0.5, 1.0],
      "entropy": 2.34,
      "top_prob": 0.45,
      "top_candidates": [
        {"id": 791, "text": "The", "prob": 0.45, "logit": 5.2},
        {"id": 362, "text": "Paris", "prob": 0.12, "logit": 3.8}
      ]
    }
  ]
}
```

## 实现计划

### Phase 1: 基础记录功能
1. 实现 `TokenSnapshot` 和 `InferenceSession` 数据结构
2. 在每个 token 生成时捕获快照
3. 实现 JSON 序列化/反序列化
4. 添加 "Save Session" 按钮

### Phase 2: 回放功能
1. 实现会话加载和解析
2. 添加回放控制 UI (播放/暂停/进度条)
3. 实现轨迹动画重绘
4. 支持变速回放

### Phase 3: 对比分析
1. 支持同时加载多个会话
2. 并排显示轨迹
3. Token-by-token 对比视图
4. 分叉点检测和高亮

### Phase 4: 高级功能
1. 会话搜索和过滤
2. 完整隐状态的按需加载
3. 导出为其他格式 (CSV, HDF5)
4. 会话合并和编辑

## 性能考虑

### 内存优化
- 使用 `std::vector::reserve()` 预分配
- 可选的流式写入模式 (边生成边保存)
- 完整隐状态仅在需要时加载

### 磁盘优化
- JSON 使用紧凑格式
- 二进制数据使用 zstd 压缩
- 支持增量保存

### GPU 显存
- **不在显存中存储历史数据**
- 显存仅用于当前推理
- 回放时从内存重新上传到 GPU

## API 设计

```cpp
class SessionRecorder {
public:
    void startSession(const std::string& prompt, const LLMEngine& engine);
    void recordToken(const TokenEvent& event, const glm::vec3& pca_pos);
    void endSession();
    
    void saveToFile(const std::string& path);
    
    bool isRecording() const;
    const InferenceSession& getCurrentSession() const;
};

class SessionPlayer {
public:
    bool loadSession(const std::string& path);
    
    void play();
    void pause();
    void seek(int step);
    void setSpeed(float speed);
    
    int getCurrentStep() const;
    int getTotalSteps() const;
    const TokenSnapshot& getCurrentSnapshot() const;
    
    // 获取到当前步骤为止的所有轨迹点
    std::vector<glm::vec3> getTrajectoryUpToCurrentStep() const;
};
```

## 下一步

实现优先级：
1. ⭐ 基础 `InferenceSession` 数据结构
2. ⭐ Token 快照捕获
3. ⭐ 保存到 JSON
4. 加载和回放 UI
5. 对比分析功能
