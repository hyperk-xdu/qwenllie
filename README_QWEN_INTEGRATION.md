# Qwen 注意力热图集成到 GPP-LLIE

## 概述

本文档说明如何将 `/root/llie` 中基于 Qwen 注意力机制的热图提取方法融入 GPP-LLIE 的先验生成流程，替代原有的 LLaVA VLM 方法。

## 核心映射关系

### 原始 GPP-LLIE 先验格式

1. **全局先验 (Global Prior)**
   - 格式: 标量 `torch.Size([])`
   - 语义: 整图质量评分（可见性、对比度、锐度的平均）
   - 生成方式: LLaVA 对整图推理 3 次，提取 logits 并 softmax

2. **局部先验 (Local Prior)**
   - 格式: `(1, 3, H, W)` 张量
   - 语义: 三通道空间图（每个通道对应一个质量维度）
   - 生成方式: LLaVA 对 4×4=16 个 patch 分别推理，拼接还原

### Qwen 注意力热图方法

**核心优势:**
- 无需多次 VLM 推理（LLaVA 需要 1+16×3=49 次）
- 直接利用模型内部注意力机制
- 更精细的空间定位能力

**实现原理:**
1. **流形拦截**: Hook 注入 LLM 层提取 Self-Attention 矩阵
2. **跨模态对齐**: 定位文本 token 和视觉 token 的索引
3. **贪心头筛选**: 通过屏蔽注意力头评估重要性
4. **热图提取**: 聚合关键头的注意力权重生成物理热图

## 集成方案

### 方案架构

```
输入图像
    ↓
Qwen 专家分析（可选，用于语义区域提取）
    ↓
三个质量维度并行提取热图:
  - Visibility (可见性)
  - Contrast (对比度)  
  - Sharpness (锐度)
    ↓
全局先验 = mean(三维度统计量)
局部先验 = stack(三维度热图) → (1, 3, H, W)
    ↓
保存为 GPP-LLIE 兼容格式
```

### 质量维度定义

```python
QUALITY_DIMENSIONS = {
    'visibility': {
        'prompt': "Where are the dark and underexposed regions?",
        'target_words': ['dark', 'underexposed', 'shadows', 'dim']
    },
    'contrast': {
        'prompt': "Where are the low-contrast regions?",
        'target_words': ['flat', 'low-contrast', 'washed', 'dull']
    },
    'sharpness': {
        'prompt': "Where are the blurry regions?",
        'target_words': ['blurry', 'soft', 'unfocused', 'fuzzy']
    }
}
```

## 使用方法

### 1. 基本用法

```bash
cd /root/GPP-LLIE

# 为 LOLv1 测试集生成先验
python extract_qwen_priors.py \
    --input-dir data/LOLv1/Test \
    --output-dir data/LOLv1_qwen_priors/Test \
    --verbose
```

### 2. 完整参数

```bash
python extract_qwen_priors.py \
    --input-dir <输入目录> \
    --output-dir <输出目录> \
    --model-path Qwen/Qwen2.5-VL-7B-Instruct \
    --lora-path /path/to/lora \
    --use-semantic-regions \  # 实验性：使用语义区域增强
    --verbose
```

### 3. 集成到推理流程

修改 `test_adjust.py` 中的先验路径：

```python
# 原始路径
input_dir = 'data/LOLv1_merged/Test'

# 改为 Qwen 生成的先验
input_dir = 'data/LOLv1_qwen_merged/Test'
```

然后创建符号链接：

```bash
mkdir -p data/LOLv1_qwen_merged/Test
cd data/LOLv1_qwen_merged/Test

ln -s ../../LOLv1/Test/input low
ln -s ../../LOLv1/Test/target high
ln -s ../../LOLv1_qwen_priors/Test/global_score global_score
ln -s ../../LOLv1_qwen_priors/Test/local_prior local_prior
```

## 技术细节

### 全局先验生成

```python
def extract_global_prior(prompt_cam, image_path):
    dimension_scores = []
    
    for dim_name, dim_config in QUALITY_DIMENSIONS.items():
        # 生成热图
        heatmap, metadata = prompt_cam.extract_heatmap(
            image_path=image_path,
            target_words=dim_config['target_words'],
            prompt_template=f"<image> {dim_config['prompt']}",
            top_k_heads=4
        )
        
        # 统计量：均值表示缺陷程度
        mean_val = heatmap.mean().item()
        
        # 质量分数 = 1 - 缺陷程度
        quality_score = 1.0 - np.clip(mean_val, 0, 1)
        dimension_scores.append(quality_score)
    
    # 三维度平均
    return np.mean(dimension_scores)
```

### 局部先验生成

```python
def extract_local_prior(prompt_cam, image_path, target_size):
    H, W = target_size
    local_maps = []
    
    for dim_name, dim_config in QUALITY_DIMENSIONS.items():
        # 生成热图
        heatmap, metadata = prompt_cam.extract_heatmap(...)
        
        # 调整到目标尺寸
        heatmap_np = heatmap.cpu().numpy()
        resized = cv2.resize(heatmap_np, (W, H))
        
        # 归一化
        resized = np.clip(resized, 0, 1)
        local_maps.append(resized)
    
    # 堆叠为 (1, 3, H, W)
    local_prior = np.stack(local_maps, axis=0)
    return torch.from_numpy(local_prior).float().unsqueeze(0)
```

## 优势对比

| 特性 | LLaVA 方法 | Qwen 注意力方法 |
|------|-----------|----------------|
| **推理次数** | 49次/图 | 3次/图 |
| **速度** | 慢 | 快 |
| **空间精度** | Patch级 (4×4) | Pixel级 |
| **可解释性** | Token logits | Attention weights |
| **依赖** | LLaVA模型 | Qwen模型 |
| **内存占用** | 中等 | 较高（需存储attention） |

## 实验性功能

### 语义区域增强

启用 `--use-semantic-regions` 后，会先用 Qwen 分析图像提取具体物体（如"鞋子"、"书架"），然后为每个物体生成额外的热图，与质量维度热图融合。

```bash
python extract_qwen_priors.py \
    --input-dir data/LOLv1/Test \
    --output-dir data/LOLv1_qwen_semantic/Test \
    --use-semantic-regions
```

## 故障排查

### 问题1: CUDA OOM

**原因**: 注意力矩阵占用大量显存

**解决**:
```python
# 在 extract_qwen_priors.py 中调整
top_k_heads=2  # 减少头数（默认4）
```

### 问题2: 热图全为零

**原因**: Target words 未在 prompt 中出现

**解决**: 检查 `QUALITY_DIMENSIONS` 中的 `target_words` 是否与 `prompt` 匹配

### 问题3: 尺寸不匹配

**原因**: 生成的热图尺寸与原图不一致

**解决**: `extract_local_prior` 会自动 resize，确保传入正确的 `target_size`

## 下一步

1. **性能对比**: 在 LOLv1/LOLv2 上对比 LLaVA 和 Qwen 先验的增强效果
2. **参数调优**: 调整 `top_k_heads`、质量维度权重等
3. **混合策略**: 全局用 LLaVA，局部用 Qwen（发挥各自优势）

## 参考

- Qwen 注意力提取代码: `/root/llie/prompt_cam_qwen.py`
- 语义区域方案: `/root/llie/prompt_cam_region_based.py`
- GPP-LLIE 原始先验提取: `/root/GPP-LLIE/Generative-Perceptual-Prior-Extraction/`
