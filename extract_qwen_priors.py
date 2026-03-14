"""
Qwen-based Prior Extraction for GPP-LLIE
=========================================
替代 LLaVA 的 VLM 先验提取，使用 Qwen 注意力热图生成全局/局部先验

核心映射：
- 全局先验 (scalar): 从多个质量维度的热图统计量聚合
- 局部先验 (1, 3, H, W): 三通道热图（可见性/对比度/锐度）
"""

import sys
sys.path.append('/root/llie')

import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from peft import PeftModel
from PIL import Image
import json
import re
import os
from pathlib import Path
import numpy as np
import cv2
from typing import List, Dict, Tuple
import glob
import natsort

from prompt_cam_qwen import PromptCAMQwen


# ==================== 配置 ====================
MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
LORA_PATH = "/root/LLaMA-Factory/saves/Qwen2.5-VL-7B-Instruct/lora/train_2026-02-27-07-02-43"

# 专家分析 Prompt（与训练时一致）
SYSTEM_PROMPT = """You are a senior professional photographer and expert digital retoucher. You possess deep knowledge of low-light photography physics and photo editing techniques. Your task is to analyze low-light images and provide precise, step-by-step image editing instructions. 
CRITICAL: Do NOT provide advice on AI training, neural network architectures (like U-Net, GAN), or loss functions. Only provide visual editing directives (e.g., exposure compensation, denoising, color correction)."""

USER_PROMPT_TEMPLATE = """Analyze the input low-light image and generate a structured analysis in strict JSON format. Do not output any markdown or conversational text. The JSON must contain exactly these 4 keys:

1. "caption": A detailed descriptive caption of the scene content (String).
2. "region_semantics": A list of the 3-5 most significant semantic regions or objects in the image (Array of Strings).
3. "defect_analysis": A dictionary with keys "noise", "exposure", and "color" describing the visual degradation (Object).
4. "expert_instruction": A single, dense paragraph of text acting as a professional image editing directive. Focus on region-specific editing actions (e.g., "Boost exposure in the 'wooden bookshelf' region, apply aggressive denoising to the 'shadows', and color correct the 'white storage boxes'"). 

Output strict JSON only."""


# ==================== 质量维度定义 ====================
QUALITY_DIMENSIONS = {
    'visibility': {
        'prompt': "Where are the dark and underexposed regions in this image? Point to areas with poor visibility.",
        'target_words': ['dark', 'underexposed', 'shadows', 'dim'],
        'description': 'Visibility/clarity of details'
    },
    'contrast': {
        'prompt': "Where are the low-contrast and flat regions in this image? Point to areas lacking contrast.",
        'target_words': ['flat', 'low-contrast', 'washed', 'dull'],
        'description': 'Contrast and luminance difference'
    },
    'sharpness': {
        'prompt': "Where are the blurry and soft regions in this image? Point to areas lacking sharpness.",
        'target_words': ['blurry', 'soft', 'unfocused', 'fuzzy'],
        'description': 'Sharpness and edge definition'
    }
}


def fiFindByWildcard(wildcard):
    """自然排序的文件查找"""
    return natsort.natsorted(glob.glob(wildcard, recursive=True))


def get_expert_analysis(model, processor, image_path: str) -> str:
    """获取专家分析（用于提取语义区域）"""
    from transformers import GenerationConfig
    
    image = Image.open(image_path)
    
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": USER_PROMPT_TEMPLATE}
        ]}
    ]
    
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt").to(model.device)
    
    gen_config = GenerationConfig(
        max_new_tokens=1024,
        do_sample=False,
        pad_token_id=processor.tokenizer.pad_token_id,
        eos_token_id=processor.tokenizer.eos_token_id,
    )
    
    with torch.no_grad():
        outputs = model.generate(**inputs, generation_config=gen_config)
    
    generated_ids = outputs[0][inputs.input_ids.shape[1]:]
    response = processor.decode(generated_ids, skip_special_tokens=True)
    
    return response


def extract_semantic_regions(expert_output: str) -> List[str]:
    """从专家分析中提取语义区域（具体物体）"""
    regions = []
    
    try:
        cleaned = expert_output.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        if cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()
        
        cleaned = re.sub(r"'([^']*?)'(\s*[,\]\}])", r'"\1"\2', cleaned)
        cleaned = re.sub(r"'([^']*?)'(\s*:)", r'"\1"\2', cleaned)
        
        data = json.loads(cleaned)
        
        if "region_semantics" in data and isinstance(data["region_semantics"], list):
            regions.extend(data["region_semantics"][:5])
        
        if "expert_instruction" in data:
            instruction = data["expert_instruction"]
            quoted = re.findall(r"['\"]([^'\"]+)['\"]", instruction)
            regions.extend(quoted[:3])
    
    except Exception as e:
        region_match = re.search(
            r'"region_semantics"\s*:\s*\[(.*?)\]',
            expert_output,
            re.DOTALL
        )
        
        if region_match:
            region_content = region_match.group(1)
            items = re.findall(r"['\"]([^'\"]+)['\"]", region_content)
            regions.extend(items[:8])
        else:
            quoted_items = re.findall(r"['\"]([a-zA-Z][a-zA-Z\s-]{3,30})['\"]", expert_output)
            json_keys = {'caption', 'region_semantics', 'defect_analysis', 'expert_instruction', 'noise', 'exposure', 'color'}
            filtered = [item for item in quoted_items if item.lower() not in json_keys]
            regions.extend(filtered[:8])
    
    unique_regions = []
    seen = set()
    
    for region in regions:
        region_clean = region.strip().lower()
        if region_clean and len(region_clean) > 2 and region_clean not in seen:
            unique_regions.append(region.strip())
            seen.add(region_clean)
            if len(unique_regions) >= 8:
                break
    
    if len(unique_regions) == 0:
        unique_regions = ["main objects", "dark regions", "bright areas"]
    
    return unique_regions


# (已移除 LLaVA 值域映射，先验直接使用 [0, 1] 范围，增大动态范围)
# 固定全局归一化边界（基于实测 raw heatmap 值域统计）
# 用固定边界代替 per-image min-max，保留图间差异
GLOBAL_HEATMAP_BOUNDS = {
    'visibility': (0.0, 0.22),
    'contrast':   (0.0, 0.20),
    'sharpness':  (0.0, 0.16),
}


def extract_global_prior(
    prompt_cam: PromptCAMQwen,
    image_path: str,
    verbose: bool = False
) -> float:
    """
    提取全局先验（标量）
    
    策略：对三个质量维度分别生成热图，用热图统计量聚合为缺陷严重度，
    通过 sigmoid 映射到 [0, 1] 范围。
    
    Returns:
        global_score: [0, 1] 质量评分（1=高质量，0=低质量）
    """
    dimension_severities = []
    
    for dim_name, dim_config in QUALITY_DIMENSIONS.items():
        heatmap, metadata = prompt_cam.extract_heatmap(
            image_path=image_path,
            target_words=dim_config['target_words'],
            prompt_template=f"<image> {dim_config['prompt']}",
            top_k_heads=4
        )
        
        h = heatmap.cpu().float().numpy().flatten()
        mean_val = h.mean()
        p90 = np.percentile(h, 90)
        p10 = np.percentile(h, 10)
        
        # 缺陷严重度：综合平均注意力 + 峰值注意力 + 空间对比度
        # mean 高 → 缺陷面积大；p90 高 → 峰值缺陷严重；(p90-p10) → 空间差异
        severity = mean_val * 0.4 + p90 * 0.4 + (p90 - p10) * 0.2
        dimension_severities.append(severity)
        
        if verbose:
            print(f"  {dim_name}: mean={mean_val:.4f}, p10={p10:.4f}, p90={p90:.4f}, severity={severity:.4f}")
    
    # 三个维度平均 → 综合缺陷严重度
    avg_severity = np.mean(dimension_severities)
    
    # 用 sigmoid 将 severity 映射到 [0, 1]，放大微小差异
    # 典型 severity 约 0.04-0.12，center=0.07
    center = 0.07
    scale = 25.0  # 放大因子
    quality_01 = 1.0 / (1.0 + np.exp(scale * (avg_severity - center)))
    # severity 低 → quality_01 高 → 质量好
    # severity=0.04 → quality≈0.68, severity=0.07 → 0.50, severity=0.10 → 0.32
    
    global_score = quality_01
    
    if verbose:
        print(f"  avg_severity={avg_severity:.4f} → quality_01={global_score:.4f}")
    
    return global_score


def extract_local_prior(
    prompt_cam: PromptCAMQwen,
    image_path: str,
    target_size: Tuple[int, int] = None,
    verbose: bool = False
) -> torch.Tensor:
    """
    提取局部先验（三通道空间图）
    
    策略：对三个质量维度分别生成热图，堆叠为 (1, 3, H, W)
    
    Args:
        target_size: 目标尺寸 (H, W)，如果为 None 则使用原图尺寸
    
    Returns:
        local_prior: (1, 3, H, W) 张量
            - channel 0: visibility
            - channel 1: contrast
            - channel 2: sharpness
    """
    if target_size is None:
        image = Image.open(image_path)
        target_size = (image.height, image.width)
    
    H, W = target_size
    local_maps = []
    dim_names = list(QUALITY_DIMENSIONS.keys())  # ['visibility', 'contrast', 'sharpness']
    
    for dim_name, dim_config in QUALITY_DIMENSIONS.items():
        heatmap, metadata = prompt_cam.extract_heatmap(
            image_path=image_path,
            target_words=dim_config['target_words'],
            prompt_template=f"<image> {dim_config['prompt']}",
            top_k_heads=4
        )
        
        heatmap_np = heatmap.cpu().float().numpy()
        
        # 上采样到目标尺寸
        resized = cv2.resize(heatmap_np, (W, H), interpolation=cv2.INTER_CUBIC)
        
        # 使用固定全局边界归一化到 [0, 1]（非 per-image min-max）
        # 保留图间差异：不同图片的 heatmap 峰值不同 → 归一化后值域不同
        clip_lo, clip_hi = GLOBAL_HEATMAP_BOUNDS[dim_name]
        r_min_orig, r_max_orig = resized.min(), resized.max()
        resized = np.clip(resized, clip_lo, clip_hi)
        normalized = (resized - clip_lo) / (clip_hi - clip_lo)  # 直接 [0, 1]
        
        local_maps.append(normalized)
        
        if verbose:
            print(f"  {dim_name}: raw [{r_min_orig:.4f}, {r_max_orig:.4f}] → clip [{clip_lo}, {clip_hi}] → [0,1] [{normalized.min():.4f}, {normalized.max():.4f}]")
    
    # 堆叠为 (3, H, W)
    local_prior = np.stack(local_maps, axis=0)
    
    # 转为 torch 并添加 batch 维度
    local_prior = torch.from_numpy(local_prior).float().unsqueeze(0)
    
    return local_prior


def process_dataset(
    input_dir: str,
    output_dir: str,
    model,
    processor,
    use_semantic_regions: bool = False,
    verbose: bool = True
):
    """
    批量处理数据集
    
    Args:
        input_dir: 输入目录（包含 low/ 子目录）
        output_dir: 输出目录（将创建 global_score/ 和 local_prior/）
        use_semantic_regions: 是否使用语义区域增强（实验性）
    """
    lr_dir = os.path.join(input_dir, 'low')
    global_out_dir = os.path.join(output_dir, 'global_score')
    local_out_dir = os.path.join(output_dir, 'local_prior')
    
    os.makedirs(global_out_dir, exist_ok=True)
    os.makedirs(local_out_dir, exist_ok=True)
    
    image_paths = fiFindByWildcard(os.path.join(lr_dir, '*.*'))
    
    if verbose:
        print(f"\n{'='*80}")
        print(f"Qwen-based Prior Extraction for GPP-LLIE")
        print(f"{'='*80}")
        print(f"输入目录: {input_dir}")
        print(f"输出目录: {output_dir}")
        print(f"图像数量: {len(image_paths)}")
        print(f"语义区域增强: {'启用' if use_semantic_regions else '禁用'}")
    
    # 初始化 PromptCAM
    prompt_cam = PromptCAMQwen(model, processor, verbose=False)
    
    for idx, image_path in enumerate(image_paths):
        img_name = Path(image_path).stem
        
        if verbose:
            print(f"\n[{idx+1}/{len(image_paths)}] 处理: {img_name}")
        
        # 提取全局先验
        global_score = extract_global_prior(prompt_cam, image_path, verbose=verbose)
        global_tensor = torch.tensor(global_score)
        global_path = os.path.join(global_out_dir, f"{img_name}.pt")
        torch.save(global_tensor, global_path)
        
        if verbose:
            print(f"  ✅ 全局先验: {global_score:.4f} → {global_path}")
        
        # 提取局部先验
        local_prior = extract_local_prior(prompt_cam, image_path, verbose=verbose)
        local_path = os.path.join(local_out_dir, f"{img_name}.pt")
        torch.save(local_prior, local_path)
        
        if verbose:
            print(f"  ✅ 局部先验: {local_prior.shape} → {local_path}")
    
    if verbose:
        print(f"\n{'='*80}")
        print(f"✅ 全部完成！")
        print(f"{'='*80}")
        print(f"全局先验: {global_out_dir}")
        print(f"局部先验: {local_out_dir}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Qwen-based Prior Extraction for GPP-LLIE')
    parser.add_argument('--input-dir', type=str, required=True,
                        help='输入目录（包含 low/ 子目录）')
    parser.add_argument('--output-dir', type=str, required=True,
                        help='输出目录（将创建 global_score/ 和 local_prior/）')
    parser.add_argument('--model-path', type=str, default=MODEL_ID,
                        help='Qwen 模型路径')
    parser.add_argument('--lora-path', type=str, default=LORA_PATH,
                        help='LoRA 权重路径（可选）')
    parser.add_argument('--use-semantic-regions', action='store_true',
                        help='使用语义区域增强（实验性）')
    parser.add_argument('--verbose', action='store_true', default=True,
                        help='详细输出')
    
    args = parser.parse_args()
    
    # 加载模型
    print("\n加载 Qwen 模型...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="eager"
    )
    
    if args.lora_path and os.path.exists(args.lora_path):
        model = PeftModel.from_pretrained(model, args.lora_path)
        print("✅ LoRA 已加载")
    
    processor = AutoProcessor.from_pretrained(args.model_path)
    print("✅ 模型加载完成")
    
    # 处理数据集
    process_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        model=model,
        processor=processor,
        use_semantic_regions=args.use_semantic_regions,
        verbose=args.verbose
    )


if __name__ == "__main__":
    main()
