"""
Step 1: PromptCAM 原始热图输出检查
===================================
目标：验证 PromptCAM 四阶段流程是否正常工作
检查：
  - 注意力矩阵形状 [B, heads, seq, seq]
  - 视觉token定位是否正确
  - Grid尺寸推断是否合理
  - 热图形状、值域、空间结构
  - 三个质量维度热图是否有区分度

不加载任何 GPP-LLIE 模型，纯粹测试热图生成。
"""

import sys
sys.path.append('/root/llie')

import torch
import numpy as np
import cv2
import os
from pathlib import Path
from PIL import Image

# 质量维度定义（与 extract_qwen_priors.py 一致）
QUALITY_DIMENSIONS = {
    'visibility': {
        'prompt': "Where are the dark and underexposed regions in this image? Point to areas with poor visibility.",
        'target_words': ['dark', 'underexposed', 'shadows', 'dim'],
    },
    'contrast': {
        'prompt': "Where are the low-contrast and flat regions in this image? Point to areas lacking contrast.",
        'target_words': ['flat', 'low-contrast', 'washed', 'dull'],
    },
    'sharpness': {
        'prompt': "Where are the blurry and soft regions in this image? Point to areas lacking sharpness.",
        'target_words': ['blurry', 'soft', 'unfocused', 'fuzzy'],
    }
}


def test_step1():
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    from peft import PeftModel
    from prompt_cam_qwen import PromptCAMQwen

    MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
    LORA_PATH = "/root/LLaMA-Factory/saves/Qwen2.5-VL-7B-Instruct/lora/train_2026-02-27-07-02-43"

    output_dir = Path("/root/GPP-LLIE/test_heatmap_output/step1")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 测试图像：使用 LOLv1 测试集第1张
    test_image = "/root/GPP-LLIE/data/LOLv1/Test/input/1.png"
    if not os.path.exists(test_image):
        print(f"❌ 测试图像不存在: {test_image}")
        return False

    img = Image.open(test_image)
    print(f"测试图像: {test_image}")
    print(f"图像尺寸: {img.size} (WxH), 即 H={img.height}, W={img.width}")

    # ===== 加载模型 =====
    print("\n[1] 加载 Qwen 模型...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="eager"
    )
    if os.path.exists(LORA_PATH):
        model = PeftModel.from_pretrained(model, LORA_PATH)
        print("  ✅ LoRA 已加载")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    print("  ✅ 模型加载完成")

    prompt_cam = PromptCAMQwen(model, processor, verbose=True)

    # ===== 逐维度测试 =====
    all_results = {}
    all_pass = True

    for dim_name, dim_config in QUALITY_DIMENSIONS.items():
        print(f"\n{'='*80}")
        print(f"测试维度: {dim_name}")
        print(f"{'='*80}")
        print(f"  Prompt: {dim_config['prompt']}")
        print(f"  Target words: {dim_config['target_words']}")

        heatmap, metadata = prompt_cam.extract_heatmap(
            image_path=test_image,
            target_words=dim_config['target_words'],
            prompt_template=f"<image> {dim_config['prompt']}",
            top_k_heads=4
        )

        # ===== 检查项 =====
        checks = {}

        # Check 1: 热图形状
        checks['shape_2d'] = heatmap.dim() == 2
        print(f"\n  [CHECK] 热图形状: {heatmap.shape} → {'✅' if checks['shape_2d'] else '❌'} (期望2D)")

        # Check 2: Grid 尺寸合理性
        grid_h, grid_w = metadata['grid_size']
        aspect_ratio = grid_w / grid_h if grid_h > 0 else 0
        img_aspect = img.width / img.height
        checks['grid_reasonable'] = grid_h > 1 and grid_w > 1 and 0.3 < aspect_ratio / img_aspect < 3.0
        print(f"  [CHECK] Grid: {grid_h}x{grid_w} (比例={aspect_ratio:.2f}, 图像比例={img_aspect:.2f}) → {'✅' if checks['grid_reasonable'] else '❌'}")

        # Check 3: 值域在 [0, 1]
        hmin, hmax = heatmap.min().item(), heatmap.max().item()
        checks['range_01'] = hmin >= -0.01 and hmax <= 1.01
        print(f"  [CHECK] 值域: [{hmin:.4f}, {hmax:.4f}] → {'✅' if checks['range_01'] else '❌'} (期望[0,1])")

        # Check 4: 非退化（不是全0或全同值）
        std_val = heatmap.std().item()
        checks['non_degenerate'] = std_val > 0.01
        print(f"  [CHECK] 标准差: {std_val:.6f} → {'✅' if checks['non_degenerate'] else '❌'} (期望>0.01)")

        # Check 5: 稀疏度
        sparsity = metadata['sparsity_ratio']
        checks['sparsity_ok'] = sparsity > 0.3
        print(f"  [CHECK] 稀疏度: {sparsity:.2%} → {'✅' if checks['sparsity_ok'] else '⚠️'} (期望>30%)")

        # Check 6: target_words 匹配情况
        stage_two = metadata['stage_two']
        n_targets_found = len(stage_two.target_token_indices)
        checks['targets_found'] = n_targets_found > 0
        print(f"  [CHECK] 匹配到的target token: {n_targets_found} → {'✅' if checks['targets_found'] else '❌'}")

        # 保存热图可视化
        heatmap_np = heatmap.cpu().float().numpy()
        normalized = (heatmap_np - heatmap_np.min()) / (heatmap_np.max() - heatmap_np.min() + 1e-8)
        upsampled = cv2.resize(normalized, (img.width, img.height), interpolation=cv2.INTER_CUBIC)
        heatmap_colored = cv2.applyColorMap((upsampled * 255).astype(np.uint8), cv2.COLORMAP_JET)
        image_np = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        overlay = cv2.addWeighted(image_np, 0.5, heatmap_colored, 0.5, 0)

        vis_path = output_dir / f"heatmap_{dim_name}.png"
        cv2.imwrite(str(vis_path), overlay)
        print(f"  [VIS] 热图已保存: {vis_path}")

        # 保存原始热图数据
        raw_path = output_dir / f"heatmap_{dim_name}_raw.pt"
        torch.save({
            'heatmap': heatmap.cpu(),
            'grid_size': metadata['grid_size'],
            'sparsity': sparsity,
            'target_indices': stage_two.target_token_indices,
            'visual_range': (stage_two.visual_token_start, stage_two.visual_token_end),
            'checks': checks,
        }, str(raw_path))

        dim_pass = all(checks.values())
        all_results[dim_name] = checks
        if not dim_pass:
            all_pass = False

    # ===== 跨维度对比 =====
    print(f"\n{'='*80}")
    print(f"跨维度差异分析")
    print(f"{'='*80}")

    heatmaps = {}
    for dim_name in QUALITY_DIMENSIONS:
        raw = torch.load(str(output_dir / f"heatmap_{dim_name}_raw.pt"), map_location='cpu')
        heatmaps[dim_name] = raw['heatmap']

    dim_names = list(heatmaps.keys())
    for i, n1 in enumerate(dim_names):
        for n2 in dim_names[i+1:]:
            h1 = heatmaps[n1].float()
            h2 = heatmaps[n2].float()
            # 如果形状不同，resize到相同大小
            if h1.shape != h2.shape:
                h2_np = cv2.resize(h2.numpy(), (h1.shape[1], h1.shape[0]))
                h2 = torch.from_numpy(h2_np)
            cos_sim = torch.nn.functional.cosine_similarity(h1.flatten().unsqueeze(0), h2.flatten().unsqueeze(0)).item()
            mse = ((h1 - h2) ** 2).mean().item()
            print(f"  {n1} vs {n2}: cosine_sim={cos_sim:.4f}, MSE={mse:.6f}")
            if cos_sim > 0.95:
                print(f"    ⚠️  两个维度高度相似，可能缺乏区分度!")

    # ===== 总结 =====
    print(f"\n{'='*80}")
    print(f"Step 1 总结")
    print(f"{'='*80}")
    for dim_name, checks in all_results.items():
        status = '✅ PASS' if all(checks.values()) else '❌ FAIL'
        failed = [k for k, v in checks.items() if not v]
        print(f"  {dim_name}: {status}" + (f" (失败: {failed})" if failed else ""))
    print(f"\n  总体: {'✅ ALL PASS' if all_pass else '❌ HAS FAILURES'}")
    print(f"  输出目录: {output_dir}")

    return all_pass


if __name__ == "__main__":
    success = test_step1()
    exit(0 if success else 1)
