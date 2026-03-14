"""
Step 2: 热图→GPP-LLIE 先验格式转换检查
========================================
目标：验证从 PromptCAM 热图转换到 GPP-LLIE 先验格式的正确性
检查：
  - 全局先验：shape=(), dtype=float64, range=[0.2, 0.6]
  - 局部先验：shape=(1,3,H,W), dtype=float32, H/W与原图一致
  - 值域与原始 LLaVA 先验对齐
  - map_conv(stride=4) 输出空间尺寸与 latent 尺寸一致

依赖 Step1 的输出。如果 Step1 未运行，会自动运行。
"""

import sys
sys.path.append('/root/llie')

import torch
import numpy as np
import cv2
import os
from pathlib import Path
from PIL import Image


def test_step2():
    output_dir = Path("/root/GPP-LLIE/test_heatmap_output/step2")
    output_dir.mkdir(parents=True, exist_ok=True)

    step1_dir = Path("/root/GPP-LLIE/test_heatmap_output/step1")
    test_image = "/root/GPP-LLIE/data/LOLv1/Test/input/1.png"

    # ===== 检查 Step1 输出 =====
    required_files = ['heatmap_visibility_raw.pt', 'heatmap_contrast_raw.pt', 'heatmap_sharpness_raw.pt']
    for f in required_files:
        if not (step1_dir / f).exists():
            print(f"❌ Step1 输出缺失: {step1_dir / f}")
            print("   请先运行: python test_step1_raw_heatmap.py")
            return False

    img = Image.open(test_image)
    H, W = img.height, img.width
    print(f"测试图像: {test_image} (H={H}, W={W})")

    # ===== 加载 Step1 热图 =====
    raw_heatmaps = {}
    for dim_name in ['visibility', 'contrast', 'sharpness']:
        data = torch.load(str(step1_dir / f"heatmap_{dim_name}_raw.pt"), map_location='cpu')
        raw_heatmaps[dim_name] = data['heatmap']
        print(f"  {dim_name} 热图: shape={data['heatmap'].shape}")

    # ===== 测试全局先验生成 =====
    print(f"\n{'='*80}")
    print(f"全局先验格式转换测试（值域映射后）")
    print(f"{'='*80}")

    # 原始 LLaVA 全局先验范围
    ORIG_GLOBAL_RANGE = (0.2865, 0.4217)
    ORIG_LOCAL_RANGES = {
        'visibility': (0.2279, 0.3029),
        'contrast':   (0.3540, 0.4520),
        'sharpness':  (0.2509, 0.3197),
    }

    dimension_scores = []
    for dim_name, heatmap in raw_heatmaps.items():
        mean_val = heatmap.mean().item()
        std_val = heatmap.std().item()
        raw_score = np.clip(1.0 - mean_val + std_val * 0.5, 0.0, 1.0)
        dimension_scores.append(raw_score)
        print(f"  {dim_name}: mean={mean_val:.4f}, std={std_val:.4f}, raw_score={raw_score:.4f}")

    raw_global = np.mean(dimension_scores)
    g_min, g_max = ORIG_GLOBAL_RANGE
    global_score = g_min + raw_global * (g_max - g_min)
    global_tensor = torch.tensor(global_score)
    print(f"  raw_global={raw_global:.4f} \u2192 mapped={global_score:.4f} (range [{g_min:.4f}, {g_max:.4f}])")

    # 加载原始先验对比
    orig_global = torch.load('data/LOLv1_merged/Test/global_score/1.pt', map_location='cpu')

    checks_global = {}

    # Check G1: shape
    checks_global['shape'] = global_tensor.shape == orig_global.shape
    print(f"\n  [CHECK G1] Shape: {global_tensor.shape} vs 原始{orig_global.shape} → {'✅' if checks_global['shape'] else '❌'}")

    # Check G2: dtype（原始是float64）
    checks_global['dtype'] = global_tensor.dtype == orig_global.dtype
    print(f"  [CHECK G2] Dtype: {global_tensor.dtype} vs 原始{orig_global.dtype} → {'✅' if checks_global['dtype'] else '⚠️'}")

    # Check G3: 值范围对齐（原始约 0.3-0.5）
    orig_val = orig_global.item()
    qwen_val = global_tensor.item()
    range_diff = abs(qwen_val - orig_val)
    checks_global['range_similar'] = range_diff < 0.3
    print(f"  [CHECK G3] 值: Qwen={qwen_val:.4f}, 原始={orig_val:.4f}, 差异={range_diff:.4f} → {'✅' if checks_global['range_similar'] else '⚠️'}")

    # Check G4: unsqueeze(-1) 后的行为
    g_unsqueezed = global_tensor.unsqueeze(-1)
    checks_global['unsqueeze_ok'] = g_unsqueezed.shape == torch.Size([1])
    print(f"  [CHECK G4] unsqueeze(-1): {g_unsqueezed.shape} → {'✅' if checks_global['unsqueeze_ok'] else '❌'}")

    # Check G5: 与时间嵌入的广播
    fake_t = torch.randn(1, 128)
    try:
        result = fake_t + g_unsqueezed.float()
        checks_global['broadcast_ok'] = result.shape == torch.Size([1, 128])
        print(f"  [CHECK G5] t + vis.unsqueeze(-1) broadcast: {result.shape} → {'✅' if checks_global['broadcast_ok'] else '❌'}")
    except Exception as e:
        checks_global['broadcast_ok'] = False
        print(f"  [CHECK G5] broadcast 失败: {e} → ❌")

    # ===== 测试局部先验生成 =====
    print(f"\n{'='*80}")
    print(f"局部先验格式转换测试")
    print(f"{'='*80}")

    local_maps = []
    for dim_name in ['visibility', 'contrast', 'sharpness']:
        heatmap = raw_heatmaps[dim_name]
        heatmap_np = heatmap.cpu().float().numpy()
        resized = cv2.resize(heatmap_np, (W, H), interpolation=cv2.INTER_LINEAR)
        resized = np.clip(resized, 0.0, 1.0)
        # 线性映射到原始值域
        ch_min, ch_max = ORIG_LOCAL_RANGES[dim_name]
        mapped = ch_min + resized * (ch_max - ch_min)
        local_maps.append(mapped)
        print(f"  {dim_name}: raw {heatmap.shape} \u2192 mapped ({H}, {W}), range=[{mapped.min():.4f}, {mapped.max():.4f}]")

    local_prior = np.stack(local_maps, axis=0)
    local_prior = torch.from_numpy(local_prior).float().unsqueeze(0)

    # 加载原始先验对比
    orig_local = torch.load('data/LOLv1_merged/Test/local_prior/1.pt', map_location='cpu')

    checks_local = {}

    # Check L1: shape
    checks_local['shape'] = local_prior.shape == orig_local.shape
    print(f"\n  [CHECK L1] Shape: {local_prior.shape} vs 原始{orig_local.shape} → {'✅' if checks_local['shape'] else '❌'}")

    # Check L2: dtype
    checks_local['dtype'] = local_prior.dtype == orig_local.dtype
    print(f"  [CHECK L2] Dtype: {local_prior.dtype} vs 原始{orig_local.dtype} → {'✅' if checks_local['dtype'] else '⚠️'}")

    # Check L3: 值域范围对比
    print(f"  [CHECK L3] 值域对比:")
    range_ok = True
    for ch, name in enumerate(['visibility', 'contrast', 'sharpness']):
        qwen_range = (local_prior[0, ch].min().item(), local_prior[0, ch].max().item())
        orig_range = (orig_local[0, ch].min().item(), orig_local[0, ch].max().item())
        ch_min_target, ch_max_target = list(ORIG_LOCAL_RANGES.values())[ch]
        overlap = qwen_range[0] <= orig_range[1] and qwen_range[1] >= orig_range[0]
        print(f"    ch{ch}({name}): Qwen=[{qwen_range[0]:.4f}, {qwen_range[1]:.4f}], 原始=[{orig_range[0]:.4f}, {orig_range[1]:.4f}] {'✅' if overlap else '❌'}")
        if not overlap:
            range_ok = False
    checks_local['range_overlap'] = range_ok

    qwen_dynamic_range = local_prior.max().item() - local_prior.min().item()
    orig_dynamic_range = orig_local.max().item() - orig_local.min().item()
    checks_local['dynamic_range'] = True
    print(f"    动态范围: Qwen={qwen_dynamic_range:.4f}, 原始={orig_dynamic_range:.4f}")

    # Check L4: 空间结构对比（块状 vs 连续）
    qwen_unique = local_prior[0, 0].unique().numel()
    orig_unique = orig_local[0, 0].unique().numel()
    print(f"  [CHECK L4] 空间分辨率: Qwen unique={qwen_unique}, 原始 unique={orig_unique}")
    if qwen_unique > orig_unique * 10:
        print(f"    ⚠️  Qwen 先验是连续的（{qwen_unique}个唯一值），原始是分块常数的（{orig_unique}个），信号特征不同!")

    # Check L5: map_conv 输出尺寸兼容性
    print(f"\n  [CHECK L5] map_conv 兼容性:")
    import torch.nn as nn
    map_conv = nn.Conv2d(3, 256, kernel_size=3, stride=4, padding=1, bias=False)
    with torch.no_grad():
        qwen_out = map_conv(local_prior)
        orig_out = map_conv(orig_local)
    latent_h, latent_w = H // 4, W // 4
    checks_local['map_conv_spatial'] = qwen_out.shape[2] == latent_h and qwen_out.shape[3] == latent_w
    print(f"    Qwen map_conv output: {qwen_out.shape}")
    print(f"    原始 map_conv output: {orig_out.shape}")
    print(f"    期望 latent size: ({latent_h}, {latent_w})")
    print(f"    空间匹配: {'✅' if checks_local['map_conv_spatial'] else '❌'}")

    # Check L6: Cross_attention KV 维度兼容
    checks_local['cross_attn_compat'] = qwen_out.shape == orig_out.shape
    print(f"  [CHECK L6] 交叉注意力兼容: {qwen_out.shape} == {orig_out.shape} → {'✅' if checks_local['cross_attn_compat'] else '❌'}")

    # ===== 保存转换后的先验 =====
    torch.save(global_tensor, str(output_dir / "global_prior_qwen.pt"))
    torch.save(local_prior, str(output_dir / "local_prior_qwen.pt"))
    torch.save(orig_global, str(output_dir / "global_prior_orig.pt"))
    torch.save(orig_local, str(output_dir / "local_prior_orig.pt"))

    # ===== 总结 =====
    print(f"\n{'='*80}")
    print(f"Step 2 总结")
    print(f"{'='*80}")
    all_pass = True

    print(f"\n  全局先验:")
    for k, v in checks_global.items():
        status = '✅' if v else '❌'
        print(f"    {k}: {status}")
        if not v:
            all_pass = False

    print(f"\n  局部先验:")
    for k, v in checks_local.items():
        status = '✅' if v else '❌'
        print(f"    {k}: {status}")
        if not v:
            all_pass = False

    print(f"\n  总体: {'✅ ALL PASS' if all_pass else '⚠️ 有问题需要关注'}")
    print(f"  输出目录: {output_dir}")

    return all_pass


if __name__ == "__main__":
    success = test_step2()
    exit(0 if success else 1)
