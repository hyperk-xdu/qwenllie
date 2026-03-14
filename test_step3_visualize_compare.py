"""
Step 3: 热图可视化对比（Qwen vs 原始 LLaVA）
==============================================
目标：并排可视化两种先验的空间结构差异
检查：
  - Qwen 热图是否定位到了有意义的区域（暗部/模糊/低对比度）
  - 原始 LLaVA 分块常数先验的空间结构
  - 两者在 map_conv 后的特征分布差异

依赖 Step2 的输出。
"""

import torch
import numpy as np
import cv2
import os
from pathlib import Path
from PIL import Image


def make_comparison_image(img_np, qwen_map, orig_map, title, save_path):
    """
    生成对比图：原图 | Qwen热图 | 原始LLaVA热图
    """
    H, W = img_np.shape[:2]

    # Qwen 热图上采样
    qwen_np = qwen_map.cpu().float().numpy()
    if qwen_np.shape != (H, W):
        qwen_np = cv2.resize(qwen_np, (W, H), interpolation=cv2.INTER_CUBIC)
    qwen_norm = (qwen_np - qwen_np.min()) / (qwen_np.max() - qwen_np.min() + 1e-8)
    qwen_color = cv2.applyColorMap((qwen_norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    qwen_overlay = cv2.addWeighted(img_np, 0.5, qwen_color, 0.5, 0)

    # 原始 LLaVA 热图
    orig_np = orig_map.cpu().float().numpy()
    orig_norm = (orig_np - orig_np.min()) / (orig_np.max() - orig_np.min() + 1e-8)
    orig_color = cv2.applyColorMap((orig_norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    orig_overlay = cv2.addWeighted(img_np, 0.5, orig_color, 0.5, 0)

    # 拼接
    gap = np.ones((H, 10, 3), dtype=np.uint8) * 255
    combined = np.hstack([img_np, gap, qwen_overlay, gap, orig_overlay])

    # 添加标题
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(combined, "Input", (10, 30), font, 1, (255, 255, 255), 2)
    cv2.putText(combined, f"Qwen ({title})", (W + 20, 30), font, 1, (255, 255, 255), 2)
    cv2.putText(combined, f"LLaVA ({title})", (2 * W + 30, 30), font, 1, (255, 255, 255), 2)

    cv2.imwrite(str(save_path), combined)


def test_step3():
    output_dir = Path("/root/GPP-LLIE/test_heatmap_output/step3")
    output_dir.mkdir(parents=True, exist_ok=True)

    step2_dir = Path("/root/GPP-LLIE/test_heatmap_output/step2")
    step1_dir = Path("/root/GPP-LLIE/test_heatmap_output/step1")
    test_image = "/root/GPP-LLIE/data/LOLv1/Test/input/1.png"

    # 检查依赖
    if not (step2_dir / "local_prior_qwen.pt").exists():
        print("❌ Step2 输出缺失，请先运行 test_step2_format_convert.py")
        return False

    # 加载数据
    img = Image.open(test_image)
    img_np = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    H, W = img.height, img.width

    qwen_local = torch.load(str(step2_dir / "local_prior_qwen.pt"), map_location='cpu')
    orig_local = torch.load(str(step2_dir / "local_prior_orig.pt"), map_location='cpu')
    qwen_global = torch.load(str(step2_dir / "global_prior_qwen.pt"), map_location='cpu')
    orig_global = torch.load(str(step2_dir / "global_prior_orig.pt"), map_location='cpu')

    print(f"测试图像: {test_image} (H={H}, W={W})")
    print(f"全局先验: Qwen={qwen_global.item():.4f}, 原始={orig_global.item():.4f}")

    # ===== 1. 三通道逐一可视化对比 =====
    print(f"\n{'='*80}")
    print(f"1. 三通道逐一可视化对比")
    print(f"{'='*80}")

    channel_names = ['visibility', 'contrast', 'sharpness']
    for ch, name in enumerate(channel_names):
        qwen_ch = qwen_local[0, ch]  # (H, W)
        orig_ch = orig_local[0, ch]  # (H, W)

        save_path = output_dir / f"compare_ch{ch}_{name}.png"
        make_comparison_image(img_np, qwen_ch, orig_ch, name, save_path)
        print(f"  ch{ch} ({name}): 保存到 {save_path}")

        # 统计对比
        print(f"    Qwen: range=[{qwen_ch.min():.4f}, {qwen_ch.max():.4f}], mean={qwen_ch.mean():.4f}, std={qwen_ch.std():.4f}")
        print(f"    原始:  range=[{orig_ch.min():.4f}, {orig_ch.max():.4f}], mean={orig_ch.mean():.4f}, std={orig_ch.std():.4f}")

    # ===== 2. map_conv 后特征对比 =====
    print(f"\n{'='*80}")
    print(f"2. map_conv 后特征分布对比")
    print(f"{'='*80}")

    import torch.nn as nn
    # 使用随机初始化的 map_conv（只关注分布特性）
    map_conv = nn.Conv2d(3, 256, kernel_size=3, stride=4, padding=1, bias=False)
    with torch.no_grad():
        qwen_feat = map_conv(qwen_local)  # (1, 256, H/4, W/4)
        orig_feat = map_conv(orig_local)

    print(f"  Qwen map_conv output: shape={qwen_feat.shape}")
    print(f"    mean={qwen_feat.mean():.6f}, std={qwen_feat.std():.6f}")
    print(f"    range=[{qwen_feat.min():.6f}, {qwen_feat.max():.6f}]")

    print(f"  原始 map_conv output: shape={orig_feat.shape}")
    print(f"    mean={orig_feat.mean():.6f}, std={orig_feat.std():.6f}")
    print(f"    range=[{orig_feat.min():.6f}, {orig_feat.max():.6f}]")

    # 标准差比值
    std_ratio = qwen_feat.std().item() / (orig_feat.std().item() + 1e-8)
    print(f"\n  std比值 (Qwen/原始): {std_ratio:.2f}")
    if std_ratio > 3.0:
        print(f"  ⚠️  Qwen 特征分布显著更广（{std_ratio:.1f}倍），建议对 Qwen 先验做值域压缩!")
    elif std_ratio < 0.3:
        print(f"  ⚠️  Qwen 特征分布显著更窄（{std_ratio:.1f}倍），信号可能太弱!")

    # ===== 3. 全局先验值对比表 =====
    print(f"\n{'='*80}")
    print(f"3. 全局先验值对比")
    print(f"{'='*80}")

    # 检查多张图
    global_dir_orig = Path("data/LOLv1_merged/Test/global_score")
    if global_dir_orig.exists():
        orig_values = []
        for pt_file in sorted(global_dir_orig.glob("*.pt")):
            v = torch.load(str(pt_file), map_location='cpu').item()
            orig_values.append(v)
        print(f"  原始全局先验统计 ({len(orig_values)} 张):")
        print(f"    min={min(orig_values):.4f}, max={max(orig_values):.4f}, mean={np.mean(orig_values):.4f}, std={np.std(orig_values):.4f}")
        print(f"  Qwen 全局先验 (当前1张): {qwen_global.item():.4f}")
        print(f"  建议: Qwen 全局先验应在 [{min(orig_values):.2f}, {max(orig_values):.2f}] 范围内")

    # ===== 4. 信号特征差异总结 =====
    print(f"\n{'='*80}")
    print(f"4. 信号特征差异总结与建议")
    print(f"{'='*80}")

    print(f"""
  ┌─────────────────┬──────────────────┬──────────────────┐
  │ 特性            │ 原始 LLaVA       │ Qwen 注意力      │
  ├─────────────────┼──────────────────┼──────────────────┤
  │ 空间结构        │ 8×8 分块常数     │ 连续平滑         │
  │ 值域范围        │ ~[0.23, 0.45]    │ ~[0, 1]          │
  │ 动态范围        │ ~0.07            │ ~1.0             │
  │ unique值数      │ ~50              │ ~数万            │
  │ 语义            │ VLM logit质量分  │ 注意力权重       │
  └─────────────────┴──────────────────┴──────────────────┘

  ⚠️  关键问题: DiT 训练时见过的局部先验是窄范围分块常数图。
     直接使用 [0,1] 连续热图可能导致:
     1. map_conv 输出特征幅值过大
     2. 交叉注意力权重分布异常
     3. 推理结果退化

  建议修正方案:
     A. 值域压缩: 将 Qwen 热图映射到原始先验的值域范围
     B. 分块平均: 将连续热图下采样为 8×8 分块常数，模拟原始结构
     C. 两者结合: 先分块再压缩
""")

    print(f"  输出目录: {output_dir}")
    return True


if __name__ == "__main__":
    test_step3()
