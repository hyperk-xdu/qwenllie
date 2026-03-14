"""
Step 4: DiT 输入维度兼容性干跑验证
====================================
目标：不做扩散采样，只验证 Qwen 先验能否通过 DiT 的一次前向传播
检查：
  - global_prior 加到时间嵌入是否正常
  - local_prior 经过 map_conv → cross_attention 是否正常
  - 输入输出维度是否匹配
  - 无 NaN / Inf

依赖 Step2 的输出 + GPP-LLIE 模型权重
"""

import torch
import numpy as np
import os
import sys
from pathlib import Path


def test_step4():
    output_dir = Path("/root/GPP-LLIE/test_heatmap_output/step4")
    output_dir.mkdir(parents=True, exist_ok=True)

    step2_dir = Path("/root/GPP-LLIE/test_heatmap_output/step2")
    test_image = "/root/GPP-LLIE/data/LOLv1/Test/input/1.png"

    # 检查依赖
    if not (step2_dir / "local_prior_qwen.pt").exists():
        print("❌ Step2 输出缺失，请先运行 test_step2_format_convert.py")
        return False

    if not os.path.exists("weights/weight_lol.pth"):
        print("❌ 模型权重缺失: weights/weight_lol.pth")
        return False

    device = torch.device('cuda:0')

    # ===== 加载先验 =====
    qwen_global = torch.load(str(step2_dir / "global_prior_qwen.pt"), map_location=device)
    qwen_local = torch.load(str(step2_dir / "local_prior_qwen.pt"), map_location=device)
    orig_global = torch.load(str(step2_dir / "global_prior_orig.pt"), map_location=device)
    orig_local = torch.load(str(step2_dir / "local_prior_orig.pt"), map_location=device)

    print(f"Qwen 全局先验: shape={qwen_global.shape}, val={qwen_global.item():.4f}")
    print(f"Qwen 局部先验: shape={qwen_local.shape}")
    print(f"原始 全局先验: shape={orig_global.shape}, val={orig_global.item():.4f}")
    print(f"原始 局部先验: shape={orig_local.shape}")

    # ===== 加载 DiT 模型 =====
    print(f"\n{'='*80}")
    print(f"加载 DiT 模型")
    print(f"{'='*80}")

    from model_incontext_revise import DiT_incontext_revise

    state_dict = torch.load('weights/weight_lol.pth', map_location=device)
    model = DiT_incontext_revise()
    model.load_state_dict(state_dict['dit'], strict=True)
    model = model.to(device)
    model.eval()
    print("  ✅ DiT 模型加载完成")

    # ===== 构造输入 =====
    H, W = qwen_local.shape[2], qwen_local.shape[3]
    latent_h, latent_w = H // 4, W // 4

    # 模拟扩散过程的输入
    x = torch.randn(1, 3, latent_h, latent_w, device=device)  # 噪声
    t = torch.tensor([500], device=device)  # 中间时间步
    y = torch.randn(1, 3, latent_h, latent_w, device=device)  # 条件特征（模拟）

    print(f"\n模拟输入:")
    print(f"  x (噪声): {x.shape}")
    print(f"  t (时间步): {t.shape}, val={t.item()}")
    print(f"  y (条件): {y.shape}")

    # ===== 测试 A: 原始先验干跑 =====
    print(f"\n{'='*80}")
    print(f"测试 A: 原始 LLaVA 先验干跑")
    print(f"{'='*80}")

    try:
        with torch.no_grad():
            out_orig = model(x, t, y=y, vis=orig_global, q_map=orig_local)
        has_nan_orig = torch.isnan(out_orig).any().item()
        has_inf_orig = torch.isinf(out_orig).any().item()
        print(f"  ✅ 前向传播成功")
        print(f"  输出: shape={out_orig.shape}")
        print(f"  输出范围: [{out_orig.min():.4f}, {out_orig.max():.4f}]")
        print(f"  输出 mean={out_orig.mean():.4f}, std={out_orig.std():.4f}")
        print(f"  NaN: {'❌ 有!' if has_nan_orig else '✅ 无'}")
        print(f"  Inf: {'❌ 有!' if has_inf_orig else '✅ 无'}")
        test_a_pass = not has_nan_orig and not has_inf_orig
    except Exception as e:
        print(f"  ❌ 前向传播失败: {e}")
        test_a_pass = False

    # ===== 测试 B: Qwen 先验干跑 =====
    print(f"\n{'='*80}")
    print(f"测试 B: Qwen 先验干跑（原始值域）")
    print(f"{'='*80}")

    try:
        with torch.no_grad():
            out_qwen = model(x, t, y=y, vis=qwen_global, q_map=qwen_local)
        has_nan_qwen = torch.isnan(out_qwen).any().item()
        has_inf_qwen = torch.isinf(out_qwen).any().item()
        print(f"  ✅ 前向传播成功")
        print(f"  输出: shape={out_qwen.shape}")
        print(f"  输出范围: [{out_qwen.min():.4f}, {out_qwen.max():.4f}]")
        print(f"  输出 mean={out_qwen.mean():.4f}, std={out_qwen.std():.4f}")
        print(f"  NaN: {'❌ 有!' if has_nan_qwen else '✅ 无'}")
        print(f"  Inf: {'❌ 有!' if has_inf_qwen else '✅ 无'}")
        test_b_pass = not has_nan_qwen and not has_inf_qwen
    except Exception as e:
        print(f"  ❌ 前向传播失败: {e}")
        import traceback
        traceback.print_exc()
        test_b_pass = False

    # ===== 测试 C: 值域压缩后的 Qwen 先验干跑 =====
    print(f"\n{'='*80}")
    print(f"测试 C: Qwen 先验干跑（值域压缩到原始范围）")
    print(f"{'='*80}")

    # 值域压缩：将 [0,1] 映射到原始先验的值域
    orig_min = orig_local.min().item()
    orig_max = orig_local.max().item()
    qwen_local_compressed = qwen_local * (orig_max - orig_min) + orig_min
    # 全局先验也压缩
    orig_g_val = orig_global.item()
    qwen_global_compressed = torch.tensor(orig_g_val, dtype=qwen_global.dtype, device=device)  # 直接用原始范围

    print(f"  压缩后局部先验: range=[{qwen_local_compressed.min():.4f}, {qwen_local_compressed.max():.4f}]")
    print(f"  原始局部先验:   range=[{orig_local.min():.4f}, {orig_local.max():.4f}]")

    try:
        with torch.no_grad():
            out_compressed = model(x, t, y=y, vis=qwen_global_compressed, q_map=qwen_local_compressed)
        has_nan_comp = torch.isnan(out_compressed).any().item()
        has_inf_comp = torch.isinf(out_compressed).any().item()
        print(f"  ✅ 前向传播成功")
        print(f"  输出: shape={out_compressed.shape}")
        print(f"  输出范围: [{out_compressed.min():.4f}, {out_compressed.max():.4f}]")
        print(f"  输出 mean={out_compressed.mean():.4f}, std={out_compressed.std():.4f}")
        print(f"  NaN: {'❌ 有!' if has_nan_comp else '✅ 无'}")
        print(f"  Inf: {'❌ 有!' if has_inf_comp else '✅ 无'}")
        test_c_pass = not has_nan_comp and not has_inf_comp
    except Exception as e:
        print(f"  ❌ 前向传播失败: {e}")
        test_c_pass = False

    # ===== 输出差异对比 =====
    if test_a_pass and test_b_pass:
        print(f"\n{'='*80}")
        print(f"输出差异对比")
        print(f"{'='*80}")

        diff_ab = ((out_orig - out_qwen) ** 2).mean().sqrt().item()
        print(f"  原始 vs Qwen(原始值域): RMSE={diff_ab:.4f}")

        if test_c_pass:
            diff_ac = ((out_orig - out_compressed) ** 2).mean().sqrt().item()
            print(f"  原始 vs Qwen(压缩值域): RMSE={diff_ac:.4f}")

            if diff_ac < diff_ab:
                print(f"  ✅ 值域压缩减少了输出差异 ({diff_ab:.4f} → {diff_ac:.4f})")
            else:
                print(f"  ⚠️  值域压缩未改善输出差异")

    # ===== 总结 =====
    print(f"\n{'='*80}")
    print(f"Step 4 总结")
    print(f"{'='*80}")
    print(f"  测试A (原始先验): {'✅ PASS' if test_a_pass else '❌ FAIL'}")
    print(f"  测试B (Qwen原始值域): {'✅ PASS' if test_b_pass else '❌ FAIL'}")
    print(f"  测试C (Qwen压缩值域): {'✅ PASS' if test_c_pass else '❌ FAIL'}")
    print(f"  输出目录: {output_dir}")

    all_pass = test_a_pass and test_b_pass and test_c_pass
    print(f"\n  总体: {'✅ ALL PASS' if all_pass else '⚠️ 有问题需要关注'}")

    if all_pass:
        print(f"\n  下一步建议:")
        print(f"  1. 检查 step3 输出的可视化图片，确认 Qwen 热图质量")
        print(f"  2. 根据值域压缩效果决定是否需要调整先验生成逻辑")
        print(f"  3. 如果一切正常，可以进入完整扩散推理测试")

    return all_pass


if __name__ == "__main__":
    success = test_step4()
    exit(0 if success else 1)
