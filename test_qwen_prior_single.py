"""
测试单张图像的 Qwen 先验提取
验证格式是否与 GPP-LLIE 兼容
"""

import sys
sys.path.append('/root/llie')

import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from peft import PeftModel
import os
from pathlib import Path

from extract_qwen_priors import (
    extract_global_prior,
    extract_local_prior,
    MODEL_ID,
    LORA_PATH
)
from prompt_cam_qwen import PromptCAMQwen


def main():
    print("=" * 80)
    print("测试 Qwen 先验提取（单张图像）")
    print("=" * 80)
    
    # 1. 加载模型
    print("\n[1/4] 加载模型...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="eager"
    )
    
    if os.path.exists(LORA_PATH):
        model = PeftModel.from_pretrained(model, LORA_PATH)
        print("   ✅ LoRA 已加载")
    
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    print("   ✅ 模型加载完成")
    
    # 2. 准备测试图像
    print("\n[2/4] 准备测试图像...")
    test_image = "/root/GPP-LLIE/data/LOLv1/Test/input/1.png"
    
    if not os.path.exists(test_image):
        print(f"   ⚠️  测试图像不存在: {test_image}")
        test_image = "/root/llie/data/LOL-v1/our485/low/22.png"
    
    print(f"   ✅ 测试图像: {test_image}")
    
    # 3. 提取全局先验
    print("\n[3/4] 提取全局先验...")
    prompt_cam = PromptCAMQwen(model, processor, verbose=False)
    
    global_score = extract_global_prior(prompt_cam, test_image, verbose=True)
    print(f"\n   全局先验结果:")
    print(f"   - 类型: {type(global_score)}")
    print(f"   - 值: {global_score:.4f}")
    print(f"   - 范围: [0, 1] ✓" if 0 <= global_score <= 1 else f"   - 范围: 异常 ✗")
    
    # 转为 torch tensor（与 GPP-LLIE 格式一致）
    global_tensor = torch.tensor(global_score)
    print(f"   - Torch shape: {global_tensor.shape}")
    print(f"   - 期望 shape: torch.Size([]) {'✓' if global_tensor.shape == torch.Size([]) else '✗'}")
    
    # 4. 提取局部先验
    print("\n[4/4] 提取局部先验...")
    from PIL import Image
    image = Image.open(test_image)
    target_size = (image.height, image.width)
    
    local_prior = extract_local_prior(prompt_cam, test_image, target_size, verbose=True)
    print(f"\n   局部先验结果:")
    print(f"   - 类型: {type(local_prior)}")
    print(f"   - Shape: {local_prior.shape}")
    print(f"   - 期望 shape: (1, 3, H, W) {'✓' if local_prior.dim() == 4 and local_prior.shape[1] == 3 else '✗'}")
    print(f"   - 数据类型: {local_prior.dtype}")
    print(f"   - 值范围: [{local_prior.min():.4f}, {local_prior.max():.4f}]")
    print(f"   - 期望范围: [0, 1] {'✓' if local_prior.min() >= 0 and local_prior.max() <= 1 else '✗'}")
    
    # 5. 保存测试
    print("\n[5/5] 保存测试...")
    output_dir = Path("/root/GPP-LLIE/qwen_prior_test")
    output_dir.mkdir(exist_ok=True)
    
    global_path = output_dir / "test_global.pt"
    local_path = output_dir / "test_local.pt"
    
    torch.save(global_tensor, global_path)
    torch.save(local_prior, local_path)
    
    print(f"   ✅ 全局先验: {global_path}")
    print(f"   ✅ 局部先验: {local_path}")
    
    # 6. 加载验证
    print("\n[6/6] 加载验证...")
    loaded_global = torch.load(global_path, map_location='cpu')
    loaded_local = torch.load(local_path, map_location='cpu')
    
    print(f"   全局先验:")
    print(f"   - Shape: {loaded_global.shape}")
    print(f"   - Value: {loaded_global.item():.4f}")
    
    print(f"   局部先验:")
    print(f"   - Shape: {loaded_local.shape}")
    print(f"   - Range: [{loaded_local.min():.4f}, {loaded_local.max():.4f}]")
    
    # 7. 与原始 GPP-LLIE 先验对比
    print("\n[7/7] 与原始先验格式对比...")
    original_global_path = "/root/GPP-LLIE/data/LOLv1_global_local_priors/Test/global_score/1.pt"
    original_local_path = "/root/GPP-LLIE/data/LOLv1_global_local_priors/Test/local_prior/1.pt"
    
    if os.path.exists(original_global_path):
        orig_global = torch.load(original_global_path, map_location='cpu')
        print(f"\n   原始全局先验:")
        print(f"   - Shape: {orig_global.shape}")
        print(f"   - Value: {orig_global.item():.4f}")
        print(f"\n   Qwen 全局先验:")
        print(f"   - Shape: {loaded_global.shape}")
        print(f"   - Value: {loaded_global.item():.4f}")
        print(f"\n   格式兼容: {'✓' if orig_global.shape == loaded_global.shape else '✗'}")
    
    if os.path.exists(original_local_path):
        orig_local = torch.load(original_local_path, map_location='cpu')
        print(f"\n   原始局部先验:")
        print(f"   - Shape: {orig_local.shape}")
        print(f"   - Range: [{orig_local.min():.4f}, {orig_local.max():.4f}]")
        print(f"\n   Qwen 局部先验:")
        print(f"   - Shape: {loaded_local.shape}")
        print(f"   - Range: [{loaded_local.min():.4f}, {loaded_local.max():.4f}]")
        print(f"\n   格式兼容: {'✓' if orig_local.shape == loaded_local.shape else '✗'}")
    
    print("\n" + "=" * 80)
    print("✅ 测试完成！")
    print("=" * 80)
    print("\n如果所有检查都通过 ✓，则可以运行完整批处理:")
    print("  bash run_qwen_prior_extraction.sh")


if __name__ == "__main__":
    main()
