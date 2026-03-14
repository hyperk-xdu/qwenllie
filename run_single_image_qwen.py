"""
单张图片 Qwen 先验提取（py312 环境运行）
保存 global_score 和 local_prior 为 .pt 文件
"""
import sys
sys.path.append('/root/llie')

import torch
import os
import argparse
from pathlib import Path
from PIL import Image

from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from peft import PeftModel
from prompt_cam_qwen import PromptCAMQwen
from extract_qwen_priors import (
    extract_global_prior, extract_local_prior,
    MODEL_ID, LORA_PATH
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=str, default='data/LOLv1/Test/input/1.png')
    parser.add_argument('--output-dir', type=str, default='data/qwen_single_test')
    args = parser.parse_args()

    image_path = args.image
    output_dir = Path(args.output_dir)
    img_name = Path(image_path).stem

    (output_dir / 'global_score').mkdir(parents=True, exist_ok=True)
    (output_dir / 'local_prior').mkdir(parents=True, exist_ok=True)

    print(f"图像: {image_path}")
    img = Image.open(image_path)
    print(f"尺寸: {img.width}x{img.height}")

    # 加载模型
    print("\n加载 Qwen 模型...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16,
        device_map={"": "cuda:0"}, attn_implementation="eager"
    )
    if os.path.exists(LORA_PATH):
        model = PeftModel.from_pretrained(model, LORA_PATH)
        print("  LoRA 已加载")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    print("  模型就绪")

    prompt_cam = PromptCAMQwen(model, processor, verbose=False)

    # 提取先验
    print("\n提取全局先验...")
    global_score = extract_global_prior(prompt_cam, image_path, verbose=True)
    global_tensor = torch.tensor(global_score)
    torch.save(global_tensor, str(output_dir / 'global_score' / f'{img_name}.pt'))
    print(f"  全局先验: {global_score:.4f}")

    print("\n提取局部先验...")
    local_prior = extract_local_prior(prompt_cam, image_path, verbose=True)
    torch.save(local_prior, str(output_dir / 'local_prior' / f'{img_name}.pt'))
    print(f"  局部先验: {local_prior.shape}")

    print(f"\n保存到: {output_dir}")
    print("下一步: conda activate gppllie && python run_single_image_dit.py")


if __name__ == "__main__":
    main()
