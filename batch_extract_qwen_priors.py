"""
批量提取 Qwen 先验（训练集 + 测试集）
带断点续传：跳过已处理的图片
"""
import sys
sys.path.append('/root/llie')

import torch
import os
import time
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
    parser.add_argument('--input-dir', type=str, default='data/LOLv1/Train/input')
    parser.add_argument('--output-dir', type=str, default='data/LOLv1_qwen_priors/Train')
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    (output_dir / 'global_score').mkdir(parents=True, exist_ok=True)
    (output_dir / 'local_prior').mkdir(parents=True, exist_ok=True)

    # 收集所有图片
    images = sorted([f for f in os.listdir(input_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
    total = len(images)
    print(f"总图片数: {total}")

    # 检查已完成的
    done = set()
    for f in os.listdir(output_dir / 'global_score'):
        if f.endswith('.pt'):
            stem = Path(f).stem
            if (output_dir / 'local_prior' / f).exists():
                done.add(stem)
    
    remaining = [f for f in images if Path(f).stem not in done]
    print(f"已完成: {len(done)}, 剩余: {len(remaining)}")

    if len(remaining) == 0:
        print("全部已完成!")
        return

    # 加载模型
    print("\n加载 Qwen 模型...")
    t0 = time.time()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16,
        device_map={"": "cuda:0"}, attn_implementation="eager"
    )
    if os.path.exists(LORA_PATH):
        model = PeftModel.from_pretrained(model, LORA_PATH)
        print("  LoRA 已加载")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    prompt_cam = PromptCAMQwen(model, processor, verbose=False)
    print(f"  模型加载耗时: {time.time()-t0:.1f}s")

    # 批量处理
    t_start = time.time()
    for i, img_name in enumerate(remaining):
        stem = Path(img_name).stem
        img_path = str(input_dir / img_name)
        
        try:
            # 全局先验
            g = extract_global_prior(prompt_cam, img_path, verbose=False)
            torch.save(torch.tensor(g), str(output_dir / 'global_score' / f'{stem}.pt'))
            
            # 局部先验
            l = extract_local_prior(prompt_cam, img_path, verbose=False)
            torch.save(l, str(output_dir / 'local_prior' / f'{stem}.pt'))
            
            elapsed = time.time() - t_start
            speed = (i + 1) / elapsed
            eta = (len(remaining) - i - 1) / speed if speed > 0 else 0
            
            print(f"[{len(done)+i+1}/{total}] {img_name}: global={g:.4f}, local={l.shape} "
                  f"({speed:.2f} img/s, ETA {eta/60:.0f}min)")
            
        except Exception as e:
            print(f"[ERROR] {img_name}: {e}")
            continue

    total_time = time.time() - t_start
    print(f"\n完成! 处理 {len(remaining)} 张图, 总耗时 {total_time/60:.1f} 分钟")
    print(f"输出目录: {output_dir}")


if __name__ == "__main__":
    main()
