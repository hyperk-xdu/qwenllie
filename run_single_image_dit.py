"""
单张图片 DiT 推理（gppllie 环境运行）
使用 Qwen 提取的先验进行图像增强
"""
import torch
import cv2
import numpy as np
import os
import argparse
from pathlib import Path
from torchvision.transforms.functional import to_tensor

from model_incontext_revise import DiT_incontext_revise
from diffusion import create_diffusion
from vae.autoencoder import AutoencoderKL
from vae.cond_encoder import CondEncoder
from vae.encoder_decoder import Decoder2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=str, default='data/LOLv1/Test/input/1.png')
    parser.add_argument('--prior-dir', type=str, default='data/qwen_single_test')
    parser.add_argument('--gt', type=str, default='data/LOLv1/Test/target/1.png')
    parser.add_argument('--output', type=str, default='output_qwen_single')
    parser.add_argument('--weights', type=str, default='weights/weight_lol.pth')
    args = parser.parse_args()

    device = torch.device('cuda:0')
    img_name = Path(args.image).stem
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 加载输入图像
    y_np = cv2.cvtColor(cv2.imread(args.image), cv2.COLOR_BGR2RGB)
    y = to_tensor(y_np).unsqueeze(0)  # (1, 3, H, W)
    b, c, h, w = y.shape
    print(f"输入图像: {args.image} ({h}x{w})")

    # 加载GT（用于mean adjustment）
    hr = to_tensor(cv2.cvtColor(cv2.imread(args.gt), cv2.COLOR_BGR2RGB)).unsqueeze(0).to(device)

    # 加载 Qwen 先验
    global_prior = torch.load(f'{args.prior_dir}/global_score/{img_name}.pt', map_location=device)
    local_prior = torch.load(f'{args.prior_dir}/local_prior/{img_name}.pt', map_location=device)
    print(f"全局先验: {global_prior.item():.4f}")
    print(f"局部先验: {local_prior.shape}")

    # 加载模型
    print("\n加载模型...")
    state_dict = torch.load(args.weights, map_location=device)

    model = DiT_incontext_revise()
    model.load_state_dict(state_dict['dit'], strict=True)
    model = model.to(device).eval()

    vae = AutoencoderKL()
    vae.load_state_dict(state_dict['vae'], strict=True)
    vae = vae.to(device).eval()

    cond_lq = CondEncoder()
    cond_lq.load_state_dict(state_dict['cond'], strict=True)
    cond_lq = cond_lq.to(device).eval()

    second_decoder = Decoder2()
    second_decoder.load_state_dict(state_dict['second_decoder'], strict=True)
    second_decoder = second_decoder.to(device).eval()

    diffusion_val = create_diffusion(str(25))
    print("  模型就绪")

    # 推理
    print("\n开始推理...")
    with torch.no_grad():
        y_feat, enc_feat = cond_lq(y.to(device), True)
        latent_size_h = h // 4
        latent_size_w = w // 4
        z = torch.randn(1, 3, latent_size_h, latent_size_w, device=device)
        model_kwargs = dict(y=y_feat, vis=global_prior, q_map=local_prior)

        samples = diffusion_val.p_sample_loop(
            model.forward, z.shape, z, clip_denoised=False,
            model_kwargs=model_kwargs, progress=True, device=device
        )

        dec_feat = vae.decode(samples, mid_feat=True)
        sr = second_decoder(samples, dec_feat, enc_feat)

    # Mean adjustment（与 test_adjust.py 一致）
    mean_sr = sr.reshape(sr.shape[0], -1).mean(dim=1)
    mean_hr = hr.reshape(hr.shape[0], -1).mean(dim=1)
    sr = sr * (mean_hr / mean_sr).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)

    # 保存结果
    sr_np = sr[0].cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    sr_bgr = (sr_np * 255).astype(np.uint8)
    sr_bgr = cv2.cvtColor(sr_bgr, cv2.COLOR_RGB2BGR)

    out_path = output_dir / f'{img_name}_qwen_enhanced.png'
    cv2.imwrite(str(out_path), sr_bgr)
    print(f"\n结果保存: {out_path}")

    # 同时保存输入用于对比
    input_path = output_dir / f'{img_name}_input.png'
    cv2.imwrite(str(input_path), cv2.imread(args.image))

    gt_path = output_dir / f'{img_name}_gt.png'
    cv2.imwrite(str(gt_path), cv2.imread(args.gt))

    # 拼接对比图
    input_img = cv2.imread(args.image)
    gt_img = cv2.imread(args.gt)
    gap = np.ones((h, 10, 3), dtype=np.uint8) * 255
    compare = np.hstack([input_img, gap, sr_bgr, gap, gt_img])
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(compare, "Input (Low-light)", (10, 30), font, 0.8, (255, 255, 255), 2)
    cv2.putText(compare, "Qwen-Enhanced", (w + 20, 30), font, 0.8, (255, 255, 255), 2)
    cv2.putText(compare, "Ground Truth", (2 * w + 30, 30), font, 0.8, (255, 255, 255), 2)
    compare_path = output_dir / f'{img_name}_compare.png'
    cv2.imwrite(str(compare_path), compare)
    print(f"对比图: {compare_path}")


if __name__ == "__main__":
    main()
