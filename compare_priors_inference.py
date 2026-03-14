"""
对比不同先验版本的 DiT 推理效果
v1: 旧映射 Qwen 先验 (per-image min-max)
v2: 新映射 Qwen 先验 (固定边界 + sigmoid global)
llava: 原始 LLaVA 先验
"""
import torch
import cv2
import numpy as np
import os
import math
from pathlib import Path
from torchvision.transforms.functional import to_tensor

from model_incontext_revise import DiT_incontext_revise
from diffusion import create_diffusion
from vae.autoencoder import AutoencoderKL
from vae.cond_encoder import CondEncoder
from vae.encoder_decoder import Decoder2


def calc_psnr(img1, img2):
    mse = (img1 - img2).pow(2).mean().item()
    if mse < 1e-10:
        return 100.0
    return 10 * math.log10(1.0 / mse)


def run_inference(model, vae, cond_lq, second_decoder, diffusion_val, y, global_prior, local_prior, hr, device, seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    b, c, h, w = y.shape
    with torch.no_grad():
        y_feat, enc_feat = cond_lq(y.to(device), True)
        z = torch.randn(1, 3, h // 4, w // 4, device=device)
        model_kwargs = dict(y=y_feat, vis=global_prior, q_map=local_prior)
        samples = diffusion_val.p_sample_loop(
            model.forward, z.shape, z, clip_denoised=False,
            model_kwargs=model_kwargs, progress=False, device=device
        )
        dec_feat = vae.decode(samples, mid_feat=True)
        sr = second_decoder(samples, dec_feat, enc_feat)
    
    # Mean adjustment
    mean_sr = sr.reshape(1, -1).mean(1)
    mean_hr = hr.reshape(1, -1).mean(1)
    sr = torch.clamp(sr * (mean_hr / mean_sr), 0, 1)
    return sr


def main():
    device = torch.device('cuda:0')
    output_dir = Path('output_prior_compare')
    output_dir.mkdir(exist_ok=True)

    # Load models
    print("Loading models...")
    state_dict = torch.load('weights/weight_lol.pth', map_location=device)
    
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
    print("Models ready.")

    test_names = ['1', '22', '111']
    prior_configs = {
        'v1_qwen': 'data/LOLv1_qwen_priors/Test',
        'v2_qwen': 'data/LOLv1_qwen_priors_v2/Test',
        'v3_qwen': 'data/LOLv1_qwen_priors_v3/Test',
    }

    print(f"\n{'Image':>6} | {'Prior':>10} | {'Global':>8} | {'Local range':>20} | {'PSNR':>8}")
    print('-' * 70)

    for name in test_names:
        y_np = cv2.cvtColor(cv2.imread(f'data/LOLv1/Test/input/{name}.png'), cv2.COLOR_BGR2RGB)
        y = to_tensor(y_np).unsqueeze(0)
        hr = to_tensor(cv2.cvtColor(cv2.imread(f'data/LOLv1/Test/target/{name}.png'), cv2.COLOR_BGR2RGB)).unsqueeze(0).to(device)
        
        results = {}
        for prior_name, prior_dir in prior_configs.items():
            gs_path = f'{prior_dir}/global_score/{name}.pt'
            lp_path = f'{prior_dir}/local_prior/{name}.pt'
            if not os.path.exists(gs_path) or not os.path.exists(lp_path):
                print(f"  {name:>6} | {prior_name:>10} | SKIP (no prior files)")
                continue
            
            global_prior = torch.load(gs_path, map_location=device)
            local_prior = torch.load(lp_path, map_location=device)
            
            sr = run_inference(model, vae, cond_lq, second_decoder, diffusion_val,
                             y, global_prior, local_prior, hr, device, seed=42)
            psnr = calc_psnr(sr, hr)
            
            lp_min, lp_max = local_prior.min().item(), local_prior.max().item()
            print(f"  {name:>6} | {prior_name:>10} | {global_prior.item():>8.4f} | [{lp_min:.4f}, {lp_max:.4f}] | {psnr:>7.2f}dB")
            
            # Save result image
            sr_np = sr[0].cpu().permute(1, 2, 0).numpy()
            sr_bgr = cv2.cvtColor((sr_np * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(output_dir / f'{name}_{prior_name}.png'), sr_bgr)
            results[prior_name] = sr_bgr
        
        # Save comparison strip
        input_img = cv2.imread(f'data/LOLv1/Test/input/{name}.png')
        gt_img = cv2.imread(f'data/LOLv1/Test/target/{name}.png')
        h, w = input_img.shape[:2]
        gap = np.ones((h, 5, 3), dtype=np.uint8) * 255
        
        strips = [input_img]
        for pn in ['v1_qwen', 'v2_qwen', 'v3_qwen']:
            if pn in results:
                strips.append(gap)
                strips.append(results[pn])
        strips.append(gap)
        strips.append(gt_img)
        
        compare = np.hstack(strips)
        cv2.imwrite(str(output_dir / f'{name}_compare.png'), compare)
        print(f"  Compare saved: {output_dir / f'{name}_compare.png'}")


if __name__ == "__main__":
    main()
