# Fine-tune DiT model with Qwen priors
# Only trains map_conv, map_norm, cross_attn, cross_norm layers
# All other layers are frozen (preserving learned image generation ability)

import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
from torch.utils.data import DataLoader
from torchvision import transforms
import numpy as np
from collections import OrderedDict
from PIL import Image
from glob import glob
from time import time
import argparse
import logging
import os
import math
from model_incontext_revise import DiT_incontext_revise
from diffusion import create_diffusion
from vae.autoencoder import AutoencoderKL
from vae.cond_encoder import CondEncoder
import options.options as option
from LoL_dataset import create_dataloader, auto_padding
from utils import util
from torchvision.utils import save_image
from torchvision.transforms import ToTensor
import cv2
import torch.utils.data as data

from torch.nn import functional as F
from vae.encoder_decoder import Decoder2
import math

from torch.utils.tensorboard import SummaryWriter
import lpips
import pyiqa


def calc_psnr(img1, img2):
    mse = (img1 - img2).pow(2).mean().item()
    if mse < 1e-10:
        return 100.0
    return 10 * math.log10(1.0 / mse)


def calc_ssim(img1, img2):
    """Simple global SSIM"""
    mu1, mu2 = img1.mean(), img2.mean()
    s1, s2 = img1.var(), img2.var()
    s12 = ((img1 - mu1) * (img2 - mu2)).mean()
    c1, c2 = 0.01**2, 0.03**2
    return ((2*mu1*mu2+c1)*(2*s12+c2) / ((mu1**2+mu2**2+c1)*(s1+s2+c2))).item()


class QwenPriorDataset(data.Dataset):
    """Dataset that properly matches files by stem name (fixes os.listdir ordering issue)"""
    def __init__(self, opt, train):
        self.opt = opt
        self.root = opt['root']
        self.crop_size = self.opt.get('GT_size', 320)
        self.train = train
        
        if train:
            self.root = os.path.join(self.root, 'Train')
        else:
            self.root = os.path.join(self.root, 'Test')
        
        self.to_tensor = ToTensor()
        
        # Get valid stems (present in all 4 directories)
        low_files = {os.path.splitext(f)[0]: f for f in os.listdir(os.path.join(self.root, 'low')) 
                     if f.endswith(('.png', '.jpg', '.jpeg'))}
        high_files = {os.path.splitext(f)[0]: f for f in os.listdir(os.path.join(self.root, 'high'))
                      if f.endswith(('.png', '.jpg', '.jpeg'))}
        gs_files = {os.path.splitext(f)[0]: f for f in os.listdir(os.path.join(self.root, 'global_score'))
                    if f.endswith('.pt')}
        lp_files = {os.path.splitext(f)[0]: f for f in os.listdir(os.path.join(self.root, 'local_prior'))
                    if f.endswith('.pt')}
        
        valid_stems = sorted(set(low_files) & set(high_files) & set(gs_files) & set(lp_files))
        print(f'Dataset: {len(valid_stems)} valid pairs from {self.root}')
        
        # Preload all data
        self.pairs = []
        for stem in valid_stems:
            lr = cv2.cvtColor(cv2.imread(os.path.join(self.root, 'low', low_files[stem])), cv2.COLOR_BGR2RGB)
            hr = cv2.cvtColor(cv2.imread(os.path.join(self.root, 'high', high_files[stem])), cv2.COLOR_BGR2RGB)
            q_map = torch.load(os.path.join(self.root, 'local_prior', lp_files[stem]), map_location='cpu')
            vis = torch.load(os.path.join(self.root, 'global_score', gs_files[stem]), map_location='cpu')
            
            if not train:
                lr, padding_params = auto_padding(lr)
                self.pairs.append([lr, hr, stem, q_map, vis, padding_params])
            else:
                self.pairs.append([lr, hr, stem, q_map, vis])
    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, item):
        if self.train:
            lr, hr, f_name, quality_map, vis = self.pairs[item]
            hr = self.to_tensor(hr.copy())
            lr = self.to_tensor(lr.copy())
            return {'LQ': lr, 'GT': hr, 'LQ_path': f_name, 'GT_path': f_name, 'global': vis, 'local': quality_map.squeeze(0)}
        else:
            lr, hr, f_name, quality_map, vis, padding_params = self.pairs[item]
            hr = self.to_tensor(hr.copy())
            lr = self.to_tensor(lr.copy())
            return {'LQ': lr, 'GT': hr, 'GT_path': f_name, 'padding_params': padding_params, 'global': vis, 'local': quality_map.squeeze(0)}


def freeze_except_prior_layers(model):
    """
    Freeze all parameters, then unfreeze only prior-related layers:
    map_conv, map_norm, cross_attn, cross_norm in each TransformerBlock
    """
    # Freeze everything
    for p in model.parameters():
        p.requires_grad = False
    
    # Unfreeze prior-related layers in each block
    trainable_count = 0
    total_count = 0
    for block in model.blocks:
        for name, module in [
            ('map_conv', block.map_conv),
            ('map_norm', block.map_norm),
            ('cross_attn', block.cross_attn),
            ('cross_norm', block.cross_norm),
        ]:
            for p in module.parameters():
                p.requires_grad = True
                trainable_count += p.numel()
    
    for p in model.parameters():
        total_count += p.numel()
    
    return trainable_count, total_count


def main(args):
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."

    opt = option.parse(args.opt, is_train=True)
    opt['dist'] = False
    rank = -1
    print('Disabled distributed training.')
    device = torch.device('cuda:0')
    
    # Setup experiment folder
    resuming = args.resume is not None
    if rank <= 0:
        if resuming:
            # Resume: keep existing experiment folder, append to logs
            os.makedirs(opt['path']['experiments_root'], exist_ok=True)
            for key, path in opt['path'].items():
                if key != 'experiments_root' and 'pretrain_model' not in key and 'resume' not in key:
                    os.makedirs(path, exist_ok=True)
        else:
            util.mkdir_and_rename(opt['path']['experiments_root'])
            util.mkdirs((path for key, path in opt['path'].items() if not key == 'experiments_root'
                            and 'pretrain_model' not in key and 'resume' not in key))
        util.setup_logger('base', opt['path']['log'], 'train_' + opt['name'], level=logging.INFO,
                          screen=True, tofile=True)
        util.setup_logger('val', opt['path']['log'], 'val_' + opt['name'], level=logging.INFO,
                          screen=True, tofile=True)
        logger = logging.getLogger('base')
        logger.info(option.dict2str(opt))

    # ===== Load weights =====
    if resuming:
        logger.info(f"Resuming from checkpoint: {args.resume}")
        ckpt = torch.load(args.resume, map_location='cpu')
        state_dict = ckpt  # checkpoint contains dit/vae/cond/second_decoder + training_state
    else:
        logger.info(f"Loading pretrained weights from {args.pretrained}")
        state_dict = torch.load(args.pretrained, map_location='cpu')
    
    model = DiT_incontext_revise()
    model.load_state_dict(state_dict['dit'], strict=True)
    model = model.to(device)
    
    # Freeze non-prior layers
    trainable_count, total_count = freeze_except_prior_layers(model)
    logger.info(f"Trainable params: {trainable_count:,} / {total_count:,} ({100*trainable_count/total_count:.1f}%)")

    diffusion = create_diffusion(timestep_respacing="")
    
    vae = AutoencoderKL()
    vae.load_state_dict(state_dict['vae'], strict=True)
    vae = vae.to(device)
    vae.eval()
    for p in vae.parameters():
        p.requires_grad = False

    cond_lq = CondEncoder()
    cond_lq.load_state_dict(state_dict['cond'], strict=True)
    cond_lq = cond_lq.to(device)
    second_decoder = Decoder2()
    if 'second_decoder' in state_dict:
        second_decoder.load_state_dict(state_dict['second_decoder'], strict=True)
    second_decoder = second_decoder.to(device)
    second_decoder.eval()
    for p in second_decoder.parameters():
        p.requires_grad = False

    # Collect trainable params
    prior_params = [p for p in model.parameters() if p.requires_grad]
    cond_params = list(cond_lq.parameters())
    
    optimizer = torch.optim.AdamW([
        {'params': prior_params, 'lr': args.lr},
        {'params': cond_params, 'lr': args.lr * 0.1},  # cond_lq gets 10x smaller lr
    ], weight_decay=0)
    
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, 
        milestones=[int(args.epochs * r) for r in [0.5, 0.75, 0.9, 0.95]], 
        gamma=0.5
    )

    # Restore optimizer/scheduler/counters if resuming
    start_epoch = 0
    resume_steps = 0
    if resuming and 'training_state' in state_dict:
        ts = state_dict['training_state']
        optimizer.load_state_dict(ts['optimizer'])
        scheduler.load_state_dict(ts['scheduler'])
        start_epoch = ts['epoch'] + 1  # resume from next epoch
        resume_steps = ts['train_steps']
        logger.info(f"Resumed: epoch={start_epoch}, train_steps={resume_steps}, lr={scheduler.get_last_lr()[0]:.2e}")
    
    for phase, dataset_opt in opt['datasets'].items():
        if phase == 'train':
            train_set = QwenPriorDataset(opt=dataset_opt, train=True)
            train_loader = create_dataloader(True, train_set, dataset_opt, opt, None)
        elif phase == 'val':
            val_set = QwenPriorDataset(opt=dataset_opt, train=False)
            val_loader = create_dataloader(False, val_set, dataset_opt, opt, None)
    
    print('Dataloaders ready.')
    model.train()

    train_steps = resume_steps
    log_steps = 0
    running_loss = 0
    start_time = time()
    best_loss = float('inf')

    # Perceptual metrics
    lpips_fn = lpips.LPIPS(net='alex').to(device).eval()
    dists_fn = pyiqa.create_metric('dists', device=device)
    logger.info("LPIPS & DISTS metrics initialized")

    # TensorBoard
    tb_dir = os.path.join(opt['path']['experiments_root'], 'tb_logs')
    writer = SummaryWriter(log_dir=tb_dir)
    logger.info(f"TensorBoard logs: {tb_dir}")
    logger.info(f"Run: tensorboard --logdir {tb_dir} --port 6006")
    writer.add_text('config', f'lr={args.lr}, epochs={args.epochs}, '
                    f'trainable={sum(p.numel() for p in model.parameters() if p.requires_grad)}, '
                    f'total={sum(p.numel() for p in model.parameters())}, '
                    f'train={len(train_set)}, val={len(val_set)}', 0)

    logger.info(f"Fine-tuning for {args.epochs} epochs (lr={args.lr}), starting from epoch {start_epoch+1}...")
    for epoch in range(start_epoch, args.epochs):
        scheduler.step()
        for data in train_loader:
            x = data['GT'].to(device)
            y = data['LQ'].to(device)
            global_prior = data['global'].to(device)
            local_prior = data['local'].to(device)
            
            with torch.no_grad():
                x = vae.encode(x).to(device)
            
            y_feat = cond_lq(y).to(device)
            
            t = torch.randint(0, diffusion.num_timesteps, (x.shape[0],), device=device)
            model_kwargs = dict(y=y_feat, vis=global_prior, q_map=local_prior)
            
            loss_dict = diffusion.training_losses(model, x, t, model_kwargs)
            loss = loss_dict["loss"].mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            log_steps += 1
            train_steps += 1

            if train_steps % args.log_every == 0:
                torch.cuda.synchronize()
                end_time = time()
                steps_per_sec = log_steps / (end_time - start_time)
                avg_loss = running_loss / log_steps
                logger.info(f"(epoch={epoch+1:04d}, step={train_steps:07d}) Loss: {avg_loss:.4f}, Steps/Sec: {steps_per_sec:.2f}, LR: {scheduler.get_last_lr()[0]:.2e}")
                
                writer.add_scalar('train/loss', avg_loss, train_steps)
                writer.add_scalar('train/steps_per_sec', steps_per_sec, train_steps)
                writer.add_scalar('train/lr', scheduler.get_last_lr()[0], train_steps)
                writer.add_scalar('train/epoch', epoch + 1, train_steps)
                
                if avg_loss < best_loss:
                    best_loss = avg_loss
                
                running_loss = 0
                log_steps = 0
                start_time = time()

        # Validation with PSNR/SSIM
        if (epoch + 1) % args.val_every == 0 or epoch == 0:
            model.eval()
            img_dir = os.path.join(opt['path']['val_images'], str(epoch+1))
            util.mkdirs(img_dir)
            diffusion_val = create_diffusion(str(args.num_sampling_steps))
            
            val_psnrs = []
            val_ssims = []
            val_lpips = []
            val_dists = []
            for val_data in val_loader:
                x_gt = val_data['GT'].to(device)
                y = val_data['LQ'].to(device)
                global_prior = val_data['global'].to(device)
                local_prior = val_data['local'].to(device)
                padding_params = val_data['padding_params']
                b, c, h, w = y.shape
                
                with torch.no_grad():
                    y_feat, enc_feat = cond_lq(y, True)
                    y_feat = y_feat.to(device)
                    latent_size_h = h // 4
                    latent_size_w = w // 4
                    z = torch.randn(1, 3, latent_size_h, latent_size_w, device=device)
                    model_kwargs = dict(y=y_feat, vis=global_prior, q_map=local_prior)
                    samples = diffusion_val.p_sample_loop(
                        model.forward, z.shape, z, clip_denoised=False, 
                        model_kwargs=model_kwargs, progress=False, device=device
                    )
                    dec_feat = vae.decode(samples, mid_feat=True)
                    sr = second_decoder(samples, dec_feat, enc_feat)
                
                    # Remove padding
                    sr = sr[:, :, padding_params[0]:sr.shape[2] - padding_params[1],
                             padding_params[2]:sr.shape[3] - padding_params[3]]
                    
                    # Mean adjustment (same as test_adjust.py)
                    mean_sr = sr.reshape(1, -1).mean(1)
                    mean_hr = x_gt.reshape(1, -1).mean(1)
                    sr = torch.clamp(sr * (mean_hr / mean_sr), 0, 1)
                    
                    # Compute metrics
                    p = calc_psnr(sr, x_gt)
                    s = calc_ssim(sr, x_gt)
                    val_psnrs.append(p)
                    val_ssims.append(s)
                    # LPIPS: expects [-1,1]
                    lp = lpips_fn(sr * 2 - 1, x_gt * 2 - 1).item()
                    val_lpips.append(lp)
                    # DISTS: expects [0,1]
                    dt = dists_fn(sr, x_gt).item()
                    val_dists.append(dt)
                    
                    # Save image
                    save_img_path = os.path.join(img_dir, val_data['GT_path'][0] + '.png')
                    save_image(sr, save_img_path, normalize=True, value_range=(0, 1))
            
            avg_psnr = sum(val_psnrs) / len(val_psnrs)
            avg_ssim = sum(val_ssims) / len(val_ssims)
            avg_lpips = sum(val_lpips) / len(val_lpips)
            avg_dists = sum(val_dists) / len(val_dists)
            logger.info(f"[Val epoch={epoch+1:04d}] PSNR={avg_psnr:.2f}dB, SSIM={avg_ssim:.4f}, LPIPS={avg_lpips:.4f}, DISTS={avg_dists:.4f} ({len(val_psnrs)} images)")
            
            writer.add_scalar('val/psnr', avg_psnr, train_steps)
            writer.add_scalar('val/ssim', avg_ssim, train_steps)
            writer.add_scalar('val/lpips', avg_lpips, train_steps)
            writer.add_scalar('val/dists', avg_dists, train_steps)
            # Log validation images
            val_imgs = sorted(glob(os.path.join(img_dir, '*.png')))[:4]
            for vi, vp in enumerate(val_imgs):
                img_t = ToTensor()(Image.open(vp).convert('RGB'))
                writer.add_image(f'val/sample_{vi}', img_t, train_steps)
            
            model.train()
            torch.set_grad_enabled(True)  # safety: ensure grad is re-enabled

        # Save checkpoint (with full training state for resume)
        if (epoch + 1) % args.save_every == 0 or epoch == 0:
            save_dir = os.path.join(opt['path']['models'], str(epoch+1))
            util.mkdirs(save_dir)
            
            combined = {
                'dit': model.state_dict(),
                'vae': vae.state_dict(),
                'cond': cond_lq.state_dict(),
                'training_state': {
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'epoch': epoch,
                    'train_steps': train_steps,
                },
            }
            if 'second_decoder' in state_dict:
                combined['second_decoder'] = state_dict['second_decoder']
            
            save_path = os.path.join(save_dir, f'weight_qwen_finetune_ep{epoch+1}.pth')
            torch.save(combined, save_path)
            logger.info(f"Saved checkpoint to {save_path}")
            # Also save as 'latest' for easy resume
            latest_path = os.path.join(opt['path']['models'], 'latest.pth')
            torch.save(combined, latest_path)

    # Save final model
    final_path = os.path.join(opt['path']['models'], 'weight_qwen_finetune_final.pth')
    combined = {
        'dit': model.state_dict(),
        'vae': vae.state_dict(),
        'cond': cond_lq.state_dict(),
    }
    if 'second_decoder' in state_dict:
        combined['second_decoder'] = state_dict['second_decoder']
    torch.save(combined, final_path)
    logger.info(f"Final model saved to {final_path}")
    logger.info("Fine-tuning Done!")
    writer.close()


if __name__ == "__main__":
    import signal, traceback, sys
    def _sig_handler(signum, frame):
        print(f"\n[SIGNAL] Received signal {signum} ({signal.Signals(signum).name})", file=sys.stderr, flush=True)
        traceback.print_stack(frame, file=sys.stderr)
        sys.exit(1)
    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGHUP, _sig_handler)

    parser = argparse.ArgumentParser()
    parser.add_argument('--opt', type=str, default='LOLv1_finetune_qwen.yml')
    parser.add_argument('--pretrained', type=str, default='weights/weight_lol.pth')
    parser.add_argument('--resume', type=str, default=None, help='Path to checkpoint to resume from')
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--log-every', type=int, default=10)
    parser.add_argument('--val-every', type=int, default=50)
    parser.add_argument('--save-every', type=int, default=50)
    parser.add_argument('--num-sampling-steps', type=int, default=25)
    args = parser.parse_args()
    try:
        main(args)
    except Exception as e:
        print(f"\n[FATAL ERROR] {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)
