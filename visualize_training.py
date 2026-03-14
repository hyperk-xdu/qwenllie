"""
微调训练过程可视化监控
实时解析训练日志，绘制 Loss / PSNR / SSIM 曲线
用法：
  python visualize_training.py                          # 自动找最新日志
  python visualize_training.py --log path/to/train.log  # 指定日志
  python visualize_training.py --watch                  # 持续刷新模式
"""
import re
import os
import glob
import argparse
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np


def parse_log(log_path):
    """解析训练日志，提取 loss / PSNR / SSIM 数据"""
    losses = []    # (epoch, step, loss)
    metrics = []   # (epoch, psnr, ssim)
    
    with open(log_path, 'r') as f:
        for line in f:
            # Loss line: (epoch=0001, step=0000485) Loss: 0.1139, Steps/Sec: 2.95, LR: 1.00e-05
            m = re.search(r'epoch=(\d+), step=(\d+)\) Loss: ([\d.]+)', line)
            if m:
                losses.append((int(m.group(1)), int(m.group(2)), float(m.group(3))))
            
            # Val line: [Val epoch=0001] PSNR=27.81dB, SSIM=0.9657 (15 images)
            m = re.search(r'\[Val epoch=(\d+)\] PSNR=([\d.]+)dB, SSIM=([\d.]+)', line)
            if m:
                metrics.append((int(m.group(1)), float(m.group(2)), float(m.group(3))))
    
    return losses, metrics


def plot_training(losses, metrics, save_path='training_monitor.png', log_name=''):
    """绘制训练监控图"""
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle(f'DiT Fine-tuning Monitor\n{log_name}', fontsize=14, fontweight='bold')
    
    gs = gridspec.GridSpec(2, 2, hspace=0.35, wspace=0.3)
    
    # ---- 1. Loss vs Step ----
    ax1 = fig.add_subplot(gs[0, 0])
    if losses:
        steps = [l[1] for l in losses]
        loss_vals = [l[2] for l in losses]
        ax1.plot(steps, loss_vals, 'b-', alpha=0.3, linewidth=0.8, label='Raw')
        # Smoothed (moving average, window=5)
        if len(loss_vals) >= 5:
            kernel = np.ones(5) / 5
            smoothed = np.convolve(loss_vals, kernel, mode='valid')
            ax1.plot(steps[2:len(smoothed)+2], smoothed, 'b-', linewidth=2, label='Smoothed (5)')
        ax1.set_xlabel('Step')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training Loss')
        ax1.legend(fontsize=9)
        ax1.grid(True, alpha=0.3)
    
    # ---- 2. Loss vs Epoch (per-epoch average) ----
    ax2 = fig.add_subplot(gs[0, 1])
    if losses:
        epoch_losses = {}
        for ep, st, lv in losses:
            epoch_losses.setdefault(ep, []).append(lv)
        epochs_sorted = sorted(epoch_losses.keys())
        avg_losses = [np.mean(epoch_losses[e]) for e in epochs_sorted]
        ax2.plot(epochs_sorted, avg_losses, 'ro-', markersize=4, linewidth=1.5)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Avg Loss')
        ax2.set_title('Per-Epoch Average Loss')
        ax2.grid(True, alpha=0.3)
        # Annotate min
        if avg_losses:
            min_idx = np.argmin(avg_losses)
            ax2.annotate(f'min={avg_losses[min_idx]:.4f}\n(ep{epochs_sorted[min_idx]})',
                        xy=(epochs_sorted[min_idx], avg_losses[min_idx]),
                        fontsize=9, color='red', fontweight='bold',
                        xytext=(10, 10), textcoords='offset points',
                        arrowprops=dict(arrowstyle='->', color='red'))
    
    # ---- 3. PSNR vs Epoch ----
    ax3 = fig.add_subplot(gs[1, 0])
    if metrics:
        ep_vals = [m[0] for m in metrics]
        psnr_vals = [m[1] for m in metrics]
        ax3.plot(ep_vals, psnr_vals, 'gs-', markersize=8, linewidth=2)
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('PSNR (dB)')
        ax3.set_title('Validation PSNR')
        ax3.grid(True, alpha=0.3)
        for i, (e, p) in enumerate(zip(ep_vals, psnr_vals)):
            ax3.annotate(f'{p:.2f}', (e, p), fontsize=9, fontweight='bold',
                        textcoords='offset points', xytext=(0, 10), ha='center')
        # Best marker
        if psnr_vals:
            best_idx = np.argmax(psnr_vals)
            ax3.axhline(y=psnr_vals[best_idx], color='green', linestyle='--', alpha=0.5)
    else:
        ax3.text(0.5, 0.5, 'No validation data yet', transform=ax3.transAxes,
                ha='center', va='center', fontsize=14, color='gray')
    
    # ---- 4. SSIM vs Epoch ----
    ax4 = fig.add_subplot(gs[1, 1])
    if metrics:
        ep_vals = [m[0] for m in metrics]
        ssim_vals = [m[2] for m in metrics]
        ax4.plot(ep_vals, ssim_vals, 'ms-', markersize=8, linewidth=2)
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('SSIM')
        ax4.set_title('Validation SSIM')
        ax4.grid(True, alpha=0.3)
        for i, (e, s) in enumerate(zip(ep_vals, ssim_vals)):
            ax4.annotate(f'{s:.4f}', (e, s), fontsize=9, fontweight='bold',
                        textcoords='offset points', xytext=(0, 10), ha='center')
        if ssim_vals:
            best_idx = np.argmax(ssim_vals)
            ax4.axhline(y=ssim_vals[best_idx], color='purple', linestyle='--', alpha=0.5)
    else:
        ax4.text(0.5, 0.5, 'No validation data yet', transform=ax4.transAxes,
                ha='center', va='center', fontsize=14, color='gray')
    
    # Summary text
    summary_parts = []
    if losses:
        summary_parts.append(f'Steps: {losses[-1][1]}  |  Epochs: {losses[-1][0]}')
        summary_parts.append(f'Latest Loss: {losses[-1][2]:.4f}')
    if metrics:
        best_psnr = max(metrics, key=lambda x: x[1])
        best_ssim = max(metrics, key=lambda x: x[2])
        summary_parts.append(f'Best PSNR: {best_psnr[1]:.2f}dB (ep{best_psnr[0]})')
        summary_parts.append(f'Best SSIM: {best_ssim[2]:.4f} (ep{best_ssim[0]})')
    
    fig.text(0.5, 0.01, '  |  '.join(summary_parts), ha='center', fontsize=11,
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    return save_path


def find_latest_log(exp_dir='experiments/GPP_LLIE_LOLv1_finetune_qwen'):
    """找到最新的训练日志"""
    logs = sorted(glob.glob(os.path.join(exp_dir, 'train_*.log')))
    return logs[-1] if logs else None


def main():
    parser = argparse.ArgumentParser(description='训练过程可视化监控')
    parser.add_argument('--log', type=str, default=None, help='日志文件路径')
    parser.add_argument('--output', type=str, default='training_monitor.png', help='输出图片路径')
    parser.add_argument('--watch', action='store_true', help='持续刷新模式（每30秒更新）')
    parser.add_argument('--interval', type=int, default=30, help='刷新间隔（秒）')
    args = parser.parse_args()
    
    log_path = args.log or find_latest_log()
    if not log_path:
        print("未找到训练日志文件！")
        return
    
    print(f"监控日志: {log_path}")
    print(f"输出图片: {args.output}")
    
    if args.watch:
        print(f"持续刷新模式（每 {args.interval} 秒）, Ctrl+C 退出")
        try:
            while True:
                losses, metrics = parse_log(log_path)
                plot_training(losses, metrics, args.output, os.path.basename(log_path))
                n_ep = losses[-1][0] if losses else 0
                n_val = len(metrics)
                best_p = f"{max(m[1] for m in metrics):.2f}dB" if metrics else "N/A"
                print(f"  [{time.strftime('%H:%M:%S')}] ep={n_ep}, val={n_val}, best_psnr={best_p} → {args.output}")
                time.sleep(args.interval)
        except KeyboardInterrupt:
            print("\n监控已停止")
    else:
        losses, metrics = parse_log(log_path)
        out = plot_training(losses, metrics, args.output, os.path.basename(log_path))
        print(f"已生成: {out}")
        if losses:
            print(f"  总步数: {losses[-1][1]}, 总轮数: {losses[-1][0]}")
        if metrics:
            best = max(metrics, key=lambda x: x[1])
            print(f"  最佳 PSNR: {best[1]:.2f}dB (epoch {best[0]})")


if __name__ == "__main__":
    main()
