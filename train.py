import os
import random
from argparse import ArgumentParser
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import torch
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.ticker import FormatStrFormatter
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from arguments import ModelParams, OptimizationParams, get_combined_args
from model import ChannelMLP
from scene import Scene
from utils.general_utils import safe_state
from utils.loss import weighted_l1_loss


def prepare_output_dir(model_path: str):
    os.makedirs(model_path, exist_ok=True)
    os.makedirs(os.path.join(model_path, "pred_compare"), exist_ok=True)


def save_run_args_txt(model_path: str, model_params, opt_params, raw_args):
    txt_path = os.path.join(model_path, "run_args.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("[Model Params]\n")
        for k, v in sorted(vars(model_params).items()):
            f.write(f"{k}: {v}\n")

        f.write("\n[Optimization Params]\n")
        for k, v in sorted(vars(opt_params).items()):
            f.write(f"{k}: {v}\n")

        f.write("\n[RawArgs Namespace]\n")
        for k, v in sorted(vars(raw_args).items()):
            f.write(f"{k}: {v}\n")


def make_timestamp_model_path(base_dir: str = "outputs") -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(base_dir, timestamp)


def build_scheduler(optimizer, opt_params, total_iterations: int):
    scheduler_type = getattr(opt_params, "lr_scheduler", "cosine").lower()
    if scheduler_type == "cosine":
        min_lr = float(getattr(opt_params, "min_lr", 1e-5))
        eta_min = min(min_lr, optimizer.param_groups[0]["lr"])
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(total_iterations, 1),
            eta_min=eta_min,
        )
    return None


def evaluate_and_save_random_test_samples(scene, model, device, model_params, num_samples=50):
    save_dir = os.path.join(model_params.model_path, "pred_compare")
    os.makedirs(save_dir, exist_ok=True)
    npy_path = os.path.join(model_params.model_path, "compare_samples.npy")

    total = len(scene.test_set)
    num_samples = min(num_samples, total)
    rng = random.Random(12345)
    indices = rng.sample(range(total), num_samples)

    print(f"[Evaluation] Predicting {num_samples} random test samples...")
    gt_list = []
    pred_list = []
    sample_indices = []

    model.eval()
    with torch.no_grad():
        for rank, idx in enumerate(indices):
            magnitude, rx_pos = scene.test_set[idx]

            rx_pos = rx_pos.to(device)
            magnitude = magnitude.to(device).reshape(scene.beam_rows, scene.beam_cols)

            pred_mag = model(rx_pos.unsqueeze(0)).squeeze(0)

            gt_mag_np = magnitude.detach().cpu().numpy()
            pred_mag_np = pred_mag.detach().cpu().numpy()
            gt_list.append(gt_mag_np)
            pred_list.append(pred_mag_np)
            sample_indices.append(idx)

            fig, axes = plt.subplots(2, 1, figsize=(8, 5), constrained_layout=True)

            im0 = axes[0].imshow(gt_mag_np, aspect="equal", interpolation="nearest")
            axes[0].set_title("Ground Truth")
            axes[0].set_xlabel("")
            axes[0].set_ylabel("")
            axes[0].set_aspect("equal")
            divider0 = make_axes_locatable(axes[0])
            cax0 = divider0.append_axes("right", size="3.5%", pad=0.08)
            cbar0 = fig.colorbar(im0, cax=cax0)
            cbar0.ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
            cbar0.update_ticks()

            im1 = axes[1].imshow(pred_mag_np, aspect="equal", interpolation="nearest")
            axes[1].set_title("Predicted")
            axes[1].set_xlabel("")
            axes[1].set_ylabel("")
            axes[1].set_aspect("equal")
            divider1 = make_axes_locatable(axes[1])
            cax1 = divider1.append_axes("right", size="3.5%", pad=0.08)
            cbar1 = fig.colorbar(im1, cax=cax1)
            cbar1.ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
            cbar1.update_ticks()

            fig_path = os.path.join(save_dir, f"{rank:02d}.png")
            plt.savefig(fig_path, dpi=150)
            plt.close(fig)

    packed = {
        "indices": np.asarray(sample_indices, dtype=np.int64),
        "gt": np.stack(gt_list, axis=0),
        "pred": np.stack(pred_list, axis=0),
    }
    np.save(npy_path, packed)
    print(f"[Eval] Saved comparison figures to {save_dir}")
    print(f"[Eval] Saved packed sample arrays to {npy_path}")


def training(model_params, opt_params, raw_args):
    device = torch.device(model_params.data_device if torch.cuda.is_available() else "cpu")

    if not getattr(model_params, "model_path", None):
        model_params.model_path = make_timestamp_model_path("outputs")

    prepare_output_dir(model_params.model_path)
    save_run_args_txt(model_params.model_path, model_params, opt_params, raw_args)

    scene = Scene(model_params)

    fixed_subset_debug = False
    fixed_indices = list(range(256))
    if fixed_subset_debug:
        fixed_count = min(len(scene.train_set), len(fixed_indices))
        fixed_indices = fixed_indices[:fixed_count]
        subset = Subset(scene.train_set, fixed_indices)
        scene.train_iter = DataLoader(
            subset,
            batch_size=scene.batch_size,
            shuffle=False,
            num_workers=0,
        )
        scene.num_epochs = 1000

    model = ChannelMLP(
        input_dim=3,
        hidden_dim=256,
        num_hidden_layers=5,
        output_rows=scene.beam_rows,
        output_cols=scene.beam_cols,
        activation="gelu",
        use_fourier_features=getattr(model_params, "use_fourier_features", True),
        fourier_num_frequencies=getattr(model_params, "fourier_num_frequencies", 6),
    ).to(device)

    lr = float(getattr(opt_params, "lr", 1e-3))
    weight_decay = float(getattr(opt_params, "weight_decay", 0.0))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    num_epochs = scene.num_epochs
    iters_per_epoch = len(scene.train_iter)
    total_iterations = iters_per_epoch * num_epochs
    scheduler = build_scheduler(optimizer, opt_params, total_iterations)

    debug_fixed_subset = True
    if debug_fixed_subset:
        debug_count = min(256, len(scene.train_set))
        debug_indices = list(range(debug_count))
    else:
        debug_indices = [0]

    def compute_subset_debug_stats(indices):
        rows = []
        model.eval()
        with torch.no_grad():
            for idx in indices:
                dbg_mag, dbg_rx = scene.train_set[idx]
                dbg_mag = dbg_mag.to(device).reshape(scene.beam_rows, scene.beam_cols)
                dbg_rx = dbg_rx.to(device)

                dbg_pred_mag = model(dbg_rx.unsqueeze(0)).squeeze(0)
                loss_val = weighted_l1_loss(dbg_pred_mag, dbg_mag).item()
                zero_val = torch.mean(torch.abs(dbg_mag)).item()
                ratio_val = loss_val / max(zero_val, 1e-12)
                rows.append(
                    {
                        "idx": idx,
                        "loss": loss_val,
                        "zero": zero_val,
                        "ratio_to_zero": ratio_val,
                    }
                )

        mean_loss = sum(r["loss"] for r in rows) / len(rows)
        mean_zero = sum(r["zero"] for r in rows) / len(rows)
        mean_ratio = sum(r["ratio_to_zero"] for r in rows) / len(rows)
        return rows, mean_loss, mean_zero, mean_ratio

    init_rows, init_loss, zero_loss, init_ratio = compute_subset_debug_stats(debug_indices)
    print(f"[Debug] subset mean init loss: {init_loss:.8f}")
    print(f"[Debug] subset mean zero baseline: {zero_loss:.8f}")
    print(f"[Debug] subset mean init ratio_to_zero: {init_ratio:.8f}")

    print(f"[Train] Device: {device}")
    print(f"[Train] Source path: {getattr(model_params, 'source_path', '')}")
    print(f"[Train] Output path: {model_params.model_path}")
    print(f"[Train] Train set size: {len(scene.train_set)}")
    print(f"[Train] Test set size: {len(scene.test_set)}")
    print(f"[Train] Batch size: {scene.batch_size}")
    print(f"[Train] Epochs: {num_epochs}")
    print(f"[Train] Total iterations: {total_iterations}")

    iteration = 0
    ema_loss = 0.0
    progress_bar = tqdm(total=total_iterations, desc="Training progress")

    model.train()
    for _ in range(num_epochs):
        for magnitude, rx_pos in scene.train_iter:
            iteration += 1

            magnitude = magnitude.to(device).reshape(-1, scene.beam_rows, scene.beam_cols)
            rx_pos = rx_pos.to(device).reshape(-1, 3)

            pred_mag = model(rx_pos)
            loss = weighted_l1_loss(pred_mag, magnitude)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            ema_loss = 0.4 * loss.item() + 0.6 * ema_loss
            progress_bar.set_postfix({"Loss": f"{ema_loss:.8f}"})
            progress_bar.update(1)

    progress_bar.close()

    final_rows, final_loss, final_zero, final_ratio = compute_subset_debug_stats(debug_indices)
    print(f"[Debug] subset mean final loss: {final_loss:.8f}")
    print(f"[Debug] loss ratio final/init: {final_loss / max(init_loss, 1e-12):.8f}")
    print(f"[Debug] loss ratio final/zero: {final_loss / max(zero_loss, 1e-12):.8f}")
    print(f"[Debug] subset mean final ratio_to_zero: {final_ratio:.8f}")

    debug_csv_path = os.path.join(model_params.model_path, "debug_subset_losses.csv")
    with open(debug_csv_path, "w", encoding="utf-8") as f:
        f.write("idx,init_loss,final_loss,zero_loss,init_ratio_to_zero,final_ratio_to_zero\n")
        for r0, rT in zip(init_rows, final_rows):
            f.write(
                f"{r0['idx']},"
                f"{r0['loss']:.8f},"
                f"{rT['loss']:.8f},"
                f"{rT['zero']:.8f},"
                f"{r0['ratio_to_zero']:.8f},"
                f"{rT['ratio_to_zero']:.8f}\n"
            )

    final_ratios = sorted(r["ratio_to_zero"] for r in final_rows)
    print(f"[Debug] per-sample final ratio_to_zero min: {final_ratios[0]:.8f}")
    print(f"[Debug] per-sample final ratio_to_zero median: {final_ratios[len(final_ratios) // 2]:.8f}")
    print(f"[Debug] per-sample final ratio_to_zero max: {final_ratios[-1]:.8f}")
    print(f"[Debug] saved per-sample debug csv to: {debug_csv_path}")

    model_ckpt = os.path.join(model_params.model_path, "model.pth")
    torch.save(
        {
            "iteration": iteration,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "model_params": vars(model_params),
            "opt_params": vars(opt_params),
        },
        model_ckpt,
    )
    print(f"[Save] Saved model checkpoint to {model_ckpt}")

    evaluate_and_save_random_test_samples(
        scene=scene,
        model=model,
        device=device,
        model_params=model_params,
        num_samples=50,
    )
    print("[Train] Done.")


if __name__ == "__main__":
    parser = ArgumentParser(description="pureMLP training script")

    model_params = ModelParams(parser)
    opt_params = OptimizationParams(parser)

    parser.add_argument("--quiet", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=0)

    args = get_combined_args(parser)

    safe_state(args.quiet)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    mp = model_params.extract(args)
    op = opt_params.extract(args)

    training(mp, op, args)
