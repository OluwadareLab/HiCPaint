import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from src.loss.losses import AdversarialLoss
from src.train_lib import (
    LossConfig,
    _infinite_batches,
    _resume_data_cursor,
    build_dataloaders,
    save_checkpoint,
    train_steps,
)
from src.utils.diffusion import DiffusionSchedule


class _TinyBatchDataset(Dataset):
    def __len__(self):
        return 2

    def __getitem__(self, _idx):
        gt = torch.ones(1, 4, 4)
        mask = torch.zeros(1, 4, 4)
        mask[:, 1:3, 1:3] = 1.0
        masked = gt * (1.0 - mask)
        zeros = torch.zeros_like(gt)
        return {
            "gt": gt,
            "mask": mask,
            "masked": masked,
            "edge": zeros,
            "line": zeros,
            "dot": zeros,
        }


class _NonFiniteFirstModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.5))
        self.calls = 0

    def forward(self, x, _t, _y, structure=None):
        del structure
        self.calls += 1
        output = self.weight.expand(x.shape[0], 1, x.shape[-2], x.shape[-1])
        return output * float("nan") if self.calls == 1 else output


class TrainingResumeCursorTests(unittest.TestCase):
    def setUp(self):
        self.loader = DataLoader(
            TensorDataset(torch.arange(5)),
            batch_size=2,
            shuffle=False,
            drop_last=False,
        )

    def test_cursor_tracks_consumed_batches_across_epoch_boundary(self):
        batches = _infinite_batches(self.loader)

        observed = [next(batches)[1] for _ in range(4)]

        self.assertEqual(observed, [(0, 1), (0, 2), (1, 0), (1, 1)])

    def test_resume_starts_at_next_batch_without_repeating_saved_batch(self):
        batches = _infinite_batches(self.loader, start_epoch=3, start_batch=1)

        batch, cursor = next(batches)

        self.assertEqual(batch[0].tolist(), [2, 3])
        self.assertEqual(cursor, (3, 2))

    def test_resume_at_epoch_end_starts_next_epoch(self):
        batches = _infinite_batches(self.loader, start_epoch=3, start_batch=3)

        batch, cursor = next(batches)

        self.assertEqual(batch[0].tolist(), [0, 1])
        self.assertEqual(cursor, (4, 1))

    def test_resume_uses_saved_cursor_instead_of_optimizer_step_estimate(self):
        cursor = _resume_data_cursor(
            {
                "global_step": 2,
                "data_epoch": 3,
                "data_batch_offset": 1,
            },
            batches_per_epoch=5,
        )

        self.assertEqual(cursor, (3, 1))

    def test_legacy_checkpoint_keeps_epoch_estimate_fallback(self):
        cursor = _resume_data_cursor({"global_step": 10}, batches_per_epoch=5)

        self.assertEqual(cursor, (2, 0))

    def test_checkpoint_persists_consumed_data_cursor(self):
        model = nn.Linear(1, 1)
        disc = nn.Linear(1, 1)
        optimizer_g = torch.optim.AdamW(model.parameters(), lr=1e-3)
        optimizer_d = torch.optim.AdamW(disc.parameters(), lr=1e-3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.pt"
            save_checkpoint(
                str(path),
                model,
                disc,
                optimizer_g,
                optimizer_d,
                scheduler=None,
                epoch=4,
                best_score=0.5,
                global_step=10,
                data_cursor=(3, 2),
            )

            checkpoint = torch.load(path, map_location="cpu", weights_only=False)

        self.assertEqual(checkpoint["data_epoch"], 3)
        self.assertEqual(checkpoint["data_batch_offset"], 2)

    def test_skipped_update_advances_cursor_for_consumed_batch(self):
        model = _NonFiniteFirstModel()
        disc = nn.Linear(1, 1)
        optimizer_g = torch.optim.AdamW(model.parameters(), lr=1e-3)
        optimizer_d = torch.optim.AdamW(disc.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer_g, lambda _step: 1.0)
        loader = DataLoader(_TinyBatchDataset(), batch_size=1, shuffle=False)
        batch_iter = _infinite_batches(loader)

        metrics, _step, _bucket_sums, _bucket_counts, cursor = train_steps(
            model=model,
            disc=disc,
            batch_iter=batch_iter,
            schedule=DiffusionSchedule(num_timesteps=4),
            optimizer_g=optimizer_g,
            optimizer_d=optimizer_d,
            scheduler=scheduler,
            adv_loss=AdversarialLoss(),
            device=torch.device("cpu"),
            grad_clip=1.0,
            loss_cfg=LossConfig(
                ssim_weight=0.0,
                strat_weight=0.0,
                insulation_weight=0.0,
                grad_weight=0.0,
                adv_weight=0.0,
            ),
            num_steps=1,
            use_adv=False,
            prediction="x0",
            log_every=0,
            grad_accum_steps=1,
        )

        self.assertEqual(metrics["skipped_steps"], 1.0)
        self.assertEqual(cursor, (1, 0))

    def test_single_process_training_uses_epoch_seeded_sampler(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image_dir = root / "images"
            image_dir.mkdir()
            np.save(image_dir / "sample.npy", np.ones((8, 8), dtype=np.float32))
            record_files = {}
            for split in ("train", "val", "test"):
                record_file = root / f"{split}.txt"
                record_file.write_text("sample.npy\n", encoding="utf-8")
                record_files[f"{split}_records"] = str(record_file)

            _, samplers = build_dataloaders(
                img_dir=str(image_dir),
                batch_size=1,
                eval_batch_size=1,
                image_size=8,
                mask_size=2,
                num_workers=0,
                max_zero_frac=1.0,
                **record_files,
            )

            sampler = samplers["train"]
            self.assertIsNotNone(sampler)
            sampler.set_epoch(4)
            first_order = list(sampler)
            sampler.set_epoch(4)
            self.assertEqual(list(sampler), first_order)


if __name__ == "__main__":
    unittest.main()
