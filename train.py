import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision.utils import save_image

from model.base_model.discriminatorV3 import Discriminator
from model.base_model.generatorV3 import Generator


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


def load_config(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def read_rgb(path, size):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Failed to read image: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (size, size), interpolation=cv2.INTER_CUBIC)
    image = image.astype(np.float32) / 255.0
    return torch.from_numpy(image).permute(2, 0, 1)


class PairedImageDataset(Dataset):
    def __init__(self, input_dir, gt_dir, size=256):
        self.input_dir = Path(input_dir)
        self.gt_dir = Path(gt_dir)
        self.size = size
        self.names = sorted(
            p.name for p in self.input_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES and (self.gt_dir / p.name).exists()
        )
        if not self.names:
            raise RuntimeError(f"No paired images found in {self.input_dir} and {self.gt_dir}")

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        return read_rgb(self.input_dir / name, self.size), read_rgb(self.gt_dir / name, self.size), name


def save_checkpoints(generator, discriminator, out_dir):
    gen_dir = Path(out_dir) / "generator"
    dis_dir = Path(out_dir) / "discriminator"
    gen_dir.mkdir(parents=True, exist_ok=True)
    dis_dir.mkdir(parents=True, exist_ok=True)
    torch.save(generator.state_dict(), gen_dir / "generator.pth")
    torch.save(discriminator.state_dict(), dis_dir / "discriminator.pth")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="./config/config.json")
    parser.add_argument("--train_path", default="./DataSets/EUVP")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--epoch", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--checkpoint_interval", type=int, default=1)
    parser.add_argument("--sample_interval", type=int, default=100)
    parser.add_argument("--resume", type=str, default="False")
    parser.add_argument("--save_dir", default="./saveModels")
    parser.add_argument("--sample_dir", default="./samples")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    params = load_config(args.config)
    size = int(params.get("img_dim", 256))
    dataset = PairedImageDataset(Path(args.train_path) / "input", Path(args.train_path) / "GT", size=size)
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=True, num_workers=args.num_workers, pin_memory=device.type == "cuda")

    generator = Generator(params).to(device)
    discriminator = Discriminator().to(device)
    gen_ckpt = Path(args.save_dir) / "generator" / "generator.pth"
    dis_ckpt = Path(args.save_dir) / "discriminator" / "discriminator.pth"
    if args.resume.lower() == "true" and gen_ckpt.exists() and dis_ckpt.exists():
        generator.load_state_dict(torch.load(gen_ckpt, map_location=device))
        discriminator.load_state_dict(torch.load(dis_ckpt, map_location=device))

    opt_g = torch.optim.Adam(generator.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=args.lr, betas=(0.5, 0.999))
    adv_loss = nn.BCEWithLogitsLoss()
    l1_loss = nn.L1Loss()
    sample_dir = Path(args.sample_dir)
    sample_dir.mkdir(parents=True, exist_ok=True)

    step = 0
    for epoch in range(1, args.epoch + 1):
        generator.train()
        discriminator.train()
        for batch_idx, (inputs, targets, _) in enumerate(loader, 1):
            inputs = inputs.to(device)
            targets = targets.to(device)

            fake = generator(inputs)[3]
            pred_fake = discriminator(inputs, fake)
            valid = torch.ones_like(pred_fake)
            loss_g = adv_loss(pred_fake, valid) + 100.0 * l1_loss(fake, targets)
            opt_g.zero_grad()
            loss_g.backward()
            opt_g.step()

            pred_real = discriminator(inputs, targets)
            pred_fake = discriminator(inputs, fake.detach())
            valid = torch.ones_like(pred_real)
            fake_label = torch.zeros_like(pred_fake)
            loss_d = 0.5 * (adv_loss(pred_real, valid) + adv_loss(pred_fake, fake_label))
            opt_d.zero_grad()
            loss_d.backward()
            opt_d.step()

            step += 1
            if batch_idx == 1 or batch_idx % 20 == 0:
                print(
                    f"Epoch[{epoch}/{args.epoch}] Batch[{batch_idx}/{len(loader)}] "
                    f"G: {loss_g.item():.4f} D: {loss_d.item():.4f}"
                )
            if args.sample_interval > 0 and step % args.sample_interval == 0:
                save_image(torch.cat([inputs[:4], fake[:4], targets[:4]], dim=0), sample_dir / f"step_{step}.png", nrow=4)

        if epoch % args.checkpoint_interval == 0 or epoch == args.epoch:
            save_checkpoints(generator, discriminator, args.save_dir)
            print(f"Saved checkpoints to {args.save_dir}")


if __name__ == "__main__":
    main()
