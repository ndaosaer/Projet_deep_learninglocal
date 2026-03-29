# Saer/train.py â€” Boucle d'entraÃ®nement DCGAN

import os, sys, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from config import cfg
from model  import Generator, Discriminator
from utils.dataset_loader import load_ffhq_arrow
from utils.visualizer     import show_generated_samples, plot_losses

import torch.nn as nn
import torch.optim as optim


def train():
    device = torch.device(cfg["device"])
    print(f"[DCGAN] DÃ©marrage sur {device}")

    train_loader, _ = load_ffhq_arrow(
        cfg["data_path"], cfg["img_size"],
        cfg["batch_size"], cfg["num_workers"]
    )

    G = Generator(cfg["latent_dim"], cfg["img_size"]).to(device)
    D = Discriminator(cfg["img_size"]).to(device)

    criterion = nn.BCEWithLogitsLoss()
    opt_G = optim.Adam(G.parameters(), lr=cfg["lr_g"],
                       betas=(cfg["beta1"], 0.999))
    opt_D = optim.Adam(D.parameters(), lr=cfg["lr_d"],
                       betas=(cfg["beta1"], 0.999))

    # Vecteur fixe pour visualiser la progression
    fixed_z = torch.randn(16, cfg["latent_dim"], 1, 1).to(device)

    g_losses, d_losses = [], []
    os.makedirs(cfg["output_dir"] + "checkpoints",      exist_ok=True)
    os.makedirs(cfg["output_dir"] + "generated_images", exist_ok=True)
    os.makedirs(cfg["output_dir"] + "metrics",          exist_ok=True)

    for epoch in range(cfg["epochs"]):
        for i, batch in enumerate(train_loader):
            real = batch["pixel_values"].to(device)
            b    = real.size(0)

            real_labels = torch.ones(b).to(device)
            fake_labels = torch.zeros(b).to(device)

            # â”€â”€ Discriminateur â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
            D.zero_grad()
            loss_real = criterion(D(real), real_labels)

            z    = torch.randn(b, cfg["latent_dim"], 1, 1).to(device)
            fake = G(z).detach()
            loss_fake = criterion(D(fake), fake_labels)

            loss_D = (loss_real + loss_fake) / 2
            loss_D.backward()
            opt_D.step()

            # â”€â”€ GÃ©nÃ©rateur â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
            G.zero_grad()
            z    = torch.randn(b, cfg["latent_dim"], 1, 1).to(device)
            fake = G(z)
            loss_G = criterion(D(fake), real_labels)
            loss_G.backward()
            opt_G.step()

            g_losses.append(loss_G.item())
            d_losses.append(loss_D.item())

            if i % 50 == 0:
                print(f"  Epoch {epoch+1}/{cfg['epochs']} | Batch {i} | "
                      f"G: {loss_G.item():.4f} | D: {loss_D.item():.4f}")

        # Checkpoint et images
        if (epoch + 1) % cfg["save_every"] == 0:
            ckpt = f"{cfg['output_dir']}checkpoints/dcgan_epoch{epoch+1}.pth"
            torch.save({"G": G.state_dict(), "D": D.state_dict(),
                        "epoch": epoch + 1}, ckpt)

            # GÃ©nÃ©rer avec le vecteur fixe pour voir la progression
            G.eval()
            with torch.no_grad():
                imgs = G(fixed_z).cpu()
            G.train()
            import torchvision.utils as vutils
            import matplotlib.pyplot as plt
            imgs = (imgs * 0.5 + 0.5).clamp(0, 1)
            grid = vutils.make_grid(imgs, nrow=4, padding=2)
            npimg = grid.numpy().transpose((1, 2, 0))
            plt.figure(figsize=(8, 8))
            plt.imshow(npimg); plt.axis("off")
            plt.title(f"DCGAN â€” Epoch {epoch+1}")
            save_path = f"{cfg['output_dir']}generated_images/epoch{epoch+1}.png"
            plt.savefig(save_path, dpi=150); plt.close()
            print(f"  [Checkpoint] {ckpt}")

    plot_losses(g_losses, d_losses,
                save_path=f"{cfg['output_dir']}metrics/losses.png")
    print("[DCGAN] EntraÃ®nement terminÃ©.")


if __name__ == "__main__":
    train()
