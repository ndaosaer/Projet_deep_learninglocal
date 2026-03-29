# utils/visualizer.py
import torch
import matplotlib.pyplot as plt
import torchvision.utils as vutils


def show_real_samples(dataloader, n=16, title="Exemples rÃ©els", save_path=None):
    batch = next(iter(dataloader))
    imgs = batch["image"][:n]
    imgs = (imgs * 0.5 + 0.5).clamp(0, 1)
    _show_grid(vutils.make_grid(imgs, nrow=4, padding=2), title, save_path)


def show_generated_samples(generator, latent_dim, device, n=16,
                           title="Images gÃ©nÃ©rÃ©es", save_path=None):
    generator.eval()
    with torch.no_grad():
        z = torch.randn(n, latent_dim, 1, 1).to(device)
        imgs = generator(z).cpu()
    imgs = (imgs * 0.5 + 0.5).clamp(0, 1)
    _show_grid(vutils.make_grid(imgs, nrow=4, padding=2), title, save_path)
    generator.train()


def plot_losses(g_losses, d_losses, save_path=None):
    plt.figure(figsize=(10, 4))
    plt.plot(g_losses, label="GÃ©nÃ©rateur",    color="#185FA5")
    plt.plot(d_losses, label="Discriminateur",color="#1D9E75")
    plt.xlabel("ItÃ©ration"); plt.ylabel("Loss")
    plt.title("DCGAN â€” Ã‰volution des pertes")
    plt.legend(); plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def _show_grid(grid, title, save_path):
    npimg = grid.numpy().transpose((1, 2, 0))
    plt.figure(figsize=(8, 8))
    plt.imshow(npimg); plt.title(title); plt.axis("off"); plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()
