# Saer/model.py â€” Architecture DCGAN
# Deep Convolutional GAN (Radford et al., 2015)
# Architecture la plus simple des trois â€” bonne baseline

import torch
import torch.nn as nn


def _weights_init(m):
    """Initialisation des poids recommandÃ©e par le papier original DCGAN."""
    classname = m.__class__.__name__
    if "Conv" in classname:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif "BatchNorm" in classname:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


class Generator(nn.Module):
    """
    GÃ©nÃ©rateur DCGAN.
    EntrÃ©e  : vecteur de bruit z (latent_dim Ã— 1 Ã— 1)
    Sortie  : image RGB (3 Ã— img_size Ã— img_size)

    Architecture : ConvTranspose2d Ã— 4 â†’ image 64Ã—64
    Chaque couche double la rÃ©solution spatiale.
    """
    def __init__(self, latent_dim=100, img_size=64, ngf=64):
        super().__init__()
        self.net = nn.Sequential(
            # z â†’ 4Ã—4
            nn.ConvTranspose2d(latent_dim, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
            # 4Ã—4 â†’ 8Ã—8
            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 4),
            nn.ReLU(True),
            # 8Ã—8 â†’ 16Ã—16
            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf * 2),
            nn.ReLU(True),
            # 16Ã—16 â†’ 32Ã—32
            nn.ConvTranspose2d(ngf * 2, ngf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ngf),
            nn.ReLU(True),
            # 32Ã—32 â†’ 64Ã—64
            nn.ConvTranspose2d(ngf, 3, 4, 2, 1, bias=False),
            nn.Tanh()
        )
        self.apply(_weights_init)

    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    """
    Discriminateur DCGAN.
    EntrÃ©e  : image RGB (3 Ã— 64 Ã— 64)
    Sortie  : score rÃ©el/faux (scalaire)

    Architecture miroir du gÃ©nÃ©rateur : Conv2d Ã— 4 â†’ scalaire
    Chaque couche divise la rÃ©solution par 2.
    """
    def __init__(self, img_size=64, ndf=64):
        super().__init__()
        self.net = nn.Sequential(
            # 64Ã—64 â†’ 32Ã—32
            nn.Conv2d(3, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # 32Ã—32 â†’ 16Ã—16
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            # 16Ã—16 â†’ 8Ã—8
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            # 8Ã—8 â†’ 4Ã—4
            nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),
            # 4Ã—4 â†’ 1Ã—1 â†’ scalaire
            nn.Conv2d(ndf * 8, 1, 4, 1, 0, bias=False)
        )
        self.apply(_weights_init)

    def forward(self, x):
        return self.net(x).view(-1, 1).squeeze(1)
