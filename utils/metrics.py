# utils/metrics.py
import torch
import numpy as np
from torchvision import models, transforms
from scipy import linalg


def _get_inception_features(dataloader, device):
    inception = models.inception_v3(pretrained=True, transform_input=False)
    inception.fc = torch.nn.Identity()
    inception.eval().to(device)
    features = []
    resize = transforms.Resize((299, 299))
    with torch.no_grad():
        for batch in dataloader:
            imgs = batch["image"].to(device)
            imgs = torch.stack([resize(img) for img in imgs])
            feat = inception(imgs)
            features.append(feat.cpu().numpy())
    return np.concatenate(features, axis=0)


def compute_fid(real_loader, fake_loader, device="cpu"):
    print("[FID] Extraction features rÃ©elles ...")
    mu_r, sigma_r = _stats(_get_inception_features(real_loader, device))
    print("[FID] Extraction features gÃ©nÃ©rÃ©es ...")
    mu_f, sigma_f = _stats(_get_inception_features(fake_loader, device))
    fid = _frechet_distance(mu_r, sigma_r, mu_f, sigma_f)
    print(f"[FID] Score : {fid:.4f}")
    return fid


def _stats(feats):
    return np.mean(feats, axis=0), np.cov(feats, rowvar=False)


def _frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return diff @ diff + np.trace(sigma1 + sigma2 - 2 * covmean)
