# Saer/config.py â€” Configuration DCGAN
MODE = "local"   # "local" | "runpod"

CONFIG = {
    "local": {
        "data_path": "../data/ffhq256_local",
        "img_size"   : 64,
        "latent_dim" : 100,
        "batch_size" : 32,
        "epochs"     : 5,
        "lr_g"       : 0.0002,
        "lr_d"       : 0.0002,
        "beta1"      : 0.5,
        "save_every" : 1,
        "num_workers": 0,
        "device"     : "cpu",
        "output_dir" : "./outputs/"
    },
    "runpod": {
        "data_path"  : "/workspace/data/ffhq256/",
        "img_size"   : 64,
        "latent_dim" : 100,
        "batch_size" : 128,
        "epochs"     : 100,
        "lr_g"       : 0.0002,
        "lr_d"       : 0.0002,
        "beta1"      : 0.5,
        "save_every" : 10,
        "num_workers": 4,
        "device"     : "cuda",
        "output_dir" : "/workspace/Saer/outputs/"
    }
}

cfg = CONFIG[MODE]
print(f"[Config] Mode : {MODE} | Image : {cfg['img_size']}px | "
      f"Latent : {cfg['latent_dim']} | Batch : {cfg['batch_size']}")
