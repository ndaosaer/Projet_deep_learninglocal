# Saer/api/serve.py â€” API Flask DCGAN
import os, sys, io, base64, glob, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

from flask import Flask, jsonify, request
from Saer.model  import Generator
from Saer.config import cfg

app = Flask(__name__)

def load_latest_generator():
    ckpts = sorted(glob.glob(f"{cfg['output_dir']}checkpoints/*.pth"))
    if not ckpts:
        raise FileNotFoundError("Aucun checkpoint. Lancez train.py d'abord.")
    print(f"[API] Chargement : {ckpts[-1]}")
    G = Generator(cfg["latent_dim"], cfg["img_size"])
    state = torch.load(ckpts[-1], map_location="cpu")
    G.load_state_dict(state["G"])
    G.eval()
    return G

G = load_latest_generator()

@app.route("/generate", methods=["POST"])
def generate():
    n = request.json.get("n", 1)
    z = torch.randn(n, cfg["latent_dim"], 1, 1)
    with torch.no_grad():
        imgs = G(z)
    imgs = (imgs * 0.5 + 0.5).clamp(0, 1)
    from torchvision import transforms
    to_pil = transforms.ToPILImage()
    results = []
    for img in imgs:
        buf = io.BytesIO()
        to_pil(img).save(buf, format="PNG")
        results.append(base64.b64encode(buf.getvalue()).decode())
    return jsonify({"images": results, "model": "DCGAN",
                    "resolution": f"{cfg['img_size']}px"})

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": "DCGAN"})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5003, debug=False)
