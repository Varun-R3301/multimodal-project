import sys
import cv2
import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image
from config import *
from datasets import XrayDataset
from models import get_model

def main():
    idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    model = get_model("resnet18")
    model.load_state_dict(torch.load(ROOT / "outputs/resnet18_best.pt"))
    model.eval()

    ds = XrayDataset("test")
    x, y = ds[idx]
    with torch.no_grad():
        probs = torch.sigmoid(model(x.unsqueeze(0)))[0].numpy()
    top = int(probs.argmax())
    true = [d for d, v in zip(DISEASES, y.numpy()) if v == 1] or ["No Finding"]

    cam = GradCAM(model=model, target_layers=[model.layer4[-1]])
    heat = cam(input_tensor=x.unsqueeze(0), targets=[ClassifierOutputTarget(top)])[0]

    img = cv2.imread(str(ROOT / ds.df.path[idx]), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    rgb = np.stack([img] * 3, axis=-1)
    overlay = show_cam_on_image(rgb, heat, use_rgb=True)
    out = ROOT / f"outputs/gradcam_{idx}.png"
    cv2.imwrite(str(out), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    print("true labels:", true)
    print("predicted:", DISEASES[top], round(float(probs[top]), 3))
    print("saved:", out)

if __name__ == "__main__":
    main()