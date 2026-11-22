import torch, torch.nn as nn
from models import get_model
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

def load_model(name, device="cpu"):
    m = get_model(name)
    sd = torch.load(f"outputs/{name}_best.pt", map_location="cpu")
    if isinstance(sd, dict) and "model" in sd: sd = sd["model"]
    m.load_state_dict(sd)
    for mod in m.modules():                      # Grad-CAM breaks with inplace ReLU
        if isinstance(mod, (nn.ReLU, nn.ReLU6)): mod.inplace = False
    return m.to(device).eval()

def head_of(m, name):
    return m.fc if name == "resnet18" else m.classifier

def cam_layer(m, name):
    if name == "resnet18":
        return m.layer4[-1]
    if name == "mobilenet_v2":
        return m.features[-1]
    if name == "densenet121":
        return m.features.denseblock4
    raise ValueError(name)

def gradcam(m, name, x, cls_idx, rgb):
    """x: 1x3x224x224 tensor on model device; rgb: HxWx3 float in 0-1."""
    with GradCAM(model=m, target_layers=[cam_layer(m, name)]) as cam:
        g = cam(input_tensor=x, targets=[ClassifierOutputTarget(cls_idx)])[0]
    return show_cam_on_image(rgb.astype("float32"), g, use_rgb=True)