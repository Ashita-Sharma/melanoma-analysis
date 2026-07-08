import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image
import pandas as pd
import torchvision.transforms as transforms
from lenet5 import LeNet5

# Configurations
DEVICE      = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
NUM_CLASSES = 7
CLASS_NAMES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
IMG_SIZE    = 32

# Transforming (same as test, no augmentation)
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# Implementation
class GradCAM:
    def __init__(self, model, target_layer):
        self.model        = model
        self.target_layer = target_layer
        self.gradients    = None
        self.activations  = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_tensor, class_idx=None):
        self.model.eval()
        input_tensor = input_tensor.unsqueeze(0).to(DEVICE)

        # Forward pass
        output = self.model(input_tensor)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        # Backward pass for target class
        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0][class_idx] = 1
        output.backward(gradient=one_hot)

        # Compute Grad-CAM
        weights     = self.gradients.mean(dim=[2, 3], keepdim=True)
        cam         = (weights * self.activations).sum(dim=1, keepdim=True)
        cam         = F.relu(cam)
        cam         = cam.squeeze().cpu().numpy()

        # Normalise to 0-1
        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)

        return cam, class_idx


def load_model(checkpoint_path):
    model = LeNet5(num_classes=NUM_CLASSES).to(DEVICE)
    model.load_state_dict(torch.load(checkpoint_path,
                                     map_location=DEVICE))
    model.eval()
    return model


def get_original_image(img_path):
    """Returns original image resized to 32x32 for display."""
    img = Image.open(img_path).convert('RGB')
    img = img.resize((IMG_SIZE, IMG_SIZE))
    return np.array(img)

def overlay_gradcam(original_img, cam):
    """Overlays Grad-CAM heatmap on original image."""
    # Resize CAM from 10x10 to 32x32 to match original image
    cam_resized = np.array(
        Image.fromarray((cam * 255).astype(np.uint8)).resize(
            (original_img.shape[1], original_img.shape[0]),
            Image.BILINEAR
        )
    ) / 255.0

    heatmap = cm.jet(cam_resized)[:, :, :3]  # RGB heatmap
    heatmap  = (heatmap * 255).astype(np.uint8)
    overlay  = (0.5 * original_img + 0.5 * heatmap).astype(np.uint8)
    return overlay, heatmap


def visualise_gradcam_across_tiers(test_df, tiers, seed=0):
    """
    For a single test image, shows Grad-CAM across different
    data tiers side by side.
    """
    # Pick one image per class for visualisation
    class_samples = {}
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        subset = test_df[test_df['label'] == cls_idx]
        if len(subset) > 0:
            class_samples[cls_name] = subset.iloc[1]

    for cls_name, row in class_samples.items():
        img_path     = row['path']
        true_label   = int(row['label'])
        original_img = get_original_image(img_path)
        input_tensor = transform(Image.open(img_path).convert('RGB'))

        fig, axes = plt.subplots(1, len(tiers) + 1,
                                 figsize=(4 * (len(tiers) + 1), 4))

        # Original image
        axes[0].imshow(original_img)
        axes[0].set_title(f'Original\n({cls_name})', fontsize=10)
        axes[0].axis('off')

        # Grad-CAM for each tier
        for i, tier in enumerate(tiers):
            ckpt = f'model_tier{int(tier*100)}_seed{seed}.pth'
            try:
                model      = load_model(ckpt)
                target_layer = model.block2[0]  # last conv layer
                gradcam    = GradCAM(model, target_layer)
                cam, pred_idx = gradcam.generate(input_tensor,
                                                 class_idx=true_label)
                overlay, _  = overlay_gradcam(original_img, cam)
                pred_name   = CLASS_NAMES[pred_idx]

                axes[i + 1].imshow(overlay)
                axes[i + 1].set_title(
                    f'{int(tier*100)}% data\nPred: {pred_name}',
                    fontsize=10,
                    color='green' if pred_idx == true_label else 'red'
                )
                axes[i + 1].axis('off')

            except FileNotFoundError:
                axes[i + 1].text(0.5, 0.5, 'No checkpoint',
                                 ha='center', va='center')
                axes[i + 1].axis('off')

        plt.suptitle(f'Grad-CAM: {cls_name} across data tiers',
                     fontsize=13, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'gradcam_{cls_name}_50.png', dpi=150,
                    bbox_inches='tight')
        plt.close()
        print(f"Saved gradcam_{cls_name}_50.png")


if __name__ == '__main__':
    test_df = pd.read_csv('test.csv')
    TIERS   = [1.0, 0.5, 0.25, 0.1, 0.01]   # 5 key tiers for now

    print("Generating Grad-CAM visualisations...")
    visualise_gradcam_across_tiers(test_df, TIERS, seed=0)
    print("\nAll Grad-CAM images saved!")