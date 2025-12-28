import os
import numpy as np
import matplotlib.pyplot as plt

def save_test_sample(
        image_tensor,
        mask_tensor,
        pred_tensor,
        sample_idx,
        save_dir,
        dataset_name,
        threshold=0.5,
        test_data_name=None
):

    img = image_tensor.detach().cpu().numpy()
    msk = mask_tensor.detach().cpu().numpy()
    pred = pred_tensor.detach().cpu().numpy()

    img = np.squeeze(img)
    msk = np.squeeze(msk)
    pred = np.squeeze(pred)

    if img.ndim == 3:
        if img.shape[0] in (1, 3):
            img = np.transpose(img, (1, 2, 0))
            img = np.squeeze(img)
    elif img.ndim != 2:
        raise ValueError(f"Unsupported image shape after squeeze: {img.shape}")

    if img.dtype != np.uint8 and img.max() > 1.0:
        img = img / 255.0
    img = np.clip(img, 0, 1)

    if msk.ndim != 2:
        raise ValueError(f"Mask must be 2D, got {msk.shape}")
    if pred.ndim != 2:
        raise ValueError(f"Prediction must be 2D, got {pred.shape}")

    if dataset_name != 'retinal':
        msk = (msk > 0.5).astype(np.uint8)
        pred = (pred > threshold).astype(np.uint8)

    plt.figure(figsize=(6, 18))

    plt.subplot(3, 1, 1)
    plt.imshow(img, cmap='gray' if img.ndim == 2 else None)
    plt.title("Image")
    plt.axis('off')

    plt.subplot(3, 1, 2)
    plt.imshow(msk, cmap='gray')
    plt.title("Ground Truth")
    plt.axis('off')

    plt.subplot(3, 1, 3)
    plt.imshow(pred, cmap='gray')
    plt.title("Prediction")
    plt.axis('off')

    os.makedirs(save_dir, exist_ok=True)
    prefix = f"{test_data_name}_" if test_data_name else ""
    filepath = os.path.join(save_dir, f"{prefix}{sample_idx}.png")

    plt.savefig(filepath, bbox_inches='tight', pad_inches=0, dpi=150)
    plt.close()
