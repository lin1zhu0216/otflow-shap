import torch
from resnet.train import train_resnet_on_cub50

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on device: {device}\n")

    model = train_resnet_on_cub50(
        epochs=30,
        batch_size=32,
        lr=1e-4,
        device=device,
        data_path="./data/CUB50_crop/train",
        save_path="./weights/resnet_cub50.pth"
    )

    print("\n✅ Training completed!")
