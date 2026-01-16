import torch
from train import train_resnet_on_cub50
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4) # Adam default
    parser.add_argument("--data_path", type=str, default="/home/zhangcenwei/workspace/RectifiedFlow/assets/CUB50_32")
    parser.add_argument("--save_path", type=str, default="./classifier/weights/resnet_cub50.pth")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--strong_aug", action="store_true", help="Enable AutoAugment and Cutout")
    parser.add_argument("--arch", type=str, default="resnet18", choices=["resnet18", "densenet121"], help="Backbone architecture")
    
    args = parser.parse_args()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 Launching Training on {device} | Arch: {args.arch}")
    
    from train import train_classifier_on_cub50
    train_classifier_on_cub50(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=device,
        data_path=args.data_path,
        save_path=args.save_path,
        resume_path=args.resume,
        strong_aug=args.strong_aug,
        arch=args.arch
    )
