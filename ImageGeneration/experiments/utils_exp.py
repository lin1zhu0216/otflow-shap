
import os
import sys
import torch
import torchvision.models as models
import torchvision.transforms as transforms
import torchvision.datasets as datasets

# Path handling
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from configs.rectified_flow.cifar10_rf_gaussian_ddpmpp import get_config
from models.ncsnpp import NCSNpp
from classifier.model import CustomResNet
from pipeline.shapley_engine import ClassifierWrapper, FlowShapleyIntegrator
from pipeline.eval_metrics import Evaluator

def load_models(device, model_type='2rf'):
    """
    Load fine-tuned Flow and Classifier.
    Args:
        device: torch device
        model_type: '2rf' (OT) or '1rf' (Random)
    Returns: integrator, evaluator
    """
    print(f"🔹 Loading Models (Type: {model_type})...")
    
    # 1. Flow Model
    # Both use same config structure basically, assuming architecture is same
    # If 1-RF used different config, we should toggle here.
    # Instruction says: "Both models need same architecture". 
    # Usually 1-RF config is 'cifar10_rf_gaussian_ddpmpp' too but maybe different params?
    # Assuming config is compatible.
    
    config = get_config()
    config.device = device
    score_model = NCSNpp(config).to(device)
    score_model = torch.nn.DataParallel(score_model)
    
    if model_type == '2rf':
        ckpt_path = "/home/zhangcenwei/workspace/RectifiedFlow/ImageGeneration/logs/2_rectified_flow/checkpoints/checkpoint_6.pth"
    elif model_type == '1rf':
        ckpt_path = "/home/zhangcenwei/workspace/RectifiedFlow/ImageGeneration/logs/1_rectified_flow/checkpoints/checkpoint_8.pth"
    else:
        raise ValueError(f"Unknown model_type: {model_type}")
        
    try:
        loaded_state = torch.load(ckpt_path, map_location=device)
        score_model.load_state_dict(loaded_state['model'], strict=True)
        print(f"   ✅ Flow Model ({model_type}) Loaded: {ckpt_path}")
    except Exception as e:
        print(f"   ❌ Flow Model Load Failed: {e}")
        raise e
    score_model.eval()

    # 2. Classifier
    base_resnet = models.resnet18(pretrained=False)
    classifier = CustomResNet(base_resnet, num_classes=50).to(device)
    cls_ckpt_path = "/home/zhangcenwei/workspace/RectifiedFlow/ImageGeneration/classifier/classifier/weights/resnet_cub50_stage2.pth"
    
    try:
        classifier.load_state_dict(torch.load(cls_ckpt_path, map_location=device))
        print(f"   ✅ Classifier Loaded: {cls_ckpt_path}")
    except Exception as e:
        print(f"   ❌ Classifier Load Failed: {e}")
        raise e
    classifier.eval()

    # 3. Setup Components
    wrapper = ClassifierWrapper(classifier).to(device)
    integrator = FlowShapleyIntegrator(score_model, wrapper)
    evaluator = Evaluator(wrapper)
    
    return integrator, evaluator

def get_test_loader(batch_size=100, num_workers=4, shuffle=True):
    """
    Get CUB-50 Test Loader (32x32, [-1, 1])
    """
    data_root = '/home/zhangcenwei/workspace/RectifiedFlow/assets/CUB50_32'
    
    transform_test = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    test_dataset = datasets.ImageFolder(root=os.path.join(data_root, 'test'), transform=transform_test)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)
    
    print(f"🔹 Data Loader Ready. Test Sizer: {len(test_dataset)}")
    return test_loader
