# Training models

Skip this directory if you only want to [explain a CIFAR-10 image](../README.md). Training runs independently of the explainer. Run all commands below from the repository root.

```bash
python -m pip install -r training/requirements.txt
```

## Data

Use the [dataset download links](../README.md#dataset-downloads) in the main README. The paths below assume you run the commands from the repository root. Pass `--data data` to the 1-RF trainers. The [image experiments](../experiments/README.md#image-studies) in `run_paper.py` use the dataset-specific paths below. Keep the class labels and their order consistent across classifier training and evaluation.

### CIFAR-10

Download and extract the Python archive with torchvision.

```bash
python -c "from torchvision.datasets import CIFAR10; CIFAR10('data/cifar10', download=True)"
```

Check that `data/cifar10/cifar-10-batches-py/` contains `data_batch_1` through `data_batch_5` and `test_batch`. For evaluation, use `--data data/cifar10`.

### CUB-200-2011

1. Extract `CUB_200_2011.tgz`. In `CUB_200_2011/`, match `images.txt`, `bounding_boxes.txt`, and `train_test_split.txt` by image ID. Split flag `1` selects training images and `0` selects test images.
2. Convert each image to RGB. Crop a square with side length equal to the shorter image dimension, centered on the annotated bounding box. Shift the crop inside the image boundaries as needed, then resize to 32 × 32 with bicubic interpolation.
3. Preserve the class folders under `data/otflow/CUB200_32/train/` and `data/otflow/CUB200_32/test/`. Check for 200 classes in each split, with 5,994 training images and 5,794 test images. For evaluation, use `--data data/otflow/CUB200_32/test`.

### CelebA-HQ

1. Extract `CelebAMask-HQ.zip`. Resize the 30,000 RGB images in `CelebA-HQ-img/` to 256 × 256 with Lanczos resampling. Save them under `data/otflow/celeba_256/images/`, keeping each numeric image ID. The segmentation masks are unused.
2. Create `data/otflow/celeba_256/labels.csv` with columns `filename,label,split`. Use the saved filename relative to `images/`. For the binary classifier, match the image ID to the `Male` attribute in `CelebAMask-HQ-attribute-anno.txt` and map `-1` to `0` and `+1` to `1`. If you use the [original CelebA annotations](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html), look up each image by the mapping table’s `orig_file` column. The unconditional flow uses only filenames and splits.
3. Match each image ID to `idx` in `CelebA-HQ-to-CelebA-mapping.txt`. Use the corresponding `orig_idx` for the [authors' split rule](https://github.com/switchablenorms/CelebAMask-HQ/blob/master/face_parsing/Data_preprocessing/g_partition.py). For evaluation, use `--data data/otflow/celeba_256`.

| `orig_idx` | `split` | Images |
| --- | --- | ---: |
| Below 162771 | `train` | 24,183 |
| 162771 through 182637 | `val` | 2,993 |
| 182638 and above | `test` | 2,824 |

## Released CIFAR-10 flow configuration

The [four-GPU trainer](flow/train_cifar_ddp.py) runs **100,000 optimizer steps** by default. It uses NCSN++ with 128 images per GPU, a global batch of 512, seed 42 and EMA decay 0.9999.

The CIFAR-10 trainer requires four visible CUDA GPUs on one node with BF16 support. It also verifies the pytorch-fid Inception weights. Cache those once before starting the distributed run.

```bash
python -c "from pytorch_fid.inception import InceptionV3; InceptionV3([3])"
torchrun --standalone --nproc-per-node=4 -m training.flow.train_cifar_ddp --data data --output runs/cifar-ddp
```

The trainer saves intermediate EMA weights at 10,000 and 50,000 steps under `checkpoints/`. At 100,000 steps it writes `cifar10_1rf.pth`, evaluates FID with 10,000 generated images and exits. The run directory also contains loss and throughput logs, sample grids and `resume.pt`.

Start in a fresh directory. To pause early, add `--until 50000`. Run the command again without that option to resume the same schedule through 100,000 steps. Keep the training state and loss history together.

The [published EMA](https://huggingface.co/Vieeeen/otflow-shap-cifar10-1rf-100k) is named `ema_100000.pth`. Its `complete=False` flag reflects the longer schedule originally planned for that run. New runs mark the 100,000-step export as complete.

## Single-GPU flow training and Reflow

The single-GPU trainer uses independent presets. CIFAR-10 defaults to 200,000 steps with batch 128, CUB to 150,000 with batch 64, and CelebA-HQ to 100,000 with batch 16. Use `--until` to pause at a particular update, then rerun the same command with a higher cutoff. The following examples require CUDA.

```bash
python -m training.flow.train_1rf --dataset cifar10 --data data --output runs/single
python -m training.flow.train_1rf --dataset cub200 --data data --output runs/single --export-steps 15000 45000 75000 120000
python -m training.flow.train_1rf --dataset celeba256 --data data --output runs/single
```

CUB fine-tuning initializes from `runs/single/cifar10/cifar10_1rf.pth` by default. Use `--init-cifar weights/ema_100000.pth` to start directly from the released CIFAR-10 export. The numbered exports support the Figure 5 checkpoint comparison. For Table 2, repeat CUB training with three different seeds and output directories. Provide the same CIFAR-10 initialization to each run.

[Reflow](flow/reflow.py) generates a fixed set of teacher pairs using RK45 and updates a student initialized from the teacher. The pairs are held in host memory. Choose the pair count and update budget to suit your resources.

```bash
python -m training.flow.reflow --teacher runs/single/cub200/cub200_1rf.pth --pairs 5000 --steps 150000 --output runs/cub-rf2
```

## Optional baselines

[Diffusion training](diffusion/train.py) uses the DDIM noise-prediction objective. The following command is a short test. Increase the training budget for an actual comparison. Pass `--dataset celeba --data data/otflow/celeba_256` for the face configuration.

```bash
python -m training.diffusion.train --dataset cifar --data data/cifar10 --steps 100 --output runs/ddim
```

[Classifier training](classifier/train.py) fits a ResNet-18 from scratch with inverse-frequency class weights and saves the best validation checkpoint. Supply either the CSV layout or a directory with `train/` and `val/` ImageFolder splits. For CUB, reserve validation images from the training set in a separate classifier directory. Keep the test split for evaluation.

```bash
python -m training.classifier.train --data data/otflow/celeba_256 --size 256 --epochs 10 --output runs/face-classifier
```

The public CIFAR-10 classifier is [Eduardo Dadalto's pretrained ResNet-18](https://huggingface.co/edadaltocg/resnet18_cifar10). Its CIFAR stem and channel normalization are handled in [the release loader](../cifar10/release.py).
