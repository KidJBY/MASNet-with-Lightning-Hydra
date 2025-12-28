
<p align="center">
  <h1 align="center">MASNet with Lightning-Hydra</h1>
</p>



This repository provides a modern re-implementation of the paper:  
**"Automatic Segmentation of Hemorrhages in the Ultra-wide Field Retina: Multi-scale Attention Subtraction Networks and an Ultra-wide Field Retinal Hemorrhage Dataset"**  
using **PyTorch Lightning** and **Hydra** for structured, scalable, and configurable training.

- 📄 **Paper**: [IEEE Xplore](https://ieeexplore.ieee.org/document/10670296)  
- 💻 **Official Code & Dataset**: [wurenkai/UWF-RHS-Dataset-and-MASNet](https://github.com/wurenkai/UWF-RHS-Dataset-and-MASNet)

The original code has been fully refactored to:

- Use **PyTorch Lightning** for clean training logic and multi-GPU support
- Manage configurations via **Hydra**, enabling easy hyperparameter sweeps and experiment tracking

> 🔧 Note: This project is for research and educational purposes only. The UWF-RHS dataset must be obtained from the official source.



**0. Main Environments.**

This project requires the following core dependencies:

- Python ≥ 3.8  
- PyTorch ≥ 2.0  
- TorchVision ≥ 0.15  
- PyTorch Lightning ≥ 2.0  
- Hydra Core ≥ 1.3  
- hydra-colorlog>=1.2

Install with:

```bash
pip install -r requirements.txt
```



**1. Data Preparation** </br>
Download the **UWF-RHS dataset** from the [official repository](https://github.com/wurenkai/UWF-RHS-Dataset-and-MASNet).

 Organize as:

```
data/
├── train/
│   ├── images/
│   └── masks/
├── val/
│   ├── images/
│   └── masks/
└── test/
    ├── images/
    └── masks/
```

Set the data path in your Hydra config (e.g., `conf/data/uwf_rhs.yaml`).



**2. Training with Hydra.**

Train with default configuration:

```
python train.py
```

- After trianing, you could obtain the outputs in './results/'

  

**3. Test the MASNet.** </br>
First, in the test.py file, you should change the address of the checkpoint in '.conf/test.yaml' 

```
python test.py
```

- After testing, you could obtain the outputs in './results' 



## Citation

If you find this repository helpful, please consider citing:

```
@article{wu2024automatic,
  title={Automatic Segmentation of Hemorrhages in the Ultra-wide Field Retina: Multi-scale Attention Subtraction Networks and An Ultra-wide Field Retinal Hemorrhage Dataset},
  author={Wu, Renkai and Liang, Pengchen and Huang, Yiqi and Chang, Qing and Yao, Huiping},
  journal={IEEE Journal of Biomedical and Health Informatics},
  year={2024},
  publisher={IEEE}
}
```
