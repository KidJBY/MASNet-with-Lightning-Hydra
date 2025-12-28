## **From Official Code & Dataset**: [wurenkai/UWF-RHS-Dataset-and-MASNet](https://github.com/wurenkai/UWF-RHS-Dataset-and-MASNet)

### Dataset Introduction

This is the UWF-RHS dataset presented in 'Automatic Segmentation of Hemorrhages in the Ultra-wide Field Retina: Multi-scale Attention Subtraction Networks and An Ultra-wide Field Retinal Hemorrhage Dataset', please see the [article](https://doi.org/10.1109/JBHI.2024.3457512) and [codebase](https://github.com/wurenkai/UWF-RHS-Dataset-and-MASNet) for details on how to use it.

Run the Enhanced.py file when you need to get the same 2580 images as in the paper. You will then get 5160 images in the Enhanced folder, which includes the enhanced images and masks.

Note: If you need to perform splitting the dataset into training set, validation set and test set, you should first perform a random division of 215 images. After that run the Enhanced.py file for the respective training, validation and test sets.

If you use our dataset and methods, please cite our article:
```
@article{wu2024automatic,
  title={Automatic Segmentation of Hemorrhages in the Ultra-wide Field Retina: Multi-scale Attention Subtraction Networks and An Ultra-wide Field Retinal Hemorrhage Dataset},
  author={Wu, Renkai and Liang, Pengchen and Huang, Yiqi and Chang, Qing and Yao, Huiping},
  journal={IEEE Journal of Biomedical and Health Informatics},
  year={2024},
  publisher={IEEE}
}
```



**Some supplementary operations I provided**

You can use `document_handle.py` to split the dataset and use `dataset_type_change.py` to generate `.npy` files.