import os
import numpy as np
from PIL import Image


def images_to_npy(folder_path):
    img_arrays = []
    for filename in os.listdir(folder_path):
        if filename.endswith(('png', 'jpg', 'jpeg')):
            file_path = os.path.join(folder_path, filename)
            img = Image.open(file_path)
            img_array = np.array(img)
            img_arrays.append(img_array)
            print(f"Processed image {filename}")
    return img_arrays


def concatenate_npy_files(img_arrays, output_file):
    if len(img_arrays) == 0:
        print("没有找到任何图片进行处理")
        return

    concatenated_array = np.stack(img_arrays, axis=0)

    np.save(output_file, concatenated_array)
    print(f"已保存拼接后的.npy文件至{output_file}")

all_path = r"your/data/path"
output_path = os.path.join(all_path,"output")
folder_splits = ['train','test','val']

for i in folder_splits:
    image_folder_path = os.path.join(output_path, i, 'images')
    image_output_file = os.path.join(output_path, 'data_' + i + '.npy')
    img_arrays = images_to_npy(image_folder_path)
    concatenate_npy_files(img_arrays, image_output_file)

    mask_folder_path = os.path.join(output_path, i, 'masks')
    mask_output_file = os.path.join(output_path, 'mask_' + i + '.npy')
    img_arrays = images_to_npy(mask_folder_path)
    concatenate_npy_files(img_arrays, mask_output_file)
