import os
import shutil
from sklearn.model_selection import train_test_split

all_path = r"your/data/path"
original_image_path = os.path.join(all_path,"images")
original_mask_path = os.path.join(all_path,"masks")
output_path = os.path.join(all_path,"output")

image_document_name = os.listdir(original_image_path)
mask_document_name = os.listdir(original_mask_path)
image_files = []
image_split = []
mask_split = []

for i in image_document_name:
    if i.endswith(".png"):
        image_files.append(i)

for i in image_files:
    image_split.append(os.path.splitext(i)[0])

for i in image_split:
    mask_path = os.path.join(original_mask_path,i+'.png')
    if os.path.exists(mask_path):
        mask_split.append(i)

# 划分数据集-训练集70%，验证集15%，测试集15%
train_name, remain_document = train_test_split(
    image_split,
    train_size = 0.7,
    random_state=50
)

val_name, test_name = train_test_split(
    remain_document,
    train_size = 0.5,
    random_state=50
)

# 划分新的数据集文件夹
folder_splits = ['train','test','val']

for i in folder_splits:
    os.makedirs(os.path.join(output_path,i,'images'),exist_ok=True)
    os.makedirs(os.path.join(output_path,i,'masks'),exist_ok=True)

# 训练集复制并重命名文件
for new_name, old_name in enumerate(train_name):
    new_name = str(new_name).zfill(4) + '.png'
    # 原始路径
    original_img = os.path.join(original_image_path, old_name + ".png")
    original_mask = os.path.join(original_mask_path, old_name + ".png")
    # 新路径
    new_img = os.path.join(output_path, 'train', 'images', new_name)
    new_mask = os.path.join(output_path, 'train', 'masks', new_name)
    # 复制文件
    shutil.copy(original_img, new_img)
    shutil.copy(original_mask, new_mask)


# 测试集复制并重命名文件
for new_name, old_name in enumerate(test_name):
    new_name = str(new_name).zfill(4) + '.png'
    # 原始路径
    original_img = os.path.join(original_image_path, old_name + ".png")
    original_mask = os.path.join(original_mask_path, old_name + ".png")
    # 新路径
    new_img = os.path.join(output_path, 'test', 'images', new_name)
    new_mask = os.path.join(output_path, 'test', 'masks', new_name)
    # 复制文件
    shutil.copy(original_img, new_img)
    shutil.copy(original_mask, new_mask)


# 验证集复制并重命名文件
for new_name, old_name in enumerate(val_name):
    new_name = str(new_name).zfill(4) + '.png'
    # 原始路径
    original_img = os.path.join(original_image_path, old_name + ".png")
    original_mask = os.path.join(original_mask_path, old_name + ".png")
    # 新路径
    new_img = os.path.join(output_path, 'val', 'images', new_name)
    new_mask = os.path.join(output_path, 'val', 'masks', new_name)
    # 复制文件
    shutil.copy(original_img, new_img)
    shutil.copy(original_mask, new_mask)












