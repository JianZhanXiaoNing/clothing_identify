import pandas as pd
import numpy as np
import os
from PIL import Image
from sklearn.model_selection import train_test_split

# 配置路径
INPUT_CSV = r"C:\Users\19734\Desktop\fashion\fashion-mnist_test.csv"
OUTPUT_DIR = r"C:\Users\19734\Desktop\python\dataset_generated\fashion_mnist_c1_subset_overfit"

def create_overfit_dataset():
    # 读取数据
    df = pd.read_csv(INPUT_CSV)
    # 选择高度重叠的类别：0=T-shirt，6=Shirt（衬衫）
    TARGET_CLASSES = [0, 6]
    SAMPLES_PER_CLASS = 20
    df_subset = pd.DataFrame()
    for cls in TARGET_CLASSES:
        cls_data = df[df['label'] == cls].head(SAMPLES_PER_CLASS)
        df_subset = pd.concat([df_subset, cls_data], ignore_index=True)

    # 7:3划分（总40张→训练28，测试12）
    train_data, test_data = train_test_split(
        df_subset, test_size=0.3, stratify=df_subset['label'], random_state=42
    )

    # 类别映射
    fashion_mnist_labels = {0: 'T-shirt', 6: 'Shirt'}

    # 创建目录
    for split in ['train', 'test']:
        for cls in TARGET_CLASSES:
            cls_dir = os.path.join(OUTPUT_DIR, split, fashion_mnist_labels[cls])
            os.makedirs(cls_dir, exist_ok=True)

    # 保存图像
    def save_images(data, split_name):
        for idx, row in data.iterrows():
            label = row['label']
            pixel_data = row.iloc[1:].values.astype(np.uint8).reshape(28, 28)
            img = Image.fromarray(pixel_data, mode='L').resize((224, 224), Image.Resampling.LANCZOS)
            save_path = os.path.join(
                OUTPUT_DIR, split_name, fashion_mnist_labels[label],
                f"{fashion_mnist_labels[label]}_{idx:03d}.png"
            )
            img.save(save_path)

    save_images(train_data, 'train')
    save_images(test_data, 'test')

    # 统计
    print("=== 高重叠类别数据集生成完成 ===")
    print(f"路径：{OUTPUT_DIR}")
    print(f"训练集：{len(train_data)}张 | 测试集：{len(test_data)}张")
    print(f"类别：T-shirt（{len(train_data[train_data['label']==0])}张）、Shirt（{len(train_data[train_data['label']==6])}张）")

create_overfit_dataset()
# import pandas as pd
# import numpy as np
# import os
# from PIL import Image
# from sklearn.model_selection import train_test_split
#
#
# def create_fashion_mnist_subset(input_csv_path,
#                                 output_data_dir,
#                                 target_classes=[0, 1],  # 可修改：0=T-shirt,1=Trouser,2=Pullover等
#                                 samples_per_class=30,  # 可修改：每类20-80张（建议值）
#                                 img_size=(224, 224),  # 可修改：128×128（轻量化）或224×224
#                                 test_size=0.3):  # 固定7:3划分，无需修改
#
#     # 1. 读取并筛选数据
#     df = pd.read_csv(input_csv_path)
#     df_subset = pd.DataFrame()
#     for cls in target_classes:
#         cls_data = df[df['label'] == cls].head(samples_per_class)
#         df_subset = pd.concat([df_subset, cls_data], ignore_index=True)
#
#     # 2. 按类别比例划分训练/测试集
#     train_data, test_data = train_test_split(
#         df_subset, test_size=test_size, stratify=df_subset['label'], random_state=42
#     )
#
#     # 3. 定义类别名称映射（便于文件夹命名）
#     fashion_mnist_labels = {
#         0: 'T-shirt_top', 1: 'Trouser', 2: 'Pullover', 3: 'Dress', 4: 'Coat',
#         5: 'Sandal', 6: 'Shirt', 7: 'Sneaker', 8: 'Bag', 9: 'Ankle_boot'
#     }
#
#     # 4. 创建目录结构
#     for split in ['train', 'test']:
#         for cls in target_classes:
#             cls_dir = os.path.join(output_data_dir, split, fashion_mnist_labels[cls])
#             os.makedirs(cls_dir, exist_ok=True)
#
#     # 5. 保存图像（CSV像素→灰度图）
#     def save_images(data, split_name):
#         for idx, row in data.iterrows():
#             label = row['label']
#             pixel_data = row.iloc[1:].values.astype(np.uint8).reshape(28, 28)
#             img = Image.fromarray(pixel_data, mode='L').resize(img_size, Image.Resampling.LANCZOS)
#             save_path = os.path.join(
#                 output_data_dir, split_name, fashion_mnist_labels[label],
#                 f"{fashion_mnist_labels[label]}_{idx:03d}.png"
#             )
#             img.save(save_path)
#
#     save_images(train_data, 'train')
#     save_images(test_data, 'test')
#
#     # 6. 输出统计结果
#     print("=== 数据集生成完成 ===")
#     print(f"根目录：{output_data_dir}")
#     for split, data in [('训练集', train_data), ('测试集', test_data)]:
#         print(f"\n{split}：")
#         for cls in target_classes:
#             print(f"  - {fashion_mnist_labels[cls]}：{len(data[data['label'] == cls])}张")
#
#
# # -------------------------- 本地运行时修改此部分路径 --------------------------
# INPUT_CSV = "C:/Users/19734/Desktop/fashion/fashion-mnist_test.csv"  # 如"E:/data/fashion-mnist_test.csv"
# OUTPUT_DIR = "C:/Users/19734/Desktop/python/dataset_generated/fashion_mnist_c1_subset"  # 如"E:/data/Fashion_MNIST_C1_Dataset"
# # ------------------------------------------------------------------------------
#
# # 执行函数
# if __name__ == "__main__":
#     create_fashion_mnist_subset(INPUT_CSV, OUTPUT_DIR)
