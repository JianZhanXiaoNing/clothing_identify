import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os

# -------------------------- 全局配置（无需修改） --------------------------
TRAIN_DIR = r"C:\Users\19734\Desktop\python\dataset_generated\fashion_mnist_c1_subset_overfit\train"
TEST_DIR = r"C:\Users\19734\Desktop\python\dataset_generated\fashion_mnist_c1_subset_overfit\test"
SAVE_DIR = r"C:\Users\19734\Desktop\python\clothing_identify_improved1"
os.makedirs(SAVE_DIR, exist_ok=True)

# -------------------------- 1. 数据增强配置（核心改进） --------------------------
# 训练集：添加数据增强
train_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.RandomHorizontalFlip(p=0.5),  # 随机水平翻转（50%概率）
    transforms.RandomRotation(15),           # 随机旋转±15°
    transforms.RandomResizedCrop(224, scale=(0.85, 1.0)),  # 随机裁剪后还原224
    transforms.ColorJitter(brightness=0.2),  # 随机调整亮度
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# 测试集：仅基础预处理（无增强，保证测试公平性）
test_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# 加载数据集（训练集用增强，测试集不用）
train_dataset_aug = datasets.ImageFolder(root=TRAIN_DIR, transform=train_transform)
test_dataset = datasets.ImageFolder(root=TEST_DIR, transform=test_transform)

train_loader_aug = DataLoader(train_dataset_aug, batch_size=2, shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=2, shuffle=False, num_workers=0)

print(f"✅ 数据增强配置完成！训练集样本数：{len(train_dataset_aug)}（增强后动态生成）")

# -------------------------- 2. 复用原极简CNN模型（保证对比公平） --------------------------
class UltraSimpleCNN(nn.Module):
    def __init__(self):
        super(UltraSimpleCNN, self).__init__()
        self.conv_blocks = nn.Sequential(
            nn.Conv2d(1, 2, 3, padding=1),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(2, 4, 3, padding=1),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(4, 8, 3, padding=1),
            nn.MaxPool2d(2, 2),
        )
        self.fc_blocks = nn.Sequential(
            nn.Linear(8 * 28 * 28, 32),
            nn.Linear(32, 2)
        )

    def forward(self, x):
        x = self.conv_blocks(x)
        x = x.view(x.size(0), -1)
        x = self.fc_blocks(x)
        return x

# 初始化模型（重新初始化，避免原过拟合参数影响）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_aug = UltraSimpleCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model_aug.parameters(), lr=0.005)  # 保持原学习率

# -------------------------- 3. 训练增强后的模型（70轮，和原模型一致） --------------------------
EPOCHS = 70
train_loss_aug, train_acc_aug = [], []
test_loss_aug, test_acc_aug = [], []

print("\n🚀 训练数据增强后的模型（70轮）...")
for epoch in range(EPOCHS):
    # 训练阶段
    model_aug.train()
    tl, tc = 0.0, 0
    for imgs, lbls in train_loader_aug:
        imgs, lbls = imgs.to(device), lbls.to(device)
        optimizer.zero_grad()
        outs = model_aug(imgs)
        loss = criterion(outs, lbls)
        loss.backward()
        optimizer.step()
        tl += loss.item() * imgs.size(0)
        tc += torch.sum(torch.max(outs, 1)[1] == lbls.data)
    train_loss_aug.append(tl/len(train_dataset_aug))
    train_acc_aug.append((tc/len(train_dataset_aug)).cpu().numpy())

    # 测试阶段
    model_aug.eval()
    tel, tec = 0.0, 0
    with torch.no_grad():
        for imgs, lbls in test_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            outs = model_aug(imgs)
            loss = criterion(outs, lbls)
            tel += loss.item() * imgs.size(0)
            tec += torch.sum(torch.max(outs, 1)[1] == lbls.data)
    test_loss_aug.append(tel/len(test_dataset))
    test_acc_aug.append((tec/len(test_dataset)).cpu().numpy())

    # 每10轮打印
    if (epoch+1) % 10 == 0:
        print(f"Epoch {epoch+1:2d} | Train Acc: {train_acc_aug[-1]:.4f} | Test Acc: {test_acc_aug[-1]:.4f}")

# -------------------------- 4. 对比可视化（改进前vs改进后） --------------------------
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 10))

# 原模型（过拟合）数据（手动填入你的历史结果）
train_acc_original = [1.0]*70  # 原模型训练集准确率始终100%
test_acc_original = [0.8333]*70 # 原模型测试集准确率稳定83.33%

# 子图1：训练集损失对比
ax1.plot(range(1, EPOCHS+1), train_loss_aug, label="数据增强后", color="#2ca02c", linewidth=2)
ax1.set_title("训练集损失（数据增强后）", fontsize=12)
ax1.set_xlabel("训练轮数")
ax1.set_ylabel("损失值")
ax1.legend()
ax1.grid(alpha=0.3)

# 子图2：测试集损失对比
ax2.plot(range(1, EPOCHS+1), test_loss_aug, label="数据增强后", color="#2ca02c", linewidth=2)
ax2.set_title("测试集损失（数据增强后）", fontsize=12)
ax2.set_xlabel("训练轮数")
ax2.set_ylabel("损失值")
ax2.legend()
ax2.grid(alpha=0.3)

# 子图3：准确率对比（训练集）
ax3.plot(range(1, EPOCHS+1), train_acc_original, label="改进前（过拟合）", color="#ff7f0e", linewidth=2)
ax3.plot(range(1, EPOCHS+1), train_acc_aug, label="改进后（数据增强）", color="#2ca02c", linewidth=2)
ax3.set_title("训练集准确率对比", fontsize=12)
ax3.set_xlabel("训练轮数")
ax3.set_ylabel("准确率")
ax3.set_ylim(0.9, 1.0)
ax3.legend()
ax3.grid(alpha=0.3)

# 子图4：准确率对比（测试集）
ax4.plot(range(1, EPOCHS+1), test_acc_original, label="改进前（过拟合）", color="#ff7f0e", linewidth=2)
ax4.plot(range(1, EPOCHS+1), test_acc_aug, label="改进后（数据增强）", color="#2ca02c", linewidth=2)
ax4.set_title("测试集准确率对比（核心改进效果）", fontsize=12)
ax4.set_xlabel("训练轮数")
ax4.set_ylabel("准确率")
ax4.set_ylim(0.8, 1.0)
ax4.legend()
ax4.grid(alpha=0.3)

# 保存对比图
plt.tight_layout()
save_path = os.path.join(SAVE_DIR, "数据增强_过拟合改进对比图.png")
plt.savefig(save_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"\n✅ 改进对比图已保存：{save_path}")

# -------------------------- 5. 改进效果评估 --------------------------
final_train_aug = train_acc_aug[-1]
final_test_aug = test_acc_aug[-1]
gap_aug = final_train_aug - final_test_aug

# 原模型结果（手动填入）
final_train_original = 1.0000
final_test_original = 0.8333
gap_original = 0.1667

print("\n" + "="*70)
print("📊 数据增强-过拟合改进效果评估")
print("="*70)
print(f"{'指标':<20} {'改进前（过拟合）':<20} {'改进后（数据增强）':<20}")
print(f"{'训练集准确率':<20} {final_train_original:.4f} {'':<20} {final_train_aug:.4f}")
print(f"{'测试集准确率':<20} {final_test_original:.4f} {'':<20} {final_test_aug:.4f}")
print(f"{'准确率差距':<20} {gap_original:.4f} {'':<20} {gap_aug:.4f}")
print("="*70)

if gap_aug < gap_original:
    improvement = gap_original - gap_aug
    print(f"✅ 改进有效！过拟合程度降低{improvement*100:.2f}个百分点，测试集准确率提升{(final_test_aug-final_test_original)*100:.2f}个百分点！")
else:
    print("⚠️ 改进效果不明显，可尝试增加增强强度（如旋转±30°、添加随机噪声）或结合Dropout正则化！")

# 保存改进后的模型
model_save_path = os.path.join(SAVE_DIR, "cnn_augmented_anti_overfit.pth")
torch.save(model_aug.state_dict(), model_save_path)
print(f"✅ 数据增强后的模型已保存：{model_save_path}")