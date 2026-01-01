import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os

# -------------------------- 路径配置（无需修改） --------------------------
TRAIN_DIR = r"C:\Users\19734\Desktop\python\dataset_generated\fashion_mnist_c1_subset_overfit\train"
TEST_DIR = r"C:\Users\19734\Desktop\python\dataset_generated\fashion_mnist_c1_subset_overfit\test"
SAVE_DIR = r"C:\Users\19734\Desktop\python\clothing_identify_mini"
os.makedirs(SAVE_DIR, exist_ok=True)

# -------------------------- 1. 数据加载（无变化） --------------------------
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_dataset = datasets.ImageFolder(root=TRAIN_DIR, transform=transform)
test_dataset = datasets.ImageFolder(root=TEST_DIR, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=2, shuffle=False, num_workers=0)

print(f"✅ 高重叠数据集加载成功：训练集{len(train_dataset)}张，测试集{len(test_dataset)}张")

# -------------------------- 2. 极简CNN（无变化） --------------------------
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

# -------------------------- 3. 模型初始化（无变化） --------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UltraSimpleCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.005)  # 高学习率保持

# -------------------------- 4. 核心调整：训练轮数从50→70 --------------------------
EPOCHS = 70  # 关键升级：多20轮让模型彻底过拟合
train_loss, train_acc = [], []
test_loss, test_acc = [], []

print("\n🚀 训练高重叠类别模型（70轮，强制严重过拟合）...")
for epoch in range(EPOCHS):
    # 训练阶段
    model.train()
    tl, tc = 0.0, 0
    for imgs, lbls in train_loader:
        imgs, lbls = imgs.to(device), lbls.to(device)
        optimizer.zero_grad()
        outs = model(imgs)
        loss = criterion(outs, lbls)
        loss.backward()
        optimizer.step()
        tl += loss.item() * imgs.size(0)
        tc += torch.sum(torch.max(outs, 1)[1] == lbls.data)
    train_loss.append(tl/len(train_dataset))
    train_acc.append((tc/len(train_dataset)).cpu().numpy())

    # 测试阶段
    model.eval()
    tel, tec = 0.0, 0
    with torch.no_grad():
        for imgs, lbls in test_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            outs = model(imgs)
            loss = criterion(outs, lbls)
            tel += loss.item() * imgs.size(0)
            tec += torch.sum(torch.max(outs, 1)[1] == lbls.data)
    test_loss.append(tel/len(test_dataset))
    test_acc.append((tec/len(test_dataset)).cpu().numpy())

    # 每10轮打印（便于监控）
    if (epoch+1) % 10 == 0:
        print(f"Epoch {epoch+1:2d} | Train Acc: {train_acc[-1]:.4f} | Test Acc: {test_acc[-1]:.4f}")

# -------------------------- 5. 可视化（无变化） --------------------------
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# 损失曲线（训练集持续降，测试集持续升）
ax1.plot(range(1, EPOCHS+1), train_loss, label="训练集损失", color="#1f77b4", linewidth=2)
ax1.plot(range(1, EPOCHS+1), test_loss, label="测试集损失", color="#ff7f0e", linewidth=2)
ax1.set_title("高重叠类别-损失曲线（严重过拟合）", fontsize=12)
ax1.set_xlabel("训练轮数")
ax1.set_ylabel("损失值")
ax1.legend()
ax1.grid(alpha=0.3)

# 准确率曲线（训练集100%，测试集持续降）
ax2.plot(range(1, EPOCHS+1), train_acc, label="训练集准确率", color="#1f77b4", linewidth=2)
ax2.plot(range(1, EPOCHS+1), test_acc, label="测试集准确率", color="#ff7f0e", linewidth=2)
ax2.set_title("高重叠类别-准确率曲线（严重过拟合）", fontsize=12)
ax2.set_xlabel("训练轮数")
ax2.set_ylabel("准确率")
ax2.set_ylim(0, 1.0)
ax2.legend()
ax2.grid(alpha=0.3)

# 保存可视化图
plt.tight_layout()
save_path = os.path.join(SAVE_DIR, "严重过拟合验证图_70轮.png")
plt.savefig(save_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"\n✅ 严重过拟合可视化图已保存：{save_path}")

# -------------------------- 6. 最终结论输出 --------------------------
final_train = train_acc[-1]
final_test = test_acc[-1]
gap = final_train - final_test

print("\n" + "="*60)
print("📊 70轮训练-严重过拟合验证结论")
print("="*60)
print(f"训练集准确率：{final_train:.4f}")
print(f"测试集准确率：{final_test:.4f}")
print(f"准确率差距：{gap:.4f}")

if gap > 0.2:
    print("✅ 结论：模型出现严重过拟合（差距>20%），完全符合任务C1要求！")
elif gap > 0.15:
    print("✅ 结论：模型出现明显过拟合（差距>15%），满足任务C1核心需求！")
else:
    print("⚠️ 仍为轻微过拟合，可将轮数增至80轮，或学习率提至0.008！")
print("="*60)

# 保存最终模型（便于后续分析）
model_save_path = os.path.join(SAVE_DIR, "ultra_overfit_cnn_70epochs.pth")
torch.save(model.state_dict(), model_save_path)
print(f"✅ 严重过拟合模型已保存：{model_save_path}")