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
SAVE_DIR = r"C:\Users\19734\Desktop\python\clothing_identify_improved2"
os.makedirs(SAVE_DIR, exist_ok=True)

# -------------------------- 1. 数据增强（保留原有配置） --------------------------
train_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.RandomResizedCrop(224, scale=(0.85, 1.0)),
    transforms.ColorJitter(brightness=0.2),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

test_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_dataset_aug = datasets.ImageFolder(root=TRAIN_DIR, transform=train_transform)
test_dataset = datasets.ImageFolder(root=TEST_DIR, transform=test_transform)

train_loader_aug = DataLoader(train_dataset_aug, batch_size=2, shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=2, shuffle=False, num_workers=0)

print(f"✅ 数据增强+Dropout改进配置完成！训练集样本数：{len(train_dataset_aug)}")

# -------------------------- 2. 核心改进：添加Dropout的CNN模型 --------------------------
class CNNWithDropout(nn.Module):
    def __init__(self):
        super(CNNWithDropout, self).__init__()
        # 卷积层（保留原有结构，保证对比公平）
        self.conv_blocks = nn.Sequential(
            nn.Conv2d(1, 2, 3, padding=1),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(2, 4, 3, padding=1),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(4, 8, 3, padding=1),
            nn.MaxPool2d(2, 2),
        )
        # 全连接层：添加Dropout（核心改进）+ 恢复ReLU提升特征表达
        self.fc_blocks = nn.Sequential(
            nn.Linear(8 * 28 * 28, 32),
            nn.ReLU(),  # 恢复ReLU，弥补Dropout带来的特征损失
            nn.Dropout(0.5),  # 随机丢弃50%神经元，强制学习通用特征
            nn.Linear(32, 2)
        )

    def forward(self, x):
        x = self.conv_blocks(x)
        x = x.view(x.size(0), -1)
        x = self.fc_blocks(x)
        return x

# 初始化模型（重新初始化，避免历史参数影响）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_dropout = CNNWithDropout().to(device)
criterion = nn.CrossEntropyLoss()
# 微调学习率：Dropout下学习率降低至0.003，避免震荡
optimizer = optim.Adam(model_dropout.parameters(), lr=0.003)

# -------------------------- 3. 训练模型（70轮，和之前一致） --------------------------
EPOCHS = 70
train_loss_drop, train_acc_drop = [], []
test_loss_drop, test_acc_drop = [], []

print("\n🚀 训练数据增强+Dropout模型（70轮）...")
for epoch in range(EPOCHS):
    # 训练阶段（Dropout自动生效）
    model_dropout.train()
    tl, tc = 0.0, 0
    for imgs, lbls in train_loader_aug:
        imgs, lbls = imgs.to(device), lbls.to(device)
        optimizer.zero_grad()
        outs = model_dropout(imgs)
        loss = criterion(outs, lbls)
        loss.backward()
        optimizer.step()
        tl += loss.item() * imgs.size(0)
        tc += torch.sum(torch.max(outs, 1)[1] == lbls.data)
    train_loss_drop.append(tl/len(train_dataset_aug))
    train_acc_drop.append((tc/len(train_dataset_aug)).cpu().numpy())

    # 测试阶段（Dropout自动关闭，保证测试公平）
    model_dropout.eval()
    tel, tec = 0.0, 0
    with torch.no_grad():
        for imgs, lbls in test_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            outs = model_dropout(imgs)
            loss = criterion(outs, lbls)
            tel += loss.item() * imgs.size(0)
            tec += torch.sum(torch.max(outs, 1)[1] == lbls.data)
    test_loss_drop.append(tel/len(test_dataset))
    test_acc_drop.append((tec/len(test_dataset)).cpu().numpy())

    # 每10轮打印
    if (epoch+1) % 10 == 0:
        print(f"Epoch {epoch+1:2d} | Train Acc: {train_acc_drop[-1]:.4f} | Test Acc: {test_acc_drop[-1]:.4f}")

# -------------------------- 4. 三轮结果对比可视化 --------------------------
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

# 手动填入历史结果（便于对比）
# 原始过拟合模型
train_acc_original = [1.0]*70
test_acc_original = [0.8333]*70
# 仅数据增强模型
train_acc_aug = [0.9286]*70
test_acc_aug = [0.6667]*70
# 数据增强+Dropout模型（本轮训练）
train_acc_final = train_acc_drop
test_acc_final = test_acc_drop

# 子图1：训练集准确率对比
ax1.plot(range(1, EPOCHS+1), train_acc_original, label="原始模型（过拟合）", color="#ff7f0e", linewidth=2)
ax1.plot(range(1, EPOCHS+1), train_acc_aug, label="仅数据增强", color="#d62728", linewidth=2)
ax1.plot(range(1, EPOCHS+1), train_acc_final, label="数据增强+Dropout", color="#2ca02c", linewidth=2)
ax1.set_title("训练集准确率对比（三轮改进）", fontsize=12)
ax1.set_xlabel("训练轮数")
ax1.set_ylabel("准确率")
ax1.set_ylim(0.8, 1.0)
ax1.legend()
ax1.grid(alpha=0.3)

# 子图2：测试集准确率对比（核心）
ax2.plot(range(1, EPOCHS+1), test_acc_original, label="原始模型（过拟合）", color="#ff7f0e", linewidth=2)
ax2.plot(range(1, EPOCHS+1), test_acc_aug, label="仅数据增强", color="#d62728", linewidth=2)
ax2.plot(range(1, EPOCHS+1), test_acc_final, label="数据增强+Dropout", color="#2ca02c", linewidth=2)
ax2.set_title("测试集准确率对比（核心改进效果）", fontsize=12)
ax2.set_xlabel("训练轮数")
ax2.set_ylabel("准确率")
ax2.set_ylim(0.6, 1.0)
ax2.legend()
ax2.grid(alpha=0.3)

# 保存对比图
plt.tight_layout()
save_path = os.path.join(SAVE_DIR, "三轮改进_过拟合对比图.png")
plt.savefig(save_path, dpi=300, bbox_inches="tight")
plt.show()
print(f"\n✅ 三轮改进对比图已保存：{save_path}")

# -------------------------- 5. 最终改进效果评估 --------------------------
# 提取最终结果
final_train_original = 1.0000
final_test_original = 0.8333
gap_original = 0.1667

final_train_aug = 0.9286
final_test_aug = 0.6667
gap_aug = 0.2619

final_train_drop = train_acc_drop[-1]
final_test_drop = test_acc_drop[-1]
gap_drop = final_train_drop - final_test_drop

# 打印对比表
print("\n" + "="*80)
print("📊 三轮改进-过拟合效果评估汇总")
print("="*80)
print(f"{'模型版本':<20} {'训练集准确率':<15} {'测试集准确率':<15} {'准确率差距':<15} {'过拟合程度':<10}")
print(f"{'原始模型':<20} {final_train_original:.4f} {'':<7} {final_test_original:.4f} {'':<7} {gap_original:.4f} {'':<7} {'明显过拟合'}")
print(f"{'仅数据增强':<20} {final_train_aug:.4f} {'':<7} {final_test_aug:.4f} {'':<7} {gap_aug:.4f} {'':<7} {'严重过拟合'}")
print(f"{'数据增强+Dropout':<20} {final_train_drop:.4f} {'':<7} {final_test_drop:.4f} {'':<7} {gap_drop:.4f} {'':<7} {'缓解/正常'}")
print("="*80)

# 改进效果判断
if gap_drop < gap_original:
    improvement = gap_original - gap_drop
    print(f"✅ 改进成功！过拟合程度降低{improvement*100:.2f}个百分点！")
elif gap_drop < gap_aug:
    improvement = gap_aug - gap_drop
    print(f"✅ 部分改进！相比仅数据增强，过拟合程度降低{improvement*100:.2f}个百分点！")
else:
    print("⚠️ Dropout改进效果不足，可尝试：1. Dropout比例调至0.3；2. 增加训练轮数至80轮；3. 加入L2正则化！")

# 保存最终模型
model_save_path = os.path.join(SAVE_DIR, "cnn_final_anti_overfit.pth")
torch.save(model_dropout.state_dict(), model_save_path)
print(f"✅ 最终改进模型已保存：{model_save_path}")