import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from PIL import Image
import warnings
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm   # 新增进度条库

warnings.filterwarnings('ignore')

# ===================== 全局设置 =====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 32  # 分类任务可以使用较大的批次
EPOCHS = 200
IMG_SIZE = (224, 224)  # 分类任务标准尺寸
LEARNING_RATE = 0.001
NUM_WORKERS = 4 if DEVICE.type == "cuda" else 0
BEST_MODEL_PATH = "flower_faster_rcnn_backbone_best.pt"

# ===================== 花朵类别定义 =====================
CLASS_NAMES = [
    "向日葵", "康乃馨", "木兰", "杜鹃花", "桂花",
    "桃花", "梅花", "水仙花", "洛神花", "牡丹",
    "牵牛花", "玫瑰", "茉莉花", "荷花", "菊花",
    "蒲公英", "薰衣草", "郁金香", "风信子", "鸢尾花"
]
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}

print("=" * 60)
print(f"设备: {DEVICE}")
print(f"类别数: {NUM_CLASSES}")
print(f"类别列表: {CLASS_NAMES}")
print("=" * 60)


# ===================== Faster R-CNN Backbone模型 =====================
class FasterRCNNBackboneClassifier(nn.Module):
    """
    使用Faster R-CNN的backbone作为特征提取器 + 分类头
    利用预训练的检测模型中的特征提取部分
    """

    def __init__(self, num_classes, pretrained=True):
        super(FasterRCNNBackboneClassifier, self).__init__()

        print("📦 加载Faster R-CNN预训练模型...")
        # 加载预训练的Faster R-CNN模型
        faster_rcnn = fasterrcnn_resnet50_fpn(pretrained=pretrained)

        # 提取backbone (ResNet50 + FPN)
        self.backbone = faster_rcnn.backbone
        print("✅ Backbone加载完成")

        # FPN backbone的输出通道数（所有层级都是256）
        self.fpn_channels = 256

        # 分类头 - 使用最高分辨率的特征图(P2层)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),  # 全局平均池化 [B, 256, 1, 1]
            nn.Flatten(),  # [B, 256]
            nn.Dropout(0.3),
            nn.Linear(self.fpn_channels, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

        # 打印模型参数数量
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"📊 模型总参数: {total_params:,}")
        print(f"📊 可训练参数: {trainable_params:,}")

    def forward(self, x):
        # 通过backbone提取特征
        # features是字典，包含不同尺度的特征图: '0'(P2), '1'(P3), '2'(P4), '3'(P5), 'pool'
        features = self.backbone(x)

        # 使用最高分辨率的特征图(P2层)，对应键'0'
        # 形状: [batch_size, 256, H/4, W/4]
        x = features['0']

        # 通过分类头
        x = self.classifier(x)

        return x


# ===================== 数据集类 =====================
class FlowerDataset(Dataset):
    """花朵分类数据集"""

    def __init__(self, root_dir, transform=None, is_training=True):
        self.root_dir = root_dir
        self.transform = transform
        self.is_training = is_training
        self.images = []
        self.labels = []

        # 遍历所有类别文件夹
        for class_name in CLASS_NAMES:
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.exists(class_dir):
                print(f"⚠️ 警告：类别文件夹不存在 - {class_dir}")
                continue

            # 获取该类别所有图片
            valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
            class_images = [f for f in os.listdir(class_dir)
                            if f.lower().endswith(valid_extensions)]

            for img_name in class_images:
                img_path = os.path.join(class_dir, img_name)
                self.images.append(img_path)
                self.labels.append(CLASS_TO_IDX[class_name])

        print(f"   找到 {len(self.images)} 张图片")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]

        # 加载图片
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"❌ 加载图片失败: {img_path}, 错误: {e}")
            # 返回一个随机的图片和标签作为替代
            return self.__getitem__(np.random.randint(0, len(self.images)))

        # 应用变换
        if self.transform:
            image = self.transform(image)

        return image, label


# ===================== 数据增强 =====================
def get_transforms():
    """
    获取训练和验证的数据变换
    使用ImageNet的标准化参数
    """

    # 训练集增强
    train_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(IMG_SIZE[0], scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # 验证/测试集变换
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMG_SIZE[0]),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    return train_transform, val_transform


# ===================== 训练函数（改进版）=====================
def train_model():
    """训练Faster R-CNN Backbone模型（带进度条、混合精度、曲线绘制）"""

    print("\n" + "=" * 60)
    print("🚀 开始训练 Faster R-CNN Backbone 分类模型")
    print("=" * 60)

    # 数据集路径
    data_root = r"D:\毕业设计\代码\flower_dataset_high_quality"
    train_dir = os.path.join(data_root, "train")
    val_dir = os.path.join(data_root, "val")

    # 检查路径
    if not os.path.exists(train_dir):
        print(f"❌ 训练集路径不存在：{train_dir}")
        return None
    if not os.path.exists(val_dir):
        print(f"❌ 验证集路径不存在：{val_dir}")
        return None

    # 数据变换
    train_transform, val_transform = get_transforms()

    # 加载数据集
    print("\n📂 加载训练集...")
    train_dataset = FlowerDataset(train_dir, train_transform, is_training=True)

    print("\n📂 加载验证集...")
    val_dataset = FlowerDataset(val_dir, val_transform, is_training=False)

    if len(train_dataset) == 0:
        print("❌ 训练集为空！")
        return None
    if len(val_dataset) == 0:
        print("❌ 验证集为空！")
        return None

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True if DEVICE.type == "cuda" else False,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE * 2,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True if DEVICE.type == "cuda" else False
    )

    print(f"\n✅ 训练集: {len(train_dataset)} 张图片, {len(train_loader)} 个批次")
    print(f"✅ 验证集: {len(val_dataset)} 张图片, {len(val_loader)} 个批次")

    # 创建模型
    print("\n📦 初始化模型...")
    model = FasterRCNNBackboneClassifier(NUM_CLASSES, pretrained=True)
    model = model.to(DEVICE)

    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)  # 标签平滑防止过拟合
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)

    # 学习率调度器
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )

    # 混合精度训练（如果GPU支持）
    scaler = torch.cuda.amp.GradScaler() if DEVICE.type == "cuda" else None

    # 训练记录
    best_val_acc = 0.0
    train_losses = []
    val_accs = []
    start_time = time.time()

    print(f"\n🔥 开始训练 (设备: {DEVICE})...")
    print("-" * 60)

    for epoch in range(EPOCHS):
        # ===== 训练阶段 =====
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        # 使用 tqdm 进度条
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{EPOCHS} [Train]')
        for images, labels in pbar:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()

            # 混合精度训练
            if scaler:
                with torch.cuda.amp.autocast():
                    outputs = model(images)
                    loss = criterion(outputs, labels)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 梯度裁剪
                optimizer.step()

            # 统计
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()

            # 更新进度条显示
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*predicted.eq(labels).sum().item()/labels.size(0):.2f}%'
            })

        # 计算平均训练损失和准确率
        avg_train_loss = train_loss / len(train_loader)
        train_acc = 100. * train_correct / train_total
        train_losses.append(avg_train_loss)

        # ===== 验证阶段 =====
        model.eval()
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            pbar_val = tqdm(val_loader, desc=f'Epoch {epoch+1}/{EPOCHS} [Val]')
            for images, labels in pbar_val:
                images, labels = images.to(DEVICE), labels.to(DEVICE)

                outputs = model(images)
                _, predicted = outputs.max(1)

                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

                pbar_val.set_postfix({'acc': f'{100.*val_correct/val_total:.2f}%'})

        val_acc = 100. * val_correct / val_total
        val_accs.append(val_acc)

        # 更新学习率
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        # 计算已用时间
        elapsed_time = time.time() - start_time
        minutes = int(elapsed_time // 60)
        seconds = int(elapsed_time % 60)

        # 打印结果
        print("\n" + "-" * 60)
        print(f"Epoch [{epoch + 1}/{EPOCHS}] 总结:")
        print(f"训练损失: {avg_train_loss:.4f}")
        print(f"训练准确率: {train_acc:.2f}%")
        print(f"验证准确率: {val_acc:.2f}%")
        print(f"学习率: {current_lr:.2e}")
        print(f"已用时间: {minutes}分{seconds}秒")
        print("-" * 60)

        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc

            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': avg_train_loss,
                'train_acc': train_acc,
                'val_acc': val_acc,
                'class_names': CLASS_NAMES,
                'class_to_idx': CLASS_TO_IDX
            }

            torch.save(checkpoint, BEST_MODEL_PATH)
            print(f"✅ 保存最佳模型 (验证准确率: {val_acc:.2f}%)")

    # 训练完成
    total_time = time.time() - start_time
    hours = int(total_time // 3600)
    minutes = int((total_time % 3600) // 60)
    seconds = int(total_time % 60)

    print("\n" + "=" * 60)
    print("🎉 训练完成！")
    print(f"🏆 最佳验证准确率: {best_val_acc:.2f}%")
    print(f"⏱️ 总训练时间: {hours}小时{minutes}分{seconds}秒")
    print(f"📁 模型保存路径: {os.path.abspath(BEST_MODEL_PATH)}")
    print("=" * 60)

    # 绘制训练曲线
    plot_training_curves(train_losses, val_accs)

    return model


# ===================== 绘制训练曲线 =====================
def plot_training_curves(train_losses, val_accs):
    """绘制训练损失和验证准确率曲线"""

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(train_losses) + 1)

    # 训练损失
    ax1.plot(epochs, train_losses, 'b-', linewidth=2, label='训练损失')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('训练损失曲线')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 验证准确率
    ax2.plot(epochs, val_accs, 'r-', linewidth=2, label='验证准确率')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('验证准确率曲线')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 标注最佳准确率
    best_acc = max(val_accs)
    best_epoch = val_accs.index(best_acc) + 1
    ax2.plot(best_epoch, best_acc, 'ro', markersize=10)
    ax2.annotate(f'Best: {best_acc:.2f}%',
                 xy=(best_epoch, best_acc),
                 xytext=(best_epoch + 1, best_acc - 5),
                 arrowprops=dict(arrowstyle='->'))

    plt.tight_layout()
    plt.savefig('faster_rcnn_training_curves.png', dpi=150)
    plt.show()
    print("📊 训练曲线已保存为 faster_rcnn_training_curves.png")


# ===================== 预测函数 =====================
def predict_image(model, image_path, transform):
    """预测单张图片的类别"""

    model.eval()

    # 加载并预处理图片
    try:
        image = Image.open(image_path).convert('RGB')
    except Exception as e:
        print(f"❌ 无法加载图片: {e}")
        return None, 0

    # 显示原图
    plt.figure(figsize=(6, 6))
    plt.imshow(image)
    plt.axis('off')
    plt.title('输入图片')
    plt.show()

    # 预处理
    image_tensor = transform(image).unsqueeze(0).to(DEVICE)

    # 预测
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

    pred_class = IDX_TO_CLASS[predicted.item()]
    confidence = confidence.item()

    # 获取所有类别的概率
    all_probs = probabilities[0].cpu().numpy()
    top5_idx = np.argsort(all_probs)[-5:][::-1]

    print(f"\n📊 预测结果:")
    print(f"  预测类别: {pred_class}")
    print(f"  置信度: {confidence:.2%}")
    print(f"\n📈 Top-5 预测:")
    for i, idx in enumerate(top5_idx):
        print(f"  {i + 1}. {IDX_TO_CLASS[idx]}: {all_probs[idx]:.2%}")

    return pred_class, confidence


# ===================== 检查数据集 =====================
def check_dataset():
    """检查数据集结构和统计信息"""

    print("\n🔍 检查数据集结构...")
    data_root = r"D:\毕业设计\代码\flower_dataset_high_quality"

    if not os.path.exists(data_root):
        print(f"❌ 数据集根目录不存在：{data_root}")
        return

    total_stats = {}

    for split in ["train", "val", "test"]:
        split_path = os.path.join(data_root, split)
        if os.path.exists(split_path):
            print(f"\n📁 {split.upper()} 集:")
            split_stats = {}
            total_imgs = 0

            for class_name in CLASS_NAMES:
                class_path = os.path.join(split_path, class_name)
                if os.path.exists(class_path):
                    imgs = [f for f in os.listdir(class_path)
                            if f.lower().endswith(('.jpg', '.png', '.jpeg', '.webp'))]
                    if imgs:
                        split_stats[class_name] = len(imgs)
                        total_imgs += len(imgs)
                        print(f"   {class_name}: {len(imgs)} 张")

            total_stats[split] = {
                'total': total_imgs,
                'per_class': split_stats
            }
            print(f"\n  总计: {total_imgs} 张图片")

    # 打印统计摘要
    print("\n" + "=" * 60)
    print("📊 数据集统计摘要")
    print("=" * 60)
    for split, stats in total_stats.items():
        print(f"{split}: {stats['total']} 张")

    return total_stats


# ===================== 主程序 =====================
if __name__ == "__main__":
    print("=" * 60)
    print("🌻 花朵分类 - Faster R-CNN Backbone 版本（改进版）")
    print("=" * 60)
    print("1. 检查数据集结构")
    print("2. 训练模型")
    print("3. 预测单张图片")
    print("4. 查看模型信息")

    choice = input("\n请选择 (1-4): ").strip()

    if choice == '1':
        check_dataset()

    elif choice == '2':
        model = train_model()

        # 训练完成后询问是否测试
        if model is not None:
            test_now = input("\n是否测试一张图片？(y/n): ").strip().lower()
            if test_now == 'y':
                img_path = input("输入图片路径: ").strip()
                if os.path.exists(img_path):
                    _, val_transform = get_transforms()
                    predict_image(model, img_path, val_transform)
                else:
                    print("❌ 图片不存在")

    elif choice == '3':
        # 加载已训练的模型进行预测
        if os.path.exists(BEST_MODEL_PATH):
            print(f"📦 加载模型: {BEST_MODEL_PATH}")
            checkpoint = torch.load(BEST_MODEL_PATH, map_location=DEVICE)

            # 创建模型并加载权重
            model = FasterRCNNBackboneClassifier(NUM_CLASSES, pretrained=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            model = model.to(DEVICE)

            print(f"✅ 模型加载成功！验证准确率: {checkpoint['val_acc']:.2f}%")

            img_path = input("\n输入图片路径: ").strip()
            if os.path.exists(img_path):
                _, val_transform = get_transforms()
                predict_image(model, img_path, val_transform)
            else:
                print("❌ 图片不存在")
        else:
            print(f"❌ 模型文件不存在: {BEST_MODEL_PATH}")
            print("请先训练模型！")

    elif choice == '4':
        # 显示模型信息
        model = FasterRCNNBackboneClassifier(NUM_CLASSES, pretrained=True)
        print(f"\n📋 模型结构:")
        print(model)

        # 如果有保存的最佳模型，显示其信息
        if os.path.exists(BEST_MODEL_PATH):
            checkpoint = torch.load(BEST_MODEL_PATH, map_location=DEVICE)
            print(f"\n📊 最佳模型信息:")
            print(f"  训练轮次: {checkpoint['epoch']}")
            print(f"  训练损失: {checkpoint['train_loss']:.4f}")
            print(f"  训练准确率: {checkpoint.get('train_acc', 0):.2f}%")
            print(f"  验证准确率: {checkpoint['val_acc']:.2f}%")

    else:
        print("❌ 无效选项")

    input("\n按回车退出...")