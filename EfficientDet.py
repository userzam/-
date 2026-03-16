"""
EfficientDet 改造为图像分类器
使用本地预训练权重（手动下载版）
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import timm
import warnings
warnings.filterwarnings('ignore')

# ===================== 配置参数 =====================
class Config:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 16
    epochs = 200
    img_size = 224
    learning_rate = 0.001
    num_workers = 0 if torch.cuda.is_available() else 0
    model_save_path = "efficientnet_classifier_best.pth"
    data_root = r"D:\毕业设计\代码\flower_dataset_high_quality"

    # 本地权重路径 - 你手动下载的位置
    local_weights_path = r"D:\毕业设计\代码\tf_efficientnet_b0-0af12548.pth"

    # EfficientNet变体选择
    model_variant = 'b0'  # b0, b1, b2, b3, b4, b5, b6, b7
    pretrained = True  # 使用本地预训练权重
    dropout_rate = 0.3
    label_smoothing = 0.1

# ===================== 花朵类别定义 =====================
CLASS_NAMES = [
    "向日葵", "康乃馨", "木兰", "杜鹃花", "桂花",
    "桃花", "梅花", "水仙花", "洛神花", "牡丹",
    "牵牛花", "玫瑰", "茉莉花", "荷花", "菊花",
    "蒲公英", "薰衣草", "郁金香", "风信子", "鸢尾花"
]
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {idx: name for idx, name in enumerate(CLASS_NAMES)}

# ===================== EfficientNet模型定义（本地权重版） =====================
class EfficientNetClassifier(nn.Module):
    """
    基于EfficientNet的图像分类器
    支持从本地加载预训练权重
    """
    def __init__(self, num_classes, variant='b0', pretrained=True, dropout=0.3):
        super().__init__()

        # EfficientNet各变体的特征维度
        feature_dims = {
            'b0': 1280, 'b1': 1280, 'b2': 1408,
            'b3': 1536, 'b4': 1792, 'b5': 2048,
            'b6': 2304, 'b7': 2560
        }

        # 完整的模型名称映射
        model_names = {
            'b0': 'tf_efficientnet_b0', 'b1': 'tf_efficientnet_b1',
            'b2': 'tf_efficientnet_b2', 'b3': 'tf_efficientnet_b3',
            'b4': 'tf_efficientnet_b4', 'b5': 'tf_efficientnet_b5',
            'b6': 'tf_efficientnet_b6', 'b7': 'tf_efficientnet_b7'
        }

        self.variant = variant
        self.feature_dim = feature_dims[variant]
        model_name = model_names[variant]

        print(f"📦 创建EfficientNet-{variant.upper()}模型...")

        # 先创建不带预训练权重的模型
        self.backbone = timm.create_model(
            model_name,
            pretrained=False,  # 先不加载在线权重
            num_classes=0,     # 去掉分类头
            global_pool=''      # 不使用全局池化
        )

        # 如果需要使用预训练权重
        if pretrained:
            self._load_local_weights()

        # 全局平均池化
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # 分类头
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout/2),
            nn.Linear(512, num_classes)
        )

        # 初始化分类头
        self._init_classifier()

        # 打印模型信息
        self.print_model_info()

    def _load_local_weights(self):
        """从本地文件加载预训练权重"""
        try:
            if os.path.exists(Config.local_weights_path):
                print(f"📂 从本地加载预训练权重: {Config.local_weights_path}")

                # 加载权重文件
                state_dict = torch.load(Config.local_weights_path, map_location='cpu')

                # 如果是完整的模型权重（可能包含分类头），需要过滤掉分类头部分
                if 'classifier' in state_dict:
                    # 只加载backbone部分的权重
                    backbone_state_dict = {k: v for k, v in state_dict.items()
                                         if not k.startswith('classifier')}
                    self.backbone.load_state_dict(backbone_state_dict, strict=False)
                    print("✅ 成功加载backbone权重（过滤了分类头）")
                else:
                    # 直接加载（可能是纯backbone权重）
                    self.backbone.load_state_dict(state_dict, strict=False)
                    print("✅ 成功加载backbone权重")
            else:
                print(f"⚠️ 本地权重文件不存在: {Config.local_weights_path}")
                print("将使用随机初始化的权重继续训练")
        except Exception as e:
            print(f"⚠️ 加载本地权重失败: {e}")
            print("将使用随机初始化的权重继续训练")

    def _init_classifier(self):
        """初始化分类头的权重"""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # 提取特征
        features = self.backbone(x)  # [B, C, H, W]

        # 全局池化
        pooled = self.global_pool(features)  # [B, C, 1, 1]
        flattened = pooled.flatten(1)  # [B, C]

        # 分类
        output = self.classifier(flattened)

        return output

    def print_model_info(self):
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"✅ 模型初始化完成")
        print(f"  变体: EfficientNet-{self.variant.upper()}")
        print(f"  特征维度: {self.feature_dim}")
        print(f"  总参数: {total_params/1e6:.2f}M")
        print(f"  可训练参数: {trainable_params/1e6:.2f}M")

# ===================== 数据集类 =====================
class FlowerDataset(Dataset):
    """花朵分类数据集"""

    def __init__(self, root_dir, transform=None, is_training=True):
        self.root_dir = root_dir
        self.transform = transform
        self.is_training = is_training
        self.images = []
        self.labels = []

        # 检查目录是否存在
        if not os.path.exists(root_dir):
            raise FileNotFoundError(f"目录不存在: {root_dir}")

        # 遍历每个类别
        for class_name in CLASS_NAMES:
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.exists(class_dir):
                print(f"⚠️ 警告: 类别目录不存在 - {class_dir}")
                continue

            # 获取所有图片
            valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
            for f in os.listdir(class_dir):
                if f.lower().endswith(valid_extensions):
                    self.images.append(os.path.join(class_dir, f))
                    self.labels.append(CLASS_TO_IDX[class_name])

        print(f"  找到 {len(self.images)} 张图片")

        if len(self.images) == 0:
            raise ValueError(f"目录中没有找到图片: {root_dir}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]

        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"❌ 加载图片失败: {img_path}, 错误: {e}")
            # 返回下一个样本
            return self.__getitem__((idx + 1) % len(self.images))

        if self.transform:
            image = self.transform(image)

        return image, label

# ===================== 数据增强 =====================
def get_transforms():
    """获取训练和验证的数据变换"""

    # ImageNet标准化参数
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    # 训练集增强
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(Config.img_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
        transforms.RandomErasing(p=0.1)  # 随机擦除增强
    ])

    # 验证集变换
    val_transform = transforms.Compose([
        transforms.Resize(int(Config.img_size * 1.14)),
        transforms.CenterCrop(Config.img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])

    return train_transform, val_transform

# ===================== 训练函数 =====================
def train_model():
    """训练EfficientNet分类模型"""

    print("\n" + "=" * 60)
    print("🚀 开始训练 EfficientNet 分类模型")
    print("=" * 60)

    # 准备数据路径
    train_dir = os.path.join(Config.data_root, "train")
    val_dir = os.path.join(Config.data_root, "val")

    # 数据变换
    train_transform, val_transform = get_transforms()

    # 加载数据集
    print("\n📂 加载训练集...")
    train_dataset = FlowerDataset(train_dir, train_transform, is_training=True)

    print("\n📂 加载验证集...")
    val_dataset = FlowerDataset(val_dir, val_transform, is_training=False)

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.batch_size,
        shuffle=True,
        num_workers=Config.num_workers,
        pin_memory=True if Config.device.type == "cuda" else False,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=Config.batch_size * 2,
        shuffle=False,
        num_workers=Config.num_workers,
        pin_memory=True if Config.device.type == "cuda" else False
    )

    print(f"\n📊 数据集统计:")
    print(f"  训练集: {len(train_dataset)} 张图片, {len(train_loader)} 个批次")
    print(f"  验证集: {len(val_dataset)} 张图片, {len(val_loader)} 个批次")

    # 创建模型
    print("\n🔧 初始化模型...")
    model = EfficientNetClassifier(
        num_classes=NUM_CLASSES,
        variant=Config.model_variant,
        pretrained=Config.pretrained,
        dropout=Config.dropout_rate
    )
    model = model.to(Config.device)

    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss(label_smoothing=Config.label_smoothing)
    optimizer = optim.AdamW(model.parameters(), lr=Config.learning_rate, weight_decay=0.01)

    # 学习率调度器
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )

    # 混合精度训练（如果GPU支持）
    scaler = torch.cuda.amp.GradScaler() if Config.device.type == "cuda" else None

    # 训练记录
    best_val_acc = 0.0
    train_losses = []
    val_accs = []
    start_time = time.time()

    print(f"\n🔥 开始训练 (设备: {Config.device})...")

    for epoch in range(Config.epochs):
        # ===== 训练阶段 =====
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{Config.epochs} [Train]')
        for images, labels in pbar:
            images, labels = images.to(Config.device), labels.to(Config.device)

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
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            # 统计
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()

            # 更新进度条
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
            pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{Config.epochs} [Val]')
            for images, labels in pbar:
                images, labels = images.to(Config.device), labels.to(Config.device)

                outputs = model(images)
                _, predicted = outputs.max(1)

                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

                pbar.set_postfix({'acc': f'{100.*val_correct/val_total:.2f}%'})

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
        print(f"\n📊 Epoch {epoch+1} 总结:")
        print(f"  训练损失: {avg_train_loss:.4f}")
        print(f"  训练准确率: {train_acc:.2f}%")
        print(f"  验证准确率: {val_acc:.2f}%")
        print(f"  学习率: {current_lr:.2e}")
        print(f"  已用时间: {minutes}分{seconds}秒")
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
                'variant': Config.model_variant
            }

            torch.save(checkpoint, Config.model_save_path)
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
    print(f"📁 模型保存路径: {os.path.abspath(Config.model_save_path)}")
    print("=" * 60)

    # 绘制训练曲线
    plot_training_curves(train_losses, val_accs)

    return model

# ===================== 绘制训练曲线 =====================
def plot_training_curves(train_losses, val_accs):
    """绘制训练曲线"""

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

    # 添加最佳准确率标注
    best_acc = max(val_accs)
    best_epoch = val_accs.index(best_acc) + 1
    ax2.plot(best_epoch, best_acc, 'ro', markersize=10)
    ax2.annotate(f'Best: {best_acc:.2f}%',
                xy=(best_epoch, best_acc),
                xytext=(best_epoch+1, best_acc-5),
                arrowprops=dict(arrowstyle='->'))

    plt.tight_layout()
    plt.savefig('efficientnet_training_curves.png', dpi=150)
    plt.show()
    print("📊 训练曲线已保存为 efficientnet_training_curves.png")

# ===================== 预测函数 =====================
def predict_image(model, image_path, transform):
    """预测单张图片"""

    model.eval()

    # 加载图片
    try:
        image = Image.open(image_path).convert('RGB')
    except Exception as e:
        print(f"❌ 无法加载图片: {e}")
        return None, 0

    # 显示原图
    plt.figure(figsize=(8, 8))
    plt.imshow(image)
    plt.axis('off')
    plt.title('输入图片', fontsize=14)
    plt.show()

    # 预处理
    image_tensor = transform(image).unsqueeze(0).to(Config.device)

    # 预测
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

    pred_class = IDX_TO_CLASS[predicted.item()]
    confidence = confidence.item()

    # 获取Top-5预测
    all_probs = probabilities[0].cpu().numpy()
    top5_idx = np.argsort(all_probs)[-5:][::-1]

    print("\n" + "=" * 50)
    print("📊 预测结果")
    print("=" * 50)
    print(f"🎯 预测类别: {pred_class}")
    print(f"📈 置信度: {confidence:.2%}")
    print("\n📋 Top-5 预测:")
    print("-" * 40)
    for i, idx in enumerate(top5_idx):
        print(f"{i+1}. {IDX_TO_CLASS[idx]}: {all_probs[idx]:.2%}")
    print("=" * 50)

    return pred_class, confidence

# ===================== 检查数据集 =====================
def check_dataset():
    """检查数据集结构"""

    print("\n🔍 检查数据集结构...")

    if not os.path.exists(Config.data_root):
        print(f"❌ 数据集根目录不存在：{Config.data_root}")
        return

    stats = {}

    for split in ["train", "val", "test"]:
        split_path = os.path.join(Config.data_root, split)
        if os.path.exists(split_path):
            print(f"\n📁 {split.upper()} 集:")
            total = 0

            for class_name in CLASS_NAMES:
                class_path = os.path.join(split_path, class_name)
                if os.path.exists(class_path):
                    imgs = [f for f in os.listdir(class_path)
                           if f.lower().endswith(('.jpg', '.png', '.jpeg', '.webp'))]
                    count = len(imgs)
                    total += count
                    if count > 0:
                        print(f"  {class_name}: {count} 张")

            stats[split] = total
            print(f"\n  总计: {total} 张图片")

    return stats

# ===================== 测试本地权重加载 =====================
def test_local_weights():
    """测试本地权重是否能正确加载"""

    print("\n" + "=" * 60)
    print("🔍 测试本地权重加载")
    print("=" * 60)

    # 检查权重文件是否存在
    if os.path.exists(Config.local_weights_path):
        file_size = os.path.getsize(Config.local_weights_path) / (1024*1024)
        print(f"✅ 找到权重文件: {Config.local_weights_path}")
        print(f"   文件大小: {file_size:.2f} MB")

        # 尝试加载权重
        try:
            state_dict = torch.load(Config.local_weights_path, map_location='cpu')
            print(f"✅ 成功加载权重文件")
            print(f"   权重字典大小: {len(state_dict)} 个键值对")

            # 打印前5个键名
            print("\n   权重键名示例:")
            keys = list(state_dict.keys())[:5]
            for i, key in enumerate(keys):
                print(f"     {i+1}. {key}")

            return True
        except Exception as e:
            print(f"❌ 加载权重文件失败: {e}")
            return False
    else:
        print(f"❌ 权重文件不存在: {Config.local_weights_path}")
        return False

# ===================== 主程序 =====================
if __name__ == "__main__":
    print("=" * 60)
    print("🌻 花朵分类 - EfficientNet (本地权重版)")
    print("=" * 60)
    print("1. 检查数据集结构")
    print("2. 训练模型")
    print("3. 预测单张图片")
    print("4. 查看模型信息")
    print("5. 测试本地权重加载")

    choice = input("\n请选择 (1-5): ").strip()

    if choice == '1':
        check_dataset()

    elif choice == '2':
        # 先测试本地权重
        if test_local_weights():
            print("\n✅ 本地权重可用，开始训练...")
        else:
            print("\n⚠️ 本地权重不可用，将使用随机初始化继续训练")
            proceed = input("是否继续？(y/n): ").strip().lower()
            if proceed != 'y':
                exit()

        model = train_model()

        # 训练完成后测试
        test_img = input("\n是否测试一张图片？(y/n): ").strip().lower()
        if test_img == 'y':
            img_path = input("输入图片路径: ").strip()
            if os.path.exists(img_path):
                _, val_transform = get_transforms()
                predict_image(model, img_path, val_transform)
            else:
                print("❌ 图片不存在")

    elif choice == '3':
        if os.path.exists(Config.model_save_path):
            print(f"📦 加载模型: {Config.model_save_path}")
            checkpoint = torch.load(Config.model_save_path, map_location=Config.device)

            # 获取保存的变体信息
            variant = checkpoint.get('variant', Config.model_variant)

            model = EfficientNetClassifier(
                NUM_CLASSES,
                variant=variant,
                pretrained=False  # 加载保存的权重，不需要预训练
            )
            model.load_state_dict(checkpoint['model_state_dict'])
            model = model.to(Config.device)

            print(f"✅ 模型加载成功！验证准确率: {checkpoint['val_acc']:.2f}%")

            img_path = input("\n输入图片路径: ").strip()
            if os.path.exists(img_path):
                _, val_transform = get_transforms()
                predict_image(model, img_path, val_transform)
            else:
                print("❌ 图片不存在")
        else:
            print(f"❌ 模型文件不存在: {Config.model_save_path}")

    elif choice == '4':
        model = EfficientNetClassifier(NUM_CLASSES, variant=Config.model_variant, pretrained=False)
        print(f"\n📋 模型结构:")
        print(model)

        # 如果有保存的模型，显示最佳结果
        if os.path.exists(Config.model_save_path):
            checkpoint = torch.load(Config.model_save_path, map_location='cpu')
            print(f"\n🏆 最佳模型信息:")
            print(f"  训练轮次: {checkpoint['epoch']}")
            print(f"  训练损失: {checkpoint['train_loss']:.4f}")
            print(f"  训练准确率: {checkpoint.get('train_acc', 0):.2f}%")
            print(f"  验证准确率: {checkpoint['val_acc']:.2f}%")
            print(f"  模型变体: {checkpoint.get('variant', 'b0')}")

    elif choice == '5':
        test_local_weights()

    else:
        print("❌ 无效选项")

    input("\n按回车键退出...")