import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import warnings
import numpy as np
from tqdm import tqdm          # 进度条
import matplotlib.pyplot as plt # 绘图

warnings.filterwarnings('ignore')

# ===================== 全局设置（适配CPU）=====================
DEVICE = torch.device("cpu")
BATCH_SIZE = 8
EPOCHS = 200
IMG_SIZE = 128
LEARNING_RATE = 0.001

# ===================== 花朵类别定义 =====================
CLASS_NAMES = [
    "向日葵", "康乃馨", "木兰", "杜鹃花", "桂花",
    "桃花", "梅花", "水仙花", "洛神花", "牡丹",
    "牵牛花", "玫瑰", "茉莉花", "荷花", "菊花",
    "蒲公英", "薰衣草", "郁金香", "风信子", "鸢尾花"
]
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}
# 打印核对（可选，用于验证顺序）
print("类别顺序与索引映射：")
for idx, name in enumerate(CLASS_NAMES):
    print(f"{idx}: {name}")
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}


# ===================== 自定义数据集（PyTorch原生）=====================
class FlowerDataset(Dataset):
    """花朵分类数据集（纯PyTorch实现，不依赖ultralytics）"""

    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = []
        self.labels = []

        # 遍历所有类别文件夹
        for class_name in CLASS_NAMES:
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.exists(class_dir):
                print(f"⚠️  类别文件夹不存在：{class_dir}")
                continue

            # 遍历所有图片
            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    img_path = os.path.join(class_dir, img_name)
                    self.image_paths.append(img_path)
                    self.labels.append(CLASS_TO_IDX[class_name])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # 加载图片
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]

        # 数据变换
        if self.transform:
            image = self.transform(image)

        # 确保标签是tensor
        label = torch.tensor(label, dtype=torch.long)

        return image, label


# ===================== 数据变换 =====================
def get_transforms():
    """获取数据变换（适配小尺寸训练）"""
    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    return train_transform, val_transform


# ===================== 加载YOLOv8分类模型（修复梯度问题）=====================
def load_yolov8_classifier():
    """加载YOLOv8n-cls预训练模型（确保参数开启梯度）"""
    # 1. 下载预训练权重（如果不存在）
    weight_path = "yolov8n-cls.pt"
    if not os.path.exists(weight_path):
        print("📥 下载YOLOv8n分类预训练权重...")
        import urllib.request
        urllib.request.urlretrieve(
            "https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n-cls.pt",
            weight_path
        )

    # 2. 全局修改torch.load，关闭weights_only
    original_torch_load = torch.load

    def custom_load(*args, **kwargs):
        kwargs['weights_only'] = False
        return original_torch_load(*args, **kwargs)

    torch.load = custom_load

    # 3. 导入YOLO并加载模型
    from ultralytics import YOLO
    model = YOLO(weight_path)

    # 4. 正确访问并修改分类头，确保参数可训练
    for name, module in list(model.model.named_modules())[::-1]:
        if isinstance(module, nn.Linear):
            # 替换最后一层全连接层
            in_features = module.in_features
            new_fc = nn.Linear(in_features, NUM_CLASSES)
            # 确保新层参数可训练
            for param in new_fc.parameters():
                param.requires_grad = True
            setattr(model.model, name.split('.')[-1], new_fc)
            print(f"✅ 找到并替换分类头：{name} | 输入维度：{in_features} | 输出维度：{NUM_CLASSES}")
            break

    # 移到CPU，并确保所有参数开启梯度
    model.model = model.model.to(DEVICE)
    for param in model.model.parameters():
        param.requires_grad = True

    print("✅ YOLOv8模型加载并修改完成！")
    return model.model


# ===================== 新增：训练曲线绘制函数 =====================
def plot_training_curves(train_losses, val_accs, save_path='yolov8_training_curves.png'):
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
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"📊 训练曲线已保存为 {save_path}")


# ===================== 重写的 train_model 函数（带进度条和曲线）=====================
def train_model():
    print("=" * 60)
    print("🚀 花朵分类训练 - YOLOv8 改进版（带进度条和曲线）")
    print("=" * 60)

    # 1. 数据集路径
    data_root = r"D:\毕业设计\代码\flower_dataset_high_quality"
    train_dir = os.path.join(data_root, "train")
    val_dir = os.path.join(data_root, "val")

    # 检查路径
    if not os.path.exists(train_dir):
        print(f"❌ 训练集路径不存在：{train_dir}")
        return
    if not os.path.exists(val_dir):
        print(f"❌ 验证集路径不存在：{val_dir}")
        return

    # 2. 数据变换
    train_transform, val_transform = get_transforms()

    # 3. 构建数据集和加载器
    print("\n📂 加载数据集...")
    train_dataset = FlowerDataset(train_dir, train_transform)
    val_dataset = FlowerDataset(val_dir, val_transform)

    if len(train_dataset) == 0:
        print("❌ 训练集无图片，请检查路径！")
        return
    if len(val_dataset) == 0:
        print("❌ 验证集无图片，请检查路径！")
        return

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0  # Windows必须设为0
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print(f"✅ 训练集：{len(train_dataset)} 张图片，{len(train_loader)} 个批次")
    print(f"✅ 验证集：{len(val_dataset)} 张图片，{len(val_loader)} 个批次")

    # 4. 加载模型（确保可训练）
    print("\n📦 加载YOLOv8模型...")
    model = load_yolov8_classifier()
    model.train()

    # 5. 配置优化器和损失函数
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LEARNING_RATE,
        momentum=0.9
    )
    # 可选的学习率调度器（余弦退火）
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    # 6. 混合精度训练（如果GPU可用）
    scaler = torch.cuda.amp.GradScaler() if DEVICE.type == "cuda" else None

    # 7. 训练记录
    best_val_acc = 0.0
    best_model_path = "flower_best_yolov8model.pt"
    train_losses = []
    val_accs = []
    start_time = time.time()

    print(f"\n🔥 开始训练（设备: {DEVICE}，共{EPOCHS}轮）...")

    for epoch in range(EPOCHS):
        # ===== 训练阶段 =====
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        # 使用 tqdm 进度条
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{EPOCHS} [Train]')
        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(DEVICE, dtype=torch.float32)
            labels = labels.to(DEVICE, dtype=torch.long)

            optimizer.zero_grad(set_to_none=True)

            # 混合精度前向传播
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
                optimizer.step()

            # 统计
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

            # 更新进度条显示
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*(predicted==labels).sum().item()/labels.size(0):.2f}%'
            })

        # 计算平均训练损失和准确率
        avg_train_loss = train_loss / len(train_loader)
        train_acc = 100 * train_correct / train_total
        train_losses.append(avg_train_loss)

        # ===== 验证阶段 =====
        model.eval()
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{EPOCHS} [Val]')
            for images, labels in pbar:
                images = images.to(DEVICE, dtype=torch.float32)
                labels = labels.to(DEVICE, dtype=torch.long)

                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)

                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

                pbar.set_postfix({'acc': f'{100.*val_correct/val_total:.2f}%'})

        val_acc = 100 * val_correct / val_total
        val_accs.append(val_acc)

        # 更新学习率
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        # 计算已用时间
        elapsed = time.time() - start_time
        minutes = int(elapsed // 60)
        seconds = int(elapsed % 60)

        # 打印本 epoch 总结
        print(f"\n📊 Epoch {epoch+1} 总结:")
        print(f"  训练损失: {avg_train_loss:.4f} | 训练准确率: {train_acc:.2f}%")
        print(f"  验证准确率: {val_acc:.2f}% | 学习率: {current_lr:.2e}")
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
                'class_names': CLASS_NAMES
            }
            torch.save(checkpoint, best_model_path)
            print(f"✅ 更新最佳模型 (验证精度: {val_acc:.2f}%)")

    # 训练完成
    total_time = time.time() - start_time
    hours = int(total_time // 3600)
    minutes = int((total_time % 3600) // 60)
    seconds = int(total_time % 60)

    print("\n" + "=" * 60)
    print("🎉 训练完成！")
    print(f"🏆 最佳验证准确率: {best_val_acc:.2f}%")
    print(f"⏱️ 总训练时间: {hours}小时{minutes}分{seconds}秒")
    print(f"📁 最佳模型保存路径: {os.path.abspath(best_model_path)}")
    print("=" * 60)

    # 绘制训练曲线
    plot_training_curves(train_losses, val_accs, save_path='yolov8_training_curves.png')

    # 可选：测试单张图片
    test_choice = input("\n是否测试模型？(y/n)：").strip().lower()
    if test_choice == "y":
        img_path = input("输入测试图片路径：").strip()
        if os.path.exists(img_path):
            model.eval()
            image = Image.open(img_path).convert('RGB')
            transform = get_transforms()[1]
            image = transform(image).unsqueeze(0).to(DEVICE, dtype=torch.float32)

            with torch.no_grad():
                output = model(image)
                _, pred_idx = torch.max(output, 1)
                pred_class = CLASS_NAMES[pred_idx.item()]
                confidence = torch.softmax(output, dim=1)[0][pred_idx.item()].item()

            print(f"\n📊 预测结果：")
            print(f"   类别：{pred_class}")
            print(f"   置信度：{confidence:.2%}")
        else:
            print("❌ 图片不存在")


# ===================== 检查数据集 =====================
def check_dataset():
    print("\n🔍 检查数据集结构...")
    data_root = r"D:\毕业设计\代码\flower_dataset_high_quality"

    if not os.path.exists(data_root):
        print(f"❌ 数据集根目录不存在：{data_root}")
        return

    for split in ["train", "val", "test"]:
        split_path = os.path.join(data_root, split)
        if os.path.exists(split_path):
            print(f"\n📁 {split} 文件夹：")
            cls_count = 0
            total_imgs = 0

            for cls_name in CLASS_NAMES:
                cls_path = os.path.join(split_path, cls_name)
                if os.path.exists(cls_path):
                    imgs = [f for f in os.listdir(cls_path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
                    if imgs:
                        cls_count += 1
                        total_imgs += len(imgs)
                        print(f"   ✅ {cls_name}：{len(imgs)} 张图片")

            print(f"\n   总计：{cls_count} 个类别，{total_imgs} 张图片")
        else:
            print(f"\n❌ {split} 文件夹不存在：{split_path}")


# ===================== 主程序 =====================
if __name__ == "__main__":
    print("=" * 60)
    print("YOLOv8 花朵分类训练（纯PyTorch原生版，带进度条和曲线）")
    print("=" * 60)
    print("1. 检查数据集结构（必选）")
    print("2. 开始训练模型")
    choice = input("请选择(1/2)：").strip()

    if choice == "1":
        check_dataset()
    elif choice == "2":
        train_model()
    else:
        print("❌ 无效选项，只能输入1或2")

    input("\n按回车退出...")