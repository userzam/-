import os
import cv2
import numpy as np
import albumentations as A
from sklearn.model_selection import train_test_split

# ====================== 高质量预处理：花卉分类专用 ======================
# 解决中文路径
def cv2_imread(image_path):
    stream = open(image_path, 'rb')
    bytes = bytearray(stream.read())
    numpyarray = np.asarray(bytes, dtype=np.uint8)
    return cv2.imdecode(numpyarray, cv2.IMREAD_COLOR)

# ====================== 配置 ======================
DATA_ROOT    = r"D:\毕业设计\代码\test"
OUTPUT_ROOT  = r"D:\毕业设计\代码\flower_dataset_high_quality"
TARGET_SIZE  = (640, 640)
CLASSES      = [cls for cls in os.listdir(DATA_ROOT) if os.path.isdir(os.path.join(DATA_ROOT, cls))]

# 创建目录
for split in ["train", "val", "test"]:
    for cls in CLASSES:
        os.makedirs(os.path.join(OUTPUT_ROOT, split, cls), exist_ok=True)

# ====================== 超强质量过滤（核心！） ======================
# 1. 模糊检测
def is_blurry(img, threshold=50):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var() < threshold

# 2. 过暗/过亮/过灰检测（真正提升数据集质量）
def is_low_quality(img,
                   dark_thresh=40,
                   bright_thresh=220,
                   gray_thresh=25):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mean_bright = np.mean(gray)
    std_gray = np.std(gray)

    too_dark   = mean_bright < dark_thresh
    too_bright = mean_bright > bright_thresh
    too_gray   = std_gray < gray_thresh
    return too_dark or too_bright or too_gray

# ====================== 增强策略（高质量、不破坏原图） ======================
train_transform = A.Compose([
    A.Resize(TARGET_SIZE[0], TARGET_SIZE[1]),
    A.HorizontalFlip(p=0.5),
    A.RandomRotate90(p=0.4),
    A.RandomBrightnessContrast(
        brightness_limit=0.15,
        contrast_limit=0.15,
        p=0.5
    ),
])

val_test_transform = A.Compose([
    A.Resize(TARGET_SIZE[0], TARGET_SIZE[1]),
])

# ====================== 单张高质量处理 ======================
def process_image(image_path, transform, output_path):
    img = cv2_imread(image_path)
    if img is None:
        print(f"❌ 损坏图：{image_path}")
        return

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # 双重质量过滤
    if is_blurry(img):
        print(f"🌀 模糊过滤：{image_path}")
        return
    if is_low_quality(img):
        print(f"💡 过暗/过亮/过灰过滤：{image_path}")
        return

    augmented = transform(image=img)
    img = augmented["image"]
    img = np.clip(img, 0, 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    # 高质量保存（95%画质）
    cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(output_path)

# ====================== 按类别处理 ======================
def process_class(cls):
    cls_dir = os.path.join(DATA_ROOT, cls)
    exts = (".jpg", ".jpeg", ".png", ".bmp")
    img_paths = [os.path.join(cls_dir, f) for f in os.listdir(cls_dir)
                 if f.lower().endswith(exts)]

    if not img_paths:
        print(f"⚠️ {cls} 无图片")
        return

    # 7:2:1 划分
    train, temp = train_test_split(img_paths, test_size=0.3, random_state=42)
    val, test   = train_test_split(temp, test_size=1/3, random_state=42)

    for i, path in enumerate(train):
        out = os.path.join(OUTPUT_ROOT, "train", cls, f"{cls}_{i:04d}.jpg")
        process_image(path, train_transform, out)

    for i, path in enumerate(val):
        out = os.path.join(OUTPUT_ROOT, "val", cls, f"{cls}_{i:04d}.jpg")
        process_image(path, val_test_transform, out)

    for i, path in enumerate(test):
        out = os.path.join(OUTPUT_ROOT, "test", cls, f"{cls}_{i:04d}.jpg")
        process_image(path, val_test_transform, out)

    print(f"✅ {cls} 完成 | 训练{len(train)} 验证{len(val)} 测试{len(test)}")

# ====================== 执行 ======================
if __name__ == "__main__"
    print("🚀 开始生成【超高质量花卉数据集】\n")
    for cls in CLASSES:
        process_class(cls)
    print("\n🎉 高质量数据集生成完成！")
    print("📂 输出路径：", OUTPUT_ROOT)