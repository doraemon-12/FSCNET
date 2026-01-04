# Import necessary packages
from PIL import Image
import os  # 新增：用于目录创建和路径处理

# 1. 定义输入输出路径（修复扩展名 + 规范命名）
image_path = "./results/shayan4chidu_hight/visualization/sandstone2D/3716_test_SISR_ClassicDIV2K_Large_90C6G4B_DLGSANet_SRx2_scratch_img_size_48_lr5e_4.png"
output_dir = "./results/111"  # 输出目录
output_filename = "3716_binary.png"  # 带扩展名的文件名
output_path = os.path.join(output_dir, output_filename)  # 拼接完整输出路径（含扩展名）

# 2. 打开并验证输入图像
try:
    image = Image.open(image_path)
except FileNotFoundError:
    raise FileNotFoundError(f"输入图片不存在，请检查路径：{image_path}")

# 3. 图像预处理：转灰度 + 二值化（修复逻辑）
gray_image = image.convert('L')
threshold = 170  # 可根据需求调整
# 规范二值化：p>阈值则255（白），否则0（黑）
binary_image = gray_image.point(lambda p: 255 if p > threshold else 0)

# 4. 确保输出目录存在（不存在则创建）
os.makedirs(output_dir, exist_ok=True)  # exist_ok=True：目录已存在时不报错

# 5. 保存二值化图像（路径含.png扩展名）
binary_image.save(output_path)

print(f"Binary image saved to {output_path}")