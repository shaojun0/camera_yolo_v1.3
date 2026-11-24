import base64
import json

# 1. 你的 txt 文件路径
input_txt_path = "msg_31_base64.txt"  # 替换为你保存的 txt 文件名
# 2. 输出图片路径
output_image_path = "output_image.jpg"

try:
    # 读取 txt 文件中的 JSON 数据
    with open(input_txt_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 提取 trigger_frame_b64 字段
    b64_str = data.get("trigger_frame_b64", "")

    # 如果 base64 字符串中带有 "data:image/jpeg;base64," 前缀，进行截取
    if "," in b64_str:
        b64_str = b64_str.split(",")[1]

    # 解码并写入图片文件
    img_bytes = base64.b64decode(b64_str)
    with open(output_image_path, "wb") as img_file:
        img_file.write(img_bytes)

    print(f"成功转换！图片已保存为: {output_image_path}")

except Exception as e:
    print(f"转换失败，错误信息: {e}")