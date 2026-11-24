# 切换 sam3 到补丁仓库版（收尾）

## 已确认
- 你判断正确：camera env 里的 sam3 是 **pip 安装版**，不是 E:\code\sam3 补丁仓库版；pip 版构建模型时找不到自带的 `assets/bpe_simple_vocab_16e6.txt.gz` 直接报 FileNotFoundError（冒烟已复现）
- 其余链路已验证通过：OBB 解析修复在真实模型上工作正常（2 检测、obb 字段齐全）、paramnet 缺失时策略自动退 bbox 兜底符合设计

## 步骤
1. `pip uninstall sam3 -y`（卸载 pip 版）
2. 把 `E:\code\sam3` 追加进 `paramnet_repos.pth`（现在 .pth 里没有它）
3. 验证 `import sam3` 解析到 `E:\code\sam3\sam3\__init__.py`
4. 重跑端到端冒烟 `_test_e2e_3d.py`：这次 SAM3+MoGe 真实跑通，逐瓶输出 3D 读数（不再出现 [bbox] 兜底行）

## 你要做的
冒烟通过后重启服务，建 oxygen 流，日志确认 `[Oxygen3D] 3D 管线就绪,重力来源: 地面拟合(...)`