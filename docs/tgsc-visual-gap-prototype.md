# 不训练的视觉缺口修正原型

状态：CPU 原型已实现，合成机制实验与接口测试通过；尚无真实 KITTI 精度结果。
本轮没有安装依赖，使用当前已有的 NumPy/SciPy。OpenVO 与原 TGSC-V2 均未修改。
这是研究候选，不能仅凭合成实验认定论文创新或发布为 V3。

## 方法和边界

四个保留帧为 A、B、C、D，其中 B 到 C 跨越缺失帧。输入已经是简单 SE(3)
桥接或完整 V2 的轨迹，A→B、C→D 是正常步。沿用一帧 post-gap lookahead。
变换约定与 OpenVO/KITTI 一致：`T_B_C` 把 C 相机坐标映射到 B 相机坐标。

1. 在 B 中检测点，取得它们在 A/C/D 中的匹配，以及 B 中的估计 z-depth。
2. 使用 A/B 匹配和正常步 `T_A_B`，拟合一个共享深度比例 `s`；这一步不看
   跨缺口匹配，也不使用真值。它把深度对齐到正常步的里程计尺度。
3. 冻结 `s`、正常步和桥接平移方向，只优化缺口距离及旋转残差：
   `t = exp(alpha) t_bridge`，`R = R_bridge Exp(delta_rotation)`。
4. 最小化 B 中三维点在 C、D 中的鲁棒重投影残差，加零中心运动先验。
   所有拟合使用固定的 75% 匹配点；其余 25% 用于判断图像一致性是否改善。
5. 匹配覆盖度、正常步视差、深度校准误差、独立匹配误差、修正幅度和纯视觉
   Jacobian 可观测性共同决定是否接受；失败则精确返回输入桥接。
6. 只替换被接受的缺口相对变换，后续持续累积，正常步相对变换不变。

这是四帧条件优化，不是完整 bundle adjustment：相邻正常步固定，地标没有
逐点自由优化，局部深度只有一个校准比例。单目重投影不能确定独立绝对尺度，
所以不把深度尺度与缺口长度同时任意释放。

拟合目标为像素 soft-L1 损失与参数的二次先验；默认像素尺度 1 px、长度
log 残差先验 0.15、旋转先验 2°，最大长度倍率 1.5、旋转修正 5°。
这些是未用 KITTI 调优的研究默认值。多个检查只是工程保护，不作为多个创新点。
匹配点验证也不是数据集独立测试，且不能保证真实位姿误差下降。

## 当前验证结果

测试场景由静态三维点、针孔投影、0.15 px 测量噪声生成，正常步原本精确。
每种情况 5 个随机种子，三种模式共 135 次。默认联合模式的代表结果：

| 合成场景 | 接受次数 | 平移误差：修正前→后 | 旋转误差：修正前→后 |
| --- | ---: | ---: | ---: |
| 静态场景 | 5/5 | 0.28865→0.00187 m | 1.52971→0.00253° |
| 深度统一乘 1.4 | 5/5 | 0.28865→0.00187 m | 1.52971→0.00253° |
| 20% 跨缺口错误匹配 | 5/5 | 0.28865→0.00231 m | 1.52971→0.00806° |
| 匹配集中在局部 | 0/5 | 保留桥接 | 保留桥接 |
| 极低视差 | 0/5 | 保留桥接 | 保留桥接 |
| 每点深度尺度不一致 | 0/5 | 保留桥接 | 保留桥接 |
| 原桥接已经正确 | 0/5 | 保留桥接 | 保留桥接 |
| 所有观测来自共同运动物体 | 5/5 | **0.28865→0.43148 m，变差** | 1.52971→0.00227° |
| 相邻正常步尺度有 10% 偏差 | 5/5 | **0.07216→0.14570 m，变差** | 1.52971→0.00252° |

最后两个失败不能通过“重投影更小”排除：共同运动物体可能提供一致但错误的
相机运动；局部校准会继承正常步的尺度误差。真实验证必须单独统计这两类风险。
合成数据只验证几何约定、优化与保护机制；不代表特征跟踪能在长缺口上成功，
也不是实际 OpenVO 的噪声分布。不能将毫米级合成误差当作 KITTI 实测结果。

在这些同时包含距离与旋转误差的合成场景里，rotation_only/length_only 消融
都未通过接受检查；这说明当前检查会拒绝仍有明显图像残差的部分修正，
不能据此证明真实数据上联合模式一定更好。另有只注入一种误差的单元测试，
验证对应单分量模式能够修正且严格保留另一分量。

原始结果：`runs/gap_pose_graph/visual_gap_development/synthetic_{MODE}/report.json`。

## 代码与本地复现

- `src/refine_visual_gap.py`：核心修正器与轨迹接入；运行接口不接受真值。
- `runs/gap_pose_graph/run_visual_gap.py`：读取缓存，保存轨迹、每个缺口的接受/
  拒绝原因、参数和输入 SHA-256；时间戳不匹配、重复索引会报错。
- `runs/gap_pose_graph/prepare_visual_gap_observations.py`：从现有 PNG 图像/深度
  导出四帧匹配。使用 Shi–Tomasi + LK 双向检查 + essential RANSAC，需已有
  OpenCV。当前环境没有 OpenCV，真实图像提取尚未执行；只验证了帮助入口。
- `runs/gap_pose_graph/validate_visual_gap.py`：合成机制实验，真值只在生成器与
  评估器中使用，包含失败场景。
- `tests/test_refine_visual_gap.py`：19 项测试，包含合成缓存 CLI 端到端、错误
  缓存拒绝、保护机制、正常步保持、原样回退与已知失败的显式记录。

```sh
python -m unittest discover -s tests -p 'test_refine_visual_gap.py' -v
python runs/gap_pose_graph/validate_visual_gap.py \
  --mode joint --seeds 5 --output /tmp/visual-gap-new
```

所有输出目录必须尚不存在。没有提交、推送或发布环境。

## 接入真实数据

可先选一条开发序列的一种掉帧条件，无须重新运行 OpenVO 或深度网络。
需要已有的图像、对应估计深度、估计内参、保留帧号、时间戳，以及**已桥接**
轨迹。完整 V2 和简单桥接要分别对比，使用同一套观测缓存。

以下命令在已经有 cv2 的机器上执行；大写路径均为要替换的输入，不是已存在
的云端文件。`K.txt` 是当前图像分辨率下的 3×3 内参；图像必须已经去畸变。
深度单位需检查数据生成配置，示例 256 不是自动猜测。

```sh
python runs/gap_pose_graph/prepare_visual_gap_observations.py \
  --frames KEPT_FRAMES.txt --timestamps-ns TIMESTAMPS_NS.txt \
  --rgb-dir RGB_IMAGE_2 --depth-dir ESTIMATED_DEPTH_IMAGE_2 \
  --camera-matrix K.txt --depth-units-per-meter 256 \
  --output /tmp/visual-observations-new

python runs/gap_pose_graph/run_visual_gap.py \
  --poses BRIDGED_TRAJECTORY.txt --timestamps-ns TIMESTAMPS_NS.txt \
  --observations /tmp/visual-observations-new/manifest.json \
  --mode joint --output /tmp/visual-gap-real-new
```

缓存采用 `openvo.visual_gap.v1` manifest，每项包含 `gap_index` 和 NPZ 相对路径。
每个 NPZ 必须有 `source_uv/previous_uv/target_uv/next_uv`（N×2 像素），
`depth_source_m`（N 个 z-depth）、`K`、`image_size_hw`、四帧 `timestamps_ns`。
导出器另外保存原始帧号与图像哈希。NPZ 不包含图像、权重或真值，可只把缓存、
已桥接轨迹和时间戳带到本地运行；评估另外需要对应保留帧的真值轨迹。
NPZ 默认被仓库忽略，分享缓存时必须单独打包传输，不能只推送 Git。

第一轮真实验证至少应记录：全部缺口数量、四帧可用数量、匹配不足数量、
各回退原因、被接受修正的真实胜/负、相对简单桥接与 V2 的轨迹指标、增加延迟。
失败/回退样本保留在分母。所有阈值固定后再扩展到新开发序列，不根据单个
窗口结果选不同阈值，也不把开发数据重新称为最终 holdout。

现有仓库只有少量不构成四帧窗口的 Metric3D 示例图片，没有完整匹配/深度/
内参/轨迹对应数据。当前不能声称已完成真实图像跟踪或真实精度验证。
