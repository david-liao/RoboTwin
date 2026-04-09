# RoboTwin 数据采集流程详解

本文档以 `collect_data.sh` 为入口，逐层深入解析从命令行到最终生成 HDF5 数据集的完整流程。

---

## 总览：流程全景图

```
collect_data.sh
  │
  ├─ 1. 环境准备（GPU / Vulkan 配置）
  │
  └─ script/collect_data.py
       │
       ├─ 2. 渲染检测（Sapien_TEST）
       │
       ├─ 3. 任务加载 & 配置解析
       │     ├─ importlib 动态加载 envs/<task_name>.py
       │     ├─ 读取 task_config/<config>.yml
       │     └─ 解析 embodiment 配置
       │
       ├─ 4.【阶段一】Seed 搜索 & 预规划
       │     ├─ setup_demo() → 初始化场景、加载机器人与物体
       │     ├─ play_once()  → 运动规划（IK/toppra）
       │     ├─ check_success() → 验证任务是否完成
       │     └─ save_traj_data() → 保存关节轨迹 (.pkl)
       │
       ├─ 5.【阶段二】数据回放采集
       │     ├─ setup_demo()    → 用保存的 seed 重建场景
       │     ├─ load_tran_data() → 加载预规划轨迹
       │     ├─ play_once()     → 回放轨迹 + 逐帧渲染
       │     ├─ _take_picture() → 每 N 步采集 obs（RGB/深度/qpos/...）
       │     ├─ merge_pkl_to_hdf5_video() → 合并为 HDF5 + MP4
       │     └─ remove_data_cache() → 清理临时 pkl
       │
       └─ 6. 语言描述生成
             └─ gen_episode_instructions.sh → 为每个 episode 生成自然语言指令
```

---

## 第一层：`collect_data.sh`（入口）

```bash
#!/bin/bash
task_name=${1}       # 任务名，对应 envs/<task_name>.py
task_config=${2}     # 配置名，对应 task_config/<config>.yml
gpu_id=${3}          # GPU 编号

./script/.update_path.sh > /dev/null 2>&1      # 更新路径配置

export CUDA_VISIBLE_DEVICES=${gpu_id}           # 指定 GPU
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json  # Vulkan 渲染设备

PYTHONWARNINGS=ignore::UserWarning \
python script/collect_data.py $task_name $task_config       # 执行采集

rm -rf data/${task_name}/${task_config}/.cache              # 清理残留缓存
```

**用法**：`bash collect_data.sh beat_block_hammer demo_clean_large 0`

---

## 第二层：`script/collect_data.py`（主控脚本）

### 2.1 渲染检测

```python
# collect_data.py 第 237-238 行
from test_render import Sapien_TEST
Sapien_TEST()
```

在正式运行前，先实例化 `Sapien_TEST` 类（位于 `script/test_render.py`），它会：
1. 初始化 SAPIEN 物理引擎（`sapien.Engine()`）
2. 创建光线追踪渲染器（shader=`"rt"`，32 spp，深度 8）
3. 创建一个空场景验证渲染管线是否正常

通过则打印 `Render Well`，失败则打印 `Render Error` 并终止。

### 2.2 任务动态加载：`class_decorator()`

```python
def class_decorator(task_name):
    envs_module = importlib.import_module(f"envs.{task_name}")
    env_class = getattr(envs_module, task_name)
    env_instance = env_class()
    return env_instance
```

通过 `importlib` 动态导入 `envs/<task_name>.py`，获取同名类并实例化。每个任务类继承 `Base_Task`，构造函数只是 `pass`，真正的初始化在 `setup_demo()` 中完成。

### 2.3 配置解析：`main()`

```python
def main(task_name, task_config):
    task = class_decorator(task_name)                    # 加载任务
    args = yaml.load(f"./task_config/{task_config}.yml") # 读取 YAML 配置

    # 解析 embodiment（机器人类型）
    # embodiment 长度=1 → 双臂同型
    # embodiment 长度=3 → [左臂型号, 右臂型号, 间距]

    args["save_path"] = f"./data/{task_name}/{task_config}"
    run(task, args)
```

配置 YAML（如 `demo_clean_large.yml`）包含的关键字段：

| 字段 | 作用 |
|------|------|
| `episode_num` | 采集的 episode 总数 |
| `use_seed` | 是否跳过 seed 搜索，使用已有 seed |
| `save_freq` | 每 N 个仿真步采集一帧数据 |
| `embodiment` | 机器人类型（如 `[aloha-agilex]`） |
| `domain_randomization` | 域随机化设置（背景、光照、桌高等） |
| `camera` | 相机类型及是否采集 |
| `data_type` | 要采集的数据类型（rgb/depth/qpos/endpose/...） |
| `collect_data` | 是否执行第二阶段的数据采集 |

---

## 第三层：`run()`——两阶段采集核心

### 阶段一：Seed 搜索 & 预规划

**目标**：找到 `episode_num` 个能成功完成任务的随机种子，并保存对应的关节轨迹。

```
while 成功数 < episode_num:
    TASK_ENV.setup_demo(seed=epid)   ──→  初始化场景
    TASK_ENV.play_once()             ──→  执行运动规划
    if 规划成功 and 任务完成:
        保存 seed 到 seed.txt
        save_traj_data(episode_idx)  ──→  保存轨迹到 _traj_data/episodeN.pkl
    TASK_ENV.close_env()
    epid += 1
```

#### `setup_demo()` → `_init_task_env_()` 做了什么

这是 `Base_Task` 中最核心的初始化方法，按顺序执行：

```
_init_task_env_()
  ├─ 设置随机种子（np.random.seed / torch.manual_seed）
  ├─ 解析域随机化参数
  ├─ setup_scene()
  │     ├─ 创建 SAPIEN 物理引擎 + 光线追踪渲染器
  │     ├─ 创建物理场景（时间步 1/250s，摩擦系数 0.5）
  │     ├─ 设置光源（支持随机光照）
  │     └─ 创建 Viewer（仅 render_freq > 0 时）
  │
  ├─ create_table_and_wall()
  │     ├─ 创建墙壁 + 桌面（支持随机纹理、随机桌高）
  │     └─ 随机选择 assets/background_texture/ 下的纹理贴图
  │
  ├─ load_robot() → 加载双臂机器人 URDF、初始化运动规划器
  ├─ load_camera() → 配置头部/腕部相机
  ├─ robot.move_to_homestate() → 移动到初始位姿
  ├─ load_actors() → 【子类实现】加载任务特定的物体
  ├─ get_cluttered_table() → 如果开启杂物桌面，随机放置干扰物
  └─ check_stable() → 仿真 2500 步，检查物体是否稳定
```

#### `play_once()` —— 任务逻辑（子类实现）

以 `beat_block_hammer` 为例：

```python
def play_once(self):
    block_pose = self.block.get_functional_point(0, "pose").p
    arm_tag = ArmTag("left" if block_pose[0] < 0 else "right")

    self.move(self.grasp_actor(self.hammer, arm_tag=arm_tag))    # 抓取锤子
    self.move(self.move_by_displacement(arm_tag, z=0.07))         # 抬起
    self.move(self.place_actor(self.hammer, target_pose=...))     # 放到方块上
```

`self.move()` 是 `Base_Task` 的核心方法，它：
1. 将高层动作（抓取/移动/放置）分解为左右臂的 `Action` 列表
2. 调用运动规划器（mplib/cuRobo）计算关节轨迹
3. 通过 toppra 进行时间最优轨迹规划
4. 调用 `take_dense_action()` 逐步执行关节指令
5. **阶段一**中同时将轨迹记录到 `self.left_joint_path` / `self.right_joint_path`

#### `save_traj_data()` —— 保存预规划轨迹

```python
def save_traj_data(self, idx):
    traj_data = {
        "left_joint_path": self.left_joint_path,
        "right_joint_path": self.right_joint_path,
    }
    save_pkl(f"{save_dir}/_traj_data/episode{idx}.pkl", traj_data)
```

**断点续传**：seed.txt 在每次循环后更新，下次运行会从已有的 seed 数量处继续。

---

### 阶段二：数据回放采集

**目标**：用阶段一找到的 seed 重建场景，回放轨迹的同时采集传感器数据。

```
for episode_idx in range(episode_num):
    TASK_ENV.setup_demo(seed=seed_list[episode_idx])  ──→  重建确定性场景
    traj_data = TASK_ENV.load_tran_data(episode_idx)  ──→  加载预规划轨迹
    TASK_ENV.set_path_lst(args)                        ──→  注入轨迹，关闭规划
    info = TASK_ENV.play_once()                        ──→  回放轨迹 + 采集数据
    TASK_ENV.merge_pkl_to_hdf5_video()                 ──→  合并为 HDF5 + 视频
    TASK_ENV.remove_data_cache()                       ──→  清理临时文件
```

关键区别：阶段二中 `need_plan=False`，`save_data=True`。`play_once()` 中的 `self.move()` 不再调用运动规划器，而是直接回放已有轨迹。

#### 数据采集链路

```
take_dense_action()        # 逐步执行关节控制
  │
  ├─ scene.step()          # 物理仿真一步
  │
  └─ 每 save_freq 步:
       ├─ _update_render()   # 更新渲染（相机姿态、光照）
       └─ _take_picture()    # 采集一帧数据
             │
             ├─ get_obs()    # 获取所有传感器观测
             │     ├─ head_camera: rgb / depth
             │     ├─ left_wrist_camera: rgb / depth
             │     ├─ right_wrist_camera: rgb / depth
             │     ├─ qpos (关节角度)
             │     ├─ endpose (末端位姿)
             │     └─ pointcloud / segmentation (按配置)
             │
             └─ save_pkl(f".cache/episode{N}/{frame_idx}.pkl")  # 暂存每帧
```

每个 episode 大约产生 ~115 帧（取决于任务复杂度和 save_freq=15）。

#### `merge_pkl_to_hdf5_video()` —— 数据合并

```
.cache/episode0/
  ├─ 0.pkl    ←──── 第 0 帧的完整 obs
  ├─ 1.pkl
  ├─ ...
  └─ 114.pkl

         ↓  process_folder_to_hdf5_video()

data/episode0.hdf5    ←── 结构化数据（JPEG 压缩的 RGB + 数值数据）
video/episode0.mp4    ←── 头部相机 RGB 拼成的视频（libx264, 30fps）
```

**pkl → hdf5 合并过程**（`envs/utils/pkl2hdf5.py`）：
1. 按序号排序并校验 pkl 文件连续性
2. 逐帧加载，按字典结构合并为列表
3. RGB 图像用 JPEG 编码（`cv2.imencode`）后存为 HDF5 的字节数据集
4. 数值数据（qpos/endpose 等）直接存为 numpy 数组
5. 同时用 ffmpeg 将 head_camera RGB 帧编码为 MP4 视频

---

## 第四层：语言描述生成

数据采集完成后，自动调用：

```bash
cd description && bash gen_episode_instructions.sh ${task_name} ${task_config} ${language_num}
```

这个脚本运行 `utils/generate_episode_instructions.py`，它：
1. 读取 `description/task_instruction/<task_name>.json` 中的指令模板
2. 读取 `scene_info.json` 中每个 episode 的场景参数（如使用了哪只手臂、哪个物体）
3. 将模板中的占位符（如 `{A}` = 物体、`{a}` = 手臂）替换为具体值
4. 物体名可映射到 `objects_description/` 下的自然语言描述
5. 为每个 episode 生成 `language_num` 条多样化的语言指令

---

## 输出目录结构

```
data/beat_block_hammer/demo_clean_large/
├── seed.txt                         # 成功的随机种子列表（空格分隔）
├── scene_info.json                  # 每个 episode 的场景元数据
├── _traj_data/                      # 阶段一产出：预规划关节轨迹
│   ├── episode0.pkl                 #   {left_joint_path, right_joint_path}
│   ├── episode1.pkl
│   └── ...
├── data/                            # 阶段二产出：完整训练数据
│   ├── episode0.hdf5                #   observation/{head_camera/rgb, wrist_camera/rgb, ...}
│   ├── episode1.hdf5                #   action/{qpos, endpose, ...}
│   └── ...
├── video/                           # 可视化预览视频
│   ├── episode0.mp4
│   └── ...
└── episode_instructions/            # 语言描述
    ├── episode0.json
    └── ...
```

---

## HDF5 文件内部结构

```
episode0.hdf5
├── observation/
│   ├── head_camera/
│   │   ├── rgb          (N,) dtype=S{max_len}    ← JPEG 编码字节
│   │   └── depth        (N, H, W) float32         ← 深度图（如开启）
│   ├── left_wrist_camera/
│   │   └── rgb          ...
│   ├── right_wrist_camera/
│   │   └── rgb          ...
│   └── ...
├── action/
│   ├── qpos             (N, 14) float64           ← 双臂各 7 个关节角
│   └── endpose          (N, 14) float64           ← 双臂末端位姿（如开启）
└── ...
```

---

## 关键设计总结

| 设计 | 说明 |
|------|------|
| **两阶段分离** | 阶段一快速搜索可行 seed（不渲染、不存图），阶段二精确回放采集数据，避免渲染开销浪费在失败的 episode 上 |
| **断点续传** | seed.txt 和 hdf5 文件的存在性检查支持中断后继续 |
| **域随机化** | 通过配置灵活控制背景纹理、光照、桌高、杂物等，增强数据多样性 |
| **逐帧缓存** | 仿真中每帧存为独立 pkl，采集完成后合并，降低内存压力 |
| **动态任务加载** | 通过 importlib + 类名约定实现任务的插件式扩展 |
| **确定性重建** | 相同 seed → 相同随机数序列 → 完全一致的场景和轨迹 |
