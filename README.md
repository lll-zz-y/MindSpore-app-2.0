<div align="center">

# MindSpore 掌中宝

### 基于 MindSpore Lite 与华为 HMS ML Kit 的多功能 AI 移动应用

[![Android](https://img.shields.io/badge/Android-8.0%2B-brightgreen)](https://developer.android.com)
[![MindSpore Lite](https://img.shields.io/badge/MindSpore%20Lite-1.1.0-blue)](https://www.mindspore.cn/lite)
[![License](https://img.shields.io/badge/License-Apache%202.0-red)](LICENSE)

</div>

---

## 📖 项目简介

**MindSpore 掌中宝** 是一款基于 **MindSpore Lite** 和 **华为 HMS ML Kit** 的 Android 端多功能 AI 演示应用。它将多种深度学习模型和 AI 能力集成于一体，提供丰富的计算机视觉和自然语言处理功能，所有推理均在设备端完成，无需联网即可体验 AI 的魅力。

> 本项目由 **华为技术有限公司** 开源，基于 Apache 2.0 许可证。
>
> ⚠️ **注意**：MindSpore Lite 仅支持 ARM 架构的真机，无法在 x86 虚拟安卓机上加载网络模型。

---

## ✨ 核心功能

| 功能模块 | AI 能力 | 技术引擎 | 支持模式 |
|---------|---------|---------|---------|
| 🎯 **物体检测** | SSD 80 类通用物体检测 | MindSpore Lite + JNI | 相机实时 / 图片 |
| 📷 **图像分类** | MobileNetV2 图像分类 | MindSpore Lite + JNI | 相机实时 |
| 🎨 **风格迁移** | 20 种艺术风格迁移 | MindSpore Lite | 图片处理 |
| 🧍 **姿态估计** | 人体骨骼关键点检测 | 华为 HMS ML Kit | 相机实时 / 图片 |
| ✂️ **图像分割** | 人像 / 头发 / 多类分割 | 华为 HMS ML Kit | 相机实时 / 图片 |
| 👆 **手势识别** | 静态 / 实时手势识别 | 华为 HMS ML Kit | 相机实时 / 图片 |
| 📝 **文字识别 (OCR)** | 图片文字提取 | 华为 HMS ML Kit | 图片 |
| 🌍 **文本翻译** | 多语种文本翻译 | 华为 HMS ML Kit | 文本输入 |
| 🏞️ **场景检测** | 实时场景分类 | 华为 HMS ML Kit | 相机实时 / 图片 |
| 🧠 **语义分割** | DeepLabV3 像素级分割 | MindSpore Lite + JNI | 相机实时 / 图片 |
| 📦 **自定义模型** | 加载任意 `.ms` 模型推理 | MindSpore Lite | 图片 |

---

## 🏗️ 项目架构

### 整体架构

```
┌────────────────────────────────────────────────────┐
│                 App (主模块)                        │
│      TabLayout + ViewPager + MVP + ARouter          │
├───────┬───────┬───────┬───────┬────────┬───────────┤
│common │customV.│mindspore│imageOb│styleT. │semanticseg│
│(基础库)│(UI组件)│library │(检测分类)│(风格迁移)│(语义分割)  │
├───────┴───────┼───────┴───────┴────────┼───────────┤
│  custommodel  │         hms            │           │
│  (自定义模型)   │    (华为 ML Kit)       │           │
└───────────────┴────────────────────────┴───────────┘
```

### 技术栈

| 层面 | 技术 |
|------|------|
| **编程语言** | Java (Android) + C++ (JNI/NDK) |
| **AI 推理引擎** | MindSpore Lite 1.1.0、华为 HMS ML Kit |
| **架构模式** | MVP（Model-View-Presenter） |
| **模块路由** | ARouter（阿里路由框架） |
| **网络请求** | Retrofit2 + RxJava2 + OkHttp |
| **事件总线** | EventBus |
| **权限管理** | EasyPermissions |
| **构建工具** | Gradle 7.4.2 + Android Gradle Plugin 7.4.2 |
| **C++ 标准** | C++17 (CMake + NDK) |
| **最低 SDK** | Android 5.0 (API 21) |
| **目标 SDK** | Android 11 (API 30) |

### 模块依赖关系

```
app
 ├── common          ← MVP 基类、网络工具、工具类
 ├── customView      ← 自定义 UI 组件（弹窗、倒计时等）
 ├── mindsporelibrary ← MindSpore Lite 1.1.0 AAR
 ├── imageObject     ← 物体检测 + 图像分类 (C++ JNI)
 ├── styletransfer   ← 风格迁移
 ├── semanticseg     ← 语义分割 (C++ JNI)
 ├── custommodel     ← 自定义模型推理
 └── hms             ← 华为 ML Kit 集成
```

---

## 🧩 模块详解

### 1️⃣ `app` — 主应用壳

应用入口，负责整体导航与 Fragment 管理。

- **MainActivity** — 主界面（TabLayout + ViewPager 底部导航）
- **ExperienceFragment** — "体验" 外层 Fragment（含顶部 ViewPager）
- **VisionFragment** — 核心功能列表（所有 AI 功能入口）
- **MeFragment** — "我的" 页面

路由方式：通过 **ARouter** 解耦各模块，`VisionFragment` 中的按钮点击事件通过 ARouter 路径跳转到对应的模块 Activity。

### 2️⃣ `common` — 公共基础库

提供各模块共享的基础设施：

- `base/mvp/` — MVP 架构基类（BaseActivity、BaseFragment、Presenter）
- `base/adapter/` — ViewPager 通用适配器
- `net/` — Retrofit 网络请求封装
- `utils/` — 通用工具类（Utils、StringUtils、ImageUtils、DisplayUtil）
- `sp/` — SharedPreferences 管理

### 3️⃣ `customView` — 自定义 UI 组件

- **UpdateDialog** — 版本更新弹窗
- **NoticeDialog** — 通用通知弹窗
- **MSCountDownView** — 启动页倒计时控件

### 4️⃣ `mindsporelibrary` — MindSpore Lite 核心库

提供 MindSpore Lite 1.1.0 的 AAR 包，供各推理模块引用。包含 `mindspore-lite` 和 `minddata-lite` 动态库（arm64-v8a 架构）。

### 5️⃣ `imageObject` — 物体检测与图像分类

**物体检测**（SSD 算法）：
- `ObjectPhotoActivity` — 从相册选择图片检测物体
- `ObjectCameraActivity` — 相机实时检测
- 支持自定义模型文件选择
- 可检测 80 类常见物体（人、车、动物等）
- 彩色检测框 + 类别标签 + 置信度显示

**图像分类**（MobileNetV2）：
- `ImageCameraActivity` — 相机实时分类
- 显示 Top-K 分类结果及概率

### 6️⃣ `styletransfer` — 风格迁移

- 支持 **20 种艺术风格**（内置风格图片）
- 选择照片后，点击风格即可生成风格化图像
- 基于 MindSpore Lite 双模型推理

### 7️⃣ `semanticseg` — 语义分割

- DeepLabV3 模型，像素级图像分割
- 支持相机实时分割和图片分割两种模式
- 分割结果以彩色蒙版叠加显示
- C++ JNI 实现高性能推理

### 8️⃣ `custommodel` — 自定义模型推理

允许用户通过文件管理器选择任意 `.ms` 格式的 MindSpore Lite 模型进行推理，提供最大的灵活性。

### 9️⃣ `hms` — 华为 ML Kit 集成

集成华为 HMS ML Kit 的 6 大 AI 能力：

- **姿态估计** — PoseNet 骨骼点检测（普通模式 / Yoga 模式）
- **图像分割** — 人像分割、头发分割、多类分割
- **文字识别** — OCR 文字提取
- **手势识别** — 静态 / 实时手势识别
- **文本翻译** — 多语种翻译
- **场景检测** — 实时 / 静态场景分类

---

## 🚀 快速开始

### 环境要求

| 工具 | 版本 |
|------|------|
| Android Studio | 4.2+ |
| JDK | 1.8+ |
| Gradle | 7.4.2 |
| Android SDK | API 30 (Android 11) |
| NDK | 21.3.6528147 |
| CMake | 3.4.1+ |

### 构建步骤

```bash
# 1. 克隆项目
git clone <repository-url>
cd MindSpore

# 2. 编译（Windows）
gradlew assembleDebug

# 3. 编译（macOS / Linux）
./gradlew assembleDebug
```

### 在 Android Studio 中打开

1. 打开 Android Studio → **Open an existing project**
2. 选择项目根目录
3. 等待 Gradle 同步完成
4. 连接 Android 真机（arm64-v8a 架构）
5. 点击 **Run** 运行

> ⚠️ **注意**：部分模块（`hms`）依赖华为 HMS SDK，需要在华为设备或支持 HMS 的 ROM 上运行。MindSpore Lite 推理模块（`imageObject`、`semanticseg`、`styletransfer`、`custommodel`）可在任意 Android 设备上运行。

### 模型自动下载

`semanticseg` 模块的 Gradle 构建脚本中包含模型自动下载任务，如果本地没有模型文件，构建时会自动从 MindSpore 官方 CDN 下载 `.ms` 模型文件。

---

## 📦 预置模型清单

模型文件位于 `model_check/` 目录：

| 模型文件 | 用途 | 框架 |
|---------|------|------|
| `deeplabv3.ms` | 语义分割 (DeepLabV3) | MindSpore Lite |
| `mobile_segment.ms` | 轻量级分割 | MindSpore Lite |
| `posenet_model.ms` | 姿态估计 | MindSpore Lite |
| `scene_mobilenetv2.ms` | 场景检测 | MindSpore Lite |
| `garbage_mobilenetv2.ms` | 垃圾分类 | MindSpore Lite |
| `ghostnet_int8.ms` | GhostNet 图像分类 (INT8 量化) | MindSpore Lite |
| `shufflenetv2.ms` | ShuffleNetV2 图像分类 | MindSpore Lite |

---

## 🔬 技术亮点

### 1. 双引擎 AI 架构

- **MindSpore Lite**：本地推理，无需联网，模型文件为 `.ms` 格式
- **华为 HMS ML Kit**：利用华为设备端 AI 能力，提供更丰富的功能

### 2. 模块化设计

- 使用 **ARouter** 实现模块间完全解耦
- 采用 **MVP** 架构分离 UI 和业务逻辑
- 各模块可独立编译、测试

### 3. C++ JNI 高性能推理

- `imageObject`、`semanticseg` 使用 C++/NDK 实现模型推理
- 利用 CMake 构建原生库
- 支持 arm64-v8a 架构

---

## 🧪 功能演示

| 功能 | 说明 |
|------|------|
| 物体检测 | 相机实时检测并框出 80 类物体 |
| 风格迁移 | 选择照片 + 选择风格 → 生成艺术效果 |
| 语义分割 | 像素级分割，彩色蒙版叠加 |
| 姿态估计 | 骨骼关键点检测，支持 Yoga 模式 |

---

## 📚 技术文档

详细的技术路线文档请参阅 [`技术路线文档.md`](./技术路线文档.md)，其中包含：

- 完整的需求分析与评分标准
- 模型选型与技术分析
- 模型量化方案（FP16 / INT8）
- 详细架构设计与数据流
- 各模块实现细节
- 编译部署指南

---

## 📄 许可证

```
Copyright 2020-2021 Huawei Technologies Co., Ltd.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```

---

## 🙏 致谢

- [MindSpore](https://www.mindspore.cn/) — 开源深度学习框架
- [Huawei HMS ML Kit](https://developer.huawei.com/consumer/cn/hms/huawei-mlkit/) — 华为机器学习套件
- [ARouter](https://github.com/alibaba/ARouter) — 阿里巴巴路由框架
- [AndroidX](https://developer.android.com/jetpack/androidx) — Android 扩展库

---

<div align="center">
  <sub>Built with ❤️ by the MindSpore Team</sub>
</div>
