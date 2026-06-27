# MindSpore inhand 掌中宝

## 软件描述

**MindSpore inhand 掌中宝** 是一款基于 **MindSpore Lite** 和 **HMS ML Kit** 的 Android 演示应用，集成了多种 AI 模型，包括图像分类、目标检测、风格迁移、语义分割等，用于展示移动端 AI 推理的功能和性能。

> ⚠ **注意**：MindSpore Lite 仅支持 ARM 架构的真机，无法在 x86 虚拟安卓机上加载网络模型。

---

## 功能一览

### 基于 MindSpore Lite 的功能

| 功能 | 实现方式 | 模块 |
|:----|:---------|:----:|
| 🖼️ **图像分类 (MobileNetV2)** | MindSpore Lite + C++ JNI | `imageObject/` |
| 📦 **目标检测 (SSD)** | MindSpore Lite + C++ JNI | `imageObject/` |
| 🎨 **风格迁移** | MindSpore Lite（双模型） | `styletransfer/` |
| 🎯 **语义分割** | MindSpore Lite + C++ JNI | `semanticseg/` |

### 基于 HMS ML Kit 的功能

| 功能 | 实现方式 | 模块 |
|:----|:---------|:----:|
| 🧍 **姿态估计（骨骼检测）** | HMS ML Kit | `hms/` |
| 👤 **人像分割** | HMS ML Kit | `hms/` |
| 🤚 **手势识别** | HMS ML Kit | `hms/` |
| 📝 **文字识别 (OCR)** | HMS ML Kit | `hms/` |
| 🌐 **文本翻译** | HMS ML Kit | `hms/` |
| 🔍 **场景检测** | HMS ML Kit | `hms/` |

### 其他功能

| 功能 | 实现方式 | 模块 |
|:----|:---------|:----:|
| ⚙️ **自定义模型** | UI 桩（模型选择框架） | `custommodel/` |

---

## 项目架构

### 模块结构

```
MindSpore inhand 掌中宝/
├── app/                      # 主应用模块（入口 + 集成）
├── common/                   # 公共基础库（MVP 基类、网络层、工具类）
├── customView/               # 自定义 UI 组件
├── mindsporelibrary/         # MindSpore Lite SDK AAR 封装
├── imageObject/              # 图像分类 + 目标检测模块
├── styletransfer/            # 风格迁移模块
├── semanticseg/              # 语义分割模块
├── hms/                      # HMS ML Kit 能力集成模块
├── custommodel/              # 自定义模型加载模块
├── model_check/              # 预训练模型文件存放目录
└── settings.gradle           # 模块注册
```

### 架构模式

采用 **MVP**（Model-View-Presenter）架构：

```
BaseActivity<T extends BaseActivityPresenter>
    ├── init()              ← 初始化入口
    ├── getLayout()         ← 返回布局 ID
    └── presenter           ← Presenter 实例
```

模块间通过 **ARouter** 进行解耦路由跳转。

### 数据流

以 MindSpore Lite 推理为例：

```
Camera / 相册选图
       │
       ▼
Java JNI 桥接 (XXMobile.java)
       │
       ▼
C++ JNI 层 (XXNetNative.cpp)
       │
       ▼
MindSpore Lite Session
       │
       ▼
模型推理 + 后处理
       │
       ▼
Java 数据 Bean
       │
       ▼
自定义 OverlayView (Canvas 绘制)
```

---

## 技术栈

| 类别 | 技术 |
|:----|:-----|
| **构建工具** | Gradle 7.4.2 + Android Gradle Plugin 7.4.2 |
| **目标 SDK** | Android SDK 30 (minSdk 21) |
| **AI 推理引擎** | MindSpore Lite 1.1.0（C++ JNI） |
| **华为云服务** | HMS ML Kit + AGConnect 1.9.1.300 |
| **页面路由** | ARouter 1.5.2 |
| **网络层** | Retrofit 2.9.0 + RxJava 2.2.20 + OkHttp 4.9.0 |
| **事件总线** | EventBus 3.2.0 |
| **权限管理** | EasyPermissions 3.0.0 |
| **C++ 标准** | C++17 |
| **NDK 版本** | 21.3.6528147 |
| **支持的 ABI** | `arm64-v8a` |

---

## 界面导航

应用采用底部 Tab 导航结构：

```
MainActivity
├── 📱 体验 (ExperienceFragment)
│   └── 视觉 (VisionFragment) — 功能列表页
│       ├── 🖼️ 图像分类
│       ├── 📦 目标检测（拍照模式）
│       ├── 📦 目标检测（相机模式）
│       ├── 🧍 姿态估计
│       ├── 🎨 风格迁移
│       ├── 👤 人像分割
│       ├── 🔍 场景检测
│       ├── 🤚 手势识别
│       ├── 📝 文字识别
│       ├── 🌐 文本翻译
│       ├── 🎯 语义分割
│       └── ⚙️ 自定义模型
├── 🏫 学院
├── 👤 我的
└── 📖 指南
```

---

## 构建与运行

### 环境要求

- Android Studio Arctic Fox (2020.3.1) 或更高版本
- JDK 1.8+
- Gradle 7.4.2
- ARM 架构的 Android 真机（不支持 x86 模拟器）
- （可选）华为 HMS 服务相关配置

### 构建命令

```bash
# 编译 Debug APK
./gradlew :app:assembleDebug

# 输出路径
app/build/outputs/apk/debug/app-debug.apk
```

### 安装到设备

```bash
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

---

## 模块详解

### imageObject — 图像分类 & 目标检测

- **模型**：MobileNetV2（图像分类）/ SSD（目标检测，80 类通用物体）
- **实现**：C++ JNI 调用 MindSpore Lite Session
- **模式**：
  - 拍照选图检测（`ObjectPhotoActivity`）
  - 实时相机预览检测（`ObjectCameraActivity`）
- **关键文件**：
  - `cpp/MSNetWork.cpp/h` — MindSpore Lite Session 封装
  - `cpp/ObjectMindSporeNetnative.cpp/h` — JNI 推理实现
  - `camera/CameraPreview.java` — Camera2 API 预览

### styletransfer — 风格迁移

- **模型**：双模型架构（内容 + 风格），纯 Java 层推理
- **功能**：支持多种风格模板选择，实时预览
- **入口**：`StyleMainActivity`

### semanticseg — 语义分割

- **模型**：MindSpore Lite 语义分割模型
- **实现**：C++ JNI 层推理
- **模式**：支持拍照选图
- **入口**：`SegPhotoActivity`

### hms — HMS ML Kit 能力集成

集成 6 种华为机器学习云服务能力，无需 MindSpore 引擎：

| 功能 | 入口 Activity |
|:----|:-------------|
| 🧍 姿态估计 | `PosenetMainActivitys` |
| 👤 人像分割 | `ImageSegmentationLiveAnalyseActivity` |
| 🤚 手势识别 | `StillHandGestureAnalyseActivity` |
| 📝 文字识别 | `TextRecognitionActivity` |
| 🌐 文本翻译 | `TextTranslationActivity` |
| 🔍 场景检测 | *集成在体验页面中* |

### custommodel — 自定义模型

- **说明**：提供 UI 框架用于选择和加载自定义 MindSpore Lite 模型
- **状态**：界面已构建，模型推理逻辑为桩代码待实现
- **入口**：`CustomModelMainActivity`

---

## 构建配置说明

关键 Gradle 配置项：

| 配置项 | 值 |
|:-------|:---|
| `compileSdkVersion` | 30 |
| `targetSdkVersion` | 30 |
| `minSdkVersion` | 21 |
| `ndk.abiFilters` | `arm64-v8a` |
| `aaptOptions.noCompress` | `.ms`（模型文件不压缩） |
| `JVM args` | `-Xmx2048m` |
| `AndroidX` | 已启用 |

---

## 许可证

本项目基于 [Apache License 2.0](http://www.apache.org/licenses/LICENSE-2.0) 开源协议。

Copyright 2021 Huawei Technologies Co., Ltd.
