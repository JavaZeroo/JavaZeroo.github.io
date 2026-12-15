---
title: "CloudComPy库安装"
pubDate: 2022-08-30 11:16:22
description: "在 Linux + conda 环境下安装 CloudComPy 二进制包，以及读取和给点云上色的几个小细节。"
categories:
  - "🖥️Python"
tags:
  - "cv"
  - "点云配准"
---
下载链接：[https://www.simulation.openfields.fr/index.php/download-binaries](https://www.simulation.openfields.fr/index.php/download-binaries)

官方教程：[https://github.com/CloudCompare/CloudComPy/blob/master/doc/UseLinuxCondaBinary.md](https://github.com/CloudCompare/CloudComPy/blob/master/doc/UseLinuxCondaBinary.md)

## Installing, testing and using a CloudComPy binary on Linux, with conda

:::note{type="danger"}
🚫 建议把 shell 切换成 bash
🚫 我在 zsh 上安装失败，切换到 bash 后成功
:::

先从[这里](https://www.simulation.openfields.fr/index.php/download-binaries)下载 *CloudComPy_Conda39_Linux64_-date-.tgz*

GLIBC 版本需要在 ``2.29`` 以上。

检查 GLIBC 版本：
```
ldd --version
```

必须先更新 conda
```
conda update -y -n base -c defaults conda
```

新建一个 conda 环境
```
conda create --name CloudComPy39 python=3.9
```

安装需要的包
```
conda activate CloudComPy39
conda config --add channels conda-forge
conda config --set channel_priority strict
conda install "boost=1.72" "cgal=5.0" cmake ffmpeg "gdal=3.3" jupyterlab "matplotlib=3.5" "mysql=8.0" "numpy=1.22" "opencv=4.5.3" "openmp=8.0" "pcl=1.11" "pdal=2.3" "psutil=5.9" "qhull=2019.1" "qt=5.12" "scipy=1.8" sphinx_rtd_theme spyder tbb tbb-devel "xerces-c=3.2"
```

:::note{type="info"}
如果遇到 ``Solving environment: failed with initial frozen solve. Retrying with flexible solve.``，
可以尝试重新建一个 conda 环境
:::


### 如何使用

不能用 ``conda activate <env>`` 激活环境，要用 ``CloudComPy39/bin/condaCloud.sh`` 代替。

把 ``<path install>`` 换成你的 CloudComPy39 目录：
```
. <path install>/bin/condaCloud.sh activate CloudComPy39
```

**注意**：可能需要安装 libomp.so.5：
```
sudo apt-get install libomp5

```

运行全部测试（大约需要 2 分钟）：
```
. <path install>/bin/condaCloud.sh activate CloudComPy39
cd  <path install>/doc/PythonAPI_test
ctest
```

测试结果会输出到：``${HOME}/CloudComPy/Data``

### 在 VS Code 里编辑

如果直接用 VS Code 打开，就无法 ``import cloudComPy``。

**正确的做法是先激活环境，再从同一个终端启动 VS Code：**
```
. <path install>/bin/condaCloud.sh activate CloudComPy39
code -g <folder to edit>
```

### 官方文档

[https://www.simulation.openfields.fr/documentation/CloudComPy/html/index.html](https://www.simulation.openfields.fr/documentation/CloudComPy/html/index.html)

# 一些小细节

## 读取 CloudComPy 的点云数据

和 Open3D 不太一样，读取点云数据有两种方式：

1. 需要修改点云的位置时，用 ``toNpArray()``

2. 只需要复制出点云的点时，用 ``toNpArrayCopy()``

## 给 CloudComPy 点云上色

当前版本（2.12）好像有些问题，建议先转成 Open3D 的数据类型，再添加颜色🤨