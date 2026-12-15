---
title: "使用socket代理解决企业微信可信ip问题"
pubDate: 2022-09-21 11:16:22
description: "最近在网上看到有人用微信测试公众号给女朋友做每日推送。不过这种做法问题不少，主要是不能改头像和名字，很不优雅。后来找到了企业微信的 API，完全能满足我的需求。"
categories:
  - "💾服务器"
tags:
  - "折腾"
  - "网络"
  - "分享"
---
最近在网上看到有人用微信测试公众号给女朋友做每日推送。不过这种做法问题不少，主要是不能改头像和名字，很不优雅。后来找到了企业微信的 API，完全能满足我的需求。

于是打算自己重新写一个。[直达链接](https://github.com/JavaZeroo/wechat-bot)（目前还没有施工完🛠️）

## 主要思路

首先明确需求：需要一个**固定的公网 IP 来访问企业微信的 API**。

第一反应当然是租一台云服务器，同时购买固定的公网 IP，再把云服务器当作代理服务器，由它替我们访问企业微信 API。

```mermaid
flowchart LR
    A[本地服务器] --->|Socks代理| B[云服务器] ---> C[企业微信api]
    C -.-> B -.->|Socks代理| A
```

:::note{type="info"}
**为什么用 Socks 代理而不用 HTTP 代理？**

- 主要是因为 HTTP 代理无法代理 HTTPS 的流量，比较麻烦。

- Socks 代理性能更好，因为它只负责转发流量，可以简单理解为 Socks 代理更纯粹。
:::

## 实际操作
:::note{type="info"}
我的系统版本：

CentOS Linux release 7.6.1810 (Core)
:::

### 安装socks5服务端

项目地址：[https://github.com/Lozy/danted](https://github.com/Lozy/danted)

项目给出了两种安装方式，我这里用的是脚本安装，直接装在服务器上。（主要是腾讯云上好像没有自带 Docker，懒得折腾了）

首先下载脚本
```bash
wget --no-check-certificate https://raw.github.com/Lozy/danted/master/install.sh -O install.sh 
```

运行安装脚本
```bash
chmod +x install.sh && ./install.sh
```
:::note{type="info"}
**默认配置的端口是2016，且没有账号密码！！！！**

如果需要自定义参数，可以加上：

```bash
--port=端口 \
--user=账号 \
--passwd=密码
```
:::

![安装完成界面](../../assets/images/socks/安装完成.png)

### 后续配置
:::note{type="warning"}

:::


## 参考

Socks：https://cloud.tencent.com/developer/article/1682604?from=15425

安装：https://blog.csdn.net/weixin_44471270/article/details/121343578
 