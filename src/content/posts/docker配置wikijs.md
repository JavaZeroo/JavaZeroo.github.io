---
title: "docker配置wikijs"
pubDate: 2022-11-06 15:14:22
description: "默认你已经安装好了docker"
categories:
  - "💾服务器"
tags:
  - "折腾"
---
<iframe style="border-radius:12px" src="https://open.spotify.com/embed/track/1fnEaGJPQoedHBuCjU3hlm?utm_source=generator" width="100%" height="152" frameBorder="0" allowfullscreen="" allow="autoplay; clipboard-write; encrypted-media; fullscreen; picture-in-picture" loading="lazy"></iframe>


默认你已经安装好了 Docker。

## 安装

用 CentOS 7 镜像创建容器
```
docker run -i -t -d -p 8888:8888 -p 888:888 -p 80:80 -p 3306:3306 --privileged=true -v [随便设置一个文件夹]:/wwwroot --name=baota centos:7 /usr/sbin/init
```

进入容器内的 CentOS
```
docker exec -i -t baota /bin/bash
```


安装宝塔
```
yum install -y wget && wget -O install.sh http://download.bt.cn/install/install_6.0.sh && sh install.sh
```

进入宝塔面板后，在宝塔的软件商店里安装 PostgreSQL 和 Node.js

![安装插件](../../assets/images/wikijs/安装插件.png)


![PostgreSQL安装版本](../../assets/images/wikijs/安装插件_postgresql.png)
![Node.js安装版本](../../assets/images/wikijs/安装插件_nodejs.png)

下载 [wiki.js](https://github.com/requarks/wiki/releases/) 后，在 `/www/wwwroot` 下解压

<!-- ![解压后看起来长这样](../../assets/images/wikijs/) -->

![配置数据库](../../assets/images/wikijs/配置数据库.png)
![配置数据库](../../assets/images/wikijs/配置数据库_2.png)

![配置插件_nginx](../../assets/images/wikijs/配置插件_nginx.png)
![配置网站_node](../../assets/images/wikijs/配置网站_node.png)
![配置网站文件](../../assets/images/wikijs/配置网站文件.png)
![配置网站配置文件](../../assets/images/wikijs/配置网站配置文件.png)
![配置网站离线](../../assets/images/wikijs/配置网站离线.png)
