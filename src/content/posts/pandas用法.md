---
title: "Pandas的数据操作"
pubDate: 2022-08-30 09:09:16
description: "最近在打Kaggle，遇到很夸张的数据预处理。"
categories:
  - "🖥️Python"
tags:
  - "Pandas"
  - "数据处理"
---
最近在打Kaggle，遇到很夸张的数据预处理。
平时每次用 pandas 都要现翻文档，感觉太慢。以后用到什么 pandas 函数，就在这里记录一下😘

## 提取数据

### loc、iloc、ix

三者都是 DataFrame 类的方法。

- loc：按行（列）标签索引数据
- iloc：按行（列）的位置编号索引数据
- ix：既可以按行（列）标签索引数据，也可以按行（列）的位置编号索引数据