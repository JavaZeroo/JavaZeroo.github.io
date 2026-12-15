---
title: "PowerShell美化"
pubDate: 2022-09-03 14:40:53
description: "最近刚刚重装了系统，记录一下美化的过程"
categories:
  - "💻Windows"
tags:
  - "软件"
  - "分享"
---
最近刚刚重装了系统，记录一下美化的过程
## PowerShell 7 安装

在下面这个页面下载最新的 PowerShell 安装文件，建议用 ``.msi`` 文件
```
https://docs.microsoft.com/en-us/powershell/scripting/install/installing-powershell-on-windows?view=powershell-7.2#installing-the-msi-package
```
下载完之后，一路点“下一步”就行

:::note{type="info"}
⚠️建议在安装时勾选把 PowerShell 加入 Windows Terminal，省得后面手动添加。
:::

## oh-my-posh 安装

官方教程：[点这里](https://ohmyposh.dev/docs/installation/windows)

这里我就直接用 wget 了

```
https://ohmyposh.dev/docs/installation/windows
```

然后要安装 Nerd Font 字体（一种把部分字符替换成好看图标的字体🥰）

:::note{type="info"}
官方用的是 oh-my-posh 内置的安装方法。我更推荐把字体文件下载下来双击安装，这样更熟悉一点。（拒绝离开舒适区🙅🏻）
:::

当然，装完字体后还需要在 Windows Terminal 里设置一下
[设置位置](../../assets/images/PowerShell美化/terminal.jpg)

## 马上就好了！
现在一切准备就绪，只需要稍微设置一下 PowerShell 就行了

输入：
```
notepad $PROFILE
```

把下面这行复制进去，**保存！**
最后运行下面这条命令，就行了！
``
. $PROFILE
``

> 这里说个题外话😁，这一步其实就是在修改 Shell 的配置文件。
> 用过 Linux 的话可能比较熟悉：
> ```
> vim ~/.bashrc
> source ~/.bashrc
> ```
> 两边的命令是一一对应的，原理都差不多

## 主题！（当然你也可以不弄）

用下面这条命令可以看到所有预设主题
```
Get-PoshThemes
```

选一个你喜欢的，比如 ``jandedobbeleer``，
然后输入下面这条命令换成这个主题：
```
oh-my-posh init pwsh --config ~/.jandedobbeleer.omp.json | Invoke-Expression
```
:::note{type="info"}
可以看出来，``~/.jandedobbeleer.omp.json`` 就是 ``jandedobbeleer`` 对应的 JSON 文件，所有主题都以 JSON 文件的形式存储。
:::

你也可以自己创建一个主题，这里是[官方教程](https://ohmyposh.dev/docs/configuration/overview)。oh-my-posh 支持很多插件，比如 Spotify。

下面是我自己的 JSON。
你只需要新建一个 JSON 文件，把下面的代码复制进去，再把上面命令里的 ``~/.jandedobbeleer.omp.json`` 换成你的 JSON 文件就行。
```
{
  "$schema": "https://raw.githubusercontent.com/JanDeDobbeleer/oh-my-posh/main/themes/schema.json",
  "blocks": [
    {
      "alignment": "left",
      "segments": [
        {
          "background": "#003543",
          "foreground": "#fff",
          "powerline_symbol": "\ue0b0",
          "style": "powerline",
          "template": " {{ if .WSL }}WSL at {{ end }}{{.Icon}}",
          "type": "os"
        },
        {
          "background": "#003543",
          "foreground": "#d2ff5e",
          "powerline_symbol": "\ue0b0",
          "style": "powerline",
          "template": "{{ .HostName }} ",
          "type": "session"
        },
        {
          "background": "#0087D8",
          "foreground": "#003544",
          "powerline_symbol": "\ue0b0",
          "properties": {
            "folder_separator_icon": "/",
            "style": "full"
          },
          "style": "powerline",
          "template": " \ue5ff {{ .Path }} ",
          "type": "path"
        },
        {
          "background": "#d2ff5e",
          "background_templates": [
            "{{ if or (.Working.Changed) (.Staging.Changed) }}#ff9248{{ end }}",
            "{{ if and (gt .Ahead 0) (gt .Behind 0) }}#f26d50{{ end }}",
            "{{ if gt .Ahead 0 }}#89d1dc{{ end }}",
            "{{ if gt .Behind 0 }}#f17c37{{ end }}"
          ],
          "foreground": "#193549",
          "powerline_symbol": "\ue0b0",
          "properties": {
            "fetch_stash_count": true,
            "fetch_status": true
          },
          "style": "powerline",
          "template": " {{ .HEAD }}{{ if .Staging.Changed }} \uf046 {{ .Staging.String }}{{ end }}{{ if and (.Working.Changed) (.Staging.Changed) }} |{{ end }}{{ if .Working.Changed }} \uf044 {{ .Working.String }}{{ end }}{{ if gt .StashCount 0 }} \uf692 {{ .StashCount }}{{ end }} ",
          "type": "git"
        }
      ],
      "type": "prompt"
    },
    {
      "alignment": "right",
      "segments": [
        {
          "background": "#0087D8",
          "foreground": "#003544",
          "invert_powerline": true,
          "powerline_symbol": "\ue0b2",
          "properties": {
            "display_mode": "context",
            "fetch_virtual_env": true
          },
          "style": "powerline",
          "template": " \ue235 {{ .Venv }} ",
          "type": "python"
        },
        {
          "background": "#003543",
          "foreground": "#fff",
          "invert_powerline": true,
          "powerline_symbol": "\ue0b2",
          "style": "powerline",
          "template": "<#fff> \uf64f </>{{ .CurrentDate | date .Format }} ",
          "type": "time"
        }
      ],
      "type": "prompt"
    },
    {
      "alignment": "left",
      "newline": true,
      "segments": [
        {
          "foreground": "#FFD700",
          "style": "plain",
          "template": " \u26a1 ",
          "type": "root"
        },
        {
          "foreground": "#f1184c",
          "style": "plain",
          "template": "💫",
          "type": "text"
        }
      ],
      "type": "prompt"
    }
  ],
  "console_title_template": "PowerShell",
  "final_space": true,
  "transient_prompt": {
    "background": "transparent",
    "foreground": "#FFD700",
    "template": "{{if .Root}}\u26a1 {{end}}💫 "
  },
  "version": 2
}

```