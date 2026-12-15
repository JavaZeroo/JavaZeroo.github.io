---
title: "ODE常微分方程总结"
pubDate: 2023-02-24 18:54:11
description: "一阶常微分方程解法总结：可分离变量、齐次方程、线性方程、伯努利方程、恰当方程与积分因子。"
categories:
  - "📝学习"
tags:
  - "数学"
---
<iframe style="border-radius:12px" src="https://open.spotify.com/embed/track/0BRcn1RKWTKqF8OpdQmJXc?utm_source=generator" width="100%" height="352" frameBorder="0" allowfullscreen="" allow="autoplay; clipboard-write; encrypted-media; fullscreen; picture-in-picture" loading="lazy"></iframe>

> 教材：[DLI-BSc-Mathematics-Documents/Ordinary Differential Equatrions.pdf at main · JavaZeroo/DLI-BSc-Mathematics-Documents (github.com)](https://github.com/JavaZeroo/DLI-BSc-Mathematics-Documents/blob/main/y3s2/常微分方程/Ordinary Differential Equatrions.pdf)

# 第一章

## Explicit First Order Equations

形如
$$
y' = f(x, y)
$$
的方程称为显式一阶微分方程（Explicit First Order Equations）。

### $y'=f(x)$

### 1. Equations with Separated Variables 

$$
y' = f(x)g(y)
$$

这类方程可以直接分离变量，写成 $\frac{dy}{g(y)}=f(x)dx$。

两边积分后得：
$$
\int\frac{dy}{g(y)}=\int f(x)dx
$$
对初值问题（IVP）$y(\xi)=\eta$：
$$
\int^y_{\eta}\frac{dy}{g(y)}=\int^x_{\xi} f(x)dx
$$
需要注意，如果 $g(y(\xi))=g(\eta)=0$，那么直接有 $y'=0$，此时常函数 $y=\eta$ 就是解。

### 2. 一次式变量代换

$$
y'=f(ax+by+c)
$$

这种情况用 $u(x) = ax+by+c$ 做代换消去显含的 $x$。原理是 $u'=a+by'(x)=a+bf(u)$。关键在于 $u$ 和 $y$ 都是一次的，求导后刚好呈线性关系。

解出 $u(x)$ 后，代回 $u(x)=ax+by+c$ 即可得到 $y$。

### 3. 齐次微分方程（Homogeneous Differential Equation）

$$
y'=f\left(\frac{y}{x}\right)
$$

同样用代换法，令 $u(x) = \frac{y(x)}{x}, (x\neq0)$ 替换变量 $y$。由 $y'=u+xu'=f(\frac{y}{x})$，可得 $u'=\frac{f(u)-u}{x}$。

解出 $u(x)$ 后，代回 $u(x)=\frac{y(x)}{x}$ 即可得到 $y$。

### 4. 可化为齐次的微分方程

$$
y'=f\left(\frac{ax+by+c}{\alpha x+\beta y+ \gamma}\right)
$$

核心思路是通过坐标平移消去常数项，把它化成上一节的**齐次微分方程**。

先看系数行列式：
$$
\left | \begin{matrix}
a		&b		\\
\alpha &\beta    \\
\end{matrix} \right | 
$$

1. 行列式为零时，有 $a=\lambda_a \alpha, b=\lambda_b \beta$，可以直接通过一次式代换化简；
2. 行列式不为零时，下面的线性方程组有唯一解：

$$
\left\{\begin{align}
  ax+by+c&=0\\
  \alpha x+\beta y+ \gamma&=0\\
\end{align}\right.
$$
解出交点 $(x_0, y_0)$ 后，利用这组解平移坐标系，就能把原方程化成**齐次微分方程**。

具体做法是令 $\bar{x}:=x-x_0, \bar{y}:=y-y_0$，在新坐标系下定义 $\bar{y}(\bar{x}):=y(\bar{x}+x_0)-y_0$。两边求导可以消掉 $y$，把原问题转化成 $\bar{y}$ 关于新自变量（对应原 $x$ 平移后）的方程。

对 $\bar{y}$ 求导可得（代入 $\bar{y}(\bar{x}):=y(\bar{x}+x_0)-y_0, ax_0+by_0+c=0, \alpha x_0+\beta y_0+ \gamma=0$）：
$$
\frac{\bar{y}(x)}{d\bar{x}} = y'(\bar{x}+x_0)=f\left(\frac{a\bar{x}+b\bar{y}(\bar{x})}{\alpha\bar{x}+\beta\bar{y}(\bar{x})}\right)
$$
接下来按上一节**齐次微分方程**的做法求解即可。注意解出 $\bar{y}$ 后还要换回原来的 $y$：
$$
y(x):=y_0+\bar{y}(x-x_0)
$$
由此得到最终的 $y$。

## The Linear Differential Equation

形如
$$
y' + g(x)y=h(x)
$$
的方程称为一阶线性微分方程（The Linear Differential Equation）。

按右端项是否为零分成**两种**情况：$h(x)=0$ 称为齐次（homogeneous），$h(x)\neq0$ 称为非齐次（nonhomogeneous）。

当 $h(x)=0$（齐次）时，可以直接用前面的分离变量法求解，这里不再赘述。

当 $h(x)\neq0$（**nonhomogeneous**，非齐次）时，需要用常数变易法（Method of variation of constants）。

**Method of variation of constants（常数变易法）：**先求对应齐次方程的通解。对于 $y'+g(x)y=h(x)$，解齐次方程 $y'+g(x)y=0$ 可得通解：
$$
y=C\cdot e^{-\int g(x)dx}
$$
接着把常数 $C$ 换成关于 $x$ 的待定函数 $C(x)$。只要解出满足原方程的 $C(x)$，就得到了**非齐次方程的通解**。

问题转化为：如何求出 $C(x)$，使得 $y' + g(x)y=h(x)$ 成立？

先对设出的解求导，计算含 $C'(x)$ 的表达式：
$$
\begin{align}
y &=C(x)\cdot e^{-\int g(x)dx}\\
y'&=\left( C(x) \right)'\cdot e^{-\int g(x)}+C(x)\cdot \left( e^{-\int g(x)dx }\right)' \\
y'&=C'(x)\cdot e^{-\int g(x)}+C(x)\cdot \left( e^{-\int g(x)dx }\cdot\left(-\int g(x)\right)'\right) \\
y'&=C'(x)\cdot e^{-\int g(x)}+C(x)\cdot \left( e^{-\int g(x)dx }\cdot -g(x)\right) \\
&\Downarrow \\
y'&=C'\cdot e^{-\int g(x)}-gC\cdot e^{-\int g(x)dx}
\end{align}
$$
再代入原方程 $y' + g(x)y=h(x)$：
$$
\begin{align}
L_y \equiv y' + g(x)y&=h(x)\\
L_y&=C'\cdot e^{-\int g(x)dx}-gC\cdot e^{-\int g(x)dx}+gC\cdot e^{-\int g(x)dx}\\
L_y&=C'\cdot e^{-\int g(x)dx}=h(x) \\
&\Downarrow \\
C'(x)&=h(x)\cdot e^{\int g(x)dx} \\
&\Downarrow \\
C(x)&=\int h(x)\cdot e^{\int g(x)dx}dx + C_0
\end{align}
$$
由此可知，当 $y=C(x)\cdot e^{-\int g(x)dx}$ 且 $C(x)=\int h(x)\cdot e^{\int g(x)dx} + C_0$ 时，满足 $y' + g(x)y=h(x)$。由此还能得到一个解的结构性质：

>If $y, \bar{y}$ are two solutions to the nonhomogeneous equation $L_y = h$, then $L(y - y) = L_y - L_{\bar{y}} = 0, i.e., z(x) = y - \bar{y}$ is a solution of the homogeneous equation $L_y = 0$. Thus all solutions $y(x)$ of the nonhomogeneous equation can be written in the form
>$$
>y(x)=\bar{y}+z(x)
>$$

其中 $z(x)$ 对应齐次通解 $y=C\cdot e^{-\int g(x)dx}$；把 $C(x)=\int h(x)\cdot e^{\int g(x)dx} + C_0$ 代入 $y=C\cdot e^{-\int g(x)dx}$ 则给出非齐次解的形式（固定常数时对应特解 $\bar{y}$），写开即 $\bar{y}=\left(\int h(x)\cdot e^{\int g(x)dx}dx + C_0\right)\cdot e^{-\int g(x)dx}$。

### Bernoulli's Equation

伯努利方程的形式为：
$$
y'+g(x)y+h(x)y^{\alpha}=0.\alpha \neq 1
$$
解法很直接，先把 $y^{\alpha}$ 消掉。等式两边同除以 $y^{\alpha}$，得：
$$
y'y^{-\alpha}+g(x)y^{(1-\alpha)}+h(x)=0
$$
令 $z=y^{(1-\alpha)} \implies z'=(1-\alpha)y^{-\alpha}\cdot y'$ 代入原式，得：
$$
\frac{1}{1-\alpha}z'+g(x)z+h(x)=0
$$
这样就化成了非齐次的一阶线性微分方程。解出 $z$ 之后，别忘了代换回 $y$。

### Exact differential equations

恰当微分方程（Exact differential equations）的形式为：
$$
M(x,y)dx+N(x,y)dy=0,\\ \exists\ U(x, y)\ s.t.\ U_x(x,y)=M(x,y),U_y(x,y)=N(x,y)
$$

> $xdx+ydy=0$ is an exact equation, and $U(x,y)=1/2 (x^2+y^2 )$is a potential function.

### Integrating Factors

积分因子（Integrating Factors）用来把非恰当方程转化为恰当微分方程（Exact differential equations）。

> **E.g**. $ydx + 2xdy = 0$ is not exact. However, it can easily be made an exact differential equation (in the domain $x > 0$) by multiplying the equation by $1/\sqrt{x}$. The resulting differential equation
> $$
> \frac{y}{\sqrt{x}}dx+2\sqrt{x}dy=0
> $$
> is exact, and a potential function is given by
> $$
> F(x,y)=2y\sqrt{x}=0\ (x>0)
> $$

对于一个非恰当微分方程，我们要找一个积分因子 $U(x,y)$，使得两边同乘该因子后的方程 $U(x,y)\cdot M(x,y)dx+U(x,y)\cdot N(x,y)dy=0$ 变成恰当微分方程。

:::note{type="info"}
由 **Theorem on potential functions**（势函数定理）可以保证这样的 $U(x,y)$ 存在。
:::

接下来看如何求积分因子。令 $M' = U\cdot M,N'=U\cdot N$。若存在势函数满足 $F_x=M',F_y=N'$，则必有 $M'_y=N'_x$，由此可得：
:::note{type="info"}
本质上就是二阶混合偏导数相等 $F_{xy}=F_{yx}$（Jacobian Matrix）。
:::
$$
\begin{align}
&(U\cdot M)_y=(U\cdot N)_x\\
\implies &U_y\cdot M+U\cdot M_y=U_x\cdot N+U\cdot N_x \\
\end{align}
$$
通常先尝试寻找只依赖单个变量的积分因子——只与 $x$ 有关，或者只与 $y$ 有关（满足其一即可）：

1. 若只与 $x$ 有关，则 $U_y=0$，于是：

$$
\begin{align}
U_y\cdot M+U\cdot M_y&=U_x\cdot N+U\cdot N_x \\
U\cdot M_y &= U' \cdot N+U \cdot N_x \\
\frac{1}{U}U'&=\frac{M_y-N_x}{N} \\
(\ln U)'&=\frac{M_y-N_x}{N} \\
U&=e^{\int \frac{M_y-N_x}{N}dx}
\end{align}
$$
:::note{type="info"}
这里不写成 $U=C\cdot e^{\int \frac{M_y-N_x}{N}dx}$，是因为只需要找一个可用的积分因子 $U$，直接取 $C=1$ 即可。下面的情况同理。
:::

2. 若只与 $y$ 有关，则 $U_x=0$，于是：

$$
\begin{align}
U_y\cdot M+U\cdot M_y&=U_x\cdot N+U\cdot N_x \\
U'\cdot M+U\cdot M_y &= U \cdot N_x \\
\frac{1}{U}U'&=\frac{N_x-M_y}{M} \\
(\ln U)'&=\frac{N_x-M_y}{M} \\
U &=e^{\int \frac{N_x-M_y}{M}}
\end{align}
$$

### Implicit First Order Differential Equations

隐式一阶微分方程的一般形式为：
$$
F(x, y, y')=0
$$
通常有两种求解思路：要么设法解出导数化成显式微分方程，要么引入参数做参数化求解。

这里只讨论两类常见情形：

1. $F(x, y')=0 $, $F(y, y')=0$
2. $y=f(x,y')$, $x=f(y,y')$

#### 情形 1.1：方程不显含 y

对于 $F(x, y')=0 $，使用参数化：
$$
\left\{\begin{array}{l}
x=\phi(t) \\
y'=\psi(t)
\end{array}\right.
$$
此时方程变为$F(\phi(t), \psi(t))=0$，同时我们有
$$
\begin{align}
y'&=\frac{dy}{dx} \ \text{and} \ \phi'(t)=\frac{d\phi(t)}{dt} \\
dy&=y'dx \ \ \text{and} \ d\phi(t)=\phi'(t)dt\\ 
y&=\int y'dx + C\\
y&=\int \psi(t)d\phi(t) + C \\
y&=\int \psi(t)\phi'(t)dt +C

\end{align}
$$
最后得到：
$$
\left\{\begin{array}{l}
x=\phi(t) \\
y=\int \psi(t)\phi'(t)dt +C
\end{array}\right.
$$

#### 情形 1.2：方程不显含 x

对于 $F(y,y')=0$，同样引入参数化：
$$
\left\{\begin{array}{l}
y=\phi(t) \\
y'=\psi(t)
\end{array}\right.
$$
此时有$F(\phi(t),\psi(t)=0$，同时有：
$$
\begin{align}
y'&=\frac{dy}{dx} \ \text{and} \ \phi'(t)=\frac{dy}{dt} \\
dx&=\frac{dy}{\psi(t)} \ \text{and} \ dy=\phi'(t)dt \\
dx&=\frac{\phi'(t)dt}{\psi(t)} \\
\int dx&= \int \frac{\phi'(t)dt}{\psi(t)} \\
x&=\int \frac{\phi'(t)dt}{\psi(t)}
\end{align}
$$


## An Existence and Uniqueness Theorem

即**解的存在唯一性定理**。先介绍 *Lipschitz condition*（利普希茨条件）：

> We consider the following initial value problem
> $$
> y' = f(x,y),\ \text{for}\ \xi \leq x\leq \xi+a,\ y(\xi)=\eta
> $$
> The main assumptions in the following theorem are that $f$ is continuous in the strip $S=J\times\mathbb{R}$ with $J=[\xi,\xi+a]$ and satisfies a *Lipschitz condition with respect to $y$* in $S$
> $$
> |f(x,y)-f(x, \bar{y})|\leq L|y-\bar{y}|
> $$
> No restrictions are placed on the value of the *Lipschitz constant* $L\geq 0$

然后引出存在唯一性定理：

> Let $f \in C(S)$ satisfy the *Lipschitz condition*. Then the IVP has exactly one solution $y(x)$. The solution exists in the interval $J: \xi\leq x \leq\xi +a$

## **The extension of solutions**

下面三个定义与定理用于讨论**解的延拓（The extension of solutions）**：

> 1️⃣**Local Lipschitz condition.** The function $f(x,y)$ is said to satisfy a local Lipschitz condition with respect to $y$ in $D\subset R^2$ if for every $(x_0,y_0 )\in D$ there exists a neighborhood $U=U(x_0,y_0 )$ and an $L=L(x_0,y_0 )$ such that in $U\cup D$ the function $f$ satisfies the Lipschitz condition $|f(x,y)-f(x,\bar{y})|\leq L|y-\bar{y}|$.

:::note{type="info"}

注意：实际判断局部 Lipschitz 条件时，通常直接看偏导数的连续性：

>If $D$ is open and if $f \in C(D)$ has a continuous derivative $f_y$ in $D$, then f satisfies a **local Lipschitz condition** in this set.

:::

> 2️⃣**Theorem on local solvability** If $D$ is open and $f\in C(D)$ satisfies a local Lipschitz condition in $D$, then the IVP is locally uniquely solvable for$ (x_0,y_0 )∈D$; i.e., there is a neighborhood $I$ of$ x_0$ such that exactly one solution exists in $I$.



> 3️⃣**Theorem on the extension of solutions** Let $f \in C (D)$ satisfy a local Lipschitz condition with respect to $y$ in $D$. Then for every $(x_0, y_0)\in D$ the initial value problem $y' = f (x, y), y(x_0) = y_0$ has a solution that can be extended to the left and to the right comes arbitrarily close to the boundary of $D$.

最后我们有：

>  **The Peano existence theorem.**  If $f(x,y)$ is continuous in a domain $D$ and $(\xi,\eta)$ is a point in $D$, then at least one solution of the differential equation $y′=f(x,y)$ goes through $(\xi,\eta)$. Every solution can be extended to the left and to the right up to the boundary of $D$.

## Linear System

从这里开始讨论线性常微分方程组。

### Systems of n Linear Differential Equations

n 元一阶线性常微分方程组的形式为：
$$
\begin{align}
y_1' &= a_{11}(t)y_1+\cdots+ a_{1n}(t)y_n+b_1(t) \\
&\ \ \vdots \\
y_1' &= a_{11}(t)y_1+\cdots+a_{1n}(t)y_n+b_1(t) \\

\end{align}
$$
或者：
$$
\mathbf{y}'=A(t)\mathbf{y}+\mathbf{b}(t)\\
\text{where} \hfill \\
A(t)=(a_{ij}(t)),\ \mathbf{b}(t)=(b_1(t), \dots, b_n(t))^\top
$$
前面的存在唯一性定理对线性常微分方程组同样成立。

### Homogeneous Linear Systems

当非齐次项为零时，得到齐次线性常微分方程组：
$$
\mathbf{y}'=A(x)\mathbf{y}
$$
由存在唯一性定理可知：
$$
\exist \text{ exactly one solution } \mathbf{y}=\mathbf{y}(t;\tau,\boldsymbol{\eta})\ \forall \tau \in J, \boldsymbol{\eta}\in \R^n\text{ or }\C^n
$$
齐次线性常微分方程组有以下几个重要性质：

1. $ \mathbf{y} \equiv 0$ in $ J$ is a solution of the **homogeneous linear systems**.
2. There exist $n$ linearly independent solutions $_1,\dots,\mathbf{y}_n$. Every such set of $n$ linearly independent solutions is called a **fundamental system of solutions**. If $\mathbf{y}_1,\dots,\mathbf{y}_n$ is a fundamental system, then every solution $\mathbf{y}$ can be written in a unique way as a linear combination $\mathbf{y}=C_1 \mathbf{y}_1+\dots+C_n \mathbf{y}_n$.
3. A system of $n$ solutions $\mathbf{y}_1,…,\mathbf{y}_n$ can be assembled into an $n\times n$ solution matrix $\Phi(x)=(\mathbf{y}_1,\dots,\mathbf{y}_n )$. If $n$ solutions $\mathbf{y}_1,\dots,\mathbf{y}_n$  are linearly independent, then $\Phi(x)$ is a **Fundamental Matrix.**

#### **The Wronskian**

下面用朗斯基行列式（Wronskian）判断齐次线性常微分方程组的一组解是线性无关还是线性相关：

- **The Wronskian.** If $\Phi(x)=(\mathbf{y}_1,\dots,\mathbf{y}_n )$ is a solution matrix of $\mathbf{y}^′=A(x)\mathbf{y}$, then its determinant $W(x)=|\Phi(x)|$is called the Wronskian determinant.  

- **Theorem** If $\mathbf{y}_1,\dots,\mathbf{y}_n$ are linearly dependent in $J$, then the Wronskian $W(x)\equiv0$.

- **Theorem** If $\mathbf{y}_1,…,\mathbf{y}_n$ is a fundamental system of equation $\mathbf{y}'=A(x)\mathbf{y}$, then the Wronskian $W(x)\neq0$ in $J$.

- **Theorem.** There exists a fundamental system of solutions for equation $\mathbf{y}'=A(x)\mathbf{y}$.


因此，可以先求出 $n$ 个解拼成解矩阵，再看它的行列式（即 **The Wronskian**）是否为零，以此判断它是否构成基解矩阵（**Fundamental Matrix**）。

### **Inhomogeneous Systems**

非齐次线性常微分方程组即本节开头的形式：
$$
\mathbf{y}'=A(t)\mathbf{y}+\mathbf{b}(t)
$$
下面的定理与线性代数中线性方程组的结论类似：非齐次方程组的通解，等于对应齐次方程组的通解加上非齐次方程组的一个特解。

- **Theorem.** Let $\tilde{\mathbf{y}}(x)$be a fixed solution of the inhomogeneous equation (1). If $\mathbf{y}_0 (x)$ is an arbitrary solution of the homogeneous equation, then $\mathbf{y}(x)=\tilde{\mathbf{y}}(x)+\mathbf{y}_0 (x)$is a solution of the inhomogeneous equation, and all solutions of the inhomogeneous equation are obtained in this way.
