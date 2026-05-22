---
name: push-to-github
description: 推送代码到 GitHub 远程仓库。当用户说"推送GitHub仓库"、"推送仓库"、"推送到GitHub"或"push仓库"等时触发。
---

# 推送 GitHub 仓库

将当前仓库的变更自动提交并推送到 GitHub 远程仓库。

## 执行流程

### 1. 检查 Git 仓库状态

```bash
git status
```

### 2. 如果未初始化 Git 仓库

当前目录如果不是 git 仓库，先初始化：

```bash
git init
git remote add origin https://github.com/ydh1-1/rag_agent.git
```

如果已存在 remote 但地址不对，更新它：

```bash
git remote set-url origin https://github.com/ydh1-1/rag_agent.git
```

### 3. 确保主分支名为 main

```bash
git branch -M main
```

### 4. 检查是否有变更

如果 `git status` 显示没有变更，告知用户无需推送，流程结束。

### 5. 暂存变更

```bash
git add .
```

### 6. 排除敏感文件

检查暂存区是否包含 `.env` 文件（不应该包含，因为有 .gitignore），如果误包含则取消暂存：

```bash
git reset HEAD .env
```

### 7. 提交

使用当前时间戳作为 commit message：

```bash
git commit -m "update: $(date '+%Y-%m-%d %H:%M')"
```

### 8. 推送到远程仓库

```bash
git push -u origin main
```

如果是后续推送（已设置 upstream），直接用：

```bash
git push origin main
```

## 错误处理

- **remote 已存在但不同**: 先查看当前 remote (`git remote -v`)，询问用户是否覆盖
- **推送冲突**: 提示用户远程有新提交，需要先 `git pull`
- **认证失败**: 提示用户检查 GitHub 凭据配置
- **没有变更**: 直接告知用户，不执行后续操作

## 结果报告

执行完成后，向用户报告：
- 提交的 commit hash（短格式）
- 推送到的分支和远程地址
- 变更文件数量和行数摘要
