#!/bin/bash

# 自动化提交更改到GitHub的脚本

echo "开始自动化提交更改到GitHub..."

# 检查当前目录
echo "当前目录: $(pwd)"

# 检查git状态
echo "检查git状态..."
git status

# 检查远程仓库
echo "检查远程仓库..."
git remote -v

# 添加所有更改
echo "添加所有更改..."
git add .

# 检查是否有更改需要提交
if git diff --cached --quiet; then
    echo "没有更改需要提交"
    exit 0
else
    echo "检测到更改，正在提交..."
    
    # 提交更改
    git commit -m "Improve training stability and error handling

- Add gradient clipping to prevent exploding gradients
- Add memory overflow handling in training and validation loops
- Improve numerical stability in Dice loss calculations
- Add comprehensive logging functionality
- Implement early stopping mechanism
- Add periodic checkpoint saving
- Add exception handling for robust training"
    
    if [ $? -eq 0 ]; then
        echo "更改提交成功!"
        
        # 获取当前分支
        CURRENT_BRANCH=$(git branch --show-current)
        echo "当前分支: $CURRENT_BRANCH"
        
        # 推送到远程仓库
        echo "推送更改到远程仓库..."
        git push origin $CURRENT_BRANCH
        
        if [ $? -eq 0 ]; then
            echo "✅ 成功提交并推送更改到GitHub!"
            echo "仓库: https://github.com/yang888-gif/mba_gcn"
            echo "分支: $CURRENT_BRANCH"
        else
            echo "❌ 推送失败，请检查网络连接或认证信息"
            exit 1
        fi
    else
        echo "❌ 提交失败"
        exit 1
    fi
fi