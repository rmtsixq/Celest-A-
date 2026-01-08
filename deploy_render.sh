#!/bin/bash
# Render.com Deployment Helper Script

echo "=========================================="
echo "Celest-A API - Render.com Deploy"
echo "=========================================="
echo ""

# Check if git is initialized
if [ ! -d ".git" ]; then
    echo "Git repository not found. Initializing..."
    git init
    git add .
    git commit -m "Initial commit - API ready for deployment"
    echo ""
    echo "Please add remote repository:"
    echo "  git remote add origin <your-github-repo-url>"
    echo "  git push -u origin main"
    exit 1
fi

# Check if changes exist
if [ -n "$(git status --porcelain)" ]; then
    echo "Uncommitted changes found. Committing..."
    git add .
    read -p "Commit message (default: Deploy to Render): " commit_msg
    commit_msg=${commit_msg:-"Deploy to Render"}
    git commit -m "$commit_msg"
    echo ""
fi

# Push to GitHub
echo "Pushing to GitHub..."
git push origin main

echo ""
echo "=========================================="
echo "Next Steps:"
echo "=========================================="
echo "1. Go to https://render.com"
echo "2. Sign in with GitHub"
echo "3. Click 'New +' → 'Web Service'"
echo "4. Select your repository"
echo "5. Use these settings:"
echo "   - Build Command: pip install -r requirements.txt"
echo "   - Start Command: gunicorn api.index:app --bind 0.0.0.0:\$PORT --workers 2 --timeout 120"
echo "6. Click 'Create Web Service'"
echo ""
echo "Your API will be available at: https://your-app-name.onrender.com"
echo "=========================================="


