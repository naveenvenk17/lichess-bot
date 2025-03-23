#!/bin/bash
# Initialize Git repository and make first commit

# Initialize Git repo
git init

# Add all files except those in .gitignore
git add .

# Make initial commit
git commit -m "Initial commit of Lichess Bot"

# Instructions for adding a remote repository
echo ""
echo "Repository initialized with initial commit."
echo ""
echo "To add a remote repository, use:"
echo "git remote add origin <your-repository-url>"
echo "git branch -M main"
echo "git push -u origin main"
echo ""
echo "Remember: config_backup.py containing your API keys and device information"
echo "has been excluded via .gitignore and will not be pushed to the repository." 