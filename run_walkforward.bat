@echo off
chcp 65001 >nul
cd /d D:\ShortMLProject
"C:\Users\82656\.conda\envs\shortml\python.exe" experiments\exp_walkforward_validation.py
