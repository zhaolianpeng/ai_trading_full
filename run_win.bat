@echo off
REM 快速运行脚本
REM 使用方法: run_win.bat

REM 获取脚本所在目录（项目根目录）
set SCRIPT_DIR=%~dp0
cd /d "%SCRIPT_DIR%"

REM 检查 main.py 是否存在
if not exist "main.py" (
    echo 错误: 找不到 main.py 文件
    echo 请确保在项目根目录下运行此脚本
    exit /b 1
)

REM 设置默认参数（如果未设置）
if not defined DATA_SOURCE set DATA_SOURCE=yahoo
if not defined MARKET_SYMBOL set MARKET_SYMBOL=BTC-USD
if not defined MARKET_PERIOD set MARKET_PERIOD=1y
if not defined MARKET_INTERVAL set MARKET_INTERVAL=1h
if not defined USE_LLM set USE_LLM=False

echo ==========================================
echo AI Trading System
echo ==========================================
echo 项目目录: %SCRIPT_DIR%
echo 数据源: %DATA_SOURCE%
echo 交易对: %MARKET_SYMBOL%
echo ==========================================
echo.

REM 运行主程序
python main.py