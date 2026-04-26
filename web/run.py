import uvicorn
import os
import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

if __name__ == "__main__":
    print("=" * 50)
    print("🎨 Tiler Web Server")
    print("=" * 50)
    print()
    print("🚀 正在启动服务器...")
    print("📂 访问地址: http://localhost:8000")
    print("📚 API文档: http://localhost:8000/docs")
    print()
    print("=" * 50)
    print()
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
