from flask import Flask, render_template
from blueprints.generate import generate_bp
from blueprints.objectGen import objectGen_bp
from blueprints.segment_anything import segment_anything_bp
from blueprints.image_processor import image_processor_bp
from blueprints.lama import lama_bp
import webbrowser
import threading
import gc
import sys
import os

# 設定記憶體管理
def setup_memory_management():
    """設定記憶體管理"""
    try:
        import torch
        if torch.cuda.is_available():
            # 設定 CUDA 記憶體分配策略
            torch.cuda.set_per_process_memory_fraction(0.6)  # 降低到 60% 的 GPU 記憶體
            torch.cuda.empty_cache()
            print("CUDA 記憶體管理已設定")
        else:
            print("使用 CPU 模式")
        
        # 設定 PyTorch 記憶體分配策略
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'
        print("PyTorch 記憶體管理已設定")
    except Exception as e:
        print(f"設定記憶體管理時發生錯誤: {e}")

def cleanup_memory():
    """清理記憶體"""
    try:
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("記憶體已清理")
    except Exception as e:
        print(f"清理記憶體時發生錯誤: {e}")

def preload_models():
    """預先載入所需模型（例如圖片→文字描述 BLIP）"""
    try:
        from blueprints.image_processor import utils as img_utils
        # 預先建立 HF 快取資料夾（避免中文路徑問題）
        try:
            import os as _os
            cache_dir = r"C:\ai_models_cache"
            _os.makedirs(cache_dir, exist_ok=True)
            _os.environ.setdefault('HF_HOME', cache_dir)
            _os.environ.setdefault('HF_HUB_CACHE', _os.path.join(cache_dir, 'hub'))
            _os.environ.setdefault('TRANSFORMERS_CACHE', _os.path.join(cache_dir, 'transformers'))
        except Exception:
            pass

        if hasattr(img_utils, 'load_blip_model'):
            print("正在預先載入 BLIP 模型...")
            success = img_utils.load_blip_model()
            print("BLIP 模型載入完成" if success else "BLIP 模型載入失敗，將於首次使用時再嘗試")
    except Exception as e:
        print(f"預載模型時發生錯誤: {e}")

# 建立 Flask 應用程式
app = Flask(__name__, static_folder='static', static_url_path='/static')

# 註冊藍圖
try:
    app.register_blueprint(generate_bp, url_prefix='/generator')
    app.register_blueprint(objectGen_bp, url_prefix='/objectGen')
    app.register_blueprint(segment_anything_bp, url_prefix='/segment_anything')
    app.register_blueprint(image_processor_bp, url_prefix='/image_processor')
    app.register_blueprint(lama_bp, url_prefix='/lama')
    print("所有藍圖已成功註冊")
except Exception as e:
    print(f"註冊藍圖時發生錯誤: {e}")

@app.route('/')
def home():
    try:
        return render_template('首頁.html')
    except Exception as e:
        print(f"載入首頁時發生錯誤: {e}")
        return "載入頁面時發生錯誤，請檢查日誌", 500

@app.route('/generate')
def generate():
    try:
        return render_template('生成圖片介面.html')
    except Exception as e:
        print(f"載入生成頁面時發生錯誤: {e}")
        return "載入頁面時發生錯誤，請檢查日誌", 500

@app.route('/editor')
def editor():
    try:
        return render_template('圖片編輯.html')
    except Exception as e:
        print(f"載入編輯器頁面時發生錯誤: {e}")
        return "載入頁面時發生錯誤，請檢查日誌", 500

def open_browser():
    """在瀏覽器中開啟應用程式"""
    try:
        webbrowser.open_new('http://127.0.0.1:5000/')
    except Exception as e:
        print(f"開啟瀏覽器時發生錯誤: {e}")

if __name__ == '__main__':
    try:
        print("正在啟動應用程式...")
        
        # 設定記憶體管理
        setup_memory_management()

        # 預載模型
        preload_models()
        
        # 延遲開啟瀏覽器，確保伺服器已啟動
        threading.Timer(2.0, open_browser).start()
        
        # 啟動 Flask 應用程式
        print("啟動 Flask 伺服器...")
        app.run(debug=False, host='127.0.0.1', port=5000)
        
    except KeyboardInterrupt:
        print("\n應用程式被使用者中斷")
        cleanup_memory()
    except Exception as e:
        print(f"啟動應用程式時發生嚴重錯誤: {e}")
        cleanup_memory()
        sys.exit(1)

