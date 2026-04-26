import os
import sys
import io
import numpy as np
import cv2
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient
from fastapi import UploadFile
from io import BytesIO

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "web"))


class TestWebUploadAPI:
    @pytest.fixture
    def test_client(self):
        try:
            import web.main as web_main
            return TestClient(web_main.app)
        except ImportError:
            pytest.skip("Web module not available")
    
    @pytest.fixture
    def test_image_bytes(self):
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.rectangle(img, (10, 10), (40, 40), (255, 0, 0), -1)
        _, buffer = cv2.imencode('.png', img)
        return buffer.tobytes()
    
    def test_upload_image_success(self, test_client, test_image_bytes):
        response = test_client.post(
            "/api/upload/image",
            files={"file": ("test.png", test_image_bytes, "image/png")}
        )
        
        assert response.status_code == 200
        data = response.json()
        assert data["success"] == True
        assert "job_id" in data
        assert "filename" in data
        assert "path" in data
    
    def test_upload_image_invalid_file(self, test_client):
        invalid_data = b"not a valid image"
        
        response = test_client.post(
            "/api/upload/image",
            files={"file": ("fake.png", invalid_data, "image/png")}
        )
        
        assert response.status_code == 200
    
    def test_upload_multiple_tiles(self, test_client, test_image_bytes):
        files = [
            ("files", ("tile1.png", test_image_bytes, "image/png")),
            ("files", ("tile2.png", test_image_bytes, "image/png")),
        ]
        
        response = test_client.post(
            "/api/upload/tiles",
            files=files
        )
        
        assert response.status_code == 200
        data = response.json()
        assert data["success"] == True
        assert data["count"] == 2
    
    def test_upload_tiles_with_invalid_files(self, test_client, test_image_bytes):
        files = [
            ("files", ("tile1.png", test_image_bytes, "image/png")),
            ("files", ("document.txt", b"text content", "text/plain")),
        ]
        
        response = test_client.post(
            "/api/upload/tiles",
            files=files
        )
        
        assert response.status_code == 200
        data = response.json()
        assert data["success"] == True
        assert data["count"] == 1
    
    def test_upload_tiles_no_valid_files(self, test_client):
        files = [
            ("files", ("document1.txt", b"text content", "text/plain")),
            ("files", ("document2.pdf", b"pdf content", "application/pdf")),
        ]
        
        response = test_client.post(
            "/api/upload/tiles",
            files=files
        )
        
        assert response.status_code == 400


class TestStatusAPI:
    @pytest.fixture
    def test_client(self):
        try:
            import web.main as web_main
            return TestClient(web_main.app)
        except ImportError:
            pytest.skip("Web module not available")
    
    def test_get_status_invalid_job_id(self, test_client):
        response = test_client.get("/api/status/invalid_job_id")
        
        assert response.status_code == 404
    
    def test_get_status_empty_job_id(self, test_client):
        response = test_client.get("/api/status/")
        
        assert response.status_code == 404
    
    def test_get_status_null_job_id(self, test_client):
        response = test_client.get("/api/status/null")
        
        assert response.status_code == 400


class TestOutputAPI:
    @pytest.fixture
    def test_client(self):
        try:
            import web.main as web_main
            return TestClient(web_main.app)
        except ImportError:
            pytest.skip("Web module not available")
    
    def test_get_output_nonexistent(self, test_client):
        response = test_client.get("/api/output/nonexistent_job_id")
        
        assert response.status_code == 404
    
    def test_get_output_invalid_job_id(self, test_client):
        response = test_client.get("/api/output/null")
        
        assert response.status_code == 400


class TestTilesListAPI:
    @pytest.fixture
    def test_client(self):
        try:
            import web.main as web_main
            return TestClient(web_main.app)
        except ImportError:
            pytest.skip("Web module not available")
    
    def test_list_tiles(self, test_client):
        response = test_client.get("/api/tiles/list")
        
        assert response.status_code == 200
        data = response.json()
        assert "success" in data
        assert "tiles" in data
        assert "count" in data
        assert isinstance(data["tiles"], list)


class TestGenTilesAPI:
    @pytest.fixture
    def test_client(self):
        try:
            import web.main as web_main
            return TestClient(web_main.app)
        except ImportError:
            pytest.skip("Web module not available")
    
    @pytest.fixture
    def test_image_bytes(self):
        img = np.zeros((50, 50, 3), dtype=np.uint8)
        _, buffer = cv2.imencode('.png', img)
        return buffer.tobytes()
    
    def test_gen_tiles_nonexistent_image(self, test_client):
        response = test_client.post(
            "/api/gen-tiles",
            data={
                "image_job_id": "nonexistent",
                "depth": 4,
                "rotations": "[0]"
            }
        )
        
        assert response.status_code == 404


class TestTilerRunAPI:
    @pytest.fixture
    def test_client(self):
        try:
            import web.main as web_main
            return TestClient(web_main.app)
        except ImportError:
            pytest.skip("Web module not available")
    
    def test_run_tiler_nonexistent_image(self, test_client):
        response = test_client.post(
            "/api/tiler/run",
            data={
                "image_job_id": "nonexistent_image",
                "tiles_job_id": "minecraft",
                "color_depth": 32,
                "image_scale": 1.0,
                "resizing_scales": "[0.5, 0.4, 0.3, 0.2, 0.1]",
                "pixel_shift_x": 5,
                "pixel_shift_y": 5,
                "overlap_tiles": False,
                "pool_size": 4
            }
        )
        
        assert response.status_code == 404


class TestExportAPI:
    @pytest.fixture
    def test_client(self):
        try:
            import web.main as web_main
            return TestClient(web_main.app)
        except ImportError:
            pytest.skip("Web module not available")
    
    def test_export_zip_nonexistent(self, test_client):
        response = test_client.get("/api/export/zip/nonexistent")
        
        assert response.status_code == 404
    
    def test_export_zip_invalid_id(self, test_client):
        response = test_client.get("/api/export/zip/null")
        
        assert response.status_code == 400


class TestShareAPI:
    @pytest.fixture
    def test_client(self):
        try:
            import web.main as web_main
            return TestClient(web_main.app)
        except ImportError:
            pytest.skip("Web module not available")
    
    def test_get_share_link_nonexistent(self, test_client):
        response = test_client.get("/api/share/link/nonexistent")
        
        assert response.status_code == 404
    
    def test_get_share_card_nonexistent(self, test_client):
        response = test_client.get("/api/share/card/nonexistent")
        
        assert response.status_code == 404


class TestRootEndpoint:
    @pytest.fixture
    def test_client(self):
        try:
            import web.main as web_main
            return TestClient(web_main.app)
        except ImportError:
            pytest.skip("Web module not available")
    
    def test_root_endpoint(self, test_client):
        response = test_client.get("/")
        
        assert response.status_code == 200


class TestJobStatusManagement:
    def test_update_job_status(self):
        try:
            import web.main as web_main
        except ImportError:
            pytest.skip("Web module not available")
        
        import uuid
        job_id = str(uuid.uuid4())
        
        web_main.update_job_status(
            job_id,
            "running",
            50,
            "Test message"
        )
        
        assert job_id in web_main.job_status
        assert web_main.job_status[job_id]["status"] == "running"
        assert web_main.job_status[job_id]["progress"] == 50
        assert web_main.job_status[job_id]["message"] == "Test message"


class TestFindTilesFolder:
    def test_find_tiles_folder_nonexistent(self):
        try:
            import web.main as web_main
        except ImportError:
            pytest.skip("Web module not available")
        
        result = web_main.find_tiles_folder("nonexistent_folder_name")
        
        assert result is None


class TestIsImageFile:
    def test_is_image_file_valid_extensions(self):
        try:
            import web.main as web_main
        except ImportError:
            pytest.skip("Web module not available")
        
        valid_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif']
        
        for ext in valid_extensions:
            assert web_main.is_image_file(f"test{ext}") == True
            assert web_main.is_image_file(f"test{ext.upper()}") == True
    
    def test_is_image_file_invalid_extensions(self):
        try:
            import web.main as web_main
        except ImportError:
            pytest.skip("Web module not available")
        
        invalid_extensions = ['.txt', '.pdf', '.doc', '.exe', '']
        
        for ext in invalid_extensions:
            assert web_main.is_image_file(f"test{ext}") == False


class TestSafeCV2Imread:
    def test_safe_cv2_imread_nonexistent(self, temp_dir):
        try:
            import web.main as web_main
        except ImportError:
            pytest.skip("Web module not available")
        
        nonexistent_path = os.path.join(temp_dir, "nonexistent.png")
        
        result = web_main.safe_cv2_imread(nonexistent_path)
        
        assert result is None
    
    def test_safe_cv2_imread_directory(self, temp_dir):
        try:
            import web.main as web_main
        except ImportError:
            pytest.skip("Web module not available")
        
        result = web_main.safe_cv2_imread(temp_dir)
        
        assert result is None
    
    def test_safe_cv2_imread_invalid_format(self, temp_dir):
        try:
            import web.main as web_main
        except ImportError:
            pytest.skip("Web module not available")
        
        invalid_path = os.path.join(temp_dir, "fake.png")
        with open(invalid_path, "wb") as f:
            f.write(b"not a valid image")
        
        result = web_main.safe_cv2_imread(invalid_path)
        
        assert result is None


class TestReadImageSafe:
    def test_read_image_safe_invalid_path(self, temp_dir):
        try:
            import web.main as web_main
        except ImportError:
            pytest.skip("Web module not available")
        
        nonexistent_path = os.path.join(temp_dir, "nonexistent.png")
        
        result = web_main.read_image_safe(
            nonexistent_path,
            mainImage=False,
            color_depth=32,
            image_scale=1.0
        )
        
        assert result is None


class TestResizeImageSafe:
    def test_resize_image_safe_invalid_ratio(self, test_image_4ch):
        try:
            import web.main as web_main
        except ImportError:
            pytest.skip("Web module not available")
        
        result_zero = web_main.resize_image_safe(test_image_4ch, 0)
        result_negative = web_main.resize_image_safe(test_image_4ch, -1)
        
        assert np.array_equal(result_zero, test_image_4ch)
        assert np.array_equal(result_negative, test_image_4ch)


class TestConfigModels:
    def test_tiler_config_defaults(self):
        try:
            from web.main import TilerConfig
        except ImportError:
            pytest.skip("Web module not available")
        
        config = TilerConfig()
        
        assert config.color_depth == 32
        assert config.image_scale == 1.0
        assert config.resizing_scales == [0.5, 0.4, 0.3, 0.2, 0.1]
        assert config.pixel_shift_x == 5
        assert config.pixel_shift_y == 5
        assert config.overlap_tiles == False
        assert config.pool_size == 4
    
    def test_tiler_config_custom(self):
        try:
            from web.main import TilerConfig
        except ImportError:
            pytest.skip("Web module not available")
        
        config = TilerConfig(
            color_depth=64,
            image_scale=0.5,
            resizing_scales=[0.8, 0.6, 0.4],
            pixel_shift_x=10,
            pixel_shift_y=10,
            overlap_tiles=True,
            pool_size=8
        )
        
        assert config.color_depth == 64
        assert config.image_scale == 0.5
        assert config.resizing_scales == [0.8, 0.6, 0.4]
        assert config.pixel_shift_x == 10
        assert config.pixel_shift_y == 10
        assert config.overlap_tiles == True
        assert config.pool_size == 8
    
    def test_gen_tiles_config_defaults(self):
        try:
            from web.main import GenTilesConfig
        except ImportError:
            pytest.skip("Web module not available")
        
        config = GenTilesConfig()
        
        assert config.depth == 4
        assert config.rotations == [0]
    
    def test_gen_tiles_config_custom(self):
        try:
            from web.main import GenTilesConfig
        except ImportError:
            pytest.skip("Web module not available")
        
        config = GenTilesConfig(
            depth=5,
            rotations=[0, 90, 180, 270]
        )
        
        assert config.depth == 5
        assert config.rotations == [0, 90, 180, 270]
