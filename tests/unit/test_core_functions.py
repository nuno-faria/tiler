import os
import sys
import numpy as np
import cv2
import pytest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import conf


class TestColorQuantization:
    def test_color_quantization_basic(self):
        from tiler import color_quantization
        
        img = np.array([[[128, 128, 128, 255]]], dtype=np.uint8).astype(float)
        result = color_quantization(img, 32)
        
        assert result is not None
        assert result.dtype == np.float64 or result.dtype == np.float32
    
    def test_color_quantization_with_depths(self):
        from tiler import color_quantization
        
        test_img = np.array([[[255, 128, 64, 255], [0, 0, 0, 255]]], dtype=np.uint8).astype(float)
        
        for depth in [8, 16, 32, 64]:
            result = color_quantization(test_img.copy(), depth)
            assert result is not None
            assert result.shape == test_img.shape
    
    def test_color_quantization_edge_cases(self):
        from tiler import color_quantization
        
        black_img = np.zeros((10, 10, 4), dtype=np.uint8).astype(float)
        result_black = color_quantization(black_img, 32)
        assert np.all(result_black == 0)
        
        white_img = np.full((10, 10, 4), 255, dtype=np.uint8).astype(float)
        result_white = color_quantization(white_img, 32)
        assert np.all(result_white == 255)


class TestReadImage:
    def test_read_image_3ch(self, test_image_path, mock_conf_module):
        from tiler import read_image
        
        img = read_image(test_image_path, mainImage=False)
        
        assert img is not None
        assert len(img.shape) == 3
        assert img.shape[2] == 4
        assert img.dtype == np.uint8
    
    def test_read_image_4ch(self, test_image_4ch_path, mock_conf_module):
        from tiler import read_image
        
        img = read_image(test_image_4ch_path, mainImage=False)
        
        assert img is not None
        assert len(img.shape) == 3
        assert img.shape[2] == 4
    
    def test_read_image_with_scale(self, test_image_path, mock_conf_module):
        from tiler import read_image
        
        original_img = cv2.imread(test_image_path, cv2.IMREAD_UNCHANGED)
        original_shape = original_img.shape
        
        img = read_image(test_image_path, mainImage=True)
        
        assert img is not None
        assert img.shape[0] == int(original_shape[0] * conf.IMAGE_SCALE)
        assert img.shape[1] == int(original_shape[1] * conf.IMAGE_SCALE)


class TestResizeImage:
    def test_resize_image_basic(self, test_image_4ch):
        from tiler import resize_image
        
        original_shape = test_image_4ch.shape
        
        scaled_img = resize_image(test_image_4ch, 0.5)
        
        assert scaled_img is not None
        assert scaled_img.shape[0] == int(original_shape[0] * 0.5)
        assert scaled_img.shape[1] == int(original_shape[1] * 0.5)
        assert scaled_img.shape[2] == original_shape[2]
    
    def test_resize_image_ratio_1(self, test_image_4ch):
        from tiler import resize_image
        
        original_shape = test_image_4ch.shape
        scaled_img = resize_image(test_image_4ch, 1.0)
        
        assert scaled_img.shape == original_shape
    
    def test_resize_image_large_scale(self, test_image_4ch):
        from tiler import resize_image
        
        original_shape = test_image_4ch.shape
        scaled_img = resize_image(test_image_4ch, 2.0)
        
        assert scaled_img.shape[0] == original_shape[0] * 2
        assert scaled_img.shape[1] == original_shape[1] * 2
        assert scaled_img.shape[2] == original_shape[2]


class TestSafeCV2Imread:
    def test_safe_cv2_imread_valid(self, test_image_path):
        try:
            from web.main import safe_cv2_imread
        except ImportError:
            pytest.skip("Web module not available")
        
        img = safe_cv2_imread(test_image_path)
        assert img is not None
        assert len(img.shape) >= 2
    
    def test_safe_cv2_imread_nonexistent(self, temp_dir):
        try:
            from web.main import safe_cv2_imread
        except ImportError:
            pytest.skip("Web module not available")
        
        nonexistent_path = os.path.join(temp_dir, "nonexistent.png")
        img = safe_cv2_imread(nonexistent_path)
        assert img is None
    
    def test_safe_cv2_imread_invalid_format(self, temp_dir, invalid_image_file):
        try:
            from web.main import safe_cv2_imread
        except ImportError:
            pytest.skip("Web module not available")
        
        img = safe_cv2_imread(invalid_image_file)
        assert img is None


class TestReadImageSafe:
    def test_read_image_safe_valid(self, test_image_path):
        try:
            from web.main import read_image_safe
        except ImportError:
            pytest.skip("Web module not available")
        
        img = read_image_safe(test_image_path, mainImage=False, color_depth=32, image_scale=1.0)
        assert img is not None
        assert len(img.shape) == 3
        assert img.shape[2] == 4
        assert img.dtype == np.uint8
    
    def test_read_image_safe_with_scale(self, test_image_path):
        try:
            from web.main import read_image_safe
        except ImportError:
            pytest.skip("Web module not available")
        
        original_img = cv2.imread(test_image_path, cv2.IMREAD_UNCHANGED)
        original_shape = original_img.shape
        
        img = read_image_safe(test_image_path, mainImage=True, color_depth=32, image_scale=0.5)
        
        assert img is not None
        expected_height = max(1, int(original_shape[0] * 0.5))
        expected_width = max(1, int(original_shape[1] * 0.5))
        assert img.shape[0] == expected_height
        assert img.shape[1] == expected_width
    
    def test_read_image_safe_invalid_path(self, temp_dir):
        try:
            from web.main import read_image_safe
        except ImportError:
            pytest.skip("Web module not available")
        
        nonexistent_path = os.path.join(temp_dir, "nonexistent.png")
        img = read_image_safe(nonexistent_path, mainImage=False, color_depth=32, image_scale=1.0)
        assert img is None


class TestResizeImageSafe:
    def test_resize_image_safe_basic(self, test_image_4ch):
        try:
            from web.main import resize_image_safe
        except ImportError:
            pytest.skip("Web module not available")
        
        original_shape = test_image_4ch.shape
        
        scaled_img = resize_image_safe(test_image_4ch, 0.5)
        
        assert scaled_img is not None
        assert scaled_img.shape[0] == int(original_shape[0] * 0.5)
        assert scaled_img.shape[1] == int(original_shape[1] * 0.5)
    
    def test_resize_image_safe_zero_ratio(self, test_image_4ch):
        try:
            from web.main import resize_image_safe
        except ImportError:
            pytest.skip("Web module not available")
        
        result = resize_image_safe(test_image_4ch, 0)
        assert result is test_image_4ch
    
    def test_resize_image_safe_negative_ratio(self, test_image_4ch):
        try:
            from web.main import resize_image_safe
        except ImportError:
            pytest.skip("Web module not available")
        
        result = resize_image_safe(test_image_4ch, -1)
        assert result is test_image_4ch
