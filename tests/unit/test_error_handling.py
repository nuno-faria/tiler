import os
import sys
import numpy as np
import cv2
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


class TestInvalidImageHandling:
    def test_read_invalid_image_file(self, invalid_image_file, mock_conf_module):
        from tiler import read_image
        
        with pytest.raises(Exception):
            img = read_image(invalid_image_file, mainImage=False)
            if img is None:
                raise ValueError("Image is None")
    
    def test_safe_read_invalid_image(self, invalid_image_file):
        try:
            from web.main import read_image_safe
        except ImportError:
            pytest.skip("Web module not available")
        
        img = read_image_safe(invalid_image_file, mainImage=False, color_depth=32, image_scale=1.0)
        
        assert img is None
    
    def test_read_nonexistent_image(self, temp_dir, mock_conf_module):
        from tiler import read_image
        
        nonexistent_path = os.path.join(temp_dir, "nonexistent.png")
        
        with pytest.raises(Exception):
            img = read_image(nonexistent_path, mainImage=False)
            if img is None:
                raise ValueError("Image is None")
    
    def test_safe_read_nonexistent_image(self, temp_dir):
        try:
            from web.main import read_image_safe
        except ImportError:
            pytest.skip("Web module not available")
        
        nonexistent_path = os.path.join(temp_dir, "nonexistent.png")
        
        img = read_image_safe(nonexistent_path, mainImage=False, color_depth=32, image_scale=1.0)
        
        assert img is None
    
    def test_read_directory_as_image(self, test_tiles_dir, mock_conf_module):
        from tiler import read_image
        
        with pytest.raises(Exception):
            img = read_image(test_tiles_dir, mainImage=False)
            if img is None:
                raise ValueError("Image is None")
    
    def test_safe_read_directory_as_image(self, test_tiles_dir):
        try:
            from web.main import safe_cv2_imread
        except ImportError:
            pytest.skip("Web module not available")
        
        img = safe_cv2_imread(test_tiles_dir)
        
        assert img is None


class TestEmptyFileHandling:
    def test_read_empty_file(self, empty_file, mock_conf_module):
        from tiler import read_image
        
        with pytest.raises(Exception):
            img = read_image(empty_file, mainImage=False)
            if img is None:
                raise ValueError("Image is None")
    
    def test_safe_read_empty_file(self, empty_file):
        try:
            from web.main import read_image_safe
        except ImportError:
            pytest.skip("Web module not available")
        
        img = read_image_safe(empty_file, mainImage=False, color_depth=32, image_scale=1.0)
        
        assert img is None
    
    def test_load_tiles_empty_dir(self, temp_dir):
        try:
            from web.main import load_tiles_safe
        except ImportError:
            pytest.skip("Web module not available")
        
        empty_dir = os.path.join(temp_dir, "empty_tiles")
        os.makedirs(empty_dir, exist_ok=True)
        
        tiles, loaded_count = load_tiles_safe(
            [empty_dir],
            color_depth=32,
            resizing_scales=[0.5]
        )
        
        assert loaded_count == 0
        assert len(tiles) == 0


class TestInvalidParameters:
    def test_color_distance_invalid_colors(self):
        from tiler import color_distance
        
        with pytest.raises(Exception):
            color_distance(None, (0, 0, 0))
    
    def test_color_distance_web_invalid(self):
        try:
            from web.main import color_distance as color_distance_web
        except ImportError:
            pytest.skip("Web module not available")
        
        result = color_distance_web("invalid", (0, 0, 0))
        
        assert result == float('inf')
    
    def test_mode_color_invalid_input(self):
        from tiler import mode_color
        
        with pytest.raises(Exception):
            mode_color(None)
    
    def test_mode_color_web_invalid_input(self):
        try:
            from web.main import mode_color as mode_color_web
        except ImportError:
            pytest.skip("Web module not available")
        
        result = mode_color_web(None)
        
        assert result == (None, None)
    
    def test_resize_image_invalid_ratio(self, test_image_4ch):
        from tiler import resize_image
        
        with pytest.raises(Exception):
            resize_image(test_image_4ch, -1)
    
    def test_safe_resize_image_invalid_ratio(self, test_image_4ch):
        try:
            from web.main import resize_image_safe
        except ImportError:
            pytest.skip("Web module not available")
        
        result_zero = resize_image_safe(test_image_4ch, 0)
        result_negative = resize_image_safe(test_image_4ch, -1)
        
        assert np.array_equal(result_zero, test_image_4ch)
        assert np.array_equal(result_negative, test_image_4ch)


class TestLargeImageHandling:
    def test_read_large_image(self, large_test_image, mock_conf_module):
        from tiler import read_image
        
        img = read_image(large_test_image, mainImage=False)
        
        assert img is not None
        assert len(img.shape) == 3
    
    def test_safe_read_large_image(self, large_test_image):
        try:
            from web.main import read_image_safe
        except ImportError:
            pytest.skip("Web module not available")
        
        img = read_image_safe(large_test_image, mainImage=False, color_depth=32, image_scale=0.5)
        
        assert img is not None
        assert len(img.shape) == 3
    
    def test_large_image_with_scaling(self, large_test_image, mock_conf_module):
        from tiler import read_image
        import conf
        
        img = read_image(large_test_image, mainImage=True)
        
        original_img = cv2.imread(large_test_image, cv2.IMREAD_UNCHANGED)
        
        assert img.shape[0] == int(original_img.shape[0] * conf.IMAGE_SCALE)
        assert img.shape[1] == int(original_img.shape[1] * conf.IMAGE_SCALE)


class TestEdgeCases:
    def test_single_pixel_image(self, temp_dir):
        try:
            from web.main import read_image_safe, mode_color
        except ImportError:
            pytest.skip("Web module not available")
        
        img = np.array([[[255, 0, 0, 255]]], dtype=np.uint8)
        img_path = os.path.join(temp_dir, "single_pixel.png")
        cv2.imwrite(img_path, img)
        
        loaded_img = read_image_safe(img_path, mainImage=False, color_depth=32, image_scale=1.0)
        
        assert loaded_img is not None
        assert loaded_img.shape == (1, 1, 4)
        
        color, freq = mode_color(loaded_img)
        assert color == (255, 0, 0)
        assert freq == 1.0
    
    def test_all_black_image(self, temp_dir):
        try:
            from web.main import read_image_safe, mode_color
        except ImportError:
            pytest.skip("Web module not available")
        
        img = np.zeros((50, 50, 4), dtype=np.uint8)
        img[:, :, 3] = 255
        img_path = os.path.join(temp_dir, "black.png")
        cv2.imwrite(img_path, img)
        
        loaded_img = read_image_safe(img_path, mainImage=False, color_depth=32, image_scale=1.0)
        
        assert loaded_img is not None
        
        color, freq = mode_color(loaded_img)
        assert color == (0, 0, 0)
        assert freq == 1.0
    
    def test_all_transparent_image(self, temp_dir):
        try:
            from web.main import read_image_safe, mode_color
        except ImportError:
            pytest.skip("Web module not available")
        
        img = np.zeros((50, 50, 4), dtype=np.uint8)
        img[:, :, 3] = 0
        img_path = os.path.join(temp_dir, "transparent.png")
        cv2.imwrite(img_path, img)
        
        loaded_img = read_image_safe(img_path, mainImage=False, color_depth=32, image_scale=1.0)
        
        assert loaded_img is not None
        
        color, freq = mode_color(loaded_img, ignore_alpha=False)
        assert color is None
        assert freq is None


class TestConfigValidation:
    def test_invalid_color_depth(self):
        try:
            from web.main import TilerConfig
        except ImportError:
            pytest.skip("Web module not available")
        
        from pydantic import ValidationError
        
        with pytest.raises(ValidationError):
            TilerConfig(color_depth="invalid")
    
    def test_invalid_image_scale(self):
        try:
            from web.main import TilerConfig
        except ImportError:
            pytest.skip("Web module not available")
        
        from pydantic import ValidationError
        
        with pytest.raises(ValidationError):
            TilerConfig(image_scale="invalid")
    
    def test_invalid_resizing_scales(self):
        try:
            from web.main import TilerConfig
        except ImportError:
            pytest.skip("Web module not available")
        
        from pydantic import ValidationError
        
        with pytest.raises(ValidationError):
            TilerConfig(resizing_scales="not a list")
    
    def test_valid_config(self):
        try:
            from web.main import TilerConfig
        except ImportError:
            pytest.skip("Web module not available")
        
        config = TilerConfig(
            color_depth=32,
            image_scale=1.0,
            resizing_scales=[0.5, 0.4, 0.3],
            pixel_shift_x=5,
            pixel_shift_y=5,
            overlap_tiles=False,
            pool_size=4
        )
        
        assert config.color_depth == 32
        assert config.image_scale == 1.0
        assert config.resizing_scales == [0.5, 0.4, 0.3]


class TestExceptionHandling:
    def test_most_similar_tile_exception(self):
        try:
            from web.main import most_similar_tile
        except ImportError:
            pytest.skip("Web module not available")
        
        import numpy as np
        
        tiles = [
            {'tile': np.zeros((10, 10, 4), dtype=np.uint8), 'mode': (255, 0, 0), 'rel_freq': 1.0},
        ]
        
        result = most_similar_tile("invalid", tiles)
        
        assert len(result) == 2
        assert result[0] == float('inf')
    
    def test_image_boxes_exception(self):
        try:
            from web.main import image_boxes
        except ImportError:
            pytest.skip("Web module not available")
        
        result = image_boxes("invalid", (10, 10), (5, 5))
        
        assert result == []
    
    def test_mode_color_exception(self):
        try:
            from web.main import mode_color
        except ImportError:
            pytest.skip("Web module not available")
        
        result = mode_color(None)
        
        assert result == (None, None)
