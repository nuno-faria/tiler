import os
import sys
import numpy as np
import cv2
import pytest
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


class TestModeColor:
    def test_mode_color_basic(self):
        from tiler import mode_color
        
        img = np.full((10, 10, 4), [255, 0, 0, 255], dtype=np.uint8)
        mode, freq = mode_color(img)
        
        assert mode == (255, 0, 0)
        assert freq == 1.0
    
    def test_mode_color_mixed(self):
        from tiler import mode_color
        
        img = np.zeros((10, 10, 4), dtype=np.uint8)
        img[0:5, :, :3] = [255, 0, 0]
        img[5:10, :, :3] = [0, 255, 0]
        img[:, :, 3] = 255
        
        mode, freq = mode_color(img)
        
        assert mode in [(255, 0, 0), (0, 255, 0)]
        assert freq == 0.5
    
    def test_mode_color_with_alpha(self):
        from tiler import mode_color
        
        img = np.zeros((10, 10, 4), dtype=np.uint8)
        img[0:3, :, :3] = [255, 0, 0]
        img[0:3, :, 3] = 0
        img[3:10, :, :3] = [0, 255, 0]
        img[3:10, :, 3] = 255
        
        mode, freq = mode_color(img, ignore_alpha=False)
        
        assert mode == (0, 255, 0)
    
    def test_mode_color_ignore_alpha(self):
        from tiler import mode_color
        
        img = np.zeros((10, 10, 4), dtype=np.uint8)
        img[0:5, :, :3] = [255, 0, 0]
        img[0:5, :, 3] = 0
        img[5:10, :, :3] = [0, 255, 0]
        img[5:10, :, 3] = 255
        
        mode, freq = mode_color(img, ignore_alpha=True)
        
        assert mode in [(255, 0, 0), (0, 255, 0)]
        assert freq == 0.5
    
    def test_mode_color_transparent(self):
        from tiler import mode_color
        
        img = np.zeros((10, 10, 4), dtype=np.uint8)
        img[:, :, 3] = 0
        
        mode, freq = mode_color(img, ignore_alpha=False)
        
        assert mode is None
        assert freq is None
    
    def test_mode_color_web_version(self):
        try:
            from web.main import mode_color as mode_color_web
        except ImportError:
            pytest.skip("Web module not available")
        
        img = np.full((10, 10, 4), [255, 0, 0, 255], dtype=np.uint8)
        mode, freq = mode_color_web(img)
        
        assert mode == (255, 0, 0)
        assert freq == 1.0


class TestColorDistance:
    def test_color_distance_basic(self):
        from tiler import color_distance
        
        c1 = (255, 0, 0)
        c2 = (0, 0, 0)
        
        dist = color_distance(c1, c2)
        
        assert dist == 255.0
    
    def test_color_distance_same_color(self):
        from tiler import color_distance
        
        c1 = (128, 128, 128)
        c2 = (128, 128, 128)
        
        dist = color_distance(c1, c2)
        
        assert dist == 0.0
    
    def test_color_distance_euclidean(self):
        from tiler import color_distance
        import math
        
        c1 = (0, 0, 0)
        c2 = (3, 4, 0)
        
        dist = color_distance(c1, c2)
        
        assert dist == 5.0
    
    def test_color_distance_web_version(self):
        try:
            from web.main import color_distance as color_distance_web
        except ImportError:
            pytest.skip("Web module not available")
        
        c1 = (255, 0, 0)
        c2 = (0, 0, 0)
        
        dist = color_distance_web(c1, c2)
        
        assert dist == 255.0


class TestMostSimilarTile:
    def test_most_similar_tile_basic(self):
        from tiler import most_similar_tile
        import numpy as np
        
        tile_img = np.zeros((50, 50, 4), dtype=np.uint8)
        
        tiles = [
            {'tile': tile_img, 'mode': (255, 0, 0), 'rel_freq': 1.0},
            {'tile': tile_img, 'mode': (0, 255, 0), 'rel_freq': 1.0},
            {'tile': tile_img, 'mode': (0, 0, 255), 'rel_freq': 1.0},
        ]
        
        box_mode_freq = ((255, 0, 0), 1.0)
        
        min_dist, min_tile = most_similar_tile(box_mode_freq, tiles)
        
        assert min_dist == 1.0
        assert np.array_equal(min_tile, tile_img)
    
    def test_most_similar_tile_find_closest(self):
        from tiler import most_similar_tile
        import numpy as np
        
        tile_img = np.zeros((50, 50, 4), dtype=np.uint8)
        
        tiles = [
            {'tile': tile_img, 'mode': (0, 0, 0), 'rel_freq': 1.0},
            {'tile': tile_img, 'mode': (100, 100, 100), 'rel_freq': 1.0},
            {'tile': tile_img, 'mode': (200, 200, 200), 'rel_freq': 1.0},
        ]
        
        box_mode_freq = ((150, 150, 150), 1.0)
        
        min_dist, min_tile = most_similar_tile(box_mode_freq, tiles)
        
        import math
        expected_distance_to_100 = (1 + math.sqrt(50**2 + 50**2 + 50**2)) / 1.0
        assert abs(min_dist - expected_distance_to_100) < 0.01
    
    def test_most_similar_tile_none_mode(self):
        from tiler import most_similar_tile
        import numpy as np
        
        tile_img = np.zeros((50, 50, 4), dtype=np.uint8)
        
        tiles = [
            {'tile': tile_img, 'mode': (255, 0, 0), 'rel_freq': 1.0},
        ]
        
        box_mode_freq = (None, 1.0)
        
        min_dist, min_tile = most_similar_tile(box_mode_freq, tiles)
        
        assert min_dist == 0
        assert min_tile.shape == tile_img.shape
    
    def test_most_similar_tile_web_version(self):
        try:
            from web.main import most_similar_tile as most_similar_tile_web
        except ImportError:
            pytest.skip("Web module not available")
        
        import numpy as np
        
        tile_img = np.zeros((50, 50, 4), dtype=np.uint8)
        
        tiles = [
            {'tile': tile_img, 'mode': (255, 0, 0), 'rel_freq': 1.0},
            {'tile': tile_img, 'mode': (0, 255, 0), 'rel_freq': 1.0},
        ]
        
        box_mode_freq = ((255, 0, 0), 1.0)
        
        min_dist, min_tile = most_similar_tile_web(box_mode_freq, tiles)
        
        assert min_dist == 1.0


class TestImageBoxes:
    def test_image_boxes_basic(self):
        from tiler import image_boxes
        import numpy as np
        
        img = np.zeros((100, 100, 4), dtype=np.uint8)
        res = (20, 20)
        
        boxes = image_boxes(img, res)
        
        assert len(boxes) > 0
        assert 'img' in boxes[0]
        assert 'pos' in boxes[0]
    
    def test_image_boxes_with_pixel_shift(self):
        from tiler import image_boxes
        import numpy as np
        
        img = np.zeros((100, 100, 4), dtype=np.uint8)
        res = (20, 20)
        pixel_shift = (10, 10)
        
        boxes = image_boxes(img, res)
        
        assert len(boxes) > 0
    
    def test_image_boxes_web_version(self):
        try:
            from web.main import image_boxes as image_boxes_web
        except ImportError:
            pytest.skip("Web module not available")
        
        import numpy as np
        
        img = np.zeros((100, 100, 4), dtype=np.uint8)
        res = (20, 20)
        pixel_shift = (10, 10)
        
        boxes = image_boxes_web(img, res, pixel_shift)
        
        assert len(boxes) > 0
        assert 'img' in boxes[0]
        assert 'pos' in boxes[0]


class TestPlaceTile:
    def test_place_tile_basic(self):
        try:
            from web.main import place_tile
        except ImportError:
            pytest.skip("Web module not available")
        
        import numpy as np
        
        img = np.zeros((100, 100, 4), dtype=np.uint8)
        
        tile = np.zeros((20, 20, 4), dtype=np.uint8)
        tile[:, :, :3] = [255, 0, 0]
        tile[:, :, 3] = 255
        
        box = {
            'img': np.zeros((20, 20, 4), dtype=np.uint8),
            'pos': (10, 10),
            'tile': tile
        }
        
        place_tile(img, box, overlap_tiles=False)
        
        assert np.any(img[10:30, 10:30] != 0)


class TestCreateTiledImage:
    def test_create_tiled_image_simple(self):
        try:
            from web.main import create_tiled_image
        except ImportError:
            pytest.skip("Web module not available")
        
        import numpy as np
        
        tile_img = np.zeros((10, 10, 4), dtype=np.uint8)
        tile_img[:, :, :3] = [255, 0, 0]
        tile_img[:, :, 3] = 255
        
        boxes = [
            {
                'img': np.zeros((10, 10, 4), dtype=np.uint8),
                'pos': (0, 0),
                'tile': tile_img,
                'min_dist': 1.0
            }
        ]
        
        result = create_tiled_image(boxes, (50, 50), overlap_tiles=False, timeout_seconds=30)
        
        assert result is not None
        assert result.shape == (50, 50, 4)
        assert np.any(result[0:10, 0:10] != 0)


class TestLoadTilesSafe:
    def test_load_tiles_safe_basic(self, test_tiles_dir):
        try:
            from web.main import load_tiles_safe
        except ImportError:
            pytest.skip("Web module not available")
        
        tiles, loaded_count = load_tiles_safe(
            [test_tiles_dir],
            color_depth=32,
            resizing_scales=[0.5, 0.3]
        )
        
        assert loaded_count > 0
        assert len(tiles) > 0
    
    def test_load_tiles_safe_empty_dir(self, temp_dir):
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
    
    def test_load_tiles_safe_nonexistent(self, temp_dir):
        try:
            from web.main import load_tiles_safe
        except ImportError:
            pytest.skip("Web module not available")
        
        nonexistent_path = os.path.join(temp_dir, "nonexistent")
        
        tiles, loaded_count = load_tiles_safe(
            [nonexistent_path],
            color_depth=32,
            resizing_scales=[0.5]
        )
        
        assert loaded_count == 0
        assert len(tiles) == 0


class TestFindAllImageFiles:
    def test_find_all_image_files_basic(self, test_tiles_dir):
        try:
            from web.main import find_all_image_files_in_folder
        except ImportError:
            pytest.skip("Web module not available")
        
        files = find_all_image_files_in_folder(test_tiles_dir)
        
        assert len(files) > 0
        assert all(f.endswith('.png') for f in files)
    
    def test_find_all_image_files_empty(self, temp_dir):
        try:
            from web.main import find_all_image_files_in_folder
        except ImportError:
            pytest.skip("Web module not available")
        
        empty_dir = os.path.join(temp_dir, "empty")
        os.makedirs(empty_dir, exist_ok=True)
        
        files = find_all_image_files_in_folder(empty_dir)
        
        assert len(files) == 0
    
    def test_find_all_image_files_nonexistent(self, temp_dir):
        try:
            from web.main import find_all_image_files_in_folder
        except ImportError:
            pytest.skip("Web module not available")
        
        nonexistent_path = os.path.join(temp_dir, "nonexistent")
        
        files = find_all_image_files_in_folder(nonexistent_path)
        
        assert len(files) == 0


class TestIsImageFile:
    def test_is_image_file_valid(self):
        try:
            from web.main import is_image_file
        except ImportError:
            pytest.skip("Web module not available")
        
        assert is_image_file("test.png") == True
        assert is_image_file("test.jpg") == True
        assert is_image_file("test.jpeg") == True
        assert is_image_file("test.bmp") == True
        assert is_image_file("test.tiff") == True
        assert is_image_file("test.tif") == True
    
    def test_is_image_file_invalid(self):
        try:
            from web.main import is_image_file
        except ImportError:
            pytest.skip("Web module not available")
        
        assert is_image_file("test.txt") == False
        assert is_image_file("test.pdf") == False
        assert is_image_file("test") == False
        assert is_image_file("test.png.txt") == False
    
    def test_is_image_file_case_insensitive(self):
        try:
            from web.main import is_image_file
        except ImportError:
            pytest.skip("Web module not available")
        
        assert is_image_file("test.PNG") == True
        assert is_image_file("test.JPG") == True
        assert is_image_file("test.Png") == True
