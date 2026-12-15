"""Image identity belongs only to the prefix index, never the model IDs."""
import base64
import io
import unittest

from PIL import Image
from server.image_input import IMAGE_ID, expand_images
from strategy.decode_worker import prepare_images


def picture(color, level=6):
    buf = io.BytesIO()
    Image.new('RGB', (128, 128), color).save(buf, 'PNG', compress_level=level)
    return {'url': 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()}


class ImagePrefix(unittest.TestCase):
    def test_image_branches(self):
        red, blue = picture('red'), picture('blue')
        ids = [3, IMAGE_ID, 5, IMAGE_ID, 7]
        tokens, payload = expand_images(ids, [red, blue])
        starts = [im['start'] for im in payload['images']]

        def keys(first, second):
            raw, data = expand_images(ids, [first, second])
            self.assertEqual(raw, tokens)
            keys = prepare_images(raw, data).cache_tokens
            self.assertEqual(raw, tokens)
            self.assertEqual([i for i, k in enumerate(keys) if k != tokens[i]], starts)
            self.assertTrue(all(keys[i] < 0 for i in starts))
            return keys

        original = keys(red, blue)
        self.assertEqual(original, keys(picture('red', 0), blue))
        for i, changed in zip(starts, [keys(blue, blue), keys(red, red)]):
            self.assertEqual(original[:i], changed[:i])
            self.assertNotEqual(original[i], changed[i])
        self.assertIsNone(prepare_images([3, 5, 7], None))


if __name__ == '__main__':
    unittest.main()
